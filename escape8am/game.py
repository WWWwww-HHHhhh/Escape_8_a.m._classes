# WuJietao DSC2509043
from dataclasses import dataclass, field
from enum import Enum, auto
from math import exp
from random import Random
from typing import Callable

# WuJietao DSC2509043
from .campus_cats import CAMPUS_CATS, CAT_VIEWS, CampusCat

# WuJietao DSC2509043
WIDTH, HEIGHT = 1120, 720
ROAD_LEFT, ROAD_RIGHT = 226, 822
PLAYER_Y = 574
PLAYER_HALF_WIDTH = 21
PLAYER_LEFT = ROAD_LEFT + 34
PLAYER_RIGHT = ROAD_RIGHT - 34
LANES = (325, 524, 723)
CURVED_ROOF_BUILDINGS = ("A1", "A2", "A4", "A5")
RUN_DURATION = 60.0
START_SPEED = 310.0
FINISH_SPEED = 840.0
JUMP_DURATION = 0.76
SLIDE_DURATION = 0.88
BRIDGE_START_PROGRESS = 0.285
BRIDGE_LENGTH = 2250.0
PET_DURATION = 3.0
INTRO_CHECKIN_END = 3.2
INTRO_SIGNIN_END = 5.9
INTRO_DURATION = 7.3
DORM_ARRIVAL_DURATION = 2.6
CRASH_FPS = 18.0
CRASH_DURATION = 86 / CRASH_FPS
ATTENDANCE_RISE_DURATION = 1.8
ROLL_CALL_DURATION = 2.85
ATTENDANCE_FADE_DURATION = 0.72
CLOCK_EPSILON = 1e-9


# WuJietao DSC2509043
class Scene(Enum):
    # AI help
    TITLE = auto()
    INTRO = auto()
    COUNTDOWN = auto()
    RUN = auto()
    CRASH = auto()
    DORM_ARRIVAL = auto()
    PETTING = auto()
    PAUSED = auto()
    SUCCESS = auto()
    ROLL_CALL = auto()
    ABSENT = auto()


# WuJietao DSC2509043
class Action(Enum):
    # WuJietao DSC2509043
    JUMP = "Jump"
    SLIDE = "Slide"
    PAUSE = "Pause / resume"


# WuJietao DSC2509043
@dataclass(frozen=True)
class ObstacleStyle:
    # WuJietao DSC2509043
    name: str
    instruction: str
    half_width: int
    action: Action | None = None


# WuJietao DSC2509043
OBSTACLE_STYLES = {
    "cat": ObstacleStyle("campus cat", "Pet", 38),
    "pop_quiz": ObstacleStyle("pop quiz papers", "V sign to jump", 53, Action.JUMP),
    "attendance_banner": ObstacleStyle("attendance banner", "Fist to slide", 65, Action.SLIDE),
    "A3": ObstacleStyle("A3 Building", "Dodge", 74),
    **{label: ObstacleStyle(f"{label} Building", "Dodge", 68) for label in CURVED_ROOF_BUILDINGS},
}


# WuJietao DSC2509043
@dataclass
class Obstacle:
    # WuJietao DSC2509043
    kind: str
    x: int
    y: float = -55.0
    checked: bool = False
    cat: CampusCat | None = None
    facing: str = "front"


# WuJietao DSC2509043
@dataclass
class Game:
    # AI help
    duration: float = RUN_DURATION
    rng: Random = field(default_factory=Random, repr=False)
    notify: Callable[[str], None] = field(default=lambda _: None, repr=False)
    scene: Scene = Scene.TITLE
    scene_time: float = 0.0
    elapsed: float = 0.0
    running_time: float = 0.0
    distance: float = 0.0
    player_x: float = (ROAD_LEFT + ROAD_RIGHT) / 2
    action: Action | None = None
    action_time: float = 0.0
    slide_on_landing: bool = False
    obstacles: list[Obstacle] = field(default_factory=list)
    until_spawn: float = 0.0
    tracking_hold: bool = False
    escaped: bool = False
    best: float = 0.0
    hit_name: str = ""
    timed_out: bool = False
    active_cat: Obstacle | None = None
    pet_time: float = 0.0
    resume_scene: Scene = Scene.RUN
    cat_deck: list[CampusCat] = field(default_factory=list)
    intro_stage: int = 0
    warning_played: bool = False
    bridge_start_distance: float | None = None

    # WuJietao DSC2509043
    @property
    def ending_ready(self) -> bool:
        duration = ATTENDANCE_FADE_DURATION if self.escaped else ATTENDANCE_RISE_DURATION
        return self.scene is Scene.ABSENT and self.scene_time >= duration - CLOCK_EPSILON

    # WuJietao DSC2509043
    @property
    def course_duration(self) -> float:
        return self.duration - min(10.0, self.duration * 0.4)

    # WuJietao DSC2509043
    @property
    def progress(self) -> float:
        return min(1.0, self.running_time / self.course_duration)

    # WuJietao DSC2509043
    @property
    def speed(self) -> float:
        return START_SPEED + (FINISH_SPEED - START_SPEED) * self.progress ** 1.45

    # WuJietao DSC2509043
    @property
    def jump_progress(self) -> float | None:
        if self.action is Action.JUMP:
            return min(1.0, self.action_time / JUMP_DURATION)
        return None

    # WuJietao DSC2509043
    @property
    def height(self) -> float:
        progress = self.jump_progress
        if progress is None:
            return 0.0
        return 68 * 4 * progress * (1 - progress)

    # AI help
    @property
    def effective_action(self) -> Action | None:
        if self.action is Action.JUMP and self.height >= 22:
            return Action.JUMP
        if self.action is Action.SLIDE and self.action_time < 0.78:
            return Action.SLIDE
        return None

    # WuJietao DSC2509043
    def change_scene(self, scene: Scene) -> None:
        self.scene = scene
        self.scene_time = 0
        self.notify({
            Scene.INTRO: "start", Scene.COUNTDOWN: "start",
            Scene.CRASH: "crash_bgm",
            Scene.DORM_ARRIVAL: "win", Scene.SUCCESS: "signin",
            Scene.ROLL_CALL: "call", Scene.ABSENT: "stamp", Scene.PETTING: "pet",
        }.get(scene, ""))

    # WuJietao DSC2509043
    def start(self) -> None:
        self.elapsed = self.running_time = self.distance = 0.0
        self.player_x = (ROAD_LEFT + ROAD_RIGHT) / 2
        self.action = None
        self.action_time = 0
        self.slide_on_landing = False
        self.obstacles.clear()
        self.until_spawn = 0.55
        self.tracking_hold = self.escaped = self.timed_out = False
        self.hit_name = ""
        self.active_cat = None
        self.pet_time = 0.0
        self.resume_scene = Scene.RUN
        self.cat_deck = list(CAMPUS_CATS)
        self.rng.shuffle(self.cat_deck)
        self.intro_stage = 0
        self.warning_played = False
        self.bridge_start_distance = None
        self.change_scene(Scene.INTRO)

    # AI help
    def control(self, action: Action) -> None:
        if action is Action.PAUSE:
            if self.scene in (Scene.RUN, Scene.PETTING):
                self.resume_scene = self.scene
                self.change_scene(Scene.PAUSED)
            elif self.scene is Scene.PAUSED:
                self.change_scene(self.resume_scene)
            return
        if self.scene is not Scene.RUN or self.tracking_hold:
            return
        if self.action is Action.JUMP:
            if action is Action.SLIDE:
                self.slide_on_landing = True
            return
        if self.action is not action:
            self._begin_action(action)

    # WuJietao DSC2509043
    def _begin_action(self, action: Action, elapsed: float = 0.0) -> None:
        self.action = action
        self.action_time = elapsed
        self.slide_on_landing = False
        self.notify("jump" if action is Action.JUMP else "slide")

    # WuJietao DSC2509043
    def spawn_row(self) -> None:
        obstacle_count = 1 + int(self.progress > 0.23 and self.rng.random() < 0.54)
        available = ("pop_quiz", "curved_roof", "A3")
        if self.running_time > 4:
            available += ("attendance_banner",)

        # AI help
        cat_number = len(CAMPUS_CATS) - len(self.cat_deck)
        next_cat_progress = 0.035 + 0.775 * cat_number / (len(CAMPUS_CATS) - 1)
        cat = self.cat_deck.pop() if self.cat_deck and self.progress >= next_cat_progress else None
        for position in self.rng.sample(LANES, obstacle_count):
            if cat is not None:
                self.obstacles.append(Obstacle("cat", position, cat=cat, facing=self.rng.choice(CAT_VIEWS)))
                cat = None
            else:
                kind = self.rng.choice(available)
                if kind == "curved_roof":
                    kind = self.rng.choice(CURVED_ROOF_BUILDINGS)
                self.obstacles.append(Obstacle(kind, position))
        self.until_spawn += (1.84 - 0.57 * self.progress) * self.rng.uniform(0.92, 1.08)

    # WuJietao DSC2509043
    def _start_petting(self, obstacle: Obstacle) -> None:
        self.active_cat = obstacle
        self.pet_time = 0.0
        self.action = None
        self.slide_on_landing = False
        self.change_scene(Scene.PETTING)

    # WuJietao DSC2509043
    def _timeout(self) -> None:
        self.elapsed = self.duration
        self.timed_out = True
        self.active_cat = None
        self.change_scene(Scene.ABSENT)

    # AI help
    def _update_petting(self, dt: float, target_x: float | None) -> None:
        step = min(dt, PET_DURATION - self.pet_time)
        self.elapsed = min(self.duration, self.elapsed + step)
        self.pet_time += step
        if self.elapsed >= self.duration - CLOCK_EPSILON:
            self.elapsed = self.duration
            self.timed_out = True
        if self.pet_time < PET_DURATION - CLOCK_EPSILON:
            return
        if self.timed_out:
            self._timeout()
            return
        self.obstacles = [obstacle for obstacle in self.obstacles if obstacle is not self.active_cat]
        self.active_cat = None
        self.pet_time = 0.0
        self.change_scene(Scene.RUN)
        if dt - step > CLOCK_EPSILON:
            self.update(dt - step, target_x)

    # AI help
    def update(self, dt: float, target_x: float | None) -> None:
        self.scene_time += dt
        if self.scene is Scene.INTRO:
            if self.intro_stage < 1 and self.scene_time >= INTRO_CHECKIN_END:
                self.intro_stage = 1
                self.notify("signin")
            if self.intro_stage < 2 and self.scene_time >= INTRO_SIGNIN_END:
                self.intro_stage = 2
                self.notify("dash")
            if self.scene_time >= INTRO_SIGNIN_END:
                sprint_t = min(1.0, (self.scene_time - INTRO_SIGNIN_END) / (INTRO_DURATION - INTRO_SIGNIN_END))
                ease = sprint_t * sprint_t * (3.0 - 2.0 * sprint_t)
                self.distance += START_SPEED * ease * dt
            if self.scene_time >= INTRO_DURATION:
                self.change_scene(Scene.RUN)
            return
        if self.scene is Scene.COUNTDOWN and self.scene_time >= 3:
            self.change_scene(Scene.RUN)
            return
        if self.scene is Scene.DORM_ARRIVAL:
            if self.scene_time >= DORM_ARRIVAL_DURATION - CLOCK_EPSILON:
                self.change_scene(Scene.SUCCESS)
            return
        if self.scene is Scene.CRASH:
            if self.scene_time >= CRASH_DURATION - CLOCK_EPSILON:
                self.change_scene(Scene.ABSENT)
            return
        if self.scene is Scene.SUCCESS and self.scene_time >= ATTENDANCE_RISE_DURATION - CLOCK_EPSILON:
            self.change_scene(Scene.ROLL_CALL)
            return
        if self.scene is Scene.ROLL_CALL and self.scene_time >= ROLL_CALL_DURATION - CLOCK_EPSILON:
            self.change_scene(Scene.ABSENT)
            return
        if self.scene is Scene.ABSENT:
            if not self.warning_played and self.ending_ready:
                self.warning_played = True
                self.notify("warning")
            return
        if self.scene is Scene.PETTING:
            self._update_petting(dt, target_x)
            return
        if self.scene is not Scene.RUN or self.tracking_hold:
            return

        # AI help
        dt = min(dt, self.duration - self.elapsed, self.course_duration - self.running_time)
        self.elapsed += dt
        self.running_time += dt
        if target_x is not None:
            target = max(PLAYER_LEFT, min(PLAYER_RIGHT, target_x))
            change = target - self.player_x
            max_step = 2900 * dt
            self.player_x += max(-max_step, min(max_step, change * (1 - exp(-44 * dt))))
        if self.action is not None:
            self.action_time += dt
            duration = JUMP_DURATION if self.action is Action.JUMP else SLIDE_DURATION
            if self.action_time >= duration:
                if self.slide_on_landing:
                    self._begin_action(Action.SLIDE, self.action_time - duration)
                else:
                    self.action = None

        # AI help
        travel = self.speed * dt
        self.distance += travel
        if self.bridge_start_distance is None and self.progress >= BRIDGE_START_PROGRESS:
            self.bridge_start_distance = self.distance
        self.until_spawn -= dt
        if self.until_spawn <= 0 and self.running_time < self.course_duration - 1.9:
            self.spawn_row()

        # AI help
        for obstacle in self.obstacles:
            obstacle.y += travel
        touched_cat = None
        for obstacle in self.obstacles:
            if not obstacle.checked and obstacle.y >= PLAYER_Y:
                obstacle.checked = True
                style = OBSTACLE_STYLES[obstacle.kind]
                overlaps = abs(self.player_x - obstacle.x) < style.half_width + PLAYER_HALF_WIDTH
                avoided = style.action is not None and self.effective_action is style.action
                if overlaps and obstacle.cat is not None:
                    touched_cat = obstacle
                elif overlaps and not avoided:
                    self.best = max(self.best, self.running_time)
                    self.hit_name = style.name
                    self.action = None
                    self.notify("hit")
                    self.change_scene(Scene.CRASH)
                    return
        self.obstacles = [obstacle for obstacle in self.obstacles if obstacle.y < HEIGHT + 120]

        # AI help
        if self.running_time >= self.course_duration - CLOCK_EPSILON:
            self.running_time = self.course_duration
            self.best = self.course_duration
            self.escaped = True
            self.action = None
            self.change_scene(Scene.DORM_ARRIVAL)
        elif self.elapsed >= self.duration - CLOCK_EPSILON:
            self._timeout()
        elif touched_cat is not None:
            self._start_petting(touched_cat)
