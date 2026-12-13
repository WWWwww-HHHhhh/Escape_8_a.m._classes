# WuYuhao DSC2509044
import sys
from time import monotonic
from typing import TYPE_CHECKING
import pygame as pg
from escape8am.game import HEIGHT, WIDTH, Action, Game, Scene
from escape8am.gestures import START_HOLD_SECONDS, GestureInput
from escape8am.presentation import GESTURE_NAMES, Screen
from escape8am.sound import Sounds

# WuYuhao DSC2509044
if TYPE_CHECKING:
    from escape8am.hand_tracking import Frame, HandCamera


# WuYuhao DSC2509044
TRACKING_TIMEOUT = 0.55


# WuYuhao DSC2509044
class App:
    # AI help
    def __init__(self):
        pg.mixer.pre_init(22050, -16, 1, 512)
        pg.init()
        pg.display.set_caption("Escape the 8 AM Class")
        self.window = pg.display.set_mode((WIDTH, HEIGHT), pg.RESIZABLE)
        self.screen = Screen()
        self.clock = pg.time.Clock()
        self.audio = Sounds()
        self.game = Game(notify=self.audio.play)
        self.controls = GestureInput()
        self.frame: Frame | None = None
        self.frame_stamp = -1.0
        self.start_hold_since: float | None = None
        self.start_progress = 0.0
        self.running = True
        self.camera = self.start_camera()

    # WuYuhao DSC2509044
    def start_camera(self) -> "HandCamera":
        try:
            from escape8am.hand_tracking import HandCamera
            return HandCamera()
        except ImportError as error:
            pg.quit()
            installer = "bash Play.command" if sys.platform == "darwin" else "Install.cmd"
            raise SystemExit(f"Camera dependencies unavailable. Run {installer}. {error}") from error

    # WuYuhao DSC2509044
    def start_run(self):
        self.start_hold_since = None
        self.start_progress = 0.0
        self.controls.target = None
        self.game.start()

    # WuYuhao DSC2509044
    def viewport(self) -> pg.Rect:
        width, height = self.window.get_size()
        scale = min(width / WIDTH, height / HEIGHT)
        result = pg.Rect(0, 0, max(1, round(WIDTH * scale)), max(1, round(HEIGHT * scale)))
        result.center = (width // 2, height // 2)
        return result

    # AI help
    def read_camera(self, now: float) -> tuple[float | None, str]:
        self.frame = self.camera.latest()
        if self.frame and self.frame.timestamp != self.frame_stamp:
            self.frame_stamp = self.frame.timestamp
            points = self.frame.points or []
            action = self.controls.feed(points, self.frame_stamp)
            if action is not None and not self.game.ending_ready:
                self.game.control(action)
            elif action is Action.PAUSE:
                self.start_run()
        fresh = now - self.controls.last_seen < TRACKING_TIMEOUT
        if self.game.scene is Scene.TITLE:
            self._update_start_hold(now, pointing=fresh and self.controls.steering)
        self.game.tracking_hold = self.game.scene is Scene.RUN and not fresh
        if not fresh:
            return None, ""
        conf = f" ({round(self.controls.confidence * 100)}%)" if self.controls.classifier.ready and self.controls.confidence > 0 else ""
        if self.controls.candidate:
            label = f"{GESTURE_NAMES[self.controls.candidate]}{conf}"
        elif self.controls.steering:
            label = f"Index finger: steer{conf}"
        elif self.frame and self.frame.points:
            label = "Point to steer"
        else:
            label = ""
        return self.controls.target, label

    # AI help
    def _update_start_hold(self, now: float, pointing: bool):
        if not pointing:
            self.start_hold_since = None
            self.start_progress = 0.0
            return
        if self.start_hold_since is None:
            self.start_hold_since = now
        elapsed = now - self.start_hold_since
        self.start_progress = min(1.0, elapsed / START_HOLD_SECONDS)
        if self.start_progress >= 1.0:
            self.start_run()

    # AI help
    def run(self):
        try:
            while self.running:
                dt = min(self.clock.tick(60) / 1000.0, 0.05)
                for event in pg.event.get():
                    if event.type == pg.QUIT:
                        self.running = False
                target, gesture = self.read_camera(monotonic())
                self.game.update(dt, target)
                self.audio.update(self.game, dt)
                view = self.viewport()
                surface = self.screen.render(
                    self.game, self.frame, gesture, self.start_progress, output_size=view.size,
                )
                if view.size != self.window.get_size():
                    self.window.fill((10, 15, 26))
                image = surface if view.size == surface.get_size() else pg.transform.scale(surface, view.size)
                self.window.blit(image, view)
                pg.display.flip()
        finally:
            self.camera.close()
            pg.quit()


# WuYuhao DSC2509044
def main():
    app = App()
    app.run()
# WuYuhao DSC2509044
main()
