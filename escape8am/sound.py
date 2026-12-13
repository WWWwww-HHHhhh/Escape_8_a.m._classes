# YinBoquan DSC2509054
from array import array
from math import pi, sin
import pygame as pg
from .game import BRIDGE_LENGTH, DORM_ARRIVAL_DURATION, PLAYER_Y, Game, Scene
from .paths import ASSETS_DIR
AUDIO_DIR = ASSETS_DIR / 'audio'
RUN_SCENES = (Scene.RUN, Scene.PETTING)
CAT_MEOWS = ('cat_0', 'cat_1')
CUTSCENE_CHANNELS = {'crash_bgm': Scene.CRASH, 'warning': Scene.ABSENT, 'call': Scene.ROLL_CALL}
EFFECT_VOLUMES = {'jump': 0.2, 'slide': 0.25, 'hit': 0.15, 'crash_bgm': 0.15, 'warning': 0.4}

# YinBoquan DSC2509054
class Sounds:

    # AI help
    def __init__(self):
        self.effects = {}
        self.special_channels = {}
        self.cat_channel = None
        self.cat_paused = False
        self.cat_wait = 0.0
        self.cat_index = 0
        self.brook_channel = None
        self.duck_channel = None
        self.duck_wait = 0.6
        self.duck_count = 0
        self.music_started = False
        self.music_paused = False
        self.dorm_step_index = -1
        try:
            if not pg.mixer.get_init():
                pg.mixer.init(frequency=22050, size=-16, channels=1)
            pg.mixer.set_num_channels(max(16, pg.mixer.get_num_channels()))
            pg.mixer.set_reserved(7)
            self.special_channels = {}
            for index, name in enumerate(('cat', 'brook', 'duck', 'crash_bgm', 'warning', 'call', 'dorm_step')):
                self.special_channels[name] = pg.mixer.Channel(index)
            effects = {'start': [(392, 0.09), (523, 0.15)], 'signin': [(523, 0.08), (659, 0.08), (784, 0.15)], 'dash': [(330, 0.06), (494, 0.06), (659, 0.13)], 'jump': [(392, 0.06), (659, 0.12)], 'slide': [(327, 0.055), (210, 0.11)], 'hit': [(190, 0.08), (105, 0.13)], 'pet': [(392, 0.12), (494, 0.2)], 'win': [(523, 0.12), (659, 0.12), (784, 0.29)], 'call': [(587, 0.13), (440, 0.21)], 'stamp': [(88, 0.16)], 'warning': [(220, 0.1), (185, 0.18)]}
            for name, notes in effects.items():
                self.effects[name] = self._make(notes)
            for name, filename in {'jump': 'jump.wav', 'slide': 'slide.wav', 'call': 'roll-call.wav', 'start': 'start.wav', 'hit': 'hit.wav', 'pet': 'pet.wav', 'win': 'win.wav', 'stamp': 'stamp.wav', 'warning': 'warning-voice.wav', 'crash_bgm': 'crash-bgm.wav', 'cat_0': 'cat_0.wav', 'cat_1': 'cat_1.wav', 'brook': 'brook.wav', 'duck': 'duck.wav', 'dorm_step': 'dorm-step.wav'}.items():
                path = AUDIO_DIR / filename
                if path.is_file():
                    try:
                        self.effects[name] = pg.mixer.Sound(str(path))
                    except pg.error:
                        pass
        except pg.error:
            self.effects.clear()

    # This helper does not use object data.
    # AI help
    @staticmethod
    def _make(notes):
        rate, _, channels = pg.mixer.get_init()
        samples = array('h')
        for frequency, seconds in notes:
            count = round(rate * seconds)
            for index in range(count):
                amplitude = min(1, index / 110, (count - index) / max(1, count * 0.43))
                t = index / rate
                tone = sin(2 * pi * frequency * t) + 0.16 * sin(4 * pi * frequency * t)
                value = int(5200 * amplitude * tone)
                samples.extend([value] * channels)
        return pg.mixer.Sound(buffer=samples.tobytes())

    # YinBoquan DSC2509054
    def _has_cat_sounds(self):
        for name in CAT_MEOWS:
            if name not in self.effects:
                return False
        return True

    # AI help
    def play(self, name):
        if name == 'pet' and self._has_cat_sounds():
            return
        effect = self.effects.get(name)
        if effect is not None:
            if name in EFFECT_VOLUMES:
                effect.set_volume(EFFECT_VOLUMES[name])
            channel = self.special_channels.get(name)
            if channel is not None:
                channel.play(effect)
            else:
                effect.play()

    # YinBoquan DSC2509054
    def update(self, game, dt):
        """Update audio using the game state after each frame."""
        # AI help
        scene = game.scene
        self._stop_inactive_cutscene_audio(scene)
        self._update_music(scene, game.tracking_hold)
        self._update_dorm_steps(scene, game.scene_time)
        self._update_petting(dt, game)
        bridge_start = game.bridge_start_distance
        on_bridge = scene in RUN_SCENES and (not game.tracking_hold) and (bridge_start is not None) and (PLAYER_Y <= game.distance - bridge_start <= PLAYER_Y + BRIDGE_LENGTH)
        self._update_bridge(dt, on_bridge)

    # YinBoquan DSC2509054
    def _stop_inactive_cutscene_audio(self, scene):
        for name, allowed_scene in CUTSCENE_CHANNELS.items():
            channel = self.special_channels.get(name)
            if channel is not None and scene is not allowed_scene:
                channel.stop()

    # AI help
    def _update_music(self, scene, tracking_hold):
        if not pg.mixer.get_init():
            return
        running = scene in RUN_SCENES or scene is Scene.DORM_ARRIVAL
        paused = scene is Scene.PAUSED or (scene in RUN_SCENES and tracking_hold)
        if paused:
            if self.music_started and (not self.music_paused):
                pg.mixer.music.pause()
                self.music_paused = True
            return
        if not running:
            if self.music_started:
                pg.mixer.music.stop()
            self.music_started = False
            self.music_paused = False
            return
        if not self.music_started:
            path = AUDIO_DIR / 'run-bgm.ogg'
            if not path.is_file():
                return
            try:
                pg.mixer.music.load(str(path))
                pg.mixer.music.set_volume(0.25)
                pg.mixer.music.play(-1, fade_ms=600)
            except pg.error:
                return
            self.music_started = True
        elif self.music_paused:
            pg.mixer.music.unpause()
        self.music_paused = False
        if scene is Scene.PETTING:
            pg.mixer.music.set_volume(0.15)
        else:
            pg.mixer.music.set_volume(0.3)

    # AI help
    def _update_dorm_steps(self, scene, scene_time):
        channel = self.special_channels.get('dorm_step')
        if scene is not Scene.DORM_ARRIVAL:
            self.dorm_step_index = -1
            if channel is not None:
                channel.stop()
            return
        run_t = min(1.0, scene_time / DORM_ARRIVAL_DURATION / 0.88)
        frame = int(run_t * 420.0 / 36.0)
        step_index = (frame - 2) // 4
        if step_index > self.dorm_step_index:
            self.dorm_step_index = step_index
            effect = self.effects.get('dorm_step')
            if effect is not None and channel is not None:
                channel.set_volume(0.6 - 0.25 * run_t)
                channel.play(effect)

    # AI help
    def _update_petting(self, dt, game):
        if game.scene is Scene.PAUSED and game.resume_scene is Scene.PETTING:
            if self.cat_channel is not None and (not self.cat_paused):
                self.cat_channel.pause()
                self.cat_paused = True
            return
        if game.scene is not Scene.PETTING:
            if self.cat_channel is not None:
                self.cat_channel.stop()
                self.cat_channel = None
            self.cat_paused = False
            self.cat_wait = 0.0
            self.cat_index = 0
            return
        if self.cat_paused:
            self.cat_channel.unpause()
            self.cat_paused = False
        if self.cat_index >= len(CAT_MEOWS) or not self._has_cat_sounds():
            return
        self.cat_wait -= dt
        if self.cat_wait > 0 or (self.cat_channel and self.cat_channel.get_busy()):
            return
        effect = self.effects[CAT_MEOWS[self.cat_index]]
        self.cat_channel = self.special_channels['cat']
        self.cat_channel.play(effect)
        self.cat_index += 1
        self.cat_wait = effect.get_length() + 0.6

    # AI help
    def _update_bridge(self, dt, active):
        if not active:
            for channel in (self.brook_channel, self.duck_channel):
                if channel is not None:
                    channel.stop()
            self.brook_channel = None
            self.duck_channel = None
            self.duck_wait = 0.6
            self.duck_count = 0
            return
        brook = self.effects.get('brook')
        if brook and self.brook_channel is None:
            self.brook_channel = self.special_channels['brook']
            self.brook_channel.play(brook, loops=-1, fade_ms=350)
            if self.brook_channel:
                self.brook_channel.set_volume(0.3)
        self.duck_wait -= dt
        duck = self.effects.get('duck')
        if duck and self.duck_wait <= 0:
            self.duck_channel = self.special_channels['duck']
            self.duck_channel.play(duck)
            if self.duck_channel:
                self.duck_channel.set_volume(0.65)
            self.duck_count += 1
            if self.duck_count % 2:
                self.duck_wait = 0.4
            else:
                self.duck_wait = 1.7
