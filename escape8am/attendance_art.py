# YinBoquan DSC2509054
from functools import lru_cache
import pygame as pg
from .game import ATTENDANCE_FADE_DURATION, ATTENDANCE_RISE_DURATION, HEIGHT, Game, Scene
from .paths import ASSETS_DIR
ATTENDANCE_TOP = 8
ATTENDANCE_HEIGHT = 608

# YinBoquan DSC2509054
class AttendanceArt:

    # YinBoquan DSC2509054
    def __init__(self):
        self.signed_in_card = self._load_card('signed-in')
        self.absent_card = self._load_card('absent')

    # This helper does not use object data.
    # YinBoquan DSC2509054
    @staticmethod
    def _load_card(status):
        image = pg.image.load(ASSETS_DIR / f'attendance-{status}.png').convert()
        visible_height = round(image.get_height() * 0.85)
        return image.subsurface((0, 0, image.get_width(), visible_height))

    # Reuse recent images instead of drawing them every frame.
    # YinBoquan DSC2509054
    @lru_cache(maxsize=4)
    def _scaled_cards(self, height):
        width = max(1, round(height * self.signed_in_card.get_width() / self.signed_in_card.get_height()))
        size = (width, height)
        signed_in = pg.transform.smoothscale(self.signed_in_card, size)
        absent = pg.transform.smoothscale(self.absent_card, size)
        return (signed_in, absent)

    # AI help
    def draw(self, output, game, center_x=None):
        scale = output.get_height() / HEIGHT
        signed_in, absent = self._scaled_cards(max(1, round(ATTENDANCE_HEIGHT * scale)))
        if game.escaped:
            card = signed_in
        else:
            card = absent
        if center_x is None:
            cx = output.get_width() // 2
        else:
            cx = center_x
        top = round(ATTENDANCE_TOP * scale)
        rect = card.get_rect(midtop=(cx, top))
        is_failure = game.scene is Scene.ABSENT and (not game.escaped)
        if game.scene is Scene.SUCCESS or is_failure:
            progress = min(1.0, game.scene_time / ATTENDANCE_RISE_DURATION)
            ease = progress ** 2 * (3 - 2 * progress)
            rect.top += round((output.get_height() - rect.top) * (1 - ease))
        output.blit(card, rect)
        if game.scene is Scene.ABSENT and game.escaped:
            fade = min(1.0, game.scene_time / ATTENDANCE_FADE_DURATION)
            absent.set_alpha(round(255 * fade))
            output.blit(absent, rect)
            absent.set_alpha(None)
