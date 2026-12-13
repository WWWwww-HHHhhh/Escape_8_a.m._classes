# AI help
from functools import lru_cache
from math import cos, pi, sin
from os import name as os_name
from pathlib import Path
import pygame as pg
from .attendance_art import AttendanceArt
from .cat_art import CatArt
from .character import RunnerArt
from .game import ATTENDANCE_FADE_DURATION, ATTENDANCE_RISE_DURATION, BRIDGE_LENGTH, CRASH_DURATION, CRASH_FPS, CURVED_ROOF_BUILDINGS, DORM_ARRIVAL_DURATION, HEIGHT, INTRO_CHECKIN_END, INTRO_DURATION, INTRO_SIGNIN_END, LANES, OBSTACLE_STYLES, PLAYER_Y, PET_DURATION, ROAD_LEFT, ROAD_RIGHT, START_SPEED, WIDTH, Action, Game, Scene
from .gestures import START_HOLD_SECONDS
from .paths import ASSETS_DIR
INK = (18, 26, 43)
PANEL = (25, 37, 57)
PANEL_LIGHT = (38, 54, 75)
BORDER = (58, 79, 106)
PAPER = (243, 246, 250)
MUTED = (164, 181, 201)
CYAN = (113, 229, 215)
AMBER = (255, 203, 110)
CREAM = (255, 246, 228)
NAVY = (17, 43, 72)
TERRACOTTA = (173, 62, 39)
GREEN = (29, 107, 84)
QUIET_INK = (88, 76, 66)
STONE = (234, 217, 192)
MORTAR = (202, 171, 140)
BRICK = (188, 104, 75)
BRICK_EDGE = (136, 72, 51)
CURB = (224, 219, 206)
CURB_EDGE = (158, 151, 138)
LANE_MARK = (255, 247, 225)
WARM_SHADOW = (145, 113, 84)
BAR_TRACK = (208, 224, 211)
TITLE_BACKGROUND = ASSETS_DIR / 'campus-gate.jpg'
COURTYARD_BACKGROUND = ASSETS_DIR / 'campus-courtyard.jpg'
ROAD_TILE = ASSETS_DIR / 'xmum-road-tile.png'
BRIDGE_WOOD_TILE = ASSETS_DIR / 'bridge-wood-tile.png'
BRIDGE_WATER_TILE = ASSETS_DIR / 'bridge-water-tile.png'
CRASH_FRAMES_DIR = ASSETS_DIR / 'crash-frames'
DORM_CARTOON = ASSETS_DIR / 'dorm-lingyun8-cartoon.jpg'
GESTURE_ICONS = ASSETS_DIR / 'gesture-icons.png'
ICON_WIDTH = 48
CAMERA_PANEL = pg.Rect(843, 85, 254, 285)
CAMERA_RECT = pg.Rect(858, 128, 224, 168)
lane_centers = []
for index in range(len(LANES) - 1):
    lane_centers.append((LANES[index] + LANES[index + 1]) // 2)
LANE_DIVIDERS = tuple(lane_centers)
GESTURE_GUIDE = (('Index finger', 'Dodge buildings', 'Point to steer'), ('V sign', 'Jump over quiz papers', 'V sign to jump'), ('Make a fist', 'Slide under banners', 'Fist to slide'), ('Open palm', 'Pause or resume', 'Open palm to pause'))
FINGERS = ((0, 1, 2, 3, 4), (0, 5, 6, 7, 8), (0, 9, 10, 11, 12), (0, 13, 14, 15, 16), (0, 17, 18, 19, 20))
CAMPUS_SHEET = ASSETS_DIR / 'campus-buildings.png'
ROLL_CALL_CAPTION = 'Teacher: Where is Nai Wa?'
CURVED_ROOF_CROP = (75, 101, 742, 752)
LIBRARY_CROP = (897, 73, 842, 779)
GESTURE_NAMES = {Action.JUMP: 'V sign: jump', Action.SLIDE: 'Fist: slide', Action.PAUSE: 'Open palm: pause / resume'}

# AI help
def use_font(*, heading=False):
    if os_name == 'nt':
        font_dir = Path('C:/Windows/Fonts')
        if heading:
            candidates = ('cambriab.ttf', 'georgiab.ttf')
        else:
            candidates = ('segoeui.ttf', 'arial.ttf')
        for name in candidates:
            path = font_dir / name
            if path.is_file():
                return str(path)
        return None
    if heading:
        family = 'Cambria,Georgia,DejaVu Serif'
    else:
        family = 'Segoe UI,Arial,DejaVu Sans'
    return pg.font.match_font(family, bold=heading)

# AI help
def use_cjk_font():
    if os_name == 'nt':
        font_dir = Path('C:/Windows/Fonts')
        for name in ('msyhbd.ttc', 'msyh.ttc', 'simhei.ttf'):
            if (font_dir / name).is_file():
                return str(font_dir / name)
        return pg.font.match_font('Microsoft YaHei,SimHei')
    for path in ('/System/Library/Fonts/Hiragino Sans GB.ttc', '/System/Library/Fonts/STHeiti Medium.ttc', '/System/Library/Fonts/Supplemental/Songti.ttc'):
        if Path(path).is_file():
            return path
    return pg.font.match_font('Hiragino Sans GB,PingFang SC,Noto Sans CJK SC,WenQuanYi Micro Hei')

# YinBoquan DSC2509054
class Screen:

    # AI help
    def __init__(self):
        self.surface = pg.Surface((WIDTH, HEIGHT)).convert()
        self.runner_art = RunnerArt()
        self.cat_art = CatArt()
        self.buildings = self._load_buildings()
        self.attendance_art = AttendanceArt()
        card = self.attendance_art.signed_in_card
        card_h = 468
        card_w = round(card_h * card.get_width() / card.get_height())
        self.intro_signin_card = pg.transform.smoothscale(card, (card_w, card_h)).convert()
        self.font_path = use_font()
        self.heading_font = use_font(heading=True)
        self.cjk_font_path = use_cjk_font() or self.font_path
        self.fonts = {}
        self.preview = None
        self.preview_stamp = -1.0
        self.dim = pg.Surface((WIDTH, HEIGHT), pg.SRCALPHA).convert_alpha()
        self.dim.fill((9, 15, 30, 174))
        self.title_background = self._load_title_background()
        self.gesture_icons = pg.image.load(GESTURE_ICONS).convert_alpha()
        self.road_tile = self._load_track_tile(ROAD_TILE)
        self.road_strip = self._tile_surface(self.road_tile, self.road_tile.get_width(), HEIGHT + self.road_tile.get_height())
        self.bridge_deck_tile = self._load_track_tile(BRIDGE_WOOD_TILE)
        self.bridge_deck_strip = self._tile_surface(self.bridge_deck_tile, self.bridge_deck_tile.get_width(), HEIGHT + self.bridge_deck_tile.get_height())
        self.lake_tile = pg.image.load(BRIDGE_WATER_TILE).convert()
        self.lake_strip = self._tile_surface(self.lake_tile, 320 + self.lake_tile.get_width(), HEIGHT + self.lake_tile.get_height())
        self.bridge_shadow = pg.Surface((14, HEIGHT), pg.SRCALPHA).convert_alpha()
        self.bridge_shadow.fill((28, 48, 46, 86))
        self.crash_frame_paths = sorted(CRASH_FRAMES_DIR.glob('frame_*.jpg'))
        self.dorm_scene = self._load_dorm_scene()
        self.courtyard = self._build_courtyard()

    # Reuse recent images instead of drawing them every frame.
    # AI help
    @lru_cache(maxsize=384)
    def _text_image(self, value, size, color, bold, heading=False, cjk=False):
        key = (size, bold, heading, cjk)
        if key not in self.fonts:
            if cjk:
                font_path = self.cjk_font_path
            elif heading:
                font_path = self.heading_font
            else:
                font_path = self.font_path
            self.fonts[key] = pg.font.Font(font_path, size)
            self.fonts[key].set_bold(bold if not heading else font_path is None)
        return self.fonts[key].render(value, True, color)

    # YinBoquan DSC2509054
    def text(self, value, x, y, size=22, color=PAPER, bold=False, center=False, *, heading=False, cjk=False):
        image = self._text_image(value, size, color, bold, heading, cjk)
        if center:
            area = image.get_rect(center=(x, y))
        else:
            area = image.get_rect(topleft=(x, y))
        self.surface.blit(image, area)

    # YinBoquan DSC2509054
    def box(self, color, rect, radius=12, border=None):
        pg.draw.rect(self.surface, color, rect, border_radius=radius)
        if border:
            pg.draw.rect(self.surface, border, rect, width=1, border_radius=radius)

    # YinBoquan DSC2509054
    def progress_bar(self, rect, fraction, track, fill, *, minimum_width=0):
        radius = rect.height // 2
        self.box(track, rect, radius)
        width = max(minimum_width, round(rect.width * fraction))
        if width:
            self.box(fill, (rect.x, rect.y, width, rect.height), radius)

    # YinBoquan DSC2509054
    def campus_card(self, rect, radius=15):
        pg.draw.rect(self.surface, WARM_SHADOW, pg.Rect(rect).move(2, 3), border_radius=radius)
        pg.draw.rect(self.surface, CREAM, rect, border_radius=radius)
        pg.draw.rect(self.surface, NAVY, rect, width=2, border_radius=radius)

    # This helper does not use object data.
    # YinBoquan DSC2509054
    @staticmethod
    def _load_title_background():
        photo = pg.image.load(TITLE_BACKGROUND).convert()
        crop_height = round(photo.get_width() * HEIGHT / WIDTH)
        top = round((photo.get_height() - crop_height) * 0.65)
        crop = photo.subsurface((0, top, photo.get_width(), crop_height))
        return pg.transform.smoothscale(crop, (WIDTH, HEIGHT))

    # This helper does not use object data.
    # YinBoquan DSC2509054
    @staticmethod
    def _tile_surface(tile, total_width, total_height):
        strip = pg.Surface((total_width, total_height)).convert()
        tw, th = tile.get_size()
        for y in range(0, total_height, th):
            for x in range(0, total_width, tw):
                strip.blit(tile, (x, y))
        return strip

    # This helper does not use object data.
    # AI help
    @staticmethod
    def _load_track_tile(path):
        tile = pg.image.load(path).convert()
        road_width = ROAD_RIGHT - ROAD_LEFT
        if tile.get_width() == road_width:
            return tile
        height = round(tile.get_height() * road_width / tile.get_width())
        return pg.transform.smoothscale(tile, (road_width, height))

    # This helper does not use object data.
    # AI help
    @staticmethod
    def _load_dorm_scene():
        photo = pg.image.load(DORM_CARTOON).convert()
        crop_height = round(photo.get_width() * HEIGHT / WIDTH)
        if crop_height <= photo.get_height():
            top = (photo.get_height() - crop_height) // 2
            photo = photo.subsurface((0, top, photo.get_width(), crop_height))
        return pg.transform.smoothscale(photo, (WIDTH, HEIGHT)).convert()

    # This helper does not use object data.
    # AI help
    @staticmethod
    def _build_courtyard():
        photo = pg.image.load(COURTYARD_BACKGROUND).convert()
        base = pg.transform.smoothscale(photo, (WIDTH, HEIGHT))
        pg.draw.rect(base, CURB, (ROAD_LEFT - 16, 0, ROAD_RIGHT - ROAD_LEFT + 32, HEIGHT))
        pg.draw.rect(base, STONE, (ROAD_LEFT, 0, ROAD_RIGHT - ROAD_LEFT, HEIGHT))
        for x in (ROAD_LEFT - 16, ROAD_LEFT, ROAD_RIGHT, ROAD_RIGHT + 15):
            pg.draw.line(base, CURB_EDGE, (x, 0), (x, HEIGHT))
        return base

    # AI help
    def corridor(self, game):
        self._draw_scrolling_road(game.distance, game.progress, game.bridge_start_distance, game.elapsed)
        for obstacle in game.obstacles:
            x, y = (obstacle.x, int(obstacle.y))
            if obstacle.cat is None:
                self.obstacle(obstacle.kind, x, y)
            else:
                self.cat_art.draw_obstacle(self.surface, obstacle.cat.key, obstacle.facing, x, y, game.elapsed)
                self.cat_label(obstacle.cat.name, x, y + 18)
        self.runner_art.draw(self.surface, int(game.player_x), PLAYER_Y, game)

    # AI help
    def _draw_scrolling_road(self, distance, progress, bridge_start_distance=None, elapsed=0.0):
        self.surface.blit(self.courtyard, (0, 0))
        tile_h = self.road_tile.get_height()
        src_y = tile_h - int(distance) % tile_h
        self.surface.blit(self.road_strip, (ROAD_LEFT, 0), (0, src_y, ROAD_RIGHT - ROAD_LEFT, HEIGHT))
        pg.draw.line(self.surface, CURB_EDGE, (ROAD_LEFT, 0), (ROAD_LEFT, HEIGHT))
        pg.draw.line(self.surface, CURB_EDGE, (ROAD_RIGHT, 0), (ROAD_RIGHT, HEIGHT))
        mark_height = 54
        offset = int(distance) % (mark_height * 2)
        for y in range(offset - mark_height * 2, HEIGHT, mark_height):
            for x in (ROAD_LEFT - 15, ROAD_RIGHT + 1):
                pg.draw.line(self.surface, CURB_EDGE, (x, y), (x + 14, y))
        if bridge_start_distance is not None:
            self._draw_bridge_segment(distance, bridge_start_distance, elapsed)
        if progress > 0.91:
            finish_y = int(20 + (progress - 0.91) / 0.09 * (PLAYER_Y - 20))
            for index in range(20):
                self.box(CREAM if index % 2 else GREEN, (ROAD_LEFT + index * 30, finish_y, 28, 12), 2)

    # AI help
    def _draw_bridge_segment(self, distance, bridge_start, elapsed):
        enter_y = round(distance - bridge_start)
        exit_y = round(enter_y - BRIDGE_LENGTH)
        if enter_y <= -48 or exit_y >= HEIGHT + 48:
            return
        top_y = max(0, exit_y)
        bot_y = min(HEIGHT, enter_y)
        span_h = bot_y - top_y
        if span_h > 0:
            lake_w, lake_h = self.lake_tile.get_size()
            src_x = lake_w - int(elapsed * 26.0) % lake_w
            src_y = lake_h - int(distance * 0.58 + elapsed * 14.0) % lake_h + top_y
            left_w = ROAD_LEFT - 14
            right_x = ROAD_RIGHT + 14
            right_w = WIDTH - right_x
            self.surface.blit(self.lake_strip, (0, top_y), (src_x, src_y, left_w, span_h))
            self.surface.blit(self.lake_strip, (right_x, top_y), (src_x, src_y, right_w, span_h))
            self.surface.blit(self.bridge_shadow, (ROAD_LEFT - 28, top_y), (0, 0, 14, span_h))
            self.surface.blit(self.bridge_shadow, (ROAD_RIGHT + 14, top_y), (0, 0, 14, span_h))
            deck_h = self.bridge_deck_tile.get_height()
            deck_src_y = deck_h - int(distance) % deck_h + top_y
            self.surface.blit(self.bridge_deck_strip, (ROAD_LEFT, top_y), (0, deck_src_y, ROAD_RIGHT - ROAD_LEFT, span_h))
            self._draw_bridge_rails(distance, top_y, bot_y)
        self._draw_bridge_landings(enter_y, exit_y)

    # AI help
    def _draw_bridge_rails(self, distance, top_y, bot_y):
        span_h = bot_y - top_y
        prev_clip = self.surface.get_clip()
        self.surface.set_clip(pg.Rect(0, top_y, WIDTH, span_h))
        rail_step = 76
        rail_off = int(distance) % rail_step
        for rx in (ROAD_LEFT - 14, ROAD_RIGHT):
            pg.draw.rect(self.surface, (150, 46, 42), (rx, top_y, 14, span_h))
            pg.draw.rect(self.surface, (198, 72, 62), (rx + 2, top_y, 10, span_h))
            pg.draw.line(self.surface, (230, 120, 104), (rx + 4, top_y), (rx + 4, bot_y), 2)
            pg.draw.line(self.surface, (92, 28, 26), (rx, top_y), (rx, bot_y), 1)
            pg.draw.line(self.surface, (92, 28, 26), (rx + 13, top_y), (rx + 13, bot_y), 1)
            for ry in range(rail_off - rail_step, HEIGHT, rail_step):
                if top_y <= ry <= bot_y:
                    pg.draw.rect(self.surface, (166, 48, 44), (rx - 2, ry - 6, 18, 12))
                    pg.draw.rect(self.surface, (96, 28, 26), (rx - 2, ry - 6, 18, 12), 1)
                    pg.draw.line(self.surface, (232, 132, 114), (rx, ry - 4), (rx + 14, ry - 4), 1)
        self.surface.set_clip(prev_clip)

    # AI help
    def _draw_bridge_landings(self, enter_y, exit_y):
        for edge_y, is_entry in ((enter_y, True), (exit_y, False)):
            if -42 <= edge_y <= HEIGHT + 42:
                pg.draw.rect(self.surface, (214, 208, 196), (ROAD_LEFT - 20, edge_y - 9, ROAD_RIGHT - ROAD_LEFT + 40, 18))
                pg.draw.line(self.surface, (132, 124, 112), (ROAD_LEFT - 20, edge_y - 9), (ROAD_RIGHT + 20, edge_y - 9), 2)
                pg.draw.line(self.surface, (132, 124, 112), (ROAD_LEFT - 20, edge_y + 9), (ROAD_RIGHT + 20, edge_y + 9), 2)
                for px in (ROAD_LEFT - 22, ROAD_RIGHT - 2):
                    self.box((178, 44, 42), (px, edge_y - 12, 24, 24), 5, (104, 24, 24))
                if is_entry:
                    bank_y = edge_y + 4
                else:
                    bank_y = edge_y - 26
                for bx, bw in ((0, ROAD_LEFT - 22), (ROAD_RIGHT + 22, WIDTH - (ROAD_RIGHT + 22))):
                    pg.draw.rect(self.surface, (74, 134, 54), (bx, bank_y, bw, 22))
                    for tx in range(bx + 14, bx + bw - 8, 28):
                        pg.draw.circle(self.surface, (98, 162, 66), (tx, bank_y + 11), 11)
                    if is_entry:
                        coping_y = edge_y - 2
                    else:
                        coping_y = edge_y - 5
                    pg.draw.rect(self.surface, (198, 192, 178), (bx, coping_y, bw, 7))

    # This helper does not use object data.
    # AI help
    @staticmethod
    def _load_buildings():
        sheet = pg.image.load(CAMPUS_SHEET).convert_alpha()
        sprites = {}
        for key, crop in ((CURVED_ROOF_BUILDINGS[0], CURVED_ROOF_CROP), ('A3', LIBRARY_CROP)):
            building = sheet.subsurface(crop)
            width = 2 * OBSTACLE_STYLES[key].half_width
            height = round(width * building.get_height() / building.get_width())
            sprites[key] = pg.transform.smoothscale(building, (width, height)).convert_alpha()
        curved_roof = sprites[CURVED_ROOF_BUILDINGS[0]]
        for name in CURVED_ROOF_BUILDINGS:
            sprites[name] = curved_roof
        return sprites

    # AI help
    def obstacle(self, kind, x, y):
        if kind in self.buildings:
            building = self.buildings[kind]
            footprint = building.get_rect(midbottom=(x, y + 6))
            shadow = pg.Rect(footprint.left + 5, y - 7, footprint.width - 10, 19)
            pg.draw.ellipse(self.surface, WARM_SHADOW, shadow)
            self.surface.blit(building, footprint)
            self.obstacle_hint(f'{kind} | DODGE', x, footprint.top - 13, building=True)
            return
        instruction = OBSTACLE_STYLES[kind].instruction
        if kind == 'pop_quiz':
            self._draw_pop_quiz(x, y)
            hint_y = y - 47
        elif kind == 'attendance_banner':
            self._draw_attendance_banner(x, y)
            hint_y = y - 79
        else:
            raise ValueError(f'No drawing defined for obstacle {kind!r}')
        self.obstacle_hint(instruction, x, hint_y)

    # YinBoquan DSC2509054
    def obstacle_hint(self, label, x, y, *, building=False):
        if building:
            fill, ink = (NAVY, CREAM)
        else:
            fill, ink = (CREAM, NAVY)
        text = self._text_image(label, 13, ink, True)
        rect = text.get_rect(center=(x, y))
        self.box(fill, rect.inflate(12, 5), 6, NAVY)
        self.surface.blit(text, rect)

    # YinBoquan DSC2509054
    def _draw_pop_quiz(self, x, y):

        # YinBoquan DSC2509054
        def sheet_shape(points, fill):
            outline = []
            for dx, dy in points:
                outline.append((x + dx, y + dy))
            pg.draw.polygon(self.surface, fill, outline)
            pg.draw.polygon(self.surface, INK, outline, 1)
        # AI help
        pg.draw.ellipse(self.surface, WARM_SHADOW, (x - 64, y - 4, 128, 15))
        sheet_shape(((-57, 2), (-44, -27), (-28, -29), (-24, -34), (-10, -35), (-7, -30), (17, -33), (24, -9), (-47, 6)), (245, 181, 63))
        sheet_shape(((-43, 3), (-30, -5), (17, -33), (24, -9)), (169, 107, 33))
        sheet_shape(((3, -25), (54, -16), (54, -10), (41, 9), (5, 4)), (194, 182, 157))
        sheet_shape(((-1, -25), (47, -19), (47, -13), (35, 8), (-2, 5)), (226, 216, 192))
        sheet_shape(((-8, -27), (38, -23), (35, -9), (25, 9), (-14, 7)), (253, 239, 210))
        pg.draw.polygon(self.surface, (225, 203, 163), ((x + 25, y + 8), (x + 27, y + 1), (x + 32, y - 3)))
        self.box((164, 44, 52), (x - 5, y - 23, 37, 12), 2)
        self.text('POP QUIZ', x + 13, y - 17, 9, (255, 243, 216), True, True)
        for row in (-7, -1):
            pg.draw.rect(self.surface, (120, 116, 103), (x - 7, y + row, 4, 4), 1)
            pg.draw.line(self.surface, (120, 116, 103), (x, y + row + 2), (x + 22, y + row + 2))

    # AI help
    def _draw_attendance_banner(self, x, y):
        pg.draw.ellipse(self.surface, WARM_SHADOW, (x - 72, y + 2, 144, 14))
        for post in (x - 61, x + 61):
            self.box((103, 119, 136), (post - 10, y + 3, 20, 8), 3, INK)
            self.box((233, 171, 66), (post - 3, y - 68, 6, 74), 3)
            pg.draw.circle(self.surface, AMBER, (post, y - 66), 5)
        cloth = ((x - 59, y - 65), (x, y - 62), (x + 59, y - 65), (x + 56, y - 39), (x, y - 42), (x - 56, y - 39))
        pg.draw.polygon(self.surface, (41, 61, 118), cloth)
        pg.draw.polygon(self.surface, INK, cloth, 1)
        for inset in (-53, 47):
            pg.draw.line(self.surface, (101, 131, 183), (x + inset, y - 60), (x + inset, y - 44))
        pg.draw.line(self.surface, (125, 150, 195), (x - 48, y - 45), (x + 48, y - 45))
        self.text('8 AM ATTENDANCE', x, y - 53, 12, (255, 238, 198), True, True)

    # YinBoquan DSC2509054
    def cat_label(self, name, x, y):
        label = self._text_image(name, 13, PAPER, True)
        rect = label.get_rect(center=(x, y))
        self.box(INK, rect.inflate(16, 6), 7, BORDER)
        self.surface.blit(label, rect)

    # AI help
    def petting(self, game):
        if game.active_cat is None or game.active_cat.cat is None:
            return
        cat = game.active_cat.cat
        self.surface.blit(self.dim, (0, 0))
        frame = pg.Rect(263, 166, 533, 343)
        self.box(PANEL, frame, 18, BORDER)
        self.text(f'Petting {cat.name}', frame.centerx, frame.top + 43, 29, PAPER, True, True)
        if game.timed_out:
            status = 'Time is up.'
        else:
            status = 'The clock is still running.'
        self.text(status, frame.centerx, frame.top + 76, 16, AMBER, center=True)
        self.cat_art.draw_petting(self.surface, cat.key, game.pet_time, frame)
        self.cat_label(cat.name, frame.centerx + 30, frame.bottom - 24)
        bar = pg.Rect(frame.left + 37, frame.bottom - 12, frame.width - 74, 4)
        self.progress_bar(bar, game.pet_time / PET_DURATION, PANEL_LIGHT, CYAN)

    # AI help
    def _draw_camera_feed(self, frame, rect):
        self.box(STONE, rect, 6, MORTAR)
        if frame is None or frame.preview_rgb is None:
            self.text('Waiting for camera', *rect.center, 18, QUIET_INK, center=True)
            return
        if self.preview is None or frame.timestamp != self.preview_stamp:
            rgb = frame.preview_rgb
            size = (rgb.shape[1], rgb.shape[0])
            image = pg.image.frombuffer(rgb, size, 'RGB').convert()
            if size == rect.size:
                self.preview = image
            else:
                self.preview = pg.transform.scale(image, rect.size)
            self.preview_stamp = frame.timestamp
        self.surface.blit(self.preview, rect)
        if frame.points:
            dots = []
            for x, y in frame.points:
                dots.append((rect.left + int(x * rect.width), rect.top + int(y * rect.height)))
            previous_clip = self.surface.get_clip()
            self.surface.set_clip(rect)
            for finger in FINGERS:
                finger_points = []
                for index in finger:
                    finger_points.append(dots[index])
                pg.draw.lines(self.surface, CYAN, False, finger_points, 2)
            pg.draw.circle(self.surface, AMBER, dots[8], 6)
            self.surface.set_clip(previous_clip)

    # AI help
    def camera_card(self, frame, gesture, progress=0.0):
        self.campus_card(CAMERA_PANEL)
        self.text('Camera preview', 859, 99, 22, NAVY, heading=True)
        pg.draw.circle(self.surface, GREEN if frame and frame.points else MORTAR, (1072, 111), 4)
        self._draw_camera_feed(frame, CAMERA_RECT)
        if frame:
            status = frame.status
        else:
            status = 'Opening camera...'
        self.text(gesture or status, 860, 308, 15, GREEN if gesture else QUIET_INK)
        if progress:
            self.progress_bar(pg.Rect(860, 340, 221, 6), progress, BAR_TRACK, GREEN, minimum_width=1)

    # AI help
    def title(self, frame, gesture, start_progress, duration):
        self.surface.blit(self.title_background, (0, 0))
        panel = pg.Rect(46, 76, 676, 554)
        self.campus_card(panel, 23)
        center = panel.centerx
        self.box(CREAM, (center - 81, 97, 162, 54), 25, NAVY)
        self.text('07:59', center, 122, 36, NAVY, center=True, heading=True)
        for side in (-1, 1):
            for y, dy in ((111, -8), (123, 0), (135, 8)):
                pg.draw.line(self.surface, TERRACOTTA, (center + side * 94, y), (center + side * 111, y + dy), 3)
        self.text('Escape the 8 AM Class', center, 197, 51, NAVY, center=True, heading=True)
        pg.draw.lines(self.surface, TERRACOTTA, False, [(center - 167, 241), (center - 78, 235), (center + 45, 235), (center + 124, 239), (center + 167, 244)], 5)
        self.text('Get out before roll call.', center, 283, 31, NAVY, center=True, heading=True)
        for index, (label, help_text, _) in enumerate(GESTURE_GUIDE):
            x = panel.left + 42 + index % 2 * 302
            y = 324 + index // 2 * 103
            self.box(CREAM, (x, y, 286, 89), 14, NAVY)
            icon_area = pg.Rect(index * ICON_WIDTH, 0, ICON_WIDTH, self.gesture_icons.get_height())
            self.surface.blit(self.gesture_icons, (x + 11, y + 14), icon_area)
            pg.draw.line(self.surface, GREEN, (x + 70, y + 19), (x + 70, y + 70))
            self.text(label, x + 83, y + 13, 22, GREEN, heading=True)
            self.text(help_text, x + 83, y + 48, 18, NAVY, True)
        start_hint = f'Hold your index finger in view for {START_HOLD_SECONDS:g} seconds to start.'
        self.text(start_hint, center, 578, 23, TERRACOTTA, center=True, heading=True)
        self.camera_card(frame, gesture, start_progress)
        self.campus_card((843, 395, 254, 162))
        self.text('Class starts at', 970, 417, 21, NAVY, center=True, heading=True)
        self.text('08:00', 970, 461, 46, NAVY, center=True, heading=True)
        self.text(f'Run time limit: {duration:g} sec', 970, 506, 19, NAVY, True, True)
        self.text('Cats cost three seconds.', 970, 532, 15, QUIET_INK, center=True)

    # AI help
    def hud(self, game, frame, gesture, *, show_left=True):
        if show_left:
            self.campus_card((25, 85, 179, 278))
            remaining = max(0, int(game.duration - game.elapsed + 0.99))
            self.text('Time to roll call', 41, 107, 18, NAVY, heading=True)
            self.text(f'{remaining:02d} sec', 40, 135, 39, TERRACOTTA, heading=True)
            self.text('Exit progress', 42, 213, 18, NAVY, heading=True)
            self.progress_bar(pg.Rect(42, 250, 145, 8), game.progress, BAR_TRACK, GREEN)
            self.text(f'{round(game.progress * 100):02d}%', 42, 271, 26, NAVY, heading=True)
            self.text(f'Pace   {game.speed / START_SPEED:.1f}x', 42, 321, 18, NAVY, heading=True)
        self.camera_card(frame, gesture)
        self.campus_card((843, 395, 254, 163))
        self.text('Controls', 860, 407, 22, NAVY, heading=True)
        for index, (_, _, label) in enumerate(GESTURE_GUIDE):
            self.text(label, 860, 442 + 24 * index, 18, NAVY)

    # YinBoquan DSC2509054
    def prompt(self, headline, caption, footer=''):
        self.surface.blit(self.dim, (0, 0))
        self.box(PANEL, (300, 237, 520, 245), 18, BORDER)
        self.text(headline, 560, 311, 47, AMBER, True, True)
        self.text(caption, 560, 381, 23, PAPER, center=True)
        if footer:
            self.text(footer, 560, 435, 16, MUTED, center=True)

    # AI help
    def ending(self, game, output_size):
        if game.escaped:
            self.surface.blit(self.dorm_scene, (0, 0))
        else:
            self.corridor(game)
        self.surface.blit(self.dim, (0, 0))
        card_center_x = WIDTH // 2
        if game.scene is Scene.ROLL_CALL:
            pill = pg.Rect(WIDTH // 2 - 220, 636, 440, 46)
            self.box(CREAM, pill, 14, NAVY)
            self.text(ROLL_CALL_CAPTION, pill.centerx, pill.centery, 22, TERRACOTTA, True, True)
        if game.ending_ready:
            if game.escaped:
                base_duration = ATTENDANCE_FADE_DURATION
            else:
                base_duration = ATTENDANCE_RISE_DURATION
            anim_t = max(0.0, game.scene_time - base_duration)
            slide = min(1.0, anim_t / 0.55)
            ease = 1.0 - (1.0 - slide) ** 3
            card_center_x = round(WIDTH // 2 - 242 * ease)
            self._draw_ending_story_card(game, ease, anim_t)
        output = self.surface
        if output_size != output.get_size():
            output = pg.transform.scale(output, output_size)
        scaled_cx = round(card_center_x * output.get_width() / WIDTH)
        self.attendance_art.draw(output, game, center_x=scaled_cx)
        return output

    # AI help
    def _draw_ending_story_card(self, game, ease, anim_t):
        slide_x = round(140 * (1.0 - ease))
        card = pg.Rect(542 + slide_x, 96, 524, 526)
        self.campus_card(card, 22)
        header = pg.Rect(card.centerx - 178, card.top + 24, 356, 38)
        self.box(TERRACOTTA, header, 12, CREAM)
        self.text('8 AM ATTENDANCE WARNING', header.centerx, header.centery, 17, CREAM, True, True)
        nawa_x = card.centerx - 118
        nawa_y = card.top + 174
        bob = 3.0 * abs(sin(anim_t * pi * 2.2))
        self.runner_art.draw_pose(self.surface, nawa_x, nawa_y, progress=0.5, height=bob)
        if game.escaped:
            bubble_text = 'Caught in roll call...'
        else:
            bubble_text = 'Missed the 8 AM class...'
        self._draw_speech_bubble(bubble_text, card.centerx + 46, card.top + 126)
        div_y = card.top + 206
        pg.draw.line(self.surface, TERRACOTTA, (card.left + 44, div_y), (card.right - 44, div_y), 3)
        self.text('Skip class now,', card.centerx, card.top + 252, 34, NAVY, center=True, heading=True)
        self.text('fall behind somehow.', card.centerx, card.top + 296, 34, NAVY, center=True, heading=True)
        self.text('今日旷课，日后落伍', card.centerx, card.top + 354, 28, TERRACOTTA, center=True, cjk=True)
        if game.escaped:
            summary = 'Reached Ling Yun 8 (100%)  |  Status: Absent'
        elif game.timed_out:
            summary = f'Time ran out at {game.progress:.0%}  |  Status: Absent'
        else:
            summary = f'{game.hit_name.title()} hit at {game.progress:.0%}  |  Status: Absent'
        self.text(summary, card.centerx, card.top + 414, 16, QUIET_INK, center=True)
        restart = pg.Rect(card.centerx - 176, card.bottom - 66, 352, 42)
        self.box(GREEN, restart, 12, NAVY)
        self.text('Show an open palm to try again', restart.centerx, restart.centery, 18, CREAM, True, True)

    # AI help
    def _draw_classroom_gate(self, scroll_y, signed_in, t):
        base_y = round(318 + scroll_y)
        if base_y - 180 > HEIGHT:
            return
        center_x = (ROAD_LEFT + ROAD_RIGHT) // 2
        pg.draw.ellipse(self.surface, WARM_SHADOW, (center_x - 245, base_y - 12, 490, 26))
        wall = pg.Rect(center_x - 235, base_y - 148, 470, 148)
        self.box(CREAM, wall, 12, NAVY)
        self.box(TERRACOTTA, (wall.left - 8, wall.top - 12, wall.width + 16, 26), 8, NAVY)
        plaque = pg.Rect(center_x - 126, wall.top + 22, 252, 34)
        self.box(NAVY, plaque, 8, AMBER)
        self.text('A1-203  |  8:00 AM CLASS', plaque.centerx, plaque.centery, 16, CREAM, True, True)
        door_frame = pg.Rect(center_x - 84, wall.top + 64, 168, 84)
        self.box((122, 80, 52), door_frame, 6, INK)
        for side in (-1, 1):
            if side < 0:
                leaf_x = center_x - 78
            else:
                leaf_x = center_x + 3
            leaf = pg.Rect(leaf_x, door_frame.top + 5, 75, 79)
            self.box((166, 114, 74), leaf, 4, (96, 61, 39))
            self.box((198, 224, 236), (leaf.left + 14, leaf.top + 10, 47, 32), 4, (96, 61, 39))
            if side < 0:
                handle_x = leaf.right - 9
            else:
                handle_x = leaf.left + 9
            pg.draw.circle(self.surface, AMBER, (handle_x, leaf.top + 52), 4)

    # AI help
    def _draw_speech_bubble(self, text, x, y):
        label = self._text_image(text, 16, NAVY, True)
        bubble = label.get_rect(center=(x, y)).inflate(26, 16)
        pg.draw.rect(self.surface, WARM_SHADOW, bubble.move(2, 3), border_radius=12)
        self.box(CREAM, bubble, 12, NAVY)
        tail = ((x - 8, bubble.bottom - 1), (x + 8, bubble.bottom - 1), (x, bubble.bottom + 11))
        pg.draw.polygon(self.surface, CREAM, tail)
        pg.draw.lines(self.surface, NAVY, False, (tail[0], tail[2], tail[1]), 2)
        self.surface.blit(label, label.get_rect(center=bubble.center))

    # AI help
    def intro(self, game):
        t = game.scene_time
        center_x = (ROAD_LEFT + ROAD_RIGHT) // 2
        signed_in = t >= INTRO_CHECKIN_END
        self._draw_scrolling_road(game.distance, 0.0)
        self._draw_classroom_gate(game.distance, signed_in, t)
        start_x, start_y = (center_x, 422)
        if t < INTRO_CHECKIN_END:
            bob = 3.0 * abs(sin(t * pi * 3.5))
            self.runner_art.draw_pose(self.surface, start_x, start_y, progress=0.06, height=bob)
            self._draw_speech_bubble('Quick, sign in...', start_x, start_y - 106)
        elif t < INTRO_SIGNIN_END:
            phase = (t - INTRO_CHECKIN_END) / (INTRO_SIGNIN_END - INTRO_CHECKIN_END)
            turn = 0.06 + 0.44 * min(1.0, phase * 1.9)
            hop = 22.0 * max(0.0, sin(min(1.0, phase * 2.2) * pi))
            self.runner_art.draw_pose(self.surface, start_x, start_y, progress=turn, height=hop)
            self._draw_speech_bubble('Signed in! Time to escape!', start_x, start_y - 108 - round(hop))
        else:
            phase = min(1.0, (t - INTRO_SIGNIN_END) / (INTRO_DURATION - INTRO_SIGNIN_END))
            ease = phase * phase * (3.0 - 2.0 * phase)
            x = round(start_x + (center_x - start_x) * ease)
            y = round(start_y + (PLAYER_Y - start_y) * ease)
            turn = 0.5 + 0.5 * min(1.0, phase * 1.8)
            if phase < 0.67:
                hop = 26.0 * sin(min(1.0, phase * 1.5) * pi)
            else:
                hop = 3.0 * abs(sin(game.distance / 32))
            self.runner_art.draw_pose(self.surface, x, y, progress=turn % 1.0, height=hop)
            for index in range(6):
                ly = int((game.distance * 1.8 + index * 125) % (HEIGHT + 80)) - 40
                lx = ROAD_LEFT + 18 + index % 2 * (ROAD_RIGHT - ROAD_LEFT - 36)
                pg.draw.line(self.surface, LANE_MARK, (lx, ly), (lx, ly + 42), 2)

    # AI help
    def _draw_intro_signin_card(self, game):
        t = game.scene_time
        if t < INTRO_CHECKIN_END:
            return
        if t < INTRO_SIGNIN_END:
            pop = min(1.0, (t - INTRO_CHECKIN_END) / 0.3)
            ease = 1.0 - (1.0 - pop) ** 3
            slide_x = round(-260 * (1.0 - ease))
            alpha = round(255 * pop)
        else:
            exit_t = min(1.0, (t - INTRO_SIGNIN_END) / 0.35)
            slide_x = round(-280 * exit_t)
            alpha = round(255 * (1.0 - exit_t))
        if alpha <= 8:
            return
        card_img = self.intro_signin_card.copy()
        card_img.set_alpha(alpha)
        card_rect = card_img.get_rect(midleft=(26 + slide_x, 386))
        frame_rect = card_rect.inflate(14, 14)
        if t < INTRO_SIGNIN_END:
            pg.draw.rect(self.surface, WARM_SHADOW, frame_rect.move(4, 5), border_radius=16)
            self.box(CREAM, frame_rect, 16, GREEN)
        self.surface.blit(card_img, card_rect)
        if t < INTRO_SIGNIN_END:
            badge = pg.Rect(0, 0, 200, 40)
            badge.midbottom = (card_rect.centerx, frame_rect.top + 12)
            self.box(GREEN, badge, 12, CREAM)
            cx, cy = (badge.left + 26, badge.centery)
            pg.draw.lines(self.surface, CREAM, False, [(cx - 6, cy), (cx - 1, cy + 6), (cx + 8, cy - 6)], 3)
            self.text('SIGNED IN!', badge.centerx + 12, badge.centery, 20, CREAM, True, True)

    # AI help
    def dorm_arrival(self, game):
        t = game.scene_time
        phase = min(1.0, t / DORM_ARRIVAL_DURATION)
        self.surface.blit(self.dorm_scene, (0, 0))
        run_t = min(1.0, phase / 0.88)
        ease = run_t * (2.0 - run_t)
        x = round(WIDTH // 2 - 4)
        y = round(712 - 118 * ease)
        scale = 1.48 - 0.82 * ease
        stride = 8.0 * abs(sin(run_t * pi * 6.5)) * scale
        alpha = round(255 * (1.0 - max(0.0, (phase - 0.72) / 0.28)))
        if alpha > 6:
            shadow_w = max(8, round(54 * scale))
            shadow_h = max(4, round(13 * scale))
            shadow = pg.Surface((shadow_w, shadow_h), pg.SRCALPHA)
            pg.draw.ellipse(shadow, (24, 38, 54, round(170 * alpha / 255)), (0, 0, shadow_w, shadow_h))
            self.surface.blit(shadow, shadow.get_rect(center=(x, y)))
            base = self.runner_art.run_frame(run_t * 420.0)
            sprite = pg.transform.smoothscale(base, (max(1, round(base.get_width() * scale)), max(1, round(base.get_height() * scale))))
            sprite.set_alpha(alpha)
            self.surface.blit(sprite, sprite.get_rect(midbottom=(x, y - round(stride))))
            if phase < 0.72:
                self._draw_speech_bubble('Back at Ling Yun 8!', x, y - round(base.get_height() * scale) - 24)

    # Reuse recent images instead of drawing them every frame.
    # YinBoquan DSC2509054
    @lru_cache(maxsize=6)
    def _load_crash_frame(self, index, size):
        image = pg.image.load(self.crash_frame_paths[index]).convert()
        if image.get_size() == size:
            return image
        else:
            return pg.transform.smoothscale(image, size).convert()

    # YinBoquan DSC2509054
    def crash(self, game):
        """Play the pre-baked cartoonized crash video once for its full duration."""
        # AI help
        self.corridor(game)
        self.surface.blit(self.dim, (0, 0))
        center_x = WIDTH // 2
        if self.crash_frame_paths:
            total = len(self.crash_frame_paths)
            idx = min(total - 1, max(0, int(game.scene_time * CRASH_FPS)))
            video_size = (368, 570)
            video_rect = pg.Rect(0, 0, *video_size)
            video_rect.center = (center_x, HEIGHT // 2 - 4)
            frame_card = video_rect.inflate(24, 34)
            frame_card.centery += 4
            self.campus_card(frame_card, 20)
            clip = self._load_crash_frame(idx, video_size)
            self.surface.blit(clip, video_rect)
            pg.draw.rect(self.surface, NAVY, video_rect, width=2, border_radius=8)
            bar = pg.Rect(video_rect.left, video_rect.bottom + 8, video_rect.width, 6)
            self.progress_bar(bar, min(1.0, game.scene_time / CRASH_DURATION), BAR_TRACK, TERRACOTTA)

    # AI help
    def render(self, game, frame, gesture, start_progress, output_size=(WIDTH, HEIGHT)):
        if game.scene is Scene.TITLE:
            self.title(frame, gesture, start_progress, game.duration)
            return self.surface
        if game.scene in (Scene.SUCCESS, Scene.ROLL_CALL, Scene.ABSENT):
            return self.ending(game, output_size)
        if game.scene is Scene.INTRO:
            self.intro(game)
            self.hud(game, frame, gesture, show_left=game.scene_time < INTRO_CHECKIN_END)
            self._draw_intro_signin_card(game)
            return self.surface
        if game.scene is Scene.DORM_ARRIVAL:
            self.dorm_arrival(game)
            return self.surface
        if game.scene is Scene.CRASH:
            self.crash(game)
            return self.surface
        self.corridor(game)
        if game.scene is Scene.PETTING or (game.scene is Scene.PAUSED and game.resume_scene is Scene.PETTING):
            self.petting(game)
        self.hud(game, frame, gesture)
        if game.scene is Scene.COUNTDOWN:
            self.prompt(str(max(1, 3 - int(game.scene_time))), 'Get ready to run')
        elif game.scene is Scene.PAUSED:
            self.prompt('Paused', 'Open your palm again to resume')
        elif game.tracking_hold:
            self.prompt('Hand out of view', 'Put your hand back in view', 'Play resumes when tracking returns.')
        return self.surface
