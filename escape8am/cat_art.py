# XuGuangyuan DSC2509049
from math import ceil, floor, sin, tau
from pathlib import Path

# XuGuangyuan DSC2509049
import cv2
import numpy as np
import pygame as pg

# XuGuangyuan DSC2509049
from .campus_cats import CAMPUS_CATS, CAT_VIEWS
from .character import rgba_surface
from .paths import ASSETS_DIR


# XuGuangyuan DSC2509049
CAT_ASSETS = ASSETS_DIR / "cats"
SHADOW = (16, 25, 39)
SHOULDER_RADIUS = 11.5
HAND_RADIUS = 7.5


# XuGuangyuan DSC2509049
def trim_alpha(sprite: pg.Surface) -> pg.Surface:
    return sprite.subsurface(sprite.get_bounding_rect(min_alpha=96)).copy()


# XuGuangyuan DSC2509049
def bounded_scale(sprite: pg.Surface, width: int, height: int) -> pg.Surface:
    sprite_width, sprite_height = sprite.get_width(), sprite.get_height()
    factor = min(width / sprite_width, height / sprite_height)
    size = round(factor * sprite_width), round(factor * sprite_height)
    return pg.transform.smoothscale(sprite, size)


# XuGuangyuan DSC2509049
def smooth(value: float) -> float:
    value = max(0.0, min(1.0, value))
    return value * value * (3 - 2 * value)


# AI help
def load_views(filename: Path) -> dict[str, pg.Surface]:
    sheet = pg.image.load(filename)
    # Some tails reach past the center of the sheet. Isolate each complete
    # silhouette before assigning the four positions in the grid.
    alpha_mask = (pg.surfarray.array_alpha(sheet).T >= 111).astype(np.uint8)
    _, _, stats, _ = cv2.connectedComponentsWithStats(alpha_mask)
    figures = sorted(stats[1:], key=lambda stat: stat[cv2.CC_STAT_AREA], reverse=True)[:4]
    if len(figures) != 4:
        raise ValueError(f"Expected four cat views in {filename.name}")

    # AI help
    by_row = sorted(figures, key=lambda stat: stat[1] + stat[3] / 2)
    top_row = sorted(by_row[:2], key=lambda stat: stat[0])
    bottom_row = sorted(by_row[2:], key=lambda stat: stat[0])
    views = {}
    for facing, stat in zip(CAT_VIEWS, top_row + bottom_row):
        crop = pg.Rect(*stat[:4]).inflate(4, 4).clip(sheet.get_rect())
        views[facing] = sheet.subsurface(crop).copy()
    return views


# XuGuangyuan DSC2509049
def _top_outline(alpha: np.ndarray, width: int) -> np.ndarray:
    """Find and smooth the silhouette's top edge for hand placement."""
    # XuGuangyuan DSC2509049
    solid = alpha >= 148
    top_by_column = np.argmax(solid, axis=0).astype(np.float32)
    visible_columns = np.flatnonzero(solid.any(axis=0))
    outline = np.interp(np.arange(width), visible_columns, top_by_column[visible_columns])
    return np.convolve(np.pad(outline, (3, 3), mode="edge"), np.ones(7) / 7, mode="valid")


# XuGuangyuan DSC2509049
class MovingCat:
    """Animate breathing and a small head/tail motion with a continuous warp."""

    # AI help
    def __init__(self, sprite: pg.Surface):
        sprite = bounded_scale(sprite, 116, 76)
        rgb = pg.surfarray.array3d(sprite).transpose(1, 0, 2).astype(np.float32)
        alpha = pg.surfarray.array_alpha(sprite).T.astype(np.float32)
        self.pixels = np.dstack((rgb * (alpha[..., None] / 255), alpha))
        height, width = alpha.shape
        self.x, self.y = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))
        self.height = height
        position = self.x / (width - 1)
        self.head = np.clip((0.46 - position) / 0.23, 0, 1) ** 2
        self.tail = np.clip((position - 0.72) / 0.28, 0, 1) ** 1.8
        self.width = width

    # AI help
    def frame(self, seconds: float, nuzzle: float = 0.0) -> tuple[pg.Surface, np.ndarray]:
        breathing = sin(seconds * tau / 1.22)
        tail_sway = sin(seconds * tau / 0.96 + 0.32)
        head_sway = sin(seconds * tau / 1.72 + 0.9)
        # Limit the movement near the paws so the cat breathes in place.
        above_paws = 1 - self.y / self.height
        vertical_offset = (
            1.4 * breathing
            + (1.4 * head_sway + 3.0 * nuzzle) * self.head
            + 3.0 * tail_sway * self.tail
        )
        map_y = self.y + above_paws * vertical_offset
        # Move the head slightly toward the palm while keeping the paws planted.
        map_x = self.x + 3.0 * nuzzle * self.head * above_paws
        pixels = cv2.remap(
            self.pixels, map_x.astype(np.float32), map_y.astype(np.float32), cv2.INTER_LINEAR
        )
        alpha = pixels[..., 3]
        rgb = pixels[..., :3] * (255 / np.maximum(alpha[..., None], 1))
        sprite = rgba_surface(
            np.rint(np.clip(rgb, 0, 255)).astype(np.uint8).transpose(1, 0, 2),
            np.rint(np.clip(alpha, 0, 255)).astype(np.uint8).T,
        )
        return sprite, _top_outline(alpha, self.width)


# XuGuangyuan DSC2509049
def rub_at(seconds: float) -> tuple[float, float, float]:
    """Reach for the crown, rub in place, then pull the hand back."""
    # AI help
    reach_in = smooth(seconds / 0.38)
    withdrawal = smooth((seconds - 2.68) / 0.32)
    reach = reach_in * (1 - withdrawal)
    beat = max(0.0, seconds - 0.38) * tau / 0.73
    rub = sin(beat) * reach
    nuzzle = (0.48 + 0.52 * sin(beat - 0.65)) * reach
    return rub, reach, max(0.0, nuzzle)


# XuGuangyuan DSC2509049
def draw_arm(
    surface: pg.Surface,
    shoulder: pg.Vector2,
    hand: pg.Vector2,
    reach: float,
    body: pg.Surface,
    body_rect: pg.Rect,
):
    """Draw the arm as a rounded curve from shoulder to hand."""
    # AI help
    bend = pg.Vector2(shoulder.x + 5 + 11 * reach, max(shoulder.y, hand.y) + 23)
    progress = np.linspace(0, 1, 17, dtype=np.float32)
    anchors = np.array((tuple(shoulder), tuple(bend), tuple(hand)), dtype=np.float32)
    t = progress[:, None]
    curve = (1 - t)**2 * anchors[0] + 2 * (1 - t) * t * anchors[1] + t**2 * anchors[2]

    # AI help
    margin = SHOULDER_RADIUS + 1
    left, top = (floor(value - margin) for value in curve.min(axis=0))
    right, bottom = (ceil(value + margin) for value in curve.max(axis=0))
    pixel_y, pixel_x = np.ogrid[top:bottom, left:right]
    edge_distance = np.full((bottom - top, right - left), -np.inf, dtype=np.float32)
    curve_position = np.zeros_like(edge_distance)
    curve_y = np.zeros_like(edge_distance)
    for index, (start, end) in enumerate(zip(curve, curve[1:])):
        dx, dy = end - start
        projection = (pixel_x - start[0]) * dx + (pixel_y - start[1]) * dy
        fraction = np.clip(projection / (dx**2 + dy**2), 0, 1)
        position = progress[index] + fraction * (progress[index + 1] - progress[index])
        radius = SHOULDER_RADIUS + (HAND_RADIUS - SHOULDER_RADIUS) * position
        axis_y = start[1] + fraction * dy
        segment_edge = radius - np.hypot(pixel_x - start[0] - fraction * dx, pixel_y - axis_y)
        closer = segment_edge > edge_distance
        edge_distance[closer] = segment_edge[closer]
        curve_position[closer] = position[closer]
        curve_y[closer] = axis_y[closer]

    # AI help
    coverage = np.clip(edge_distance + 0.5, 0, 1)
    # Fade the painted shoulder into the body where the two sprites overlap.
    arm_rect = pg.Rect(left, top, right - left, bottom - top)
    overlap = arm_rect.clip(body_rect)
    if overlap:
        body_patch = body.subsurface(overlap.move(-body_rect.x, -body_rect.y))
        body_alpha = pg.surfarray.array_alpha(body_patch).T / 255
        rows = slice(overlap.top - top, overlap.bottom - top)
        columns = slice(overlap.left - left, overlap.right - left)
        shoulder_blend = np.clip((curve_position[rows, columns] - 0.04) / 0.43, 0, 1)
        shoulder_blend = shoulder_blend**2 * (3 - 2 * shoulder_blend)
        coverage[rows, columns] *= 1 - body_alpha * (1 - shoulder_blend)

    # AI help
    light = np.clip(0.64 - 0.48 * (pixel_y - curve_y) / SHOULDER_RADIUS, 0, 1)[..., None]
    arm_color = np.array((200, 132, 31)) + light * np.array((55, 83, 56))
    hand_color = np.array((86, 61, 37)) + light * np.array((49, 40, 22))
    hand_blend = np.clip((curve_position - 0.71) / 0.29, 0, 1)[..., None]
    hand_blend = hand_blend * hand_blend * (3 - 2 * hand_blend)
    rgb = np.rint(arm_color + (hand_color - arm_color) * hand_blend).astype(np.uint8)
    alpha = np.rint(255 * coverage).astype(np.uint8)
    surface.blit(rgba_surface(rgb.transpose(1, 0, 2), alpha.T), (left, top))


# XuGuangyuan DSC2509049
class CatArt:
    # AI help
    def __init__(self):
        self.idle: dict[str, dict[str, dict[int, pg.Surface]]] = {}
        self.moving: dict[str, MovingCat] = {}
        for cat in CAMPUS_CATS:
            views = load_views(CAT_ASSETS / f"{cat.key}.png")
            self.idle[cat.key] = {}
            for facing, sprite in views.items():
                base = bounded_scale(sprite, 76, 50)
                frames = {}
                for lift in (-1, 0, 1):
                    frame = base
                    if lift != 0:
                        size = base.get_width(), base.get_height() + lift
                        frame = pg.transform.smoothscale(base, size)
                    frames[lift] = frame.convert_alpha()
                self.idle[cat.key][facing] = frames
            self.moving[cat.key] = MovingCat(views["left"])
        pose = pg.image.load(CAT_ASSETS / "nawa-crouch.png")
        self.crouch = bounded_scale(trim_alpha(pose), 125, 141).convert_alpha()

    # AI help
    def draw_obstacle(self, surface: pg.Surface, key: str, facing: str, x: int, y: int, seconds: float):
        lift = max(-1, min(1, round(1.3 * sin(seconds * tau / 1.22 + x / 64))))
        sprite = self.idle[key][facing][lift]
        ground = pg.Rect(0, 0, sprite.get_width(), 13)
        ground.center = x, y
        pg.draw.ellipse(surface, SHADOW, ground)
        surface.blit(sprite, sprite.get_rect(midbottom=(x, y + 3)))

    # XuGuangyuan DSC2509049
    def draw_petting(self, surface: pg.Surface, key: str, seconds: float, box: pg.Rect):
        ground_y = box.bottom - 41
        rub, reach, nuzzle = rub_at(seconds)
        cat_sprite, cat_top_outline = self.moving[key].frame(seconds, nuzzle)
        cat_rect = cat_sprite.get_rect(midbottom=(box.centerx + 30, ground_y))

        # AI help
        extra_height = round(15 * (1 - reach))
        crouch_size = (self.crouch.get_width(), self.crouch.get_height() + extra_height)
        crouch_sprite = pg.transform.smoothscale(self.crouch, crouch_size)
        tilt = reach * 4 + rub * 1.25
        shoulder_offset = pg.Vector2(
            crouch_sprite.get_width() * .055, -crouch_sprite.get_height() * .093
        ).rotate(tilt)
        hero_sprite = pg.transform.rotozoom(crouch_sprite, -tilt, 1.0)
        hero_rect = hero_sprite.get_rect(
            midbottom=(box.centerx - 65 + round(4 * reach + 2 * rub), ground_y + 4)
        )
        pg.draw.ellipse(surface, SHADOW, (hero_rect.left + 13, ground_y - 5, hero_rect.width - 27, 17))
        pg.draw.ellipse(surface, SHADOW, (cat_rect.left + 3, ground_y - 7, cat_rect.width - 6, 15))
        surface.blit(hero_sprite, hero_rect)
        surface.blit(cat_sprite, cat_rect)

        # AI help
        shoulder = pg.Vector2(hero_rect.center) + shoulder_offset
        rest_position = shoulder + pg.Vector2(25, 15)
        contact_column = (0.207 + 0.049 * rub - 0.014 * nuzzle) * (cat_rect.width - 1)
        head_top = np.interp(contact_column, np.arange(len(cat_top_outline)), cat_top_outline)
        contact_position = pg.Vector2(
            cat_rect.left + contact_column, cat_rect.top + head_top - HAND_RADIUS + 1.5
        )
        hand_position = rest_position.lerp(contact_position, reach)
        draw_arm(surface, shoulder, hand_position, reach, hero_sprite, hero_rect)
