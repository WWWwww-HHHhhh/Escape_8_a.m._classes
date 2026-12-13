# XuGuangyuan DSC2509049
from dataclasses import dataclass
from math import cos, hypot, pi, sin, tau

# XuGuangyuan DSC2509049
import cv2
import numpy as np
import pygame as pg

# XuGuangyuan DSC2509049
from .game import Action, Game
from .paths import ASSETS_DIR


# XuGuangyuan DSC2509049
SOURCE = ASSETS_DIR / "nawa-views.jpg"
# In spin order: third (back), fourth (right), first (front), second (left).
VIEW_CROPS = (
    (632, 96, 302, 533),
    (940, 96, 228, 533),
    (91, 96, 304, 533),
    (405, 96, 222, 533),
)
SPRITE_HEIGHT = 78


# XuGuangyuan DSC2509049
def rgba_surface(rgb: np.ndarray, alpha: np.ndarray) -> pg.Surface:
    surface = pg.Surface(rgb.shape[:2], pg.SRCALPHA)
    pg.surfarray.blit_array(surface, rgb)
    pixels = pg.surfarray.pixels_alpha(surface)
    pixels[:] = alpha
    del pixels
    return surface


# XuGuangyuan DSC2509049
def extract_view(sheet: pg.Surface, crop: tuple[int, int, int, int]) -> pg.Surface:
    rgb = pg.surfarray.array3d(sheet.subsurface(crop))
    values = rgb.astype(np.float32)
    brightest = values.max(axis=2)
    chroma = brightest - values.min(axis=2)

    # Keep yellow and dark details while making the pale backdrop transparent.
    # AI help
    alpha = np.maximum((chroma - 13) / 24, (185 - brightest) / 42)
    alpha = np.rint(255 * np.clip(alpha, 0, 1)).astype(np.uint8)
    sprite = rgba_surface(rgb, alpha)
    sprite = sprite.subsurface(sprite.get_bounding_rect(min_alpha=24)).copy()
    width = round(sprite.get_width() / sprite.get_height() * SPRITE_HEIGHT)
    return pg.transform.smoothscale(sprite, (width, SPRITE_HEIGHT))


# XuGuangyuan DSC2509049
def with_backpack(sprite: pg.Surface, progress: float) -> pg.Surface:
    """Project a striped mocha backpack around the same turn as the character."""
    # XuGuangyuan DSC2509049
    scale = 3
    width, height = (size * scale for size in sprite.get_size())
    overlay = pg.Surface((width, height), pg.SRCALPHA)
    bag = (186, 146, 112)
    edge = (112, 77, 54)
    pocket = (211, 173, 135)
    stripe = (251, 226, 190)
    angle = tau * (progress % 1)
    side, rear = sin(angle), cos(angle)

    # XuGuangyuan DSC2509049
    def point(x: float, y: float) -> tuple[int, int]:
        return round(x * width), round(y * height)

    # XuGuangyuan DSC2509049
    def line(points, color, thickness: int):
        pg.draw.lines(overlay, color, False, [point(x, y) for x, y in points], thickness * scale)

    # XuGuangyuan DSC2509049
    def panel(x: float, y: float, w: float, h: float, color, radius: int):
        rect = pg.Rect(*point(x, y), *point(w, h))
        pg.draw.rect(overlay, color, rect, border_radius=radius * scale)

    # AI help
    for shoulder in (-1, 1):
        spread = 0.64 + 0.36 * abs(rear)
        center = 0.5 - 0.06 * side
        strap = tuple(
            (center + shoulder * offset * spread, y)
            for offset, y in ((0.14, 0.33), (0.20, 0.43), (0.25, 0.56), (0.23, 0.62))
        )
        opacity = round(255 * (1 - 0.90 * max(0.0, shoulder * side)))
        line(strap, (*edge, opacity), 2)
        line(strap, (*bag, opacity), 1)

    # The pack moves behind the silhouette as the chest comes into view.
    # AI help
    visible = max(0.0, min(1.0, 1 + rear / 0.53))
    bag_width = (0.31 + 0.23 * max(0.0, rear)) * visible
    if bag_width >= 0.038:
        center = 0.5 - 0.30 * side
        left = center - bag_width / 2
        inset = min(0.024, bag_width * 0.15)
        panel(center - bag_width * 0.13, 0.325, bag_width * 0.26, 0.07, edge, 3)
        panel(left, 0.36, bag_width, 0.35, edge, 5)
        panel(left + inset, 0.375, bag_width - 2 * inset, 0.32, bag, 4)
        panel(left + bag_width * 0.13, 0.515, bag_width * 0.74, 0.145, pocket, 3)
        for y in (0.549, 0.586, 0.623):
            line(((left + bag_width * 0.20, y), (left + bag_width * 0.80, y)), stripe, 1)
        if bag_width >= 0.14:
            zip_x = left + bag_width * 0.76
            line(((left + bag_width * 0.24, 0.468), (zip_x, 0.468)), edge, 1)
            line(((zip_x, 0.468), (zip_x, 0.485)), stripe, 1)

    # XuGuangyuan DSC2509049
    result = sprite.copy()
    result.blit(pg.transform.smoothscale(overlay, sprite.get_size()), (0, 0))
    return result


# XuGuangyuan DSC2509049
@dataclass(frozen=True)
class View:
    # XuGuangyuan DSC2509049
    sprite: pg.Surface
    pixels: np.ndarray
    left: np.ndarray
    right: np.ndarray

    # AI help
    @classmethod
    def from_sprite(cls, sprite: pg.Surface) -> "View":
        rgb = pg.surfarray.array3d(sprite).transpose(1, 0, 2).astype(np.float32)
        alpha = pg.surfarray.array_alpha(sprite).T.astype(np.float32)
        pixels = np.dstack((rgb * (alpha[..., None] / 255), alpha))
        silhouette = alpha > 28
        width = sprite.get_width()
        rows = np.flatnonzero(silhouette.any(axis=1))
        left = np.argmax(silhouette, axis=1)
        right = width - 1 - np.argmax(silhouette[:, ::-1], axis=1)
        # Align the silhouette scanline by scanline before blending the views.
        # This keeps the head and limbs from appearing twice at mid-turn.
        y = np.arange(SPRITE_HEIGHT)
        left = np.interp(y, rows, left[rows]).astype(np.float32)
        right = np.interp(y, rows, right[rows]).astype(np.float32)
        return cls(sprite, pixels, left, np.maximum(left + 1, right))


# XuGuangyuan DSC2509049
def warp_to_outline(view: View, position: np.ndarray, rows: np.ndarray) -> np.ndarray:
    source_x = view.left[:, None] + position * (view.right - view.left)[:, None]
    return cv2.remap(view.pixels, source_x, rows, cv2.INTER_LINEAR)


# AI help
def blend_views(first: View, second: View, fraction: float) -> pg.Surface:
    if fraction == 0:
        return first.sprite
    quarter_turn = fraction * pi / 2
    first_width = first.sprite.get_width()
    second_width = second.sprite.get_width()
    width = round(hypot(first_width * cos(quarter_turn), second_width * sin(quarter_turn)))
    weight = fraction * fraction * (3 - 2 * fraction)

    # AI help
    left = (first.left / (first_width - 1) * (1 - weight)
            + second.left / (second_width - 1) * weight) * (width - 1)
    right = (first.right / (first_width - 1) * (1 - weight)
             + second.right / (second_width - 1) * weight) * (width - 1)
    columns = np.arange(width, dtype=np.float32)[None, :]
    position = (columns - left[:, None]) / (right - left)[:, None]
    rows = np.broadcast_to(np.arange(SPRITE_HEIGHT, dtype=np.float32)[:, None], (SPRITE_HEIGHT, width))
    pixels = (warp_to_outline(first, position, rows) * (1 - weight)
              + warp_to_outline(second, position, rows) * weight)

    # XuGuangyuan DSC2509049
    alpha = pixels[..., 3]
    rgb = pixels[..., :3] * (255 / np.maximum(alpha[..., None], 1))
    return rgba_surface(
        np.rint(np.clip(rgb, 0, 255)).astype(np.uint8).transpose(1, 0, 2),
        np.rint(np.clip(alpha, 0, 255)).astype(np.uint8).T,
    )


# XuGuangyuan DSC2509049
def build_splat_sprite() -> pg.Surface:
    """Draw a 3x-supersampled cartoon sprite of Nai Wa faceplanted spread-eagle."""
    # XuGuangyuan DSC2509049
    scale = 3
    w, h = 112 * scale, 78 * scale
    canvas = pg.Surface((w, h), pg.SRCALPHA)
    yellow = (244, 206, 66)
    shade = (218, 168, 42)
    highlight = (255, 229, 118)
    paw = (122, 92, 60)
    outline = (96, 68, 36)
    eye_ring = (104, 174, 86)

    # XuGuangyuan DSC2509049
    def px(x: float, y: float) -> tuple[int, int]:
        return round(x * scale), round(y * scale)

    # AI help
    def limb(start, end, thickness: int):
        p1, p2 = px(*start), px(*end)
        r = thickness * scale
        pg.draw.line(canvas, outline, p1, p2, r * 2 + 4 * scale)
        pg.draw.circle(canvas, outline, p1, r + 2 * scale)
        pg.draw.circle(canvas, outline, p2, r + 2 * scale)
        pg.draw.line(canvas, yellow, p1, p2, r * 2)
        pg.draw.circle(canvas, yellow, p1, r)
        pg.draw.circle(canvas, paw, p2, round(r * 0.95))

    # Spread-eagle arms (upper left/right) and legs (lower left/right) splayed flat!
    # XuGuangyuan DSC2509049
    limb((39, 34), (11, 24), 7)
    limb((73, 34), (101, 24), 7)
    limb((42, 52), (18, 66), 8)
    limb((70, 52), (94, 66), 8)

    # Squished flat chubby torso & head face-down on the ground.
    # AI help
    body = pg.Rect(*px(29, 21), *px(54, 41))
    pg.draw.ellipse(canvas, outline, body.inflate(4 * scale, 4 * scale))
    pg.draw.ellipse(canvas, shade, body)
    pg.draw.ellipse(canvas, yellow, pg.Rect(*px(31, 22), *px(50, 35)))
    pg.draw.ellipse(canvas, highlight, pg.Rect(*px(39, 25), *px(32, 16)))

    # Squished head pressed flat at the top with green-ringed eyes peeking sideways.
    # AI help
    head = pg.Rect(*px(39, 10), *px(34, 24))
    pg.draw.ellipse(canvas, outline, head.inflate(4 * scale, 4 * scale))
    pg.draw.ellipse(canvas, yellow, head)
    for ex in (43, 69):
        pg.draw.circle(canvas, eye_ring, px(ex, 16), 4 * scale)
        pg.draw.circle(canvas, (26, 30, 32), px(ex, 15), 2 * scale)

    # Striped mocha backpack sitting slightly crooked on Nai Wa's flat back.
    # AI help
    bag = pg.Rect(*px(41, 31), *px(30, 22))
    pg.draw.rect(canvas, (112, 77, 54), bag.inflate(3 * scale, 3 * scale), border_radius=6 * scale)
    pg.draw.rect(canvas, (186, 146, 112), bag, border_radius=5 * scale)
    pocket = pg.Rect(*px(45, 41), *px(22, 9))
    pg.draw.rect(canvas, (211, 173, 135), pocket, border_radius=3 * scale)
    for sy in (43.5, 46, 48.5):
        pg.draw.line(canvas, (251, 226, 190), px(47, sy), px(65, sy), scale)

    # XuGuangyuan DSC2509049
    return pg.transform.smoothscale(canvas, (112, 78)).convert_alpha()


# AI help
def _extract_rgba_full(sheet: pg.Surface, crop: tuple[int, int, int, int]) -> pg.Surface:
    rgb = pg.surfarray.array3d(sheet.subsurface(crop))
    values = rgb.astype(np.float32)
    brightest = values.max(axis=2)
    chroma = brightest - values.min(axis=2)
    alpha = np.maximum((chroma - 13) / 24, (185 - brightest) / 42)
    alpha = np.rint(255 * np.clip(alpha, 0, 1)).astype(np.uint8)
    return rgba_surface(rgb, alpha)


# XuGuangyuan DSC2509049
def _feather_mask(surface: pg.Surface, keep_mask: np.ndarray) -> pg.Surface:
    """Multiply a surface's alpha by a smooth [0, 1] mask without modifying the source."""
    # XuGuangyuan DSC2509049
    out = surface.copy()
    alpha = pg.surfarray.pixels_alpha(out)
    # surfarray is (width, height), keep_mask is (height, width)
    alpha[:] = np.rint(alpha.astype(np.float32) * keep_mask.T).astype(np.uint8)
    del alpha
    return out


# XuGuangyuan DSC2509049
class BackRig:
    """Articulated rig built directly from the high-res nawa-views.jpg back artwork."""

    # XuGuangyuan DSC2509049
    def __init__(self, sheet: pg.Surface):
        full = _extract_rgba_full(sheet, VIEW_CROPS[0])  # 302 x 533
        w, h = full.get_size()
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

        # Clean soft masks splitting torso, left/right arms, and left/right legs.
        # Torso oval cuts cleanly inside shoulders (x ~ 60..242) and above crotch (y ~ 368).
        # AI help
        left_arm_m = np.clip((68.0 - xx) / 14.0, 0.0, 1.0) * np.clip((yy - 148.0) / 14.0, 0.0, 1.0) * np.clip((365.0 - yy) / 14.0, 0.0, 1.0)
        right_arm_m = np.clip((xx - 232.0) / 14.0, 0.0, 1.0) * np.clip((yy - 148.0) / 14.0, 0.0, 1.0) * np.clip((365.0 - yy) / 14.0, 0.0, 1.0)
        legs_y = np.clip((yy - 348.0) / 16.0, 0.0, 1.0)
        left_leg_m = legs_y * np.clip((150.0 - xx) / 12.0, 0.0, 1.0)
        right_leg_m = legs_y * np.clip((xx - 152.0) / 12.0, 0.0, 1.0)
        torso_m = np.clip(1.0 - np.maximum.reduce((left_arm_m, right_arm_m, left_leg_m, right_leg_m)), 0.0, 1.0)

        # XuGuangyuan DSC2509049
        self.torso = _feather_mask(full, torso_m)
        self.left_arm = _feather_mask(full, left_arm_m)
        self.right_arm = _feather_mask(full, right_arm_m)
        self.left_leg = _feather_mask(full, left_leg_m)
        self.right_leg = _feather_mask(full, right_leg_m)
        self.size = (w, h)
        # Pivot points in full-res (302 x 533) coordinates.
        self.l_shoulder = (56, 178)
        self.r_shoulder = (246, 178)
        self.l_hip = (92, 362)
        self.r_hip = (210, 362)

    # AI help
    @staticmethod
    def _blit_pivoted(
        canvas: pg.Surface,
        part: pg.Surface,
        pivot: tuple[float, float],
        dest: tuple[float, float],
        angle_deg: float = 0.0,
        scale_x: float = 1.0,
        scale_y: float = 1.0,
    ):
        pw, ph = part.get_size()
        sw, sh = max(1, round(pw * scale_x)), max(1, round(ph * scale_y))
        scaled = pg.transform.smoothscale(part, (sw, sh)) if (sw != pw or sh != ph) else part
        # Offset from scaled center to scaled pivot
        pv = pg.Vector2(pivot[0] * scale_x - sw / 2.0, pivot[1] * scale_y - sh / 2.0)
        if abs(angle_deg) > 0.1:
            rotated = pg.transform.rotozoom(scaled, angle_deg, 1.0)
            pv = pv.rotate(-angle_deg)
        else:
            rotated = scaled
        rect = rotated.get_rect(center=(round(dest[0] - pv.x), round(dest[1] - pv.y)))
        canvas.blit(rotated, rect)

    # AI help
    @staticmethod
    def _draw_backpack_hi(canvas: pg.Surface, cx: float, cy: float, scale_x: float = 1.0, scale_y: float = 1.0):
        bag = (186, 146, 112)
        edge = (112, 77, 54)
        pocket = (211, 173, 135)
        stripe = (251, 226, 190)
        w = round(148 * scale_x)
        h = round(176 * scale_y)
        # Straps wrapping cleanly around the shoulders
        for side in (-1, 1):
            pts = [
                (round(cx + side * 44 * scale_x), round(cy - 86 * scale_y)),
                (round(cx + side * 76 * scale_x), round(cy - 34 * scale_y)),
                (round(cx + side * 88 * scale_x), round(cy + 36 * scale_y)),
                (round(cx + side * 66 * scale_x), round(cy + 66 * scale_y)),
            ]
            pg.draw.lines(canvas, edge, False, pts, 14)
            pg.draw.lines(canvas, bag, False, pts, 8)
        # Top handle loop
        loop = pg.Rect(0, 0, round(46 * scale_x), round(28 * scale_y))
        loop.center = (round(cx), round(cy - h * 0.50))
        pg.draw.rect(canvas, edge, loop, border_radius=12)
        # Main rounded pack
        pack = pg.Rect(0, 0, w, h)
        pack.center = (round(cx), round(cy))
        pg.draw.rect(canvas, edge, pack.inflate(10, 10), border_radius=28)
        pg.draw.rect(canvas, bag, pack, border_radius=24)
        # Front pocket + 3 cream stripes
        pock = pg.Rect(0, 0, round(w * 0.74), round(h * 0.40))
        pock.center = (round(cx), round(cy + h * 0.21))
        pg.draw.rect(canvas, edge, pock.inflate(4, 4), border_radius=16)
        pg.draw.rect(canvas, pocket, pock, border_radius=14)
        for frac in (-0.22, 0.0, 0.22):
            sy = round(pock.centery + pock.height * frac)
            pg.draw.line(canvas, stripe, (pock.left + 12, sy), (pock.right - 12, sy), 6)
        # Zipper
        zy = round(cy - h * 0.14)
        pg.draw.line(canvas, edge, (pack.left + 18, zy), (pack.right - 18, zy), 6)
        pg.draw.line(canvas, stripe, (pack.right - 22, zy), (pack.right - 22, zy + 12), 6)

    # XuGuangyuan DSC2509049
    def compose(
        self,
        *,
        l_arm_ang: float = 0.0,
        r_arm_ang: float = 0.0,
        l_arm_scale: float = 1.0,
        r_arm_scale: float = 1.0,
        l_leg_ang: float = 0.0,
        r_leg_ang: float = 0.0,
        l_leg_sy: float = 1.0,
        r_leg_sy: float = 1.0,
        l_leg_dy: float = 0.0,
        r_leg_dy: float = 0.0,
        torso_tilt: float = 0.0,
        torso_sx: float = 1.0,
        torso_sy: float = 1.0,
        body_dy: float = 0.0,
        bag_dy: float = 0.0,
        legs_on_top: bool = False,
        target_height: int = 86,
    ) -> pg.Surface:
        cw, ch = 540, 580
        canvas = pg.Surface((cw, ch), pg.SRCALPHA)
        ox = (cw - self.size[0]) / 2.0
        oy = 36.0 + body_dy
        tcx = ox + 151.0
        tcy = oy + 240.0

        # XuGuangyuan DSC2509049
        def draw_legs():
            self._blit_pivoted(
                canvas, self.left_leg, self.l_hip,
                (ox + self.l_hip[0], oy + self.l_hip[1] + l_leg_dy),
                angle_deg=l_leg_ang, scale_x=1.0, scale_y=l_leg_sy,
            )
            self._blit_pivoted(
                canvas, self.right_leg, self.r_hip,
                (ox + self.r_hip[0], oy + self.r_hip[1] + r_leg_dy),
                angle_deg=r_leg_ang, scale_x=1.0, scale_y=r_leg_sy,
            )

        # XuGuangyuan DSC2509049
        if not legs_on_top:
            draw_legs()

        # Arms pivoted at shoulders so backward-swinging hands extend outside the torso!
        # AI help
        self._blit_pivoted(
            canvas, self.left_arm, self.l_shoulder,
            (ox + self.l_shoulder[0] - 4, oy + self.l_shoulder[1] + (1.0 - torso_sy) * 40),
            angle_deg=l_arm_ang, scale_x=l_arm_scale, scale_y=l_arm_scale,
        )
        self._blit_pivoted(
            canvas, self.right_arm, self.r_shoulder,
            (ox + self.r_shoulder[0] + 4, oy + self.r_shoulder[1] + (1.0 - torso_sy) * 40),
            angle_deg=r_arm_ang, scale_x=r_arm_scale, scale_y=r_arm_scale,
        )

        # Torso + head from real nawa-views.jpg
        # XuGuangyuan DSC2509049
        self._blit_pivoted(
            canvas, self.torso, (151, 240), (tcx, tcy),
            angle_deg=torso_tilt, scale_x=torso_sx, scale_y=torso_sy,
        )

        # Backpack with half-beat delayed bounce
        # XuGuangyuan DSC2509049
        self._draw_backpack_hi(
            canvas, tcx + torso_tilt * 0.8, oy + 278.0 * torso_sy + (1.0 - torso_sy) * 90.0 + bag_dy,
            scale_x=torso_sx * 0.94, scale_y=torso_sy * 0.94,
        )

        # XuGuangyuan DSC2509049
        if legs_on_top:
            draw_legs()

        # XuGuangyuan DSC2509049
        tw = round(cw * target_height / ch)
        return pg.transform.smoothscale(canvas, (tw, target_height)).convert_alpha()


# XuGuangyuan DSC2509049
class RunnerArt:
    # XuGuangyuan DSC2509049
    TURN_STEPS = 36

    # AI help
    def __init__(self):
        sheet = pg.image.load(SOURCE)
        self.views = tuple(View.from_sprite(extract_view(sheet, crop)) for crop in VIEW_CROPS)
        self.back = with_backpack(self.views[0].sprite, 0.0).convert_alpha()
        self.splat = build_splat_sprite()
        rig = BackRig(sheet)
        self.run_frames = self._build_run_frames(rig)
        self.jump_frames = self._build_jump_frames(rig)
        self.slide = pg.transform.smoothscale(self.back, (self.back.get_width() + 15, 38)).convert_alpha()
        # Pre-bake turning frames for intro / dorm animations.
        self._turn_frames: tuple[pg.Surface, ...] = tuple(
            self._render_turn_frame(index / self.TURN_STEPS) for index in range(self.TURN_STEPS)
        )

    # XuGuangyuan DSC2509049
    @staticmethod
    def _build_run_frames(rig: BackRig) -> tuple[pg.Surface, ...]:
        """8-frame back-view run cycle: visible alternating arm swing, leg push-off,
        gentle body sway, and half-beat delayed backpack bounce."""
        # XuGuangyuan DSC2509049
        frames = []
        frame_count = 8
        for frame_index in range(frame_count):
            progress = frame_index / frame_count
            cycle_angle = progress * tau
            swing = sin(cycle_angle)
            body_bounce = abs(cos(cycle_angle))
            backpack_bounce = abs(cos((progress - 0.16) * tau))

            # Each arm swings out as the opposite leg lifts.
            # AI help
            left_arm_swing = max(0.0, swing)
            right_arm_swing = max(0.0, -swing)
            left_leg_lift = right_arm_swing
            right_leg_lift = left_arm_swing
            frames.append(
                rig.compose(
                    l_arm_ang=-16.0 - 44.0 * left_arm_swing + 18.0 * right_arm_swing,
                    r_arm_ang=16.0 + 44.0 * right_arm_swing - 18.0 * left_arm_swing,
                    l_arm_scale=1.0 + 0.12 * left_arm_swing,
                    r_arm_scale=1.0 + 0.12 * right_arm_swing,
                    l_leg_ang=-14.0 * left_leg_lift,
                    r_leg_ang=14.0 * right_leg_lift,
                    l_leg_sy=1.03 - 0.34 * left_leg_lift,
                    r_leg_sy=1.03 - 0.34 * right_leg_lift,
                    l_leg_dy=-22.0 * left_leg_lift,
                    r_leg_dy=-22.0 * right_leg_lift,
                    torso_tilt=-4.2 * swing,
                    body_dy=-18.0 * body_bounce,
                    bag_dy=-20.0 * backpack_bounce + 8.0,
                    target_height=92,
                )
            )
        return tuple(frames)

    # XuGuangyuan DSC2509049
    @staticmethod
    def _build_jump_frames(rig: BackRig) -> tuple[pg.Surface, ...]:
        """Build the takeoff, airborne, and landing poses for a 12-frame jump."""
        # AI help
        frames = []
        frame_count = 12
        for frame_index in range(frame_count):
            progress = frame_index / (frame_count - 1)
            if progress < 0.18:
                # Crouch to launch (屈腿起跳)
                launch_progress = progress / 0.18
                frame = rig.compose(
                    l_arm_ang=-26.0 * launch_progress, r_arm_ang=26.0 * launch_progress,
                    l_leg_ang=-10.0 * launch_progress, r_leg_ang=10.0 * launch_progress,
                    l_leg_sy=1.0 - 0.18 * launch_progress, r_leg_sy=1.0 - 0.18 * launch_progress,
                    torso_sx=1.0 + 0.08 * launch_progress, torso_sy=1.0 - 0.12 * launch_progress,
                    body_dy=16.0 * launch_progress, bag_dy=14.0 * launch_progress,
                    target_height=92,
                )
            elif progress < 0.84:
                # Open the arms and tuck the feet in midair (腾空展臂、收腿)
                airborne_lift = sin(((progress - 0.18) / 0.66) * pi)
                arm_open = 52.0 + 22.0 * airborne_lift
                frame = rig.compose(
                    l_arm_ang=-arm_open, r_arm_ang=arm_open,
                    l_arm_scale=1.08, r_arm_scale=1.08,
                    l_leg_ang=-26.0, r_leg_ang=26.0,
                    l_leg_sy=0.62, r_leg_sy=0.62,
                    l_leg_dy=-30.0, r_leg_dy=-30.0,
                    torso_sx=1.03, torso_sy=0.93,
                    body_dy=-10.0 * airborne_lift, bag_dy=-14.0 * airborne_lift,
                    legs_on_top=True,
                    target_height=92,
                )
            else:
                # Compress and rebound on landing (落地回弹)
                landing_progress = (progress - 0.84) / 0.16
                squash = sin(landing_progress * pi)
                frame = rig.compose(
                    l_arm_ang=-20.0 * (1.0 - landing_progress),
                    r_arm_ang=20.0 * (1.0 - landing_progress),
                    l_leg_sy=1.0 - 0.14 * squash, r_leg_sy=1.0 - 0.14 * squash,
                    torso_sx=1.0 + 0.09 * squash, torso_sy=1.0 - 0.14 * squash,
                    body_dy=18.0 * squash, bag_dy=22.0 * squash,
                    target_height=92,
                )
            frames.append(frame)
        return tuple(frames)

    # AI help
    def _render_turn_frame(self, progress: float) -> pg.Surface:
        if progress <= 0 or progress >= 1:
            return self.back
        turn = 4 * progress
        view = int(turn) % 4
        pose = blend_views(self.views[view], self.views[(view + 1) % 4], turn % 1)
        return with_backpack(pose, progress).convert_alpha()

    # XuGuangyuan DSC2509049
    def turn_frame(self, progress: float) -> pg.Surface:
        index = round((progress % 1.0) * self.TURN_STEPS) % self.TURN_STEPS
        return self._turn_frames[index]

    # AI help
    def jump_frame(self, progress: float) -> pg.Surface:
        if progress <= 0 or progress >= 1:
            return self.run_frames[0]
        frame_count = len(self.jump_frames)
        frame_index = min(frame_count - 1, int(progress * frame_count))
        return self.jump_frames[frame_index]

    # XuGuangyuan DSC2509049
    def run_frame(self, distance: float) -> pg.Surface:
        frame_index = int(distance / 36.0) % len(self.run_frames)
        return self.run_frames[frame_index]

    # XuGuangyuan DSC2509049
    @staticmethod
    def _draw_shadow(surface: pg.Surface, x: int, y: int, width: int, height: int) -> None:
        pg.draw.ellipse(surface, (24, 38, 54), (x - width // 2, y - 3, width, height))

    # XuGuangyuan DSC2509049
    def draw_pose(self, surface: pg.Surface, x: int, y: int, progress: float = 0.0, height: float = 0.0):
        shadow_width = round(49 - height * 0.24)
        self._draw_shadow(surface, x, y, width=shadow_width, height=13)
        sprite = self.turn_frame(progress)
        surface.blit(sprite, sprite.get_rect(midbottom=(x, y - round(height))))

    # AI help
    def draw(self, surface: pg.Surface, x: int, y: int, game: Game):
        progress = game.jump_progress
        height = game.height
        if progress is not None:
            shadow_width = round(49 - height * 0.24)
            self._draw_shadow(surface, x, y, width=shadow_width, height=13)
            sprite = self.jump_frame(progress)
            sprite_bottom = y + 6 - round(height)
        elif game.action is Action.SLIDE:
            self._draw_shadow(surface, x, y, width=49, height=13)
            sprite = self.slide
            sprite_bottom = y
        else:
            sprite = self.run_frame(game.distance)
            shadow_width = round(46 - 6 * abs(sin(game.distance / 144.0 * pi)))
            self._draw_shadow(surface, x, y, width=shadow_width, height=12)
            sprite_bottom = y + 6

        # XuGuangyuan DSC2509049
        surface.blit(sprite, sprite.get_rect(midbottom=(x, sprite_bottom)))
