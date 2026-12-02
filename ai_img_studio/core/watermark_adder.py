"""Module C: Pure text watermark rendering engine (3x3 grid positioning, rotation, opacity, shadow)."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ai_img_studio.config.app_config import TextWatermarkConfig

logger = logging.getLogger(__name__)

_FALLBACK_WINDOWS_FONTS = (
    "msjh.ttc",      # Microsoft JhengHei (Traditional Chinese)
    "msjhbd.ttc",
    "msyh.ttc",      # Microsoft YaHei
    "mingliu.ttc",
    "segoeui.ttf",
    "arial.ttf",
)


def parse_hex_color(color_hex: str) -> Tuple[int, int, int]:
    """Convert `#RRGGBB` or `#RRGGBBAA` to `(R, G, B)` tuple."""
    s = (color_hex or "#FFFFFF").strip().lstrip("#")
    if len(s) >= 6:
        try:
            return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16))
        except ValueError:
            pass
    return (255, 255, 255)


def resolve_font(font_path: str, font_size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Load requested TrueType/OpenType font or fall back to a Windows CJK/Latin font."""
    size = max(12, min(300, int(font_size)))
    if font_path and Path(font_path).is_file():
        try:
            return ImageFont.truetype(font_path, size=size)
        except Exception as exc:
            logger.warning("Failed to load font '%s': %s", font_path, exc)

    win_fonts = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
    for candidate in _FALLBACK_WINDOWS_FONTS:
        p = win_fonts / candidate
        if p.is_file():
            try:
                return ImageFont.truetype(str(p), size=size)
            except Exception:
                continue

    return ImageFont.load_default()


def compute_grid_origin(
    canvas_w: int,
    canvas_h: int,
    layer_w: int,
    layer_h: int,
    position: str,
    margin_x: int,
    margin_y: int,
) -> Tuple[int, int]:
    """Calculate top-left `(x, y)` for placing a watermark layer on a 3x3 anchor grid."""
    pos = position or "bottom_right"

    if pos.endswith("_left"):
        x = margin_x
    elif pos.endswith("_right"):
        x = canvas_w - layer_w - margin_x
    else:
        # top_center, center, bottom_center
        x = (canvas_w - layer_w) // 2

    if pos.startswith("top_"):
        y = margin_y
    elif pos.startswith("bottom_"):
        y = canvas_h - layer_h - margin_y
    else:
        # middle_left, center, middle_right
        y = (canvas_h - layer_h) // 2

    return int(x), int(y)


class TextWatermarkAdder:
    """Renders multi-line text watermarks with anti-clipping rotation and 3x3 grid placement."""

    def render_watermark_layer(self, config: TextWatermarkConfig) -> Image.Image:
        """Render the rotated RGBA watermark stamp tightly bounded without clipping."""
        text = config.text or ""
        if not text.strip():
            return Image.new("RGBA", (1, 1), (0, 0, 0, 0))

        font = resolve_font(config.font_path, config.font_size)
        r, g, b = parse_hex_color(config.color_hex)
        alpha = int(round(max(0, min(100, config.opacity)) * 255 / 100.0))

        # Measure multiline text bounding box on a dummy canvas
        dummy = Image.new("RGBA", (1, 1), (0, 0, 0, 0))
        dummy_draw = ImageDraw.Draw(dummy)
        line_spacing = max(4, int(config.font_size * 0.25))
        bbox = dummy_draw.multiline_textbbox((0, 0), text, font=font, spacing=line_spacing)

        text_w = max(1, int(bbox[2] - bbox[0]))
        text_h = max(1, int(bbox[3] - bbox[1]))

        shadow_offset = max(2, int(round(config.font_size * 0.06))) if config.drop_shadow else 0
        pad = 6 + shadow_offset

        stamp_w = text_w + pad * 2
        stamp_h = text_h + pad * 2
        stamp = Image.new("RGBA", (stamp_w, stamp_h), (0, 0, 0, 0))
        draw = ImageDraw.Draw(stamp)

        draw_x = pad - bbox[0]
        draw_y = pad - bbox[1]

        if config.drop_shadow and alpha > 0:
            shadow_alpha = int(round(alpha * 0.55))
            draw.multiline_text(
                (draw_x + shadow_offset, draw_y + shadow_offset),
                text,
                font=font,
                fill=(0, 0, 0, shadow_alpha),
                spacing=line_spacing,
            )

        draw.multiline_text(
            (draw_x, draw_y),
            text,
            font=font,
            fill=(r, g, b, alpha),
            spacing=line_spacing,
        )

        # Rotate with expand=True so corners are never clipped
        angle = float(config.rotation)
        if abs(angle) > 1e-3:
            # PIL rotates counter-clockwise for positive angles; negate so +angle = clockwise visually
            stamp = stamp.rotate(-angle, resample=Image.Resampling.BICUBIC, expand=True)

        # Trim fully transparent excess borders while keeping full glyph/shadow area
        tight_bbox = stamp.getbbox()
        if tight_bbox is not None:
            stamp = stamp.crop(tight_bbox)

        return stamp

    def apply(self, image: Image.Image | np.ndarray, config: TextWatermarkConfig) -> Image.Image:
        """Composite the configured text watermark onto `image` and return an RGB PIL Image."""
        if isinstance(image, np.ndarray):
            base = Image.fromarray(image)
        else:
            base = image.copy()

        if not (config.text or "").strip() or config.opacity <= 0:
            return base.convert("RGB")

        base_rgba = base.convert("RGBA")
        stamp = self.render_watermark_layer(config)

        x, y = compute_grid_origin(
            canvas_w=base_rgba.width,
            canvas_h=base_rgba.height,
            layer_w=stamp.width,
            layer_h=stamp.height,
            position=config.position,
            margin_x=config.margin_x,
            margin_y=config.margin_y,
        )

        overlay = Image.new("RGBA", base_rgba.size, (0, 0, 0, 0))
        overlay.paste(stamp, (x, y), stamp)
        composed = Image.alpha_composite(base_rgba, overlay)
        return composed.convert("RGB")
