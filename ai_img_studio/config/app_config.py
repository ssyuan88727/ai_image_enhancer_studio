"""Application configuration, resource path resolution, and typed settings dataclasses."""

from __future__ import annotations

import os
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from ai_img_studio import __version__

APP_NAME = "AI Image Enhancer Studio"
APP_ID = "AIImageEnhancerStudio"
APP_VERSION = __version__
SETTINGS_SCHEMA_VERSION = 1

SUPPORTED_IMAGE_EXTENSIONS: tuple[str, ...] = (
    ".jpg",
    ".jpeg",
    ".png",
    ".webp",
    ".bmp",
    ".tif",
    ".tiff",
)

GRID_POSITIONS: tuple[str, ...] = (
    "top_left",
    "top_center",
    "top_right",
    "middle_left",
    "center",
    "middle_right",
    "bottom_left",
    "bottom_center",
    "bottom_right",
)

EXPORT_FORMATS: tuple[str, ...] = ("PNG", "JPEG", "WEBP")


def is_frozen() -> bool:
    """Return True when running from a PyInstaller frozen bundle."""
    return bool(getattr(sys, "frozen", False))


def get_base_dir() -> Path:
    """Return the application resource root (PyInstaller _MEIPASS or source package dir)."""
    if is_frozen() and hasattr(sys, "_MEIPASS"):
        return Path(sys._MEIPASS)  # type: ignore[attr-defined]
    return Path(__file__).resolve().parent.parent


def get_executable_dir() -> Path:
    """Return the directory containing the executable (or source package root in dev)."""
    if is_frozen():
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


def get_resource_path(*relative_parts: str) -> Path:
    """Resolve a bundled resource path consistently in dev and PyInstaller modes."""
    return get_base_dir().joinpath(*relative_parts)


def get_user_config_dir() -> Path:
    """Return writable user configuration directory.

    Supports Portable Mode if a `user_config/` folder exists next to the executable.
    Otherwise uses `%APPDATA%\\AIImageEnhancerStudio` on Windows.
    """
    portable_dir = get_executable_dir() / "user_config"
    if portable_dir.is_dir():
        return portable_dir

    appdata = os.environ.get("APPDATA")
    if appdata:
        config_dir = Path(appdata) / APP_ID
    else:
        config_dir = Path.home() / f".{APP_ID.lower()}"
    config_dir.mkdir(parents=True, exist_ok=True)
    return config_dir


def get_logs_dir() -> Path:
    """Return writable log directory, falling back to user config dir if needed."""
    candidate = get_executable_dir() / "logs"
    try:
        candidate.mkdir(parents=True, exist_ok=True)
        probe = candidate / ".write_test"
        probe.write_text("", encoding="utf-8")
        probe.unlink(missing_ok=True)
        return candidate
    except OSError:
        fallback = get_user_config_dir() / "logs"
        fallback.mkdir(parents=True, exist_ok=True)
        return fallback


def get_realesrgan_weight_path() -> Path:
    return get_resource_path("weights", "RealESRGAN_x4plus.pth")


def get_lama_weight_path() -> Path:
    return get_resource_path("weights", "big-lama.pt")


def get_det_model_path() -> Path:
    return get_resource_path("weights", "det_model", "ch_PP-OCRv4_det_infer.onnx")


def _clamp_int(value: Any, low: int, high: int, default: int) -> int:
    try:
        return max(low, min(high, int(value)))
    except (TypeError, ValueError):
        return default


def _clamp_float(value: Any, low: float, high: float, default: float) -> float:
    try:
        return max(low, min(high, float(value)))
    except (TypeError, ValueError):
        return default


def _valid_hex_color(value: Any, default: str = "#FFFFFF") -> str:
    if isinstance(value, str):
        s = value.strip()
        if s.startswith("#") and len(s) in (7, 9):
            try:
                int(s[1:], 16)
                return s.upper()
            except ValueError:
                pass
    return default


@dataclass
class WatermarkRemovalConfig:
    dilation_px: int = 12
    brush_size: int = 30
    tool: str = "brush"  # "brush" | "eraser"
    context_padding: int = 128

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "WatermarkRemovalConfig":
        if not isinstance(data, dict):
            return cls()
        tool = data.get("tool", "brush")
        if tool not in ("brush", "eraser"):
            tool = "brush"
        return cls(
            dilation_px=_clamp_int(data.get("dilation_px"), 0, 30, 12),
            brush_size=_clamp_int(data.get("brush_size"), 5, 150, 30),
            tool=tool,
            context_padding=_clamp_int(data.get("context_padding"), 32, 256, 128),
        )


@dataclass
class SuperResolutionConfig:
    scale: int = 2  # 2 or 4
    tile_size: int = 512
    tile_pad: int = 32
    pre_pad: int = 0

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "SuperResolutionConfig":
        if not isinstance(data, dict):
            return cls()
        scale = 4 if str(data.get("scale", 2)) == "4" else 2
        return cls(
            scale=scale,
            tile_size=_clamp_int(data.get("tile_size"), 128, 1024, 512),
            tile_pad=_clamp_int(data.get("tile_pad"), 8, 128, 32),
            pre_pad=_clamp_int(data.get("pre_pad"), 0, 32, 0),
        )


@dataclass
class TextWatermarkConfig:
    text: str = "© AI Image Enhancer Studio"
    font_family: str = ""
    font_path: str = ""
    font_size: int = 36
    color_hex: str = "#FFFFFF"
    opacity: int = 75  # 0..100
    rotation: float = 0.0  # -180..180
    drop_shadow: bool = True
    position: str = "bottom_right"
    margin_x: int = 24
    margin_y: int = 24

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "TextWatermarkConfig":
        if not isinstance(data, dict):
            return cls()
        pos = str(data.get("position", "bottom_right"))
        if pos not in GRID_POSITIONS:
            pos = "bottom_right"
        font_path = str(data.get("font_path", "") or "")
        # Fallback cleanly if saved font file no longer exists on disk
        if font_path and not Path(font_path).is_file():
            font_path = ""
        return cls(
            text=str(data.get("text", cls.text)),
            font_family=str(data.get("font_family", "") or ""),
            font_path=font_path,
            font_size=_clamp_int(data.get("font_size"), 12, 300, 36),
            color_hex=_valid_hex_color(data.get("color_hex"), "#FFFFFF"),
            opacity=_clamp_int(data.get("opacity"), 0, 100, 75),
            rotation=_clamp_float(data.get("rotation"), -180.0, 180.0, 0.0),
            drop_shadow=bool(data.get("drop_shadow", True)),
            position=pos,
            margin_x=_clamp_int(data.get("margin_x"), 0, 2000, 24),
            margin_y=_clamp_int(data.get("margin_y"), 0, 2000, 24),
        )


@dataclass
class ExportConfig:
    format: str = "PNG"
    quality: int = 92  # 70..100
    preserve_dpi: bool = True
    use_suffix: bool = True
    suffix: str = "_enhanced"
    output_dir: str = ""

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "ExportConfig":
        if not isinstance(data, dict):
            return cls()
        fmt = str(data.get("format", "PNG")).upper()
        if fmt not in EXPORT_FORMATS:
            fmt = "PNG"
        output_dir = str(data.get("output_dir", "") or "")
        if output_dir and not Path(output_dir).is_dir():
            output_dir = ""
        return cls(
            format=fmt,
            quality=_clamp_int(data.get("quality"), 70, 100, 92),
            preserve_dpi=bool(data.get("preserve_dpi", True)),
            use_suffix=bool(data.get("use_suffix", True)),
            suffix=str(data.get("suffix", "_enhanced")),
            output_dir=output_dir,
        )


@dataclass
class WorkspaceConfig:
    mode: str = "single"  # "single" | "batch"
    batch_remove_watermark: bool = True
    batch_super_resolve: bool = True
    batch_add_watermark: bool = False
    last_import_dir: str = ""
    window_width: int = 1440
    window_height: int = 900
    startup_preset: str = ""

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "WorkspaceConfig":
        if not isinstance(data, dict):
            return cls()
        mode = str(data.get("mode", "single"))
        if mode not in ("single", "batch"):
            mode = "single"
        last_import_dir = str(data.get("last_import_dir", "") or "")
        if last_import_dir and not Path(last_import_dir).is_dir():
            last_import_dir = ""
        return cls(
            mode=mode,
            batch_remove_watermark=bool(data.get("batch_remove_watermark", True)),
            batch_super_resolve=bool(data.get("batch_super_resolve", True)),
            batch_add_watermark=bool(data.get("batch_add_watermark", False)),
            last_import_dir=last_import_dir,
            window_width=_clamp_int(data.get("window_width"), 960, 3840, 1440),
            window_height=_clamp_int(data.get("window_height"), 640, 2160, 900),
            startup_preset=str(data.get("startup_preset", "") or ""),
        )


@dataclass
class AppSettings:
    schema_version: int = SETTINGS_SCHEMA_VERSION
    watermark_removal: WatermarkRemovalConfig = field(default_factory=WatermarkRemovalConfig)
    super_resolution: SuperResolutionConfig = field(default_factory=SuperResolutionConfig)
    text_watermark: TextWatermarkConfig = field(default_factory=TextWatermarkConfig)
    export: ExportConfig = field(default_factory=ExportConfig)
    workspace: WorkspaceConfig = field(default_factory=WorkspaceConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "AppSettings":
        if not isinstance(data, dict):
            return cls()
        return cls(
            schema_version=SETTINGS_SCHEMA_VERSION,
            watermark_removal=WatermarkRemovalConfig.from_dict(data.get("watermark_removal")),
            super_resolution=SuperResolutionConfig.from_dict(data.get("super_resolution")),
            text_watermark=TextWatermarkConfig.from_dict(data.get("text_watermark")),
            export=ExportConfig.from_dict(data.get("export")),
            workspace=WorkspaceConfig.from_dict(data.get("workspace")),
        )
