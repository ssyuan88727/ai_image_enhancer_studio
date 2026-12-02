"""User settings auto-save persistence and named presets manager."""

from __future__ import annotations

import copy
import json
import logging
import re
from pathlib import Path
from typing import Iterable

from ai_img_studio.config.app_config import AppSettings, get_user_config_dir

logger = logging.getLogger(__name__)

ALL_SETTING_SECTIONS: tuple[str, ...] = (
    "watermark_removal",
    "super_resolution",
    "text_watermark",
    "export",
    "workspace",
)

_INVALID_FILENAME_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


def sanitize_preset_name(name: str) -> str:
    """Normalize a preset name to a safe filesystem stem."""
    cleaned = _INVALID_FILENAME_CHARS.sub("_", name.strip()).strip(". ")
    if not cleaned:
        raise ValueError("預設集名稱不可為空或僅包含無效字元。")
    return cleaned[:64]


def _atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


class SettingsManager:
    """Manages `last_session.json` auto-save and named presets under `presets/`."""

    def __init__(self, config_dir: Path | None = None) -> None:
        self.config_dir = Path(config_dir) if config_dir is not None else get_user_config_dir()
        self.config_dir.mkdir(parents=True, exist_ok=True)
        self.presets_dir = self.config_dir / "presets"
        self.presets_dir.mkdir(parents=True, exist_ok=True)
        self.last_session_path = self.config_dir / "last_session.json"

    def _preset_path(self, name: str) -> Path:
        safe = sanitize_preset_name(name)
        return self.presets_dir / f"{safe}.json"

    # ------------------------------------------------------------------
    # Last Session Auto-Save / Restore
    # ------------------------------------------------------------------
    def load_last_session(self) -> AppSettings:
        """Load last saved session settings, falling back cleanly to defaults."""
        if not self.last_session_path.is_file():
            return AppSettings()
        try:
            raw = json.loads(self.last_session_path.read_text(encoding="utf-8"))
            return AppSettings.from_dict(raw)
        except Exception as exc:
            logger.warning("Failed to load %s, reverting to defaults: %s", self.last_session_path, exc)
            return AppSettings()

    def save_last_session(self, settings: AppSettings) -> Path:
        """Persist current session settings atomically."""
        _atomic_write_json(self.last_session_path, settings.to_dict())
        return self.last_session_path

    def load_startup_settings(self) -> tuple[AppSettings, str]:
        """Load startup settings.

        Loads `last_session.json` first; if `workspace.startup_preset` points to an
        existing preset, applies that preset's processing/export sections on top.
        Returns `(settings, applied_preset_name)`.
        """
        session = self.load_last_session()
        startup_preset = session.workspace.startup_preset
        if startup_preset and self.preset_exists(startup_preset):
            try:
                preset_settings = self.load_preset(startup_preset)
                merged = self.apply_preset_sections(
                    session,
                    preset_settings,
                    sections=("watermark_removal", "super_resolution", "text_watermark", "export"),
                )
                return merged, startup_preset
            except Exception as exc:
                logger.warning("Failed to apply startup preset '%s': %s", startup_preset, exc)
        return session, ""

    # ------------------------------------------------------------------
    # Named Presets CRUD
    # ------------------------------------------------------------------
    def list_presets(self) -> list[str]:
        """Return sorted list of saved preset names."""
        if not self.presets_dir.is_dir():
            return []
        return sorted(p.stem for p in self.presets_dir.glob("*.json") if p.is_file())

    def preset_exists(self, name: str) -> bool:
        try:
            return self._preset_path(name).is_file()
        except ValueError:
            return False

    def save_preset(self, name: str, settings: AppSettings) -> Path:
        """Save or overwrite a named preset."""
        path = self._preset_path(name)
        _atomic_write_json(path, settings.to_dict())
        return path

    def load_preset(self, name: str) -> AppSettings:
        """Load a named preset by name."""
        path = self._preset_path(name)
        if not path.is_file():
            raise FileNotFoundError(f"找不到預設集：{name}")
        raw = json.loads(path.read_text(encoding="utf-8"))
        return AppSettings.from_dict(raw)

    def rename_preset(self, old_name: str, new_name: str) -> Path:
        """Rename an existing preset."""
        src = self._preset_path(old_name)
        dst = self._preset_path(new_name)
        if not src.is_file():
            raise FileNotFoundError(f"找不到預設集：{old_name}")
        if dst.exists() and src != dst:
            raise FileExistsError(f"預設集名稱已存在：{new_name}")
        src.rename(dst)
        return dst

    def delete_preset(self, name: str) -> bool:
        """Delete a named preset. Returns True if deleted."""
        path = self._preset_path(name)
        if path.is_file():
            path.unlink()
            return True
        return False

    # ------------------------------------------------------------------
    # Selective Section Application, Export/Import, Reset
    # ------------------------------------------------------------------
    @staticmethod
    def apply_preset_sections(
        current: AppSettings,
        preset: AppSettings,
        sections: Iterable[str] | None = None,
    ) -> AppSettings:
        """Return a new AppSettings applying selected sections from `preset` onto `current`."""
        merged = copy.deepcopy(current)
        target_sections = list(sections) if sections is not None else list(ALL_SETTING_SECTIONS)
        for sec in target_sections:
            if sec in ALL_SETTING_SECTIONS and hasattr(preset, sec):
                setattr(merged, sec, copy.deepcopy(getattr(preset, sec)))
        return merged

    def export_preset(self, settings: AppSettings, dest_path: Path) -> Path:
        """Export settings snapshot to an arbitrary JSON file."""
        dest = Path(dest_path)
        _atomic_write_json(dest, settings.to_dict())
        return dest

    def import_preset(self, src_path: Path, preset_name: str | None = None) -> tuple[str, AppSettings]:
        """Import a preset JSON file into `presets/` and return `(saved_name, settings)`."""
        src = Path(src_path)
        raw = json.loads(src.read_text(encoding="utf-8"))
        settings = AppSettings.from_dict(raw)
        name = sanitize_preset_name(preset_name or src.stem)
        self.save_preset(name, settings)
        return name, settings

    @staticmethod
    def reset_defaults() -> AppSettings:
        """Return a fresh factory-default AppSettings instance."""
        return AppSettings()
