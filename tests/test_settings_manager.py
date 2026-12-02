"""Unit tests for SettingsManager and AppSettings persistence/presets."""

from __future__ import annotations

from pathlib import Path

import pytest

from ai_img_studio.config.app_config import AppSettings
from ai_img_studio.config.settings_manager import SettingsManager, sanitize_preset_name


def test_last_session_save_and_restore(tmp_path: Path) -> None:
    mgr = SettingsManager(config_dir=tmp_path)
    settings = AppSettings()
    settings.text_watermark.text = "© My Brand 2026"
    settings.text_watermark.position = "top_left"
    settings.text_watermark.margin_x = 40
    settings.text_watermark.rotation = -30.0
    settings.super_resolution.scale = 4
    settings.export.format = "WEBP"
    settings.export.quality = 88

    mgr.save_last_session(settings)
    loaded = mgr.load_last_session()

    assert loaded.text_watermark.text == "© My Brand 2026"
    assert loaded.text_watermark.position == "top_left"
    assert loaded.text_watermark.margin_x == 40
    assert loaded.text_watermark.rotation == -30.0
    assert loaded.super_resolution.scale == 4
    assert loaded.export.format == "WEBP"
    assert loaded.export.quality == 88


def test_corrupt_json_falls_back_to_defaults(tmp_path: Path) -> None:
    mgr = SettingsManager(config_dir=tmp_path)
    mgr.last_session_path.write_text("{broken json!!!", encoding="utf-8")

    loaded = mgr.load_last_session()
    assert loaded == AppSettings()


def test_preset_crud_and_startup_override(tmp_path: Path) -> None:
    mgr = SettingsManager(config_dir=tmp_path)
    preset_a = AppSettings()
    preset_a.text_watermark.text = "OFFICIAL WATERMARK"
    preset_a.text_watermark.position = "bottom_right"
    preset_a.super_resolution.scale = 4

    mgr.save_preset("官方浮水印", preset_a)
    assert mgr.list_presets() == ["官方浮水印"]

    mgr.rename_preset("官方浮水印", "公司浮水印")
    assert mgr.list_presets() == ["公司浮水印"]

    # Configure startup preset in last_session
    session = AppSettings()
    session.text_watermark.text = "TEMP TEXT"
    session.workspace.startup_preset = "公司浮水印"
    mgr.save_last_session(session)

    loaded, applied = mgr.load_startup_settings()
    assert applied == "公司浮水印"
    assert loaded.text_watermark.text == "OFFICIAL WATERMARK"
    assert loaded.super_resolution.scale == 4

    assert mgr.delete_preset("公司浮水印") is True
    assert mgr.list_presets() == []


def test_apply_preset_watermark_section_only(tmp_path: Path) -> None:
    current = AppSettings()
    current.super_resolution.scale = 4
    current.export.format = "JPEG"

    preset = AppSettings()
    preset.super_resolution.scale = 2
    preset.export.format = "PNG"
    preset.text_watermark.text = "ONLY WM"
    preset.text_watermark.position = "center"

    merged = SettingsManager.apply_preset_sections(current, preset, sections=["text_watermark"])
    assert merged.text_watermark.text == "ONLY WM"
    assert merged.text_watermark.position == "center"
    # Other sections untouched
    assert merged.super_resolution.scale == 4
    assert merged.export.format == "JPEG"


def test_export_and_import_preset(tmp_path: Path) -> None:
    mgr = SettingsManager(config_dir=tmp_path / "cfg")
    settings = AppSettings()
    settings.text_watermark.text = "SHARED PRESET"
    export_file = tmp_path / "shared_brand.json"

    mgr.export_preset(settings, export_file)
    name, imported = mgr.import_preset(export_file)
    assert name == "shared_brand"
    assert imported.text_watermark.text == "SHARED PRESET"
    assert "shared_brand" in mgr.list_presets()


def test_sanitize_preset_name_rejects_empty() -> None:
    assert sanitize_preset_name("  my:preset/1  ") == "my_preset_1"
    with pytest.raises(ValueError):
        sanitize_preset_name("   ")
