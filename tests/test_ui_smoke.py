"""Headless PySide6 UI tests for MainWindow (Grid, 3 Tabs, DnD, Live Preview, Unified Queue, Presets)."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PIL import Image
from PySide6.QtCore import QUrl
from PySide6.QtWidgets import QApplication, QProgressBar

from ai_img_studio.config.settings_manager import SettingsManager
from ai_img_studio.ui.main_window import (
    TAB_ADD_WATERMARK,
    TAB_REMOVE_WATERMARK,
    TAB_SUPER_RESOLUTION,
    MainWindow,
)


def _create_sample_image(path: Path, color: tuple[int, int, int] = (40, 60, 80)) -> Path:
    arr = np.full((120, 160, 3), color, dtype=np.uint8)
    Image.fromarray(arr).save(path, format="PNG")
    return path


def test_main_window_tabs_grid_dnd_preview_and_autosave(tmp_path: Path) -> None:
    app = QApplication.instance() or QApplication([])
    mgr = SettingsManager(config_dir=tmp_path / "cfg")

    img1 = _create_sample_image(tmp_path / "a.png", (30, 50, 70))
    sub_dir = tmp_path / "folder"
    sub_dir.mkdir()
    img2 = _create_sample_image(sub_dir / "b.png", (80, 40, 60))

    win = MainWindow(settings_manager=mgr)

    # 1. Verify 3 independent feature tabs
    assert win.feature_tabs.count() == 3
    assert win.feature_tabs.tabText(TAB_REMOVE_WATERMARK) == "去除浮水印"
    assert win.feature_tabs.tabText(TAB_ADD_WATERMARK) == "加上浮水印"
    assert win.feature_tabs.tabText(TAB_SUPER_RESOLUTION) == "提高解析度"

    # 2. Verify Drag & Drop path extraction (file + folder) and Progress Grid population
    dropped = win._extract_dropped_image_paths([QUrl.fromLocalFile(str(img1)), QUrl.fromLocalFile(str(sub_dir))])
    assert img1 in dropped and img2 in dropped
    win._add_paths_to_queue(dropped)
    app.processEvents()

    assert win.table_queue.rowCount() == 2
    assert win.table_queue.item(0, 0).text() == "a.png"
    assert win.table_queue.item(1, 0).text() == "b.png"
    assert isinstance(win.table_queue.cellWidget(0, 2), QProgressBar)

    # 3. Verify Live Watermark Preview on Tab 2
    win.feature_tabs.setCurrentIndex(TAB_ADD_WATERMARK)
    win.edit_wm_text.setPlainText("© Live Preview Test")
    win.grid_selector.set_position("top_right")
    win.spin_margin_x.setValue(32)
    win._render_live_watermark_preview()
    app.processEvents()

    # Original image must remain unmodified until execute is run
    active = win._active_item()
    assert active is not None and active.current_rgb is not None
    assert int(active.current_rgb[0, 0, 0]) == 30

    # 4. Unified queue execution: run add_watermark across ALL queued images
    win._on_run_add_watermark()
    assert win._worker is not None
    win._worker.wait(10000)
    app.processEvents()

    pbar0 = win.table_queue.cellWidget(0, 2)
    pbar1 = win.table_queue.cellWidget(1, 2)
    assert isinstance(pbar0, QProgressBar) and pbar0.value() == 100
    assert isinstance(pbar1, QProgressBar) and pbar1.value() == 100
    assert win.table_queue.item(0, 3).text() == "已完成"
    assert win.table_queue.item(1, 3).text() == "已完成"

    # 5. Preset & Auto-save on close
    win.radio_4x.setChecked(True)
    mgr.save_preset("測試預設", win.collect_settings_from_ui())
    win._refresh_preset_bar(selected="測試預設")
    assert "測試預設" in mgr.list_presets()

    win.close()
    app.processEvents()

    restored = mgr.load_last_session()
    assert restored.text_watermark.text == "© Live Preview Test"
    assert restored.text_watermark.position == "top_right"
    assert restored.text_watermark.margin_x == 32
    assert restored.super_resolution.scale == 4


def test_import_replaces_existing_queue_and_multiselect_delete(tmp_path: Path) -> None:
    app = QApplication.instance() or QApplication([])
    mgr = SettingsManager(config_dir=tmp_path / "cfg")

    img_old = _create_sample_image(tmp_path / "old.png", (10, 10, 10))
    img_n1 = _create_sample_image(tmp_path / "new1.png", (20, 20, 20))
    img_n2 = _create_sample_image(tmp_path / "new2.png", (30, 30, 30))
    img_n3 = _create_sample_image(tmp_path / "new3.png", (40, 40, 40))

    win = MainWindow(settings_manager=mgr)
    win._add_paths_to_queue([img_old])
    assert win.table_queue.rowCount() == 1
    assert win.table_queue.item(0, 0).text() == "old.png"

    # Re-importing must clear existing queue first
    win._add_paths_to_queue([img_n1, img_n2, img_n3])
    app.processEvents()
    assert win.table_queue.rowCount() == 3
    assert [win.table_queue.item(r, 0).text() for r in range(3)] == ["new1.png", "new2.png", "new3.png"]

    # Multi-select rows 0 and 2 and remove via _on_remove_selected (same handler as Delete & trash button)
    from PySide6.QtCore import QItemSelectionModel

    sel = win.table_queue.selectionModel()
    sel.clearSelection()
    sel.select(win.table_queue.model().index(0, 0), QItemSelectionModel.SelectionFlag.Select | QItemSelectionModel.SelectionFlag.Rows)
    sel.select(win.table_queue.model().index(2, 0), QItemSelectionModel.SelectionFlag.Select | QItemSelectionModel.SelectionFlag.Rows)
    win._on_remove_selected()
    app.processEvents()

    assert win.table_queue.rowCount() == 1
    assert win.table_queue.item(0, 0).text() == "new2.png"

    win.close()
    app.processEvents()
