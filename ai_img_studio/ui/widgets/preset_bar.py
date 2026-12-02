"""Preset selector and management toolbar widget."""

from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QLabel,
    QMenu,
    QPushButton,
    QToolButton,
    QWidget,
)


class PresetBarWidget(QWidget):
    """Compact preset switcher and manager for saving/loading user settings."""

    applyAllRequested = Signal(str)
    applyWatermarkOnlyRequested = Signal(str)
    savePresetRequested = Signal()
    renamePresetRequested = Signal(str)
    deletePresetRequested = Signal(str)
    setStartupPresetRequested = Signal(str)
    clearStartupPresetRequested = Signal()
    exportPresetRequested = Signal()
    importPresetRequested = Signal()
    resetDefaultsRequested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._startup_preset = ""

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)

        lbl = QLabel("預設集:", self)
        layout.addWidget(lbl)

        self.combo = QComboBox(self)
        self.combo.setMinimumWidth(150)
        self.combo.setToolTip("選擇已儲存的設定預設集")
        layout.addWidget(self.combo)

        self.btn_apply = QToolButton(self)
        self.btn_apply.setText("套用")
        self.btn_apply.setPopupMode(QToolButton.ToolButtonPopupMode.MenuButtonPopup)
        self.btn_apply.setToolTip("套用所選預設集（可展開選擇僅套用浮水印樣式）")
        apply_menu = QMenu(self.btn_apply)
        act_all = apply_menu.addAction("套用全部設定")
        act_wm = apply_menu.addAction("僅套用文字浮水印樣式")
        act_all.triggered.connect(self._emit_apply_all)
        act_wm.triggered.connect(self._emit_apply_wm)
        self.btn_apply.setMenu(apply_menu)
        self.btn_apply.clicked.connect(self._emit_apply_all)
        layout.addWidget(self.btn_apply)

        self.btn_save = QPushButton("儲存", self)
        self.btn_save.setToolTip("將目前設定儲存為預設集")
        self.btn_save.clicked.connect(self.savePresetRequested.emit)
        layout.addWidget(self.btn_save)

        self.btn_manage = QToolButton(self)
        self.btn_manage.setText("管理")
        self.btn_manage.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        manage_menu = QMenu(self.btn_manage)

        act_startup = manage_menu.addAction("設為啟動預設")
        act_clear_startup = manage_menu.addAction("取消啟動預設（改記憶上次設定）")
        manage_menu.addSeparator()
        act_rename = manage_menu.addAction("重新命名預設集...")
        act_delete = manage_menu.addAction("刪除所選預設集")
        manage_menu.addSeparator()
        act_export = manage_menu.addAction("匯出設定 JSON...")
        act_import = manage_menu.addAction("匯入設定 JSON...")
        manage_menu.addSeparator()
        act_reset = manage_menu.addAction("恢復出廠預設值")

        act_startup.triggered.connect(self._emit_set_startup)
        act_clear_startup.triggered.connect(self.clearStartupPresetRequested.emit)
        act_rename.triggered.connect(self._emit_rename)
        act_delete.triggered.connect(self._emit_delete)
        act_export.triggered.connect(self.exportPresetRequested.emit)
        act_import.triggered.connect(self.importPresetRequested.emit)
        act_reset.triggered.connect(self.resetDefaultsRequested.emit)

        self.btn_manage.setMenu(manage_menu)
        layout.addWidget(self.btn_manage)

    def current_preset_name(self) -> str:
        return str(self.combo.currentData() or "")

    def refresh_presets(self, names: list[str], selected: str = "", startup_preset: str = "") -> None:
        self._startup_preset = startup_preset
        self.combo.blockSignals(True)
        self.combo.clear()
        self.combo.addItem("（目前 / 上次設定）", "")
        select_idx = 0
        for name in names:
            label = f"★ {name}" if name == startup_preset else name
            self.combo.addItem(label, name)
            if name == selected:
                select_idx = self.combo.count() - 1
        self.combo.setCurrentIndex(select_idx)
        self.combo.blockSignals(False)

    def _emit_apply_all(self) -> None:
        name = self.current_preset_name()
        if name:
            self.applyAllRequested.emit(name)

    def _emit_apply_wm(self) -> None:
        name = self.current_preset_name()
        if name:
            self.applyWatermarkOnlyRequested.emit(name)

    def _emit_set_startup(self) -> None:
        name = self.current_preset_name()
        if name:
            self.setStartupPresetRequested.emit(name)

    def _emit_rename(self) -> None:
        name = self.current_preset_name()
        if name:
            self.renamePresetRequested.emit(name)

    def _emit_delete(self) -> None:
        name = self.current_preset_name()
        if name:
            self.deletePresetRequested.emit(name)
