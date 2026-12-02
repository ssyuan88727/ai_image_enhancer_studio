"""Main desktop window for AI Image Enhancer Studio."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QCloseEvent, QColor, QDragEnterEvent, QDropEvent, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QAbstractItemView,
    QButtonGroup,
    QCheckBox,
    QColorDialog,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QSplitter,
    QStyle,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from ai_img_studio.config.app_config import (
    APP_NAME,
    APP_VERSION,
    EXPORT_FORMATS,
    SUPPORTED_IMAGE_EXTENSIONS,
    AppSettings,
    ExportConfig,
    SuperResolutionConfig,
    TextWatermarkConfig,
    WatermarkRemovalConfig,
    WorkspaceConfig,
)
from ai_img_studio.config.settings_manager import SettingsManager
from ai_img_studio.core.gpu_context import GPUContext
from ai_img_studio.core.pipeline_worker import (
    PipelineWorker,
    QueueTaskItem,
    load_image_with_dpi,
)
from ai_img_studio.core.super_resolver import compute_output_resolution
from ai_img_studio.core.watermark_adder import TextWatermarkAdder
from ai_img_studio.core.watermark_detector import polygons_to_mask
from ai_img_studio.ui.interactive_canvas import InteractiveCanvas
from ai_img_studio.ui.widgets.font_picker import FontPickerWidget
from ai_img_studio.ui.widgets.grid_selector import GridSelectorWidget
from ai_img_studio.ui.widgets.preset_bar import PresetBarWidget

logger = logging.getLogger(__name__)

TAB_REMOVE_WATERMARK = 0
TAB_ADD_WATERMARK = 1
TAB_SUPER_RESOLUTION = 2


@dataclass
class ImageQueueItem:
    key: str
    path: Path
    original_rgb: np.ndarray | None = None
    current_rgb: np.ndarray | None = None
    mask: np.ndarray | None = None
    dpi: tuple[float, float] | None = None
    detected_polygons: List[np.ndarray] | None = None


class MainWindow(QMainWindow):
    """Three-column desktop studio UI with Progress Grid, 3 independent feature tabs, DnD, and live preview."""

    def __init__(self, settings_manager: SettingsManager | None = None) -> None:
        super().__init__()
        self.settings_manager = settings_manager or SettingsManager()
        self.gpu_ctx = GPUContext()
        self._wm_adder = TextWatermarkAdder()
        self._worker: PipelineWorker | None = None
        self._queue: Dict[str, ImageQueueItem] = {}
        self._row_keys: List[str] = []
        self._active_key: str | None = None
        self._startup_preset: str = ""
        self._last_import_dir: str = ""
        self._updating_ui = False

        # Debounce timer for live text watermark preview
        self._wm_preview_timer = QTimer(self)
        self._wm_preview_timer.setSingleShot(True)
        self._wm_preview_timer.setInterval(50)
        self._wm_preview_timer.timeout.connect(self._render_live_watermark_preview)

        self.setWindowTitle(f"{APP_NAME} v{APP_VERSION}")
        self.setAcceptDrops(True)
        self._build_ui()
        self._connect_signals()

        # Restore saved settings or startup preset
        settings, applied_preset = self.settings_manager.load_startup_settings()
        self._startup_preset = settings.workspace.startup_preset
        self.resize(settings.workspace.window_width, settings.workspace.window_height)
        self.apply_settings_to_ui(settings)
        self._refresh_preset_bar(selected=applied_preset)

        if applied_preset:
            self._set_status(0, f"已載入啟動預設集：{applied_preset}（可拖曳圖片或資料夾至視窗匯入）")
        else:
            self._set_status(0, "就緒 — 請點擊匯入或直接拖曳圖片／資料夾至此視窗")

    # ------------------------------------------------------------------
    # UI Construction
    # ------------------------------------------------------------------
    def _build_ui(self) -> None:
        root = QWidget(self)
        self.setCentralWidget(root)
        main_layout = QVBoxLayout(root)
        main_layout.setContentsMargins(8, 8, 8, 6)
        main_layout.setSpacing(6)

        main_layout.addWidget(self._build_top_bar())

        splitter = QSplitter(Qt.Orientation.Horizontal, self)
        splitter.addWidget(self._build_left_grid_panel())
        splitter.addWidget(self._build_center_canvas_panel())
        splitter.addWidget(self._build_right_tabs_panel())
        splitter.setStretchFactor(0, 2)
        splitter.setStretchFactor(1, 4)
        splitter.setStretchFactor(2, 2)
        splitter.setSizes([340, 700, 400])
        main_layout.addWidget(splitter, stretch=1)

        main_layout.addWidget(self._build_status_bar())

    def _build_top_bar(self) -> QFrame:
        bar = QFrame(self)
        bar.setFrameShape(QFrame.Shape.StyledPanel)
        layout = QHBoxLayout(bar)
        layout.setContentsMargins(8, 6, 8, 6)
        layout.setSpacing(10)

        self.btn_import_files = QPushButton("匯入圖片", bar)
        self.btn_import_folder = QPushButton("匯入資料夾", bar)
        layout.addWidget(self.btn_import_files)
        layout.addWidget(self.btn_import_folder)

        sep = QFrame(bar)
        sep.setFrameShape(QFrame.Shape.VLine)
        layout.addWidget(sep)

        self.preset_bar = PresetBarWidget(bar)
        layout.addWidget(self.preset_bar)

        layout.addStretch(1)

        self.lbl_gpu = QLabel(self.gpu_ctx.device_summary(), bar)
        self.lbl_gpu.setStyleSheet(
            "padding: 3px 8px; border-radius: 4px; background-color: #253244; color: #8ec5ff; font-weight: bold;"
        )
        layout.addWidget(self.lbl_gpu)
        return bar

    def _build_left_grid_panel(self) -> QWidget:
        panel = QWidget(self)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)

        hdr_row = QHBoxLayout()
        header = QLabel("處理佇列與進度 (Grid)", panel)
        header.setStyleSheet("font-weight: bold; font-size: 13px;")
        self.lbl_queue_count = QLabel("0 張", panel)
        self.lbl_queue_count.setStyleSheet("color: #9ecbff;")
        hdr_row.addWidget(header)
        hdr_row.addStretch(1)
        hdr_row.addWidget(self.lbl_queue_count)
        layout.addLayout(hdr_row)

        self.table_queue = QTableWidget(0, 4, panel)
        self.table_queue.setHorizontalHeaderLabels(["檔名", "解析度", "進度", "狀態"])
        self.table_queue.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table_queue.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.table_queue.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table_queue.setAlternatingRowColors(True)
        self.table_queue.verticalHeader().setVisible(False)
        self.table_queue.setAcceptDrops(False)

        self._shortcut_delete_queue = QShortcut(QKeySequence(Qt.Key.Key_Delete), self.table_queue)
        self._shortcut_delete_queue.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        self._shortcut_delete_queue.activated.connect(self._on_remove_selected)

        hh = self.table_queue.horizontalHeader()
        hh.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        hh.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        hh.setSectionResizeMode(2, QHeaderView.ResizeMode.Fixed)
        self.table_queue.setColumnWidth(2, 74)
        hh.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        layout.addWidget(self.table_queue, stretch=1)

        hint = QLabel("提示：拖曳圖片／資料夾匯入；支援 Ctrl/Shift 多選並按 Delete 刪除", panel)
        hint.setStyleSheet("color: #8b949e; font-size: 11px;")
        layout.addWidget(hint)

        btn_row = QHBoxLayout()
        self.btn_remove_item = QPushButton(" 移除所選 (Del)", panel)
        self.btn_remove_item.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_TrashIcon))
        self.btn_remove_item.setToolTip("將佇列中選定的項目（單選／多選）移除，亦可直接按 Delete 鍵")
        self.btn_clear_queue = QPushButton("清空佇列", panel)
        btn_row.addWidget(self.btn_remove_item)
        btn_row.addWidget(self.btn_clear_queue)
        layout.addLayout(btn_row)
        return panel

    def _build_center_canvas_panel(self) -> QWidget:
        panel = QWidget(self)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)

        tool_row = QHBoxLayout()
        self.btn_fit = QPushButton("適配視窗", panel)
        self.btn_zoom_100 = QPushButton("100%", panel)
        self.btn_compare = QPushButton("Before / After 對比", panel)
        self.btn_compare.setCheckable(True)
        self.btn_reset_image = QPushButton("還原原圖", panel)

        for b in (
            self.btn_fit,
            self.btn_zoom_100,
            self.btn_compare,
            self.btn_reset_image,
        ):
            tool_row.addWidget(b)
        tool_row.addStretch(1)
        self.lbl_img_info = QLabel("尚未載入圖片", panel)
        tool_row.addWidget(self.lbl_img_info)
        layout.addLayout(tool_row)

        self.canvas = InteractiveCanvas(panel)
        self.canvas.setAcceptDrops(False)
        layout.addWidget(self.canvas, stretch=1)
        return panel

    def _build_right_tabs_panel(self) -> QWidget:
        wrapper = QWidget(self)
        outer = QVBoxLayout(wrapper)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(8)

        # Feature Tabs (independent execution)
        self.feature_tabs = QTabWidget(wrapper)
        self.feature_tabs.addTab(self._build_tab_remove_watermark(), "去除浮水印")
        self.feature_tabs.addTab(self._build_tab_add_watermark(), "加上浮水印")
        self.feature_tabs.addTab(self._build_tab_super_resolution(), "提高解析度")
        outer.addWidget(self.feature_tabs, stretch=1)

        # Shared Export Panel
        outer.addWidget(self._build_export_panel())
        return wrapper

    def _build_tab_remove_watermark(self) -> QWidget:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)

        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(8, 10, 8, 8)
        layout.setSpacing(10)

        desc = QLabel("自動偵測或手動畫筆標記遮罩，點擊執行將對佇列中所有圖片進行 LaMa AI 修復。", tab)
        desc.setWordWrap(True)
        desc.setStyleSheet("color: #9ba3b0;")
        layout.addWidget(desc)

        self.btn_auto_detect = QPushButton("自動偵測浮水印（全部佇列）", tab)
        layout.addWidget(self.btn_auto_detect)

        tool_row = QHBoxLayout()
        tool_row.addWidget(QLabel("手動微調工具:", tab))
        self.btn_tool_brush = QPushButton("畫筆", tab)
        self.btn_tool_eraser = QPushButton("橡皮擦", tab)
        self.btn_tool_brush.setCheckable(True)
        self.btn_tool_eraser.setCheckable(True)
        self.btn_tool_brush.setChecked(True)
        self._brush_group = QButtonGroup(self)
        self._brush_group.setExclusive(True)
        self._brush_group.addButton(self.btn_tool_brush)
        self._brush_group.addButton(self.btn_tool_eraser)
        tool_row.addWidget(self.btn_tool_brush)
        tool_row.addWidget(self.btn_tool_eraser)
        layout.addLayout(tool_row)

        mask_action_row = QHBoxLayout()
        self.btn_undo_mask = QPushButton("復原遮罩", tab)
        self.btn_redo_mask = QPushButton("重做遮罩", tab)
        self.btn_clear_mask = QPushButton("清除遮罩", tab)
        mask_action_row.addWidget(self.btn_undo_mask)
        mask_action_row.addWidget(self.btn_redo_mask)
        mask_action_row.addWidget(self.btn_clear_mask)
        layout.addLayout(mask_action_row)

        rm_form = QFormLayout()
        brush_row = QHBoxLayout()
        self.slider_brush = QSlider(Qt.Orientation.Horizontal, tab)
        self.slider_brush.setRange(5, 150)
        self.slider_brush.setValue(30)
        self.lbl_brush_val = QLabel("30 px", tab)
        brush_row.addWidget(self.slider_brush)
        brush_row.addWidget(self.lbl_brush_val)
        rm_form.addRow("筆刷大小:", brush_row)

        dil_row = QHBoxLayout()
        self.slider_dilation = QSlider(Qt.Orientation.Horizontal, tab)
        self.slider_dilation.setRange(0, 30)
        self.slider_dilation.setValue(12)
        self.lbl_dilation_val = QLabel("12 px", tab)
        dil_row.addWidget(self.slider_dilation)
        dil_row.addWidget(self.lbl_dilation_val)
        rm_form.addRow("遮罩擴張:", dil_row)
        layout.addLayout(rm_form)

        self.btn_run_inpaint = QPushButton("執行去除浮水印（處理全部佇列）", tab)
        self.btn_run_inpaint.setStyleSheet("font-weight: bold; padding: 7px; background-color: #1f6feb; color: white;")
        layout.addWidget(self.btn_run_inpaint)
        layout.addStretch(1)

        scroll.setWidget(tab)
        return scroll

    def _build_tab_add_watermark(self) -> QWidget:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)

        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(8, 10, 8, 8)
        layout.setSpacing(8)

        self.chk_live_preview = QCheckBox("調整參數時於畫布即時預覽輸出結果", tab)
        self.chk_live_preview.setChecked(True)
        self.chk_live_preview.setStyleSheet("color: #9ecbff; font-weight: bold;")
        layout.addWidget(self.chk_live_preview)

        self.edit_wm_text = QPlainTextEdit(tab)
        self.edit_wm_text.setPlaceholderText("輸入浮水印文字（支援多行與 © 符號）")
        self.edit_wm_text.setFixedHeight(64)
        layout.addWidget(self.edit_wm_text)

        wm_form = QFormLayout()
        self.font_picker = FontPickerWidget(tab)
        wm_form.addRow("字型:", self.font_picker)

        self.spin_font_size = QSpinBox(tab)
        self.spin_font_size.setRange(12, 300)
        self.spin_font_size.setSuffix(" pt")
        self.spin_font_size.setValue(36)
        wm_form.addRow("字體大小:", self.spin_font_size)

        color_row = QHBoxLayout()
        self.edit_color_hex = QLineEdit("#FFFFFF", tab)
        self.edit_color_hex.setMaxLength(7)
        self.btn_pick_color = QPushButton("選色", tab)
        self.btn_pick_color.setFixedWidth(56)
        color_row.addWidget(self.edit_color_hex)
        color_row.addWidget(self.btn_pick_color)
        wm_form.addRow("文字顏色:", color_row)

        op_row = QHBoxLayout()
        self.slider_opacity = QSlider(Qt.Orientation.Horizontal, tab)
        self.slider_opacity.setRange(0, 100)
        self.slider_opacity.setValue(75)
        self.lbl_opacity_val = QLabel("75%", tab)
        op_row.addWidget(self.slider_opacity)
        op_row.addWidget(self.lbl_opacity_val)
        wm_form.addRow("透明度:", op_row)

        rot_row = QHBoxLayout()
        self.slider_rotation = QSlider(Qt.Orientation.Horizontal, tab)
        self.slider_rotation.setRange(-180, 180)
        self.slider_rotation.setValue(0)
        self.spin_rotation = QSpinBox(tab)
        self.spin_rotation.setRange(-180, 180)
        self.spin_rotation.setSuffix("°")
        rot_row.addWidget(self.slider_rotation)
        rot_row.addWidget(self.spin_rotation)
        wm_form.addRow("旋轉角度:", rot_row)

        self.chk_drop_shadow = QCheckBox("啟用文字陰影 (Drop Shadow)", tab)
        self.chk_drop_shadow.setChecked(True)
        wm_form.addRow("", self.chk_drop_shadow)

        pos_row = QHBoxLayout()
        self.grid_selector = GridSelectorWidget(tab)
        pos_row.addWidget(self.grid_selector)

        margin_form = QFormLayout()
        self.spin_margin_x = QSpinBox(tab)
        self.spin_margin_x.setRange(0, 2000)
        self.spin_margin_x.setSuffix(" px")
        self.spin_margin_x.setValue(24)
        self.spin_margin_y = QSpinBox(tab)
        self.spin_margin_y.setRange(0, 2000)
        self.spin_margin_y.setSuffix(" px")
        self.spin_margin_y.setValue(24)
        margin_form.addRow("水平邊距:", self.spin_margin_x)
        margin_form.addRow("垂直邊距:", self.spin_margin_y)
        pos_row.addLayout(margin_form)
        wm_form.addRow("九宮格定位:", pos_row)

        layout.addLayout(wm_form)

        self.btn_apply_wm = QPushButton("執行加上浮水印（處理全部佇列）", tab)
        self.btn_apply_wm.setStyleSheet("font-weight: bold; padding: 7px; background-color: #1f6feb; color: white;")
        layout.addWidget(self.btn_apply_wm)
        layout.addStretch(1)

        scroll.setWidget(tab)
        return scroll

    def _build_tab_super_resolution(self) -> QWidget:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)

        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(8, 10, 8, 8)
        layout.setSpacing(10)

        desc = QLabel("使用 Real-ESRGAN (RealESRGAN_x4plus) 分塊推論強化寫實照片細節，處理佇列中所有圖片。", tab)
        desc.setWordWrap(True)
        desc.setStyleSheet("color: #9ba3b0;")
        layout.addWidget(desc)

        scale_row = QHBoxLayout()
        scale_row.addWidget(QLabel("放大倍率:", tab))
        self.radio_2x = QRadioButton("2x（細節強化）", tab)
        self.radio_4x = QRadioButton("4x（大幅放大）", tab)
        self.radio_2x.setChecked(True)
        self._scale_group = QButtonGroup(self)
        self._scale_group.addButton(self.radio_2x)
        self._scale_group.addButton(self.radio_4x)
        scale_row.addWidget(self.radio_2x)
        scale_row.addWidget(self.radio_4x)
        layout.addLayout(scale_row)

        self.lbl_sr_preview = QLabel("目前選取圖片輸出預估: —", tab)
        self.lbl_sr_preview.setStyleSheet("color: #9ecbff; font-weight: bold;")
        layout.addWidget(self.lbl_sr_preview)

        self.btn_run_upscale = QPushButton("執行提高解析度（處理全部佇列）", tab)
        self.btn_run_upscale.setStyleSheet("font-weight: bold; padding: 7px; background-color: #1f6feb; color: white;")
        layout.addWidget(self.btn_run_upscale)
        layout.addStretch(1)

        scroll.setWidget(tab)
        return scroll

    def _build_export_panel(self) -> QGroupBox:
        grp_exp = QGroupBox("匯出儲存設定", self)
        exp_layout = QVBoxLayout(grp_exp)
        exp_layout.setSpacing(6)

        exp_form = QFormLayout()
        self.combo_format = QComboBox(grp_exp)
        for fmt in EXPORT_FORMATS:
            self.combo_format.addItem(fmt)
        exp_form.addRow("輸出格式:", self.combo_format)

        q_row = QHBoxLayout()
        self.slider_quality = QSlider(Qt.Orientation.Horizontal, grp_exp)
        self.slider_quality.setRange(70, 100)
        self.slider_quality.setValue(92)
        self.lbl_quality_val = QLabel("92%", grp_exp)
        q_row.addWidget(self.slider_quality)
        q_row.addWidget(self.lbl_quality_val)
        exp_form.addRow("壓縮品質:", q_row)

        self.chk_preserve_dpi = QCheckBox("保留原始 DPI", grp_exp)
        self.chk_preserve_dpi.setChecked(True)
        self.chk_auto_export = QCheckBox("各功能執行完成後自動匯出", grp_exp)
        self.chk_auto_export.setChecked(False)
        chk_row = QHBoxLayout()
        chk_row.addWidget(self.chk_preserve_dpi)
        chk_row.addWidget(self.chk_auto_export)
        exp_form.addRow("", chk_row)

        suf_row = QHBoxLayout()
        self.chk_use_suffix = QCheckBox("後綴:", grp_exp)
        self.chk_use_suffix.setChecked(True)
        self.edit_suffix = QLineEdit("_enhanced", grp_exp)
        suf_row.addWidget(self.chk_use_suffix)
        suf_row.addWidget(self.edit_suffix)
        exp_form.addRow("檔名規則:", suf_row)

        out_row = QHBoxLayout()
        self.edit_output_dir = QLineEdit("", grp_exp)
        self.edit_output_dir.setPlaceholderText("預設與原圖相同資料夾")
        self.btn_browse_output = QPushButton("瀏覽", grp_exp)
        self.btn_browse_output.setFixedWidth(56)
        out_row.addWidget(self.edit_output_dir)
        out_row.addWidget(self.btn_browse_output)
        exp_form.addRow("輸出資料夾:", out_row)

        exp_layout.addLayout(exp_form)

        self.btn_export_all = QPushButton("匯出儲存全部佇列圖片", grp_exp)
        self.btn_export_all.setStyleSheet("font-weight: bold; padding: 6px;")
        exp_layout.addWidget(self.btn_export_all)
        return grp_exp

    def _build_status_bar(self) -> QFrame:
        bar = QFrame(self)
        bar.setFrameShape(QFrame.Shape.StyledPanel)
        layout = QHBoxLayout(bar)
        layout.setContentsMargins(8, 4, 8, 4)

        self.progress_bar = QProgressBar(bar)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setFixedWidth(220)
        layout.addWidget(self.progress_bar)

        self.lbl_status = QLabel("就緒", bar)
        layout.addWidget(self.lbl_status, stretch=1)

        self.btn_cancel_task = QPushButton("取消任務", bar)
        self.btn_cancel_task.setEnabled(False)
        layout.addWidget(self.btn_cancel_task)
        return bar

    # ------------------------------------------------------------------
    # Signal Wiring
    # ------------------------------------------------------------------
    def _connect_signals(self) -> None:
        # Import & Grid Queue
        self.btn_import_files.clicked.connect(self._on_import_files)
        self.btn_import_folder.clicked.connect(self._on_import_folder)
        self.table_queue.currentCellChanged.connect(self._on_queue_row_changed)
        self.btn_remove_item.clicked.connect(self._on_remove_selected)
        self.btn_clear_queue.clicked.connect(self._on_clear_queue)

        # Tabs
        self.feature_tabs.currentChanged.connect(self._on_feature_tab_changed)

        # Canvas toolbar
        self.btn_fit.clicked.connect(self.canvas.fit_to_view)
        self.btn_zoom_100.clicked.connect(self.canvas.reset_zoom)
        self.btn_compare.toggled.connect(self.canvas.set_compare_mode)
        self.btn_undo_mask.clicked.connect(self.canvas.undo_mask)
        self.btn_redo_mask.clicked.connect(self.canvas.redo_mask)
        self.btn_clear_mask.clicked.connect(self.canvas.clear_mask)
        self.btn_reset_image.clicked.connect(self._on_reset_active_image)
        self.canvas.maskChanged.connect(self._on_canvas_mask_changed)

        # Tab 1: Remove Watermark
        self.btn_tool_brush.clicked.connect(lambda: self.canvas.set_tool("brush"))
        self.btn_tool_eraser.clicked.connect(lambda: self.canvas.set_tool("eraser"))
        self.slider_brush.valueChanged.connect(self._on_brush_size_changed)
        self.slider_dilation.valueChanged.connect(self._on_dilation_changed)
        self.btn_auto_detect.clicked.connect(self._on_auto_detect)
        self.btn_run_inpaint.clicked.connect(self._on_run_remove_watermark)

        # Tab 2: Add Watermark (live preview wiring)
        self.chk_live_preview.toggled.connect(self._on_live_preview_toggled)
        self.edit_wm_text.textChanged.connect(self._schedule_wm_preview)
        self.font_picker.fontChanged.connect(lambda _f, _p: self._schedule_wm_preview())
        self.spin_font_size.valueChanged.connect(lambda _v: self._schedule_wm_preview())
        self.edit_color_hex.textChanged.connect(lambda _t: self._schedule_wm_preview())
        self.btn_pick_color.clicked.connect(self._on_pick_color)
        self.slider_opacity.valueChanged.connect(self._on_opacity_changed)
        self.slider_rotation.valueChanged.connect(self._sync_rotation_from_slider)
        self.spin_rotation.valueChanged.connect(self._sync_rotation_from_spin)
        self.chk_drop_shadow.toggled.connect(lambda _c: self._schedule_wm_preview())
        self.grid_selector.positionChanged.connect(lambda _p: self._schedule_wm_preview())
        self.spin_margin_x.valueChanged.connect(lambda _v: self._schedule_wm_preview())
        self.spin_margin_y.valueChanged.connect(lambda _v: self._schedule_wm_preview())
        self.btn_apply_wm.clicked.connect(self._on_run_add_watermark)

        # Tab 3: Super Resolution
        self.radio_2x.toggled.connect(self._update_sr_resolution_preview)
        self.btn_run_upscale.clicked.connect(self._on_run_upscale)

        # Export & Cancel
        self.slider_quality.valueChanged.connect(lambda v: self.lbl_quality_val.setText(f"{v}%"))
        self.combo_format.currentTextChanged.connect(self._on_export_format_changed)
        self.btn_browse_output.clicked.connect(self._on_browse_output_dir)
        self.btn_export_all.clicked.connect(self._on_export_all)
        self.btn_cancel_task.clicked.connect(self._on_cancel_task)

        # Presets
        self.preset_bar.applyAllRequested.connect(self._on_apply_preset_all)
        self.preset_bar.applyWatermarkOnlyRequested.connect(self._on_apply_preset_wm_only)
        self.preset_bar.savePresetRequested.connect(self._on_save_preset)
        self.preset_bar.renamePresetRequested.connect(self._on_rename_preset)
        self.preset_bar.deletePresetRequested.connect(self._on_delete_preset)
        self.preset_bar.setStartupPresetRequested.connect(self._on_set_startup_preset)
        self.preset_bar.clearStartupPresetRequested.connect(self._on_clear_startup_preset)
        self.preset_bar.exportPresetRequested.connect(self._on_export_preset_json)
        self.preset_bar.importPresetRequested.connect(self._on_import_preset_json)
        self.preset_bar.resetDefaultsRequested.connect(self._on_reset_defaults)

    # ------------------------------------------------------------------
    # Drag & Drop Support
    # ------------------------------------------------------------------
    def _extract_dropped_image_paths(self, urls) -> List[Path]:
        paths: List[Path] = []
        for url in urls:
            if not url.isLocalFile():
                continue
            p = Path(url.toLocalFile())
            if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS:
                paths.append(p)
            elif p.is_dir():
                for child in sorted(p.iterdir()):
                    if child.is_file() and child.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS:
                        paths.append(child)
        return paths

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            for url in event.mimeData().urls():
                if url.isLocalFile():
                    p = Path(url.toLocalFile())
                    if p.is_dir() or p.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS:
                        event.acceptProposedAction()
                        return
        event.ignore()

    def dropEvent(self, event: QDropEvent) -> None:
        if not event.mimeData().hasUrls():
            event.ignore()
            return
        paths = self._extract_dropped_image_paths(event.mimeData().urls())
        if not paths:
            QMessageBox.information(self, "拖曳匯入", "拖曳的檔案或資料夾中沒有支援格式的圖片。")
            event.ignore()
            return
        self._last_import_dir = str(paths[0].parent)
        self._add_paths_to_queue(paths)
        event.acceptProposedAction()

    # ------------------------------------------------------------------
    # Settings <-> UI Synchronization
    # ------------------------------------------------------------------
    def collect_settings_from_ui(self) -> AppSettings:
        font_family, font_path = self.font_picker.selected_font()
        return AppSettings(
            watermark_removal=WatermarkRemovalConfig(
                dilation_px=self.slider_dilation.value(),
                brush_size=self.slider_brush.value(),
                tool="eraser" if self.btn_tool_eraser.isChecked() else "brush",
                context_padding=128,
            ),
            super_resolution=SuperResolutionConfig(
                scale=4 if self.radio_4x.isChecked() else 2,
                tile_size=512,
                tile_pad=32,
                pre_pad=0,
            ),
            text_watermark=TextWatermarkConfig(
                text=self.edit_wm_text.toPlainText(),
                font_family=font_family,
                font_path=font_path,
                font_size=self.spin_font_size.value(),
                color_hex=self.edit_color_hex.text().strip() or "#FFFFFF",
                opacity=self.slider_opacity.value(),
                rotation=float(self.spin_rotation.value()),
                drop_shadow=self.chk_drop_shadow.isChecked(),
                position=self.grid_selector.position(),
                margin_x=self.spin_margin_x.value(),
                margin_y=self.spin_margin_y.value(),
            ),
            export=ExportConfig(
                format=self.combo_format.currentText(),
                quality=self.slider_quality.value(),
                preserve_dpi=self.chk_preserve_dpi.isChecked(),
                use_suffix=self.chk_use_suffix.isChecked(),
                suffix=self.edit_suffix.text(),
                output_dir=self.edit_output_dir.text().strip(),
            ),
            workspace=WorkspaceConfig(
                mode="batch",
                batch_remove_watermark=True,
                batch_super_resolve=True,
                batch_add_watermark=self.chk_auto_export.isChecked(),
                last_import_dir=self._last_import_dir,
                window_width=self.width(),
                window_height=self.height(),
                startup_preset=self._startup_preset,
            ),
        )

    def apply_settings_to_ui(self, s: AppSettings) -> None:
        self._updating_ui = True
        try:
            # Tab 1: Watermark Removal
            self.slider_dilation.setValue(s.watermark_removal.dilation_px)
            self.slider_brush.setValue(s.watermark_removal.brush_size)
            if s.watermark_removal.tool == "eraser":
                self.btn_tool_eraser.setChecked(True)
                self.canvas.set_tool("eraser")
            else:
                self.btn_tool_brush.setChecked(True)
                self.canvas.set_tool("brush")

            # Tab 3: Super Resolution
            if s.super_resolution.scale == 4:
                self.radio_4x.setChecked(True)
            else:
                self.radio_2x.setChecked(True)
            self._update_sr_resolution_preview()

            # Tab 2: Text Watermark
            self.edit_wm_text.setPlainText(s.text_watermark.text)
            self.font_picker.set_selected_font(s.text_watermark.font_family, s.text_watermark.font_path)
            self.spin_font_size.setValue(s.text_watermark.font_size)
            self.edit_color_hex.setText(s.text_watermark.color_hex)
            self.slider_opacity.setValue(s.text_watermark.opacity)
            self.lbl_opacity_val.setText(f"{s.text_watermark.opacity}%")
            rot_int = int(round(s.text_watermark.rotation))
            self.spin_rotation.setValue(rot_int)
            self.slider_rotation.setValue(rot_int)
            self.chk_drop_shadow.setChecked(s.text_watermark.drop_shadow)
            self.grid_selector.set_position(s.text_watermark.position, emit_signal=False)
            self.spin_margin_x.setValue(s.text_watermark.margin_x)
            self.spin_margin_y.setValue(s.text_watermark.margin_y)

            # Export
            idx = self.combo_format.findText(s.export.format)
            if idx >= 0:
                self.combo_format.setCurrentIndex(idx)
            self.slider_quality.setValue(s.export.quality)
            self.chk_preserve_dpi.setChecked(s.export.preserve_dpi)
            self.chk_use_suffix.setChecked(s.export.use_suffix)
            self.edit_suffix.setText(s.export.suffix)
            self.edit_output_dir.setText(s.export.output_dir)
            self._on_export_format_changed(self.combo_format.currentText())

            # Workspace
            self._last_import_dir = s.workspace.last_import_dir
            self._startup_preset = s.workspace.startup_preset
            self.chk_auto_export.setChecked(s.workspace.batch_add_watermark)
        finally:
            self._updating_ui = False

        if self.feature_tabs.currentIndex() == TAB_ADD_WATERMARK:
            self._schedule_wm_preview()

    def _refresh_preset_bar(self, selected: str = "") -> None:
        names = self.settings_manager.list_presets()
        self.preset_bar.refresh_presets(names, selected=selected, startup_preset=self._startup_preset)

    # ------------------------------------------------------------------
    # Preset Handlers
    # ------------------------------------------------------------------
    def _on_apply_preset_all(self, name: str) -> None:
        try:
            preset = self.settings_manager.load_preset(name)
            merged = self.settings_manager.apply_preset_sections(
                self.collect_settings_from_ui(),
                preset,
                sections=("watermark_removal", "super_resolution", "text_watermark", "export"),
            )
            self.apply_settings_to_ui(merged)
            self._set_status(0, f"已套用預設集（全部設定）：{name}")
        except Exception as exc:
            QMessageBox.warning(self, "載入預設集失敗", str(exc))

    def _on_apply_preset_wm_only(self, name: str) -> None:
        try:
            preset = self.settings_manager.load_preset(name)
            merged = self.settings_manager.apply_preset_sections(
                self.collect_settings_from_ui(),
                preset,
                sections=("text_watermark",),
            )
            self.apply_settings_to_ui(merged)
            self._set_status(0, f"已套用預設集（僅文字浮水印樣式）：{name}")
        except Exception as exc:
            QMessageBox.warning(self, "載入預設集失敗", str(exc))

    def _on_save_preset(self) -> None:
        current_name = self.preset_bar.current_preset_name()
        name, ok = QInputDialog.getText(
            self,
            "儲存設定預設集",
            "請輸入預設集名稱（若名稱相同將覆寫）：",
            text=current_name or "我的浮水印設定",
        )
        if not ok or not name.strip():
            return
        try:
            settings = self.collect_settings_from_ui()
            self.settings_manager.save_preset(name.strip(), settings)
            self._refresh_preset_bar(selected=name.strip())
            self._set_status(0, f"已儲存預設集：{name.strip()}")
        except Exception as exc:
            QMessageBox.warning(self, "儲存預設集失敗", str(exc))

    def _on_rename_preset(self, old_name: str) -> None:
        new_name, ok = QInputDialog.getText(self, "重新命名預設集", "請輸入新的預設集名稱：", text=old_name)
        if not ok or not new_name.strip() or new_name.strip() == old_name:
            return
        try:
            self.settings_manager.rename_preset(old_name, new_name.strip())
            if self._startup_preset == old_name:
                self._startup_preset = new_name.strip()
            self._refresh_preset_bar(selected=new_name.strip())
            self._set_status(0, f"預設集已重新命名為：{new_name.strip()}")
        except Exception as exc:
            QMessageBox.warning(self, "重新命名失敗", str(exc))

    def _on_delete_preset(self, name: str) -> None:
        ans = QMessageBox.question(self, "刪除預設集", f"確定要刪除預設集「{name}」嗎？")
        if ans != QMessageBox.StandardButton.Yes:
            return
        self.settings_manager.delete_preset(name)
        if self._startup_preset == name:
            self._startup_preset = ""
        self._refresh_preset_bar(selected="")
        self._set_status(0, f"已刪除預設集：{name}")

    def _on_set_startup_preset(self, name: str) -> None:
        self._startup_preset = name
        self.settings_manager.save_last_session(self.collect_settings_from_ui())
        self._refresh_preset_bar(selected=name)
        self._set_status(0, f"已將「{name}」設為啟動預設集")

    def _on_clear_startup_preset(self) -> None:
        self._startup_preset = ""
        self.settings_manager.save_last_session(self.collect_settings_from_ui())
        self._refresh_preset_bar(selected=self.preset_bar.current_preset_name())
        self._set_status(0, "已取消啟動預設集，下次開啟將自動還原上次設定")

    def _on_export_preset_json(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "匯出設定 JSON", "ai_img_preset.json", "JSON (*.json)")
        if not path:
            return
        try:
            self.settings_manager.export_preset(self.collect_settings_from_ui(), Path(path))
            self._set_status(0, f"已匯出設定檔：{path}")
        except Exception as exc:
            QMessageBox.warning(self, "匯出失敗", str(exc))

    def _on_import_preset_json(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "匯入設定 JSON", "", "JSON (*.json)")
        if not path:
            return
        try:
            name, settings = self.settings_manager.import_preset(Path(path))
            self.apply_settings_to_ui(settings)
            self._refresh_preset_bar(selected=name)
            self._set_status(0, f"已匯入並套用預設集：{name}")
        except Exception as exc:
            QMessageBox.warning(self, "匯入失敗", str(exc))

    def _on_reset_defaults(self) -> None:
        ans = QMessageBox.question(self, "恢復出廠預設值", "確定要將所有面板參數恢復為出廠預設值嗎？")
        if ans != QMessageBox.StandardButton.Yes:
            return
        self.apply_settings_to_ui(self.settings_manager.reset_defaults())
        self._refresh_preset_bar(selected="")
        self._set_status(0, "已恢復出廠預設值")

    # ------------------------------------------------------------------
    # Grid Queue & Canvas Management
    # ------------------------------------------------------------------
    def _on_import_files(self) -> None:
        exts = " ".join(f"*{e}" for e in SUPPORTED_IMAGE_EXTENSIONS)
        files, _ = QFileDialog.getOpenFileNames(self, "選擇圖片檔案", self._last_import_dir, f"圖片檔案 ({exts})")
        if not files:
            return
        self._last_import_dir = str(Path(files[0]).parent)
        self._add_paths_to_queue([Path(f) for f in files])

    def _on_import_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "選擇圖片資料夾", self._last_import_dir)
        if not folder:
            return
        self._last_import_dir = folder
        paths = sorted(
            p for p in Path(folder).iterdir()
            if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
        )
        if not paths:
            QMessageBox.information(self, "匯入資料夾", "所選資料夾中找不到支援格式的圖片。")
            return
        self._add_paths_to_queue(paths)

    def _add_paths_to_queue(self, paths: List[Path]) -> None:
        if not paths:
            return
        if self._queue:
            self._on_clear_queue()

        first_added_row = -1
        for p in paths:
            key = str(p.resolve())
            if key in self._queue:
                continue

            entry = ImageQueueItem(key=key, path=p)
            self._queue[key] = entry
            self._row_keys.append(key)

            row = self.table_queue.rowCount()
            self.table_queue.insertRow(row)

            name_item = QTableWidgetItem(p.name)
            name_item.setToolTip(str(p))
            res_item = QTableWidgetItem("—")
            res_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            status_item = QTableWidgetItem("待處理")
            status_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)

            pbar = QProgressBar(self.table_queue)
            pbar.setRange(0, 100)
            pbar.setValue(0)
            pbar.setTextVisible(True)
            pbar.setFixedHeight(18)

            self.table_queue.setItem(row, 0, name_item)
            self.table_queue.setItem(row, 1, res_item)
            self.table_queue.setCellWidget(row, 2, pbar)
            self.table_queue.setItem(row, 3, status_item)

            if first_added_row == -1:
                first_added_row = row

        self.lbl_queue_count.setText(f"{len(self._queue)} 張")
        if first_added_row >= 0 and self.table_queue.currentRow() < 0:
            self.table_queue.selectRow(first_added_row)
            self.table_queue.setCurrentCell(first_added_row, 0)
        self._set_status(0, f"目前佇列共 {len(self._queue)} 張圖片")

    def _row_for_key(self, key: str) -> int:
        try:
            return self._row_keys.index(key)
        except ValueError:
            return -1

    def _update_grid_row(self, key: str, percent: int | None = None, status: str | None = None, resolution: str | None = None) -> None:
        row = self._row_for_key(key)
        if row < 0:
            return
        if resolution is not None:
            item = self.table_queue.item(row, 1)
            if item is not None:
                item.setText(resolution)
        if percent is not None:
            pbar = self.table_queue.cellWidget(row, 2)
            if isinstance(pbar, QProgressBar):
                pbar.setValue(max(0, min(100, int(percent))))
        if status is not None:
            item = self.table_queue.item(row, 3)
            if item is not None:
                item.setText(status)

    def _on_queue_row_changed(self, current_row: int, _curr_col: int, _prev_row: int, _prev_col: int) -> None:
        if current_row < 0 or current_row >= len(self._row_keys):
            self._active_key = None
            self.canvas.clear_canvas()
            self.lbl_img_info.setText("尚未載入圖片")
            self._update_sr_resolution_preview()
            return

        key = self._row_keys[current_row]
        self._active_key = key
        entry = self._queue.get(key)
        if entry is None:
            return

        if entry.original_rgb is None:
            try:
                rgb, dpi = load_image_with_dpi(entry.path)
                entry.original_rgb = rgb
                entry.current_rgb = rgb.copy()
                entry.dpi = dpi
                h, w = rgb.shape[:2]
                self._update_grid_row(key, resolution=f"{w}x{h}")
            except Exception as exc:
                self._update_grid_row(key, percent=0, status="讀取失敗")
                QMessageBox.critical(self, "讀取圖片失敗", f"無法開啟 {entry.path.name}：\n{exc}")
                return

        self._display_active_entry(fit_view=True)

    def _display_active_entry(self, fit_view: bool = False) -> None:
        entry = self._active_item()
        if entry is None or entry.current_rgb is None:
            return

        on_wm_tab = self.feature_tabs.currentIndex() == TAB_ADD_WATERMARK
        on_rm_tab = self.feature_tabs.currentIndex() == TAB_REMOVE_WATERMARK
        self.canvas.set_paint_enabled(on_rm_tab)

        if on_wm_tab and self.chk_live_preview.isChecked():
            self._render_live_watermark_preview(fit_view=fit_view)
        else:
            self.canvas.set_images(
                after_rgb=entry.current_rgb,
                before_rgb=entry.original_rgb,
                reset_mask=True,
                fit_view=fit_view,
            )
            if on_rm_tab and entry.mask is not None and entry.mask.shape[:2] == entry.current_rgb.shape[:2]:
                self.canvas.set_mask(entry.mask)

        self._update_image_info_label()

    def _active_item(self) -> ImageQueueItem | None:
        if self._active_key is None:
            return None
        return self._queue.get(self._active_key)

    def _on_remove_selected(self) -> None:
        sel_model = self.table_queue.selectionModel()
        selected_rows = sorted(
            {idx.row() for idx in sel_model.selectedRows() if 0 <= idx.row() < len(self._row_keys)},
            reverse=True,
        )
        if not selected_rows:
            cur = self.table_queue.currentRow()
            if 0 <= cur < len(self._row_keys):
                selected_rows = [cur]
        if not selected_rows:
            return

        for row in selected_rows:
            key = self._row_keys.pop(row)
            self._queue.pop(key, None)
            self.table_queue.removeRow(row)

        self.lbl_queue_count.setText(f"{len(self._queue)} 張")
        if not self._queue:
            self._active_key = None
            self.canvas.clear_canvas()
            self.lbl_img_info.setText("尚未載入圖片")
            self._update_sr_resolution_preview()
        else:
            next_row = min(selected_rows[-1], len(self._row_keys) - 1)
            self.table_queue.selectRow(next_row)
            self.table_queue.setCurrentCell(next_row, 0)
        self._set_status(0, f"已移除 {len(selected_rows)} 張圖片，佇列剩餘 {len(self._queue)} 張")

    def _on_clear_queue(self) -> None:
        self.table_queue.setRowCount(0)
        self._row_keys.clear()
        self._queue.clear()
        self._active_key = None
        self.lbl_queue_count.setText("0 張")
        self.canvas.clear_canvas()
        self.lbl_img_info.setText("尚未載入圖片")
        self._update_sr_resolution_preview()

    def _on_reset_active_image(self) -> None:
        entry = self._active_item()
        if entry is None or entry.original_rgb is None:
            return
        entry.current_rgb = entry.original_rgb.copy()
        entry.mask = None
        entry.detected_polygons = None
        h, w = entry.current_rgb.shape[:2]
        self._update_grid_row(entry.key, percent=0, status="已還原", resolution=f"{w}x{h}")
        self._display_active_entry(fit_view=False)
        self._set_status(0, "已還原為原始圖片")

    def _update_image_info_label(self) -> None:
        entry = self._active_item()
        if entry is None or entry.current_rgb is None:
            self.lbl_img_info.setText("尚未載入圖片")
        else:
            h, w = entry.current_rgb.shape[:2]
            dpi_txt = f" | {int(entry.dpi[0])} DPI" if entry.dpi else ""
            self.lbl_img_info.setText(f"{entry.path.name} ({w} x {h} px{dpi_txt})")
        self._update_sr_resolution_preview()

    # ------------------------------------------------------------------
    # Tab Switch & Live Watermark Preview
    # ------------------------------------------------------------------
    def _on_feature_tab_changed(self, idx: int) -> None:
        self.canvas.set_paint_enabled(idx == TAB_REMOVE_WATERMARK)
        if self._active_item() is not None:
            self._display_active_entry(fit_view=False)

    def _on_live_preview_toggled(self, _checked: bool) -> None:
        if self.feature_tabs.currentIndex() == TAB_ADD_WATERMARK:
            self._display_active_entry(fit_view=False)

    def _schedule_wm_preview(self) -> None:
        if self._updating_ui:
            return
        if self.feature_tabs.currentIndex() == TAB_ADD_WATERMARK and self.chk_live_preview.isChecked():
            self._wm_preview_timer.start()

    def _render_live_watermark_preview(self, fit_view: bool = False) -> None:
        if self.feature_tabs.currentIndex() != TAB_ADD_WATERMARK or not self.chk_live_preview.isChecked():
            return
        entry = self._active_item()
        if entry is None or entry.current_rgb is None:
            return
        wm_cfg = self.collect_settings_from_ui().text_watermark
        try:
            preview_pil = self._wm_adder.apply(entry.current_rgb, wm_cfg)
            preview_rgb = np.array(preview_pil, dtype=np.uint8)
            self.canvas.set_images(
                after_rgb=preview_rgb,
                before_rgb=entry.current_rgb,
                reset_mask=True,
                fit_view=fit_view,
            )
        except Exception as exc:
            logger.debug("Live watermark preview error: %s", exc)

    # ------------------------------------------------------------------
    # Control Callbacks
    # ------------------------------------------------------------------
    def _on_canvas_mask_changed(self) -> None:
        entry = self._active_item()
        if entry is not None and self.feature_tabs.currentIndex() == TAB_REMOVE_WATERMARK:
            mask = self.canvas.get_mask()
            entry.mask = mask.copy() if mask is not None else None

    def _on_brush_size_changed(self, val: int) -> None:
        self.lbl_brush_val.setText(f"{val} px")
        self.canvas.set_brush_size(val)

    def _on_dilation_changed(self, val: int) -> None:
        self.lbl_dilation_val.setText(f"{val} px")
        entry = self._active_item()
        if entry is not None and entry.detected_polygons is not None and entry.current_rgb is not None:
            mask = polygons_to_mask(entry.current_rgb.shape[:2], entry.detected_polygons, dilation_px=val)
            entry.mask = mask.copy()
            self.canvas.set_mask(mask)

    def _update_sr_resolution_preview(self) -> None:
        entry = self._active_item()
        if entry is None or entry.current_rgb is None:
            self.lbl_sr_preview.setText("目前選取圖片輸出預估: —")
            return
        h, w = entry.current_rgb.shape[:2]
        scale = 4 if self.radio_4x.isChecked() else 2
        ow, oh = compute_output_resolution(w, h, float(scale))
        self.lbl_sr_preview.setText(f"目前選取圖片輸出預估: {w} x {h} px → {ow} x {oh} px")

    def _on_pick_color(self) -> None:
        initial = QColor(self.edit_color_hex.text().strip() or "#FFFFFF")
        color = QColorDialog.getColor(initial, self, "選擇浮水印文字顏色")
        if color.isValid():
            self.edit_color_hex.setText(color.name().upper())

    def _on_opacity_changed(self, val: int) -> None:
        self.lbl_opacity_val.setText(f"{val}%")
        self._schedule_wm_preview()

    def _sync_rotation_from_slider(self, val: int) -> None:
        self.spin_rotation.blockSignals(True)
        self.spin_rotation.setValue(val)
        self.spin_rotation.blockSignals(False)
        self._schedule_wm_preview()

    def _sync_rotation_from_spin(self, val: int) -> None:
        self.slider_rotation.blockSignals(True)
        self.slider_rotation.setValue(val)
        self.slider_rotation.blockSignals(False)
        self._schedule_wm_preview()

    def _on_export_format_changed(self, fmt: str) -> None:
        enable_quality = fmt.upper() in ("JPEG", "WEBP")
        self.slider_quality.setEnabled(enable_quality)
        self.lbl_quality_val.setEnabled(enable_quality)

    def _on_browse_output_dir(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "選擇輸出資料夾", self.edit_output_dir.text())
        if folder:
            self.edit_output_dir.setText(folder)

    # ------------------------------------------------------------------
    # Unified Queue Execution (Always processes all queued images)
    # ------------------------------------------------------------------
    def _build_queue_task_items(self) -> List[QueueTaskItem]:
        items: List[QueueTaskItem] = []
        for key in self._row_keys:
            entry = self._queue[key]
            items.append(
                QueueTaskItem(
                    key=key,
                    path=entry.path,
                    image_rgb=entry.current_rgb.copy() if entry.current_rgb is not None else None,
                    mask=entry.mask.copy() if entry.mask is not None else None,
                    dpi=entry.dpi,
                )
            )
            self._update_grid_row(key, percent=0, status="排隊中...")
        return items

    def _set_busy(self, busy: bool) -> None:
        for w in (
            self.btn_auto_detect,
            self.btn_run_inpaint,
            self.btn_run_upscale,
            self.btn_apply_wm,
            self.btn_export_all,
            self.btn_import_files,
            self.btn_import_folder,
            self.btn_remove_item,
            self.btn_clear_queue,
        ):
            w.setEnabled(not busy)
        self.btn_cancel_task.setEnabled(busy)

    def _start_queue_task(self, task_type: str, force_export: bool = False) -> None:
        if self._worker is not None and self._worker.isRunning():
            QMessageBox.information(self, "任務執行中", "請等待目前任務完成或先取消任務。")
            return
        if not self._row_keys:
            QMessageBox.information(self, "提示", "圖片佇列為空，請先匯入或拖曳圖片。")
            return

        settings = self.collect_settings_from_ui()
        export_dir = Path(settings.export.output_dir) if settings.export.output_dir else None
        auto_export = force_export or self.chk_auto_export.isChecked()
        items = self._build_queue_task_items()

        worker = PipelineWorker(
            task_type=task_type,
            settings=settings,
            items=items,
            auto_export=auto_export,
            export_dir=export_dir,
        )
        self._worker = worker
        self._set_busy(True)
        worker.progress.connect(self._set_status)
        worker.itemProgress.connect(self._on_worker_item_progress)
        worker.itemResult.connect(self._on_worker_item_result)
        worker.finishedAll.connect(self._on_worker_finished)
        worker.errorOccurred.connect(self._on_worker_error)
        worker.start()

    def _on_auto_detect(self) -> None:
        self._start_queue_task("detect", force_export=False)

    def _on_run_remove_watermark(self) -> None:
        self._start_queue_task("remove_watermark")

    def _on_run_add_watermark(self) -> None:
        self._start_queue_task("add_watermark")

    def _on_run_upscale(self) -> None:
        self._start_queue_task("upscale")

    def _on_export_all(self) -> None:
        self._start_queue_task("export_all", force_export=True)

    def _on_cancel_task(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            self._worker.request_cancel()
            self._set_status(self.progress_bar.value(), "正在取消任務...")

    def _on_worker_item_progress(self, key: str, percent: int, status: str) -> None:
        self._update_grid_row(key, percent=percent, status=status)

    def _on_worker_item_result(self, key: str, task_type: str, payload) -> None:
        entry = self._queue.get(key)
        if entry is None:
            return

        if task_type == "detect":
            entry.detected_polygons = payload["polygons"]
            entry.mask = payload["mask"]
            if entry.original_rgb is None and payload.get("image_rgb") is not None:
                entry.original_rgb = payload["image_rgb"]
                entry.current_rgb = payload["image_rgb"].copy()
            h, w = entry.mask.shape[:2]
            self._update_grid_row(key, resolution=f"{w}x{h}")
            if key == self._active_key:
                self._display_active_entry(fit_view=False)
        elif task_type in ("remove_watermark", "add_watermark", "upscale"):
            if entry.original_rgb is None:
                entry.original_rgb = payload.copy()
            entry.current_rgb = payload
            entry.mask = None
            entry.detected_polygons = None
            h, w = payload.shape[:2]
            self._update_grid_row(key, resolution=f"{w}x{h}")
            if key == self._active_key:
                self._display_active_entry(fit_view=False)

    def _on_worker_finished(self, message: str) -> None:
        self._set_busy(False)
        self._set_status(100 if "完成" in message else 0, message)
        self._worker = None

    def _on_worker_error(self, err_msg: str) -> None:
        self._set_busy(False)
        self._set_status(0, f"執行錯誤：{err_msg}")
        self._worker = None
        QMessageBox.critical(self, "處理失敗", err_msg)

    def _set_status(self, percent: int, message: str) -> None:
        self.progress_bar.setValue(max(0, min(100, int(percent))))
        self.lbl_status.setText(message)

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------
    def closeEvent(self, event: QCloseEvent) -> None:
        if self._worker is not None and self._worker.isRunning():
            self._worker.request_cancel()
            self._worker.wait(3000)
        try:
            self.settings_manager.save_last_session(self.collect_settings_from_ui())
        except Exception as exc:
            logger.warning("Failed to auto-save session settings on exit: %s", exc)
        self.gpu_ctx.release_current_model()
        super().closeEvent(event)
