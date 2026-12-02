"""Background QThread task scheduler and image I/O (DPI-preserving export) utilities."""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, List

import numpy as np
from PIL import Image, ImageOps
from PySide6.QtCore import QThread, Signal

from ai_img_studio.config.app_config import AppSettings, ExportConfig
from ai_img_studio.core.gpu_context import GPUContext
from ai_img_studio.core.super_resolver import SuperResolver
from ai_img_studio.core.watermark_adder import TextWatermarkAdder
from ai_img_studio.core.watermark_detector import WatermarkDetector
from ai_img_studio.core.watermark_remover import WatermarkRemover

logger = logging.getLogger(__name__)

_FORMAT_EXTENSIONS = {
    "PNG": ".png",
    "JPEG": ".jpg",
    "WEBP": ".webp",
}


@dataclass
class QueueTaskItem:
    """Snapshot of one queued image passed to PipelineWorker."""

    key: str
    path: Path
    image_rgb: np.ndarray | None = None
    mask: np.ndarray | None = None
    dpi: tuple[float, float] | None = None


def load_image_with_dpi(path: Path) -> tuple[np.ndarray, tuple[float, float] | None]:
    """Load an image as HxWx3 RGB uint8 array, honoring EXIF orientation and extracting DPI."""
    with Image.open(path) as img:
        dpi_raw = img.info.get("dpi")
        dpi: tuple[float, float] | None = None
        if isinstance(dpi_raw, (tuple, list)) and len(dpi_raw) >= 2:
            try:
                dpi = (float(dpi_raw[0]), float(dpi_raw[1]))
            except (TypeError, ValueError):
                dpi = None
        transposed = ImageOps.exif_transpose(img)
        rgb = transposed.convert("RGB")
        return np.array(rgb, dtype=np.uint8), dpi


def build_export_path(src_path: Path, config: ExportConfig, output_dir: Path | None = None) -> Path:
    """Compute target output path respecting format extension, suffix, and output directory."""
    fmt = (config.format or "PNG").upper()
    ext = _FORMAT_EXTENSIONS.get(fmt, ".png")
    stem = src_path.stem
    if config.use_suffix and config.suffix:
        stem = f"{stem}{config.suffix}"
    target_dir = output_dir or (Path(config.output_dir) if config.output_dir else src_path.parent)
    target_dir.mkdir(parents=True, exist_ok=True)
    return target_dir / f"{stem}{ext}"


def save_image_with_config(
    image_rgb: np.ndarray,
    src_path: Path,
    config: ExportConfig,
    dpi: tuple[float, float] | None = None,
    dest_path: Path | None = None,
) -> Path:
    """Save an HxWx3 RGB uint8 numpy array using ExportConfig settings and optional DPI preservation."""
    fmt = (config.format or "PNG").upper()
    out_path = Path(dest_path) if dest_path is not None else build_export_path(src_path, config)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    pil_img = Image.fromarray(np.ascontiguousarray(image_rgb[:, :, :3], dtype=np.uint8), mode="RGB")
    save_kwargs: dict[str, Any] = {}
    if config.preserve_dpi and dpi is not None:
        save_kwargs["dpi"] = dpi

    if fmt == "JPEG":
        save_kwargs["quality"] = max(70, min(100, int(config.quality)))
        save_kwargs["subsampling"] = 0
        pil_img.save(out_path, format="JPEG", **save_kwargs)
    elif fmt == "WEBP":
        save_kwargs["quality"] = max(70, min(100, int(config.quality)))
        pil_img.save(out_path, format="WEBP", **save_kwargs)
    else:
        pil_img.save(out_path, format="PNG", **save_kwargs)

    return out_path


class PipelineWorker(QThread):
    """Unified queue QThread worker executing independent feature tasks across all queued images."""

    progress = Signal(int, str)                 # global (percent, message)
    itemProgress = Signal(str, int, str)        # (item_key, item_percent, item_status)
    itemResult = Signal(str, str, object)       # (item_key, task_type, payload)
    finishedAll = Signal(str)
    errorOccurred = Signal(str)

    def __init__(
        self,
        task_type: str,
        settings: AppSettings,
        items: List[QueueTaskItem],
        auto_export: bool = False,
        export_dir: Path | None = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.task_type = task_type
        self.settings = settings
        self.items = list(items)
        self.auto_export = auto_export
        self.export_dir = export_dir
        self._cancel_event = threading.Event()

    def request_cancel(self) -> None:
        self._cancel_event.set()

    def is_cancelled(self) -> bool:
        return self._cancel_event.is_set()

    def run(self) -> None:
        try:
            if not self.items:
                raise ValueError("圖片佇列為空，請先匯入圖片。")

            if self.task_type == "detect":
                self._run_detect()
            elif self.task_type == "remove_watermark":
                self._run_remove_watermark()
            elif self.task_type == "add_watermark":
                self._run_add_watermark()
            elif self.task_type == "upscale":
                self._run_upscale()
            elif self.task_type == "export_all":
                self._run_export_all()
            else:
                raise ValueError(f"未知的任務類型：{self.task_type}")
        except InterruptedError as exc:
            logger.info("Pipeline task cancelled: %s", exc)
            self.finishedAll.emit(str(exc))
        except Exception as exc:
            logger.exception("Pipeline task '%s' failed", self.task_type)
            self.errorOccurred.emit(str(exc))

    def _ensure_loaded(self, item: QueueTaskItem) -> tuple[np.ndarray, tuple[float, float] | None]:
        if item.image_rgb is not None:
            return item.image_rgb, item.dpi
        rgb, dpi = load_image_with_dpi(item.path)
        item.image_rgb = rgb
        item.dpi = dpi
        return rgb, dpi

    def _maybe_export(self, item: QueueTaskItem, img_rgb: np.ndarray, dpi: tuple[float, float] | None) -> Path | None:
        if not self.auto_export:
            return None
        out_path = build_export_path(item.path, self.settings.export, output_dir=self.export_dir)
        return save_image_with_config(img_rgb, item.path, self.settings.export, dpi=dpi, dest_path=out_path)

    # ------------------------------------------------------------------
    # Independent Feature Tasks (always iterate over the whole queue)
    # ------------------------------------------------------------------
    def _run_detect(self) -> None:
        detector = WatermarkDetector()
        total = len(self.items)
        for idx, item in enumerate(self.items, start=1):
            if self.is_cancelled():
                raise InterruptedError(f"自動偵測已取消（已完成 {idx - 1}/{total} 張）")
            self.itemProgress.emit(item.key, 20, "偵測浮水印中...")
            self.progress.emit(int((idx - 1) / total * 100), f"[{idx}/{total}] 自動偵測：{item.path.name}")
            rgb, _ = self._ensure_loaded(item)
            mask, polygons = detector.detect_mask(rgb, dilation_px=self.settings.watermark_removal.dilation_px)
            self.itemResult.emit(item.key, "detect", {"mask": mask, "polygons": polygons, "image_rgb": rgb})
            self.itemProgress.emit(item.key, 100, f"已偵測 ({len(polygons)} 區)")
        self.progress.emit(100, f"自動偵測完成（共 {total} 張）")
        self.finishedAll.emit(f"自動偵測完成（共 {total} 張）")

    def _run_remove_watermark(self) -> None:
        detector = WatermarkDetector()
        remover = WatermarkRemover()
        total = len(self.items)
        completed = 0

        for idx, item in enumerate(self.items, start=1):
            if self.is_cancelled():
                raise InterruptedError(f"去除浮水印已取消（已完成 {completed}/{total} 張）")

            base_pct = int((idx - 1) / total * 100)
            self.itemProgress.emit(item.key, 10, "準備中...")
            self.progress.emit(base_pct, f"[{idx}/{total}] 去除浮水印：{item.path.name}")
            rgb, dpi = self._ensure_loaded(item)

            mask = item.mask
            if mask is None or not np.any(mask > 127):
                self.itemProgress.emit(item.key, 25, "自動偵測浮水印...")
                mask, _ = detector.detect_mask(rgb, dilation_px=self.settings.watermark_removal.dilation_px)

            if np.any(mask > 127):
                def _on_inpaint_prog(p: int, msg: str, k: str = item.key) -> None:
                    scaled = 30 + int(p * 0.65)
                    self.itemProgress.emit(k, scaled, "AI 修復中...")

                result = remover.inpaint(
                    rgb,
                    mask,
                    context_padding=self.settings.watermark_removal.context_padding,
                    progress_cb=_on_inpaint_prog,
                )
            else:
                result = rgb.copy()

            saved = self._maybe_export(item, result, dpi)
            self.itemResult.emit(item.key, "remove_watermark", result)
            status = f"已完成 (已匯出)" if saved else "已完成"
            self.itemProgress.emit(item.key, 100, status)
            completed += 1

        GPUContext().release_current_model()
        self.progress.emit(100, f"去除浮水印完成（{completed}/{total} 張）")
        self.finishedAll.emit(f"去除浮水印完成（{completed}/{total} 張）")

    def _run_add_watermark(self) -> None:
        adder = TextWatermarkAdder()
        total = len(self.items)
        completed = 0

        for idx, item in enumerate(self.items, start=1):
            if self.is_cancelled():
                raise InterruptedError(f"加上浮水印已取消（已完成 {completed}/{total} 張）")

            base_pct = int((idx - 1) / total * 100)
            self.itemProgress.emit(item.key, 30, "渲染浮水印...")
            self.progress.emit(base_pct, f"[{idx}/{total}] 加上浮水印：{item.path.name}")
            rgb, dpi = self._ensure_loaded(item)

            out_pil = adder.apply(rgb, self.settings.text_watermark)
            result = np.array(out_pil, dtype=np.uint8)
            saved = self._maybe_export(item, result, dpi)
            self.itemResult.emit(item.key, "add_watermark", result)
            status = "已完成 (已匯出)" if saved else "已完成"
            self.itemProgress.emit(item.key, 100, status)
            completed += 1

        self.progress.emit(100, f"加上浮水印完成（{completed}/{total} 張）")
        self.finishedAll.emit(f"加上浮水印完成（{completed}/{total} 張）")

    def _run_upscale(self) -> None:
        resolver = SuperResolver()
        sr_cfg = self.settings.super_resolution
        total = len(self.items)
        completed = 0

        for idx, item in enumerate(self.items, start=1):
            if self.is_cancelled():
                raise InterruptedError(f"提高解析度已取消（已完成 {completed}/{total} 張）")

            base_pct = int((idx - 1) / total * 100)
            span = max(1, int(100 / total))
            self.itemProgress.emit(item.key, 5, f"{sr_cfg.scale}x 放大準備中...")
            self.progress.emit(base_pct, f"[{idx}/{total}] Real-ESRGAN {sr_cfg.scale}x：{item.path.name}")
            rgb, dpi = self._ensure_loaded(item)

            def _on_sr_prog(p: int, msg: str, k: str = item.key, bp: int = base_pct, sp: int = span) -> None:
                self.itemProgress.emit(k, min(95, p), f"{sr_cfg.scale}x 放大中 ({p}%)")
                self.progress.emit(min(99, bp + int(sp * p / 100)), f"[{idx}/{total}] {msg}")

            result = resolver.enhance(
                rgb,
                outscale=float(sr_cfg.scale),
                tile_size=sr_cfg.tile_size,
                tile_pad=sr_cfg.tile_pad,
                pre_pad=sr_cfg.pre_pad,
                progress_cb=_on_sr_prog,
                cancel_check=self.is_cancelled,
            )
            saved = self._maybe_export(item, result, dpi)
            self.itemResult.emit(item.key, "upscale", result)
            status = f"已完成 {sr_cfg.scale}x (已匯出)" if saved else f"已完成 {sr_cfg.scale}x"
            self.itemProgress.emit(item.key, 100, status)
            completed += 1

        GPUContext().release_current_model()
        self.progress.emit(100, f"提高解析度完成（{completed}/{total} 張）")
        self.finishedAll.emit(f"提高解析度完成（{completed}/{total} 張）")

    def _run_export_all(self) -> None:
        total = len(self.items)
        completed = 0
        for idx, item in enumerate(self.items, start=1):
            if self.is_cancelled():
                raise InterruptedError(f"匯出已取消（已完成 {completed}/{total} 張）")
            self.itemProgress.emit(item.key, 50, "匯出儲存中...")
            self.progress.emit(int((idx - 1) / total * 100), f"[{idx}/{total}] 匯出：{item.path.name}")
            rgb, dpi = self._ensure_loaded(item)
            out_path = build_export_path(item.path, self.settings.export, output_dir=self.export_dir)
            save_image_with_config(rgb, item.path, self.settings.export, dpi=dpi, dest_path=out_path)
            self.itemProgress.emit(item.key, 100, "已匯出")
            completed += 1

        self.progress.emit(100, f"全部匯出完成（{completed}/{total} 張）")
        self.finishedAll.emit(f"全部匯出完成（{completed}/{total} 張）")
