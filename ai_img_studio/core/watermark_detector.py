"""Module A-1: Lightweight text watermark auto-detection using PP-OCRv4 Det ONNX."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List

import cv2
import numpy as np
import pyclipper
from shapely.geometry import Polygon

from ai_img_studio.config.app_config import get_det_model_path
from ai_img_studio.core.gpu_context import GPUContext

logger = logging.getLogger(__name__)

_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape((1, 1, 3))
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape((1, 1, 3))


def dilate_mask(mask: np.ndarray, dilation_px: int) -> np.ndarray:
    """Expand a binary mask (0/255 uint8) outward by `dilation_px` pixels."""
    if mask.ndim == 3:
        mask = cv2.cvtColor(mask, cv2.COLOR_RGB2GRAY)
    binary = (mask > 127).astype(np.uint8) * 255
    radius = max(0, int(dilation_px))
    if radius == 0:
        return binary
    ksize = radius * 2 + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    return cv2.dilate(binary, kernel, iterations=1)


def polygons_to_mask(
    image_shape: tuple[int, int],
    polygons: List[np.ndarray],
    dilation_px: int = 12,
) -> np.ndarray:
    """Rasterize detected text polygons into a binary uint8 mask and apply dilation."""
    h, w = image_shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    for poly in polygons:
        pts = np.round(poly).astype(np.int32).reshape((-1, 1, 2))
        cv2.fillPoly(mask, [pts], 255)
    return dilate_mask(mask, dilation_px)


class WatermarkDetector:
    """Detects text regions via PP-OCRv4 Det ONNX and builds a binary watermark mask."""

    MODEL_KEY = "ppocrv4_det_onnx"

    def __init__(
        self,
        model_path: Path | None = None,
        limit_side_len: int = 960,
        thresh: float = 0.3,
        box_thresh: float = 0.5,
        unclip_ratio: float = 1.6,
    ) -> None:
        self.model_path = Path(model_path) if model_path is not None else get_det_model_path()
        self.limit_side_len = limit_side_len
        self.thresh = thresh
        self.box_thresh = box_thresh
        self.unclip_ratio = unclip_ratio
        self._gpu_ctx = GPUContext()

    def _create_session(self, _device, _use_fp16):
        if not self.model_path.is_file():
            raise FileNotFoundError(
                f"找不到文字偵測模型權重：{self.model_path}\n"
                "請先執行 `python scripts/download_weights.py --det` 下載模型。"
            )
        import onnxruntime as ort  # type: ignore

        available = ort.get_available_providers()
        providers = []
        if self._gpu_ctx.cuda_available and "CUDAExecutionProvider" in available:
            providers.append("CUDAExecutionProvider")
        providers.append("CPUExecutionProvider")

        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        return ort.InferenceSession(str(self.model_path), sess_options=sess_opts, providers=providers)

    def _preprocess(self, img_rgb: np.ndarray) -> tuple[np.ndarray, float, float]:
        """Resize to multiple of 32 and normalize to NCHW float32."""
        h, w = img_rgb.shape[:2]
        ratio = 1.0
        if max(h, w) > self.limit_side_len:
            ratio = self.limit_side_len / float(max(h, w))

        resize_h = max(32, int(round(h * ratio / 32.0)) * 32)
        resize_w = max(32, int(round(w * ratio / 32.0)) * 32)

        resized = cv2.resize(img_rgb, (resize_w, resize_h), interpolation=cv2.INTER_LINEAR)
        norm = (resized.astype(np.float32) / 255.0 - _IMAGENET_MEAN) / _IMAGENET_STD
        tensor = np.transpose(norm, (2, 0, 1))[np.newaxis, ...]
        return tensor, resize_h / float(h), resize_w / float(w)

    def _box_score_fast(self, bitmap: np.ndarray, contour: np.ndarray) -> float:
        h, w = bitmap.shape[:2]
        box = contour.copy()
        xmin = max(0, min(w - 1, int(np.floor(box[:, 0].min()))))
        xmax = max(0, min(w - 1, int(np.ceil(box[:, 0].max()))))
        ymin = max(0, min(h - 1, int(np.floor(box[:, 1].min()))))
        ymax = max(0, min(h - 1, int(np.ceil(box[:, 1].max()))))

        mask = np.zeros((ymax - ymin + 1, xmax - xmin + 1), dtype=np.uint8)
        box[:, 0] -= xmin
        box[:, 1] -= ymin
        cv2.fillPoly(mask, [box.reshape((-1, 1, 2)).astype(np.int32)], 1)
        return float(cv2.mean(bitmap[ymin : ymax + 1, xmin : xmax + 1], mask)[0])

    def _unclip(self, box: np.ndarray) -> np.ndarray:
        poly = Polygon(box)
        if poly.length <= 0 or poly.area <= 0:
            return box
        distance = poly.area * self.unclip_ratio / poly.length
        offset = pyclipper.PyclipperOffset()
        offset.AddPath(box.tolist(), pyclipper.JT_ROUND, pyclipper.ET_CLOSEDPOLYGON)
        expanded = offset.Execute(distance)
        if not expanded:
            return box
        return np.array(expanded[0], dtype=np.float32)

    def _postprocess(
        self,
        prob_map: np.ndarray,
        orig_h: int,
        orig_w: int,
    ) -> List[np.ndarray]:
        bitmap = (prob_map > self.thresh).astype(np.uint8)
        contours, _ = cv2.findContours(bitmap, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

        map_h, map_w = prob_map.shape[:2]
        polygons: List[np.ndarray] = []

        for contour in contours[:1000]:
            if contour.shape[0] < 4:
                continue
            rect = cv2.minAreaRect(contour)
            if min(rect[1]) < 3:
                continue

            pts = cv2.boxPoints(rect)
            score = self._box_score_fast(prob_map, pts)
            if score < self.box_thresh:
                continue

            unclipped = self._unclip(pts)
            if len(unclipped) < 3:
                continue
            unclipped_rect = cv2.minAreaRect(unclipped.reshape((-1, 1, 2)).astype(np.float32))
            if min(unclipped_rect[1]) < 5:
                continue

            box = cv2.boxPoints(unclipped_rect)
            box[:, 0] = np.clip(box[:, 0] / float(map_w) * orig_w, 0, orig_w)
            box[:, 1] = np.clip(box[:, 1] / float(map_h) * orig_h, 0, orig_h)
            polygons.append(box.astype(np.float32))

        return polygons

    def detect_polygons(self, image_rgb: np.ndarray) -> List[np.ndarray]:
        """Run PP-OCRv4 Det ONNX and return detected text box polygons in original image coords."""
        if image_rgb.ndim != 3 or image_rgb.shape[2] < 3:
            raise ValueError("image_rgb must be an HxWx3 RGB numpy array.")
        rgb = image_rgb[:, :, :3]
        orig_h, orig_w = rgb.shape[:2]

        session = self._gpu_ctx.load_model(self.MODEL_KEY, self._create_session)
        tensor, _, _ = self._preprocess(rgb)
        input_name = session.get_inputs()[0].name
        outputs = session.run(None, {input_name: tensor})
        prob_map = outputs[0][0, 0]
        return self._postprocess(prob_map, orig_h, orig_w)

    def detect_mask(self, image_rgb: np.ndarray, dilation_px: int = 12) -> tuple[np.ndarray, List[np.ndarray]]:
        """Detect text regions and return `(dilated_binary_mask, raw_polygons)`."""
        polygons = self.detect_polygons(image_rgb)
        mask = polygons_to_mask(image_rgb.shape[:2], polygons, dilation_px=dilation_px)
        return mask, polygons
