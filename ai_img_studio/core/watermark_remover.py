"""Module A-2: LaMa (big-lama.pt TorchScript) content-aware inpainting engine with ROI cropping."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from ai_img_studio.config.app_config import get_lama_weight_path
from ai_img_studio.core.gpu_context import GPUContext

logger = logging.getLogger(__name__)


def compute_roi_box(
    mask: np.ndarray,
    context_padding: int = 128,
) -> tuple[int, int, int, int] | None:
    """Return `(x1, y1, x2, y2)` union bounding box of non-zero mask expanded by `context_padding`."""
    ys, xs = np.where(mask > 127)
    if ys.size == 0 or xs.size == 0:
        return None
    h, w = mask.shape[:2]
    pad = max(0, int(context_padding))
    x1 = max(0, int(xs.min()) - pad)
    y1 = max(0, int(ys.min()) - pad)
    x2 = min(w, int(xs.max()) + 1 + pad)
    y2 = min(h, int(ys.max()) + 1 + pad)
    return (x1, y1, x2, y2)


def pad_to_modulo(arr: np.ndarray, mod: int = 8) -> tuple[np.ndarray, tuple[int, int]]:
    """Pad bottom/right of an HxW or HxWxC array with reflection so H and W are multiples of `mod`."""
    h, w = arr.shape[:2]
    pad_h = (mod - h % mod) % mod
    pad_w = (mod - w % mod) % mod
    if pad_h == 0 and pad_w == 0:
        return arr, (0, 0)
    if arr.ndim == 2:
        padded = np.pad(arr, ((0, pad_h), (0, pad_w)), mode="reflect")
    else:
        padded = np.pad(arr, ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect")
    return padded, (pad_h, pad_w)


def blend_inpainted_roi(
    original_rgb: np.ndarray,
    inpainted_roi: np.ndarray,
    mask_roi: np.ndarray,
    roi_box: tuple[int, int, int, int],
    feather_px: int = 3,
) -> np.ndarray:
    """Seamlessly paste only the masked region of `inpainted_roi` back into `original_rgb`."""
    x1, y1, x2, y2 = roi_box
    result = original_rgb.copy()
    orig_patch = result[y1:y2, x1:x2].astype(np.float32)
    rep_patch = inpainted_roi.astype(np.float32)

    alpha = (mask_roi > 127).astype(np.float32)
    if feather_px > 0:
        ksize = feather_px * 2 + 1
        # Dilate slightly before blur so boundary covers full mask cleanly
        alpha_dil = cv2.dilate(alpha, np.ones((3, 3), np.uint8), iterations=1)
        alpha = cv2.GaussianBlur(alpha_dil, (ksize, ksize), 0)
        alpha = np.clip(alpha, 0.0, 1.0)

    alpha_3 = alpha[:, :, np.newaxis]
    blended = rep_patch * alpha_3 + orig_patch * (1.0 - alpha_3)
    result[y1:y2, x1:x2] = np.clip(np.round(blended), 0, 255).astype(np.uint8)
    return result


class WatermarkRemover:
    """LaMa TorchScript inpainting engine with ROI local inference optimization."""

    MODEL_KEY = "lama_inpainting"

    def __init__(self, model_path: Path | None = None) -> None:
        self.model_path = Path(model_path) if model_path is not None else get_lama_weight_path()
        self._gpu_ctx = GPUContext()

    def _load_model(self, device, _use_fp16):
        if not self.model_path.is_file():
            raise FileNotFoundError(
                f"找不到 LaMa 修復模型權重：{self.model_path}\n"
                "請先執行 `python scripts/download_weights.py --lama` 下載模型。"
            )
        import torch  # type: ignore

        model = torch.jit.load(str(self.model_path), map_location=device)
        model.eval()
        return model

    def inpaint(
        self,
        image_rgb: np.ndarray,
        mask: np.ndarray,
        context_padding: int = 128,
        progress_cb: Callable[[int, str], None] | None = None,
    ) -> np.ndarray:
        """Inpaint masked regions (`mask > 127`) of an HxWx3 RGB uint8 image."""
        if image_rgb.ndim != 3 or image_rgb.shape[2] < 3:
            raise ValueError("image_rgb must be an HxWx3 RGB numpy array.")
        rgb = image_rgb[:, :, :3]
        if mask.ndim == 3:
            mask = cv2.cvtColor(mask, cv2.COLOR_RGB2GRAY)
        if mask.shape[:2] != rgb.shape[:2]:
            mask = cv2.resize(mask, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_NEAREST)

        roi_box = compute_roi_box(mask, context_padding=context_padding)
        if roi_box is None:
            if progress_cb:
                progress_cb(100, "遮罩為空，略過修復")
            return rgb.copy()

        import torch  # type: ignore

        if progress_cb:
            progress_cb(15, "正在載入 LaMa 修復模型...")

        model = self._gpu_ctx.load_model(self.MODEL_KEY, self._load_model)
        x1, y1, x2, y2 = roi_box
        roi_img = rgb[y1:y2, x1:x2]
        roi_mask = (mask[y1:y2, x1:x2] > 127).astype(np.uint8) * 255
        roi_h, roi_w = roi_img.shape[:2]

        padded_img, _ = pad_to_modulo(roi_img, mod=8)
        padded_mask, _ = pad_to_modulo(roi_mask, mod=8)

        img_t = (
            torch.from_numpy(padded_img)
            .permute(2, 0, 1)
            .unsqueeze(0)
            .float()
            .div_(255.0)
            .to(self._gpu_ctx.device)
        )
        mask_t = (
            torch.from_numpy((padded_mask > 127).astype(np.float32))
            .unsqueeze(0)
            .unsqueeze(0)
            .to(self._gpu_ctx.device)
        )

        if progress_cb:
            progress_cb(50, f"正在執行 LaMa AI 內容修復 ({roi_w}x{roi_h} ROI)...")

        with torch.inference_mode():
            # TorchScript big-lama expects float32 inputs; autocast accelerates conv/FFT safely on CUDA
            with self._gpu_ctx.autocast_context():
                out_t = model(img_t, mask_t)

        out_np = (
            out_t[0]
            .detach()
            .float()
            .clamp(0.0, 1.0)
            .mul(255.0)
            .permute(1, 2, 0)
            .cpu()
            .numpy()
        )
        out_roi = np.round(out_np[:roi_h, :roi_w, :]).astype(np.uint8)

        if progress_cb:
            progress_cb(90, "正在無縫融合修復區塊...")

        result = blend_inpainted_roi(rgb, out_roi, roi_mask, roi_box, feather_px=3)

        if progress_cb:
            progress_cb(100, "AI 浮水印修復完成")

        return result
