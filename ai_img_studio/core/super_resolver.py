"""Module B: Real-ESRGAN (RealESRGAN_x4plus) pure-PyTorch RRDBNet super-resolution engine."""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ai_img_studio.config.app_config import get_realesrgan_weight_path
from ai_img_studio.core.gpu_context import GPUContext

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Minimal, self-contained RRDBNet matching RealESRGAN_x4plus.pth state_dict
# ---------------------------------------------------------------------------
class ResidualDenseBlock(nn.Module):
    def __init__(self, num_feat: int = 64, num_grow_ch: int = 32) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(num_feat, num_grow_ch, 3, 1, 1)
        self.conv2 = nn.Conv2d(num_feat + num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv3 = nn.Conv2d(num_feat + 2 * num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv4 = nn.Conv2d(num_feat + 3 * num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv5 = nn.Conv2d(num_feat + 4 * num_grow_ch, num_feat, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.lrelu(self.conv1(x))
        x2 = self.lrelu(self.conv2(torch.cat((x, x1), 1)))
        x3 = self.lrelu(self.conv3(torch.cat((x, x1, x2), 1)))
        x4 = self.lrelu(self.conv4(torch.cat((x, x1, x2, x3), 1)))
        x5 = self.conv5(torch.cat((x, x1, x2, x3, x4), 1))
        return x5 * 0.2 + x


class RRDB(nn.Module):
    def __init__(self, num_feat: int = 64, num_grow_ch: int = 32) -> None:
        super().__init__()
        self.rdb1 = ResidualDenseBlock(num_feat, num_grow_ch)
        self.rdb2 = ResidualDenseBlock(num_feat, num_grow_ch)
        self.rdb3 = ResidualDenseBlock(num_feat, num_grow_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.rdb1(x)
        out = self.rdb2(out)
        out = self.rdb3(out)
        return out * 0.2 + x


class RRDBNet(nn.Module):
    """Exact RealESRGAN_x4plus architecture (23 RRDB blocks, 4x upscaling)."""

    def __init__(
        self,
        num_in_ch: int = 3,
        num_out_ch: int = 3,
        scale: int = 4,
        num_feat: int = 64,
        num_block: int = 23,
        num_grow_ch: int = 32,
    ) -> None:
        super().__init__()
        self.scale = scale
        self.conv_first = nn.Conv2d(num_in_ch, num_feat, 3, 1, 1)
        self.body = nn.Sequential(*[RRDB(num_feat=num_feat, num_grow_ch=num_grow_ch) for _ in range(num_block)])
        self.conv_body = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_up1 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_up2 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_hr = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_last = nn.Conv2d(num_feat, num_out_ch, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.conv_first(x)
        body_feat = self.conv_body(self.body(feat))
        feat = feat + body_feat
        feat = self.lrelu(self.conv_up1(F.interpolate(feat, scale_factor=2, mode="nearest")))
        feat = self.lrelu(self.conv_up2(F.interpolate(feat, scale_factor=2, mode="nearest")))
        out = self.conv_last(self.lrelu(self.conv_hr(feat)))
        return out


def compute_output_resolution(width: int, height: int, outscale: float) -> tuple[int, int]:
    """Compute expected output `(width, height)` for a given scale factor."""
    return (max(1, int(round(width * outscale))), max(1, int(round(height * outscale))))


class SuperResolver:
    """Real-ESRGAN 2x / 4x realistic photo super-resolution engine with auto-tiling."""

    MODEL_KEY = "realesrgan_x4plus"
    NET_SCALE = 4

    def __init__(self, model_path: Path | None = None) -> None:
        self.model_path = Path(model_path) if model_path is not None else get_realesrgan_weight_path()
        self._gpu_ctx = GPUContext()

    def _load_model(self, device, use_fp16: bool) -> RRDBNet:
        if not self.model_path.is_file():
            raise FileNotFoundError(
                f"找不到 Real-ESRGAN 模型權重：{self.model_path}\n"
                "請先執行 `python scripts/download_weights.py --realesrgan` 下載模型。"
            )
        model = RRDBNet(num_in_ch=3, num_out_ch=3, scale=self.NET_SCALE, num_feat=64, num_block=23, num_grow_ch=32)
        loadnet = torch.load(str(self.model_path), map_location="cpu", weights_only=True)
        if isinstance(loadnet, dict):
            if "params_ema" in loadnet:
                state_dict = loadnet["params_ema"]
            elif "params" in loadnet:
                state_dict = loadnet["params"]
            else:
                state_dict = loadnet
        else:
            state_dict = loadnet
        model.load_state_dict(state_dict, strict=True)
        model.eval()
        model = model.to(device)
        if use_fp16:
            model = model.half()
        return model

    def _run_tiled(
        self,
        model: nn.Module,
        img_tensor: torch.Tensor,
        tile_size: int,
        tile_pad: int,
        progress_cb: Callable[[int, str], None] | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> torch.Tensor:
        batch, channel, height, width = img_tensor.shape
        out_h = height * self.NET_SCALE
        out_w = width * self.NET_SCALE
        output = img_tensor.new_zeros((batch, channel, out_h, out_w))

        tiles_x = math.ceil(width / tile_size)
        tiles_y = math.ceil(height / tile_size)
        total_tiles = tiles_x * tiles_y
        done = 0

        for y in range(tiles_y):
            for x in range(tiles_x):
                if cancel_check and cancel_check():
                    raise InterruptedError("使用者已取消超解析度任務")

                ofs_x = x * tile_size
                ofs_y = y * tile_size
                in_start_x = ofs_x
                in_end_x = min(ofs_x + tile_size, width)
                in_start_y = ofs_y
                in_end_y = min(ofs_y + tile_size, height)

                in_start_x_pad = max(in_start_x - tile_pad, 0)
                in_end_x_pad = min(in_end_x + tile_pad, width)
                in_start_y_pad = max(in_start_y - tile_pad, 0)
                in_end_y_pad = min(in_end_y + tile_pad, height)

                tile = img_tensor[:, :, in_start_y_pad:in_end_y_pad, in_start_x_pad:in_end_x_pad]
                with torch.inference_mode():
                    out_tile = model(tile)

                out_start_x = in_start_x * self.NET_SCALE
                out_end_x = in_end_x * self.NET_SCALE
                out_start_y = in_start_y * self.NET_SCALE
                out_end_y = in_end_y * self.NET_SCALE

                tile_start_x = (in_start_x - in_start_x_pad) * self.NET_SCALE
                tile_end_x = (in_end_x - in_start_x_pad) * self.NET_SCALE
                tile_start_y = (in_start_y - in_start_y_pad) * self.NET_SCALE
                tile_end_y = (in_end_y - in_start_y_pad) * self.NET_SCALE

                output[:, :, out_start_y:out_end_y, out_start_x:out_end_x] = out_tile[
                    :, :, tile_start_y:tile_end_y, tile_start_x:tile_end_x
                ]

                done += 1
                if progress_cb:
                    pct = 10 + int(round(done / total_tiles * 82))
                    progress_cb(pct, f"Real-ESRGAN 分塊推論中 ({done}/{total_tiles})...")

        return output

    def enhance(
        self,
        image_rgb: np.ndarray,
        outscale: float = 2.0,
        tile_size: int = 512,
        tile_pad: int = 32,
        pre_pad: int = 0,
        progress_cb: Callable[[int, str], None] | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> np.ndarray:
        """Upscale an HxWx3 RGB uint8 image using RealESRGAN_x4plus with auto-tiling."""
        if image_rgb.ndim != 3 or image_rgb.shape[2] < 3:
            raise ValueError("image_rgb must be an HxWx3 RGB numpy array.")
        rgb = image_rgb[:, :, :3]
        orig_h, orig_w = rgb.shape[:2]

        if progress_cb:
            progress_cb(5, f"正在載入 Real-ESRGAN ({int(outscale)}x) 模型...")

        model = self._gpu_ctx.load_model(self.MODEL_KEY, self._load_model)

        img_t = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).float().div_(255.0)
        if pre_pad > 0:
            img_t = F.pad(img_t, (0, pre_pad, 0, pre_pad), mode="reflect")

        img_t = img_t.to(self._gpu_ctx.device)
        if self._gpu_ctx.use_fp16:
            img_t = img_t.half()

        if tile_size > 0 and (img_t.shape[2] > tile_size or img_t.shape[3] > tile_size):
            out_t = self._run_tiled(
                model,
                img_t,
                tile_size=tile_size,
                tile_pad=tile_pad,
                progress_cb=progress_cb,
                cancel_check=cancel_check,
            )
        else:
            if progress_cb:
                progress_cb(50, "Real-ESRGAN 推論中...")
            with torch.inference_mode():
                out_t = model(img_t)

        if pre_pad > 0:
            out_t = out_t[:, :, : orig_h * self.NET_SCALE, : orig_w * self.NET_SCALE]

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
        out_img = np.round(out_np).astype(np.uint8)

        # Downsample smoothly when outscale != 4.0 (e.g., 2.0x mode)
        target_w, target_h = compute_output_resolution(orig_w, orig_h, outscale)
        if (out_img.shape[1], out_img.shape[0]) != (target_w, target_h):
            if progress_cb:
                progress_cb(95, f"正在降採樣輸出為 {target_w} x {target_h} px...")
            out_img = cv2.resize(out_img, (target_w, target_h), interpolation=cv2.INTER_AREA)

        if progress_cb:
            progress_cb(100, f"超解析度放大完成 ({target_w} x {target_h} px)")

        return out_img
