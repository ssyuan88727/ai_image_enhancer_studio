"""Unit tests for core image engines, GPUContext, and DPI-preserving export."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image

from ai_img_studio.config.app_config import ExportConfig, TextWatermarkConfig
from ai_img_studio.core.gpu_context import GPUContext
from ai_img_studio.core.pipeline_worker import build_export_path, load_image_with_dpi, save_image_with_config
from ai_img_studio.core.super_resolver import SuperResolver, compute_output_resolution
from ai_img_studio.core.watermark_adder import TextWatermarkAdder, compute_grid_origin
from ai_img_studio.core.watermark_detector import dilate_mask, polygons_to_mask
from ai_img_studio.core.watermark_remover import blend_inpainted_roi, compute_roi_box, pad_to_modulo


def test_grid_origin_all_nine_positions() -> None:
    cw, ch, lw, lh, mx, my = 1000, 800, 200, 100, 24, 30
    assert compute_grid_origin(cw, ch, lw, lh, "top_left", mx, my) == (24, 30)
    assert compute_grid_origin(cw, ch, lw, lh, "top_center", mx, my) == (400, 30)
    assert compute_grid_origin(cw, ch, lw, lh, "top_right", mx, my) == (776, 30)
    assert compute_grid_origin(cw, ch, lw, lh, "middle_left", mx, my) == (24, 350)
    assert compute_grid_origin(cw, ch, lw, lh, "center", mx, my) == (400, 350)
    assert compute_grid_origin(cw, ch, lw, lh, "middle_right", mx, my) == (776, 350)
    assert compute_grid_origin(cw, ch, lw, lh, "bottom_left", mx, my) == (24, 670)
    assert compute_grid_origin(cw, ch, lw, lh, "bottom_center", mx, my) == (400, 670)
    assert compute_grid_origin(cw, ch, lw, lh, "bottom_right", mx, my) == (776, 670)


def test_text_watermark_rotation_and_apply() -> None:
    base = np.full((300, 400, 3), 40, dtype=np.uint8)
    adder = TextWatermarkAdder()
    cfg = TextWatermarkConfig(
        text="© Studio\n2026",
        font_size=28,
        color_hex="#FFFFFF",
        opacity=80,
        rotation=-35.0,
        drop_shadow=True,
        position="bottom_right",
        margin_x=20,
        margin_y=20,
    )
    out = adder.apply(base, cfg)
    out_np = np.array(out)
    assert out_np.shape == base.shape
    # Watermark pixels must visibly modify the dark background
    assert not np.array_equal(out_np, base)


def test_mask_polygon_rasterization_and_dilation() -> None:
    poly = np.array([[50, 50], [100, 50], [100, 70], [50, 70]], dtype=np.float32)
    mask0 = polygons_to_mask((200, 200), [poly], dilation_px=0)
    mask10 = polygons_to_mask((200, 200), [poly], dilation_px=10)
    assert mask0.shape == (200, 200)
    assert mask10.sum() > mask0.sum()
    assert dilate_mask(mask0, 0).sum() == mask0.sum()


def test_roi_cropping_modulo8_and_blending() -> None:
    mask = np.zeros((300, 400), dtype=np.uint8)
    mask[120:140, 150:180] = 255
    roi = compute_roi_box(mask, context_padding=64)
    assert roi == (86, 56, 244, 204)

    img = np.zeros((300, 400, 3), dtype=np.uint8)
    x1, y1, x2, y2 = roi
    padded, (ph, pw) = pad_to_modulo(img[y1:y2, x1:x2], mod=8)
    assert padded.shape[0] % 8 == 0
    assert padded.shape[1] % 8 == 0
    assert padded.shape[0] - ph == (y2 - y1)
    assert padded.shape[1] - pw == (x2 - x1)

    inpainted_roi = np.full((y2 - y1, x2 - x1, 3), 200, dtype=np.uint8)
    blended = blend_inpainted_roi(img, inpainted_roi, mask[y1:y2, x1:x2], roi, feather_px=2)
    assert blended[130, 165, 0] > 180  # inside mask updated
    assert blended[10, 10, 0] == 0     # outside ROI untouched


def test_super_resolver_tiled_inference_with_dummy_net() -> None:
    assert compute_output_resolution(1920, 1080, 2.0) == (3840, 2160)
    assert compute_output_resolution(640, 480, 4.0) == (2560, 1920)

    class _Dummy4xNet(torch.nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.nn.functional.interpolate(x, scale_factor=4, mode="nearest")

    resolver = SuperResolver()
    dummy_in = torch.rand((1, 3, 70, 90))
    out = resolver._run_tiled(_Dummy4xNet(), dummy_in, tile_size=32, tile_pad=8)
    assert tuple(out.shape) == (1, 3, 280, 360)


def test_gpu_context_mutual_exclusion() -> None:
    ctx1 = GPUContext()
    ctx2 = GPUContext()
    assert ctx1 is ctx2

    m1 = ctx1.load_model("model_a", lambda _d, _fp16: {"id": "a"})
    assert m1["id"] == "a"
    assert ctx1.current_model_key == "model_a"

    m2 = ctx1.load_model("model_b", lambda _d, _fp16: {"id": "b"})
    assert m2["id"] == "b"
    assert ctx1.current_model_key == "model_b"

    ctx1.release_current_model()
    assert ctx1.current_model_key is None
    assert isinstance(ctx1.device_summary(), str)


def test_dpi_preserving_export_and_suffix(tmp_path: Path) -> None:
    src = tmp_path / "photo.png"
    arr = np.full((64, 80, 3), 120, dtype=np.uint8)
    Image.fromarray(arr).save(src, format="PNG", dpi=(300, 300))

    loaded_rgb, dpi = load_image_with_dpi(src)
    assert loaded_rgb.shape == (64, 80, 3)
    assert dpi is not None and round(dpi[0]) == 300

    cfg = ExportConfig(format="JPEG", quality=90, preserve_dpi=True, use_suffix=True, suffix="_enhanced")
    out_path = build_export_path(src, cfg, output_dir=tmp_path / "out")
    assert out_path.name == "photo_enhanced.jpg"

    saved = save_image_with_config(loaded_rgb, src, cfg, dpi=dpi, dest_path=out_path)
    assert saved.is_file()
    with Image.open(saved) as check_img:
        assert check_img.format == "JPEG"
        saved_dpi = check_img.info.get("dpi")
        assert saved_dpi is not None and round(saved_dpi[0]) == 300
