"""Centralized GPU device & VRAM lifecycle manager (Mutual Exclusion Loading)."""

from __future__ import annotations

import gc
import logging
import threading
from contextlib import nullcontext
from typing import Any, Callable

logger = logging.getLogger(__name__)


class GPUContext:
    """Singleton manager enforcing single-model residency in 8GB VRAM.

    Automatically uses CUDA + FP16 when an NVIDIA GPU is available, and falls back
    gracefully to CPU + FP32 on non-CUDA machines.
    """

    _instance: "GPUContext | None" = None
    _init_lock = threading.Lock()

    def __new__(cls) -> "GPUContext":
        with cls._init_lock:
            if cls._instance is None:
                cls._instance = super().__new__(cls)
                cls._instance._initialized = False
            return cls._instance

    def __init__(self) -> None:
        if getattr(self, "_initialized", False):
            return
        self._lock = threading.RLock()
        self._current_key: str | None = None
        self._current_model: Any = None
        self._torch = None
        self._cuda_available = False
        self._device_name = "CPU"
        self._vram_total_gb = 0.0
        self._detect_device()
        self._initialized = True

    def _detect_device(self) -> None:
        try:
            import torch  # type: ignore

            self._torch = torch
            if torch.cuda.is_available():
                self._cuda_available = True
                props = torch.cuda.get_device_properties(0)
                self._device_name = props.name
                self._vram_total_gb = props.total_memory / (1024**3)
                logger.info(
                    "GPUContext initialized with CUDA: %s (%.1f GB VRAM)",
                    self._device_name,
                    self._vram_total_gb,
                )
            else:
                self._cuda_available = False
                self._device_name = "CPU"
                self._vram_total_gb = 0.0
                logger.info("GPUContext initialized in CPU fallback mode (CUDA unavailable).")
        except Exception as exc:
            self._torch = None
            self._cuda_available = False
            self._device_name = "CPU"
            self._vram_total_gb = 0.0
            logger.warning("PyTorch not available or failed to initialize: %s", exc)

    @property
    def cuda_available(self) -> bool:
        return self._cuda_available

    @property
    def use_fp16(self) -> bool:
        """Enable FP16 half-precision on CUDA devices; CPU uses FP32."""
        return self._cuda_available

    @property
    def device(self) -> Any:
        if self._torch is None:
            return "cpu"
        return self._torch.device("cuda:0" if self._cuda_available else "cpu")

    @property
    def current_model_key(self) -> str | None:
        with self._lock:
            return self._current_key

    def device_summary(self) -> str:
        """Human-readable device string for the main window top bar."""
        if self._cuda_available:
            return f"GPU: {self._device_name} ({self._vram_total_gb:.0f}GB)"
        return "裝置: CPU 模式 (CUDA 不可用)"

    def vram_usage_mb(self) -> tuple[float, float]:
        """Return `(allocated_mb, total_mb)` for CUDA device 0, or `(0.0, 0.0)` on CPU."""
        if not self._cuda_available or self._torch is None:
            return (0.0, 0.0)
        allocated = self._torch.cuda.memory_allocated(0) / (1024**2)
        total = self._vram_total_gb * 1024.0
        return (allocated, total)

    def autocast_context(self) -> Any:
        """Return a torch autocast context on CUDA FP16, or a no-op context on CPU."""
        if self._cuda_available and self._torch is not None:
            return self._torch.amp.autocast(device_type="cuda", dtype=self._torch.float16)
        return nullcontext()

    def load_model(self, model_key: str, loader_fn: Callable[[Any, bool], Any]) -> Any:
        """Load a model with mutual exclusion, unloading any previous model first."""
        with self._lock:
            if self._current_key == model_key and self._current_model is not None:
                return self._current_model

            self.release_current_model()
            logger.info("Loading model '%s' on %s (fp16=%s)...", model_key, self.device, self.use_fp16)
            model = loader_fn(self.device, self.use_fp16)
            self._current_key = model_key
            self._current_model = model
            return model

    def release_current_model(self) -> None:
        """Unload the currently resident model and aggressively reclaim VRAM."""
        with self._lock:
            if self._current_model is not None:
                logger.info("Releasing model '%s' from memory...", self._current_key)
                model = self._current_model
                self._current_model = None
                self._current_key = None

                # Move PyTorch modules to CPU before dropping references
                if self._torch is not None and hasattr(model, "to"):
                    try:
                        model.to("cpu")
                    except Exception:
                        pass
                del model

            gc.collect()
            if self._cuda_available and self._torch is not None:
                try:
                    self._torch.cuda.empty_cache()
                    self._torch.cuda.ipc_collect()
                except Exception as exc:
                    logger.debug("CUDA cache cleanup warning: %s", exc)
