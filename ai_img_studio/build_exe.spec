# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller build specification for AI Image Enhancer Studio (--onedir --windowed).

Build command (from workspace root):
    .venv\\Scripts\\pyinstaller.exe ai_img_studio\\build_exe.spec --noconfirm
"""

from pathlib import Path
from PyInstaller.utils.hooks import collect_dynamic_libs, collect_submodules

SPEC_DIR = Path(SPECPATH).resolve()
WEIGHTS_DIR = SPEC_DIR / "weights"

# Collect bundled model weights if present
datas = []
if WEIGHTS_DIR.is_dir():
    for weight_file in WEIGHTS_DIR.rglob("*"):
        if weight_file.is_file() and weight_file.suffix.lower() in (".pth", ".pt", ".onnx"):
            rel_parent = weight_file.parent.relative_to(SPEC_DIR)
            datas.append((str(weight_file), str(rel_parent)))

binaries = []
binaries += collect_dynamic_libs("onnxruntime")

hiddenimports = [
    "PIL._tkinter_finder",
    "onnxruntime.capi._pybind_state",
    "pyclipper",
    "shapely",
]
hiddenimports += collect_submodules("ai_img_studio")

excludes = [
    "matplotlib",
    "scipy",
    "tkinter",
    "_tkinter",
    "pytest",
    "IPython",
    "jupyter",
    "notebook",
    "pandas",
    "tensorboard",
]

block_cipher = None

a = Analysis(
    [str(SPEC_DIR / "main.py")],
    pathex=[str(SPEC_DIR.parent)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="AIImageEnhancerStudio",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,  # --windowed (no console window)
    disable_windowed_traceback=False,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="AIImageEnhancerStudio",
)
