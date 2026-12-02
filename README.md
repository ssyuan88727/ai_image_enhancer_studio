# AI Image Enhancer Studio (`ai-img-studio`)

Windows 10 / 11 (64-bit) 離線 AI 修圖桌面應用程式，整合 **浮水印自動偵測 + 手動遮罩 + LaMa AI 修復**、**Real-ESRGAN 寫實照片 2x/4x 超解析度放大**、**九宮格純文字浮水印**，以及 **使用者設定自動記憶與多組預設集管理**。

## 環境建置（Python 3.11）

```powershell
# 1. 建立並啟用虛擬環境
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. 安裝 PyTorch
# 若為 NVIDIA RTX 4060 Ti (CUDA 12.1) 目標機：
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# 若僅於無 NVIDIA GPU 的環境開發測試：
# pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# 3. 安裝其餘相依套件
pip install -r requirements.txt
```

## 下載離線預訓練模型權重

```powershell
.\.venv\Scripts\python.exe scripts\download_weights.py --all
```

模型會下載至 `ai_img_studio/weights/`：
- `RealESRGAN_x4plus.pth`（超解析度放大）
- `big-lama.pt`（LaMa AI 內容修復）
- `det_model/ch_PP-OCRv4_det_infer.onnx`（輕量浮水印文字偵測）

## 執行應用程式

```powershell
.\.venv\Scripts\python.exe ai_img_studio\main.py
```

## 執行自動化測試

```powershell
.\.venv\Scripts\python.exe -m pytest tests -v
```

## 打包 Windows 獨立執行檔（`.exe`）

```powershell
.\.venv\Scripts\pyinstaller.exe ai_img_studio\build_exe.spec --noconfirm
```

打包產物位於 `dist\AIImageEnhancerStudio\AIImageEnhancerStudio.exe`（`--onedir --windowed` 模式）。

## 使用者設定與預設集儲存位置

- 預設路徑：`%APPDATA%\AIImageEnhancerStudio\`（包含 `last_session.json` 與 `presets/*.json`）。
- **可攜模式（Portable Mode）**：在執行檔（或 `ai_img_studio/`）同層建立 `user_config/` 資料夾即可自動切換為可攜儲存。
