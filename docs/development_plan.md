# AI Image Enhancer Studio (`ai-img-studio`) 開發計劃書

依據規格書 [ai_image_enhancer_studio.md](file:///c:/projects/ai_image_enhancer_studio/docs/ai_image_enhancer_studio.md)（v1.0.0 定案版）擬定本開發計劃。

---

## 1. 開發環境現況與關鍵前提

經檢查本機開發環境，發現以下兩項重要資訊，將納入架構設計與測試策略：

| 項目 | 規格書目標環境 | 本機目前環境 | 因應對策 |
| :--- | :--- | :--- | :--- |
| **Python 版本** | `3.10.x` / `3.11.x` | 預設 `3.13.3`，另已安裝 `3.11`（可透過 `py -3.11` 呼叫） | 專案虛擬環境統一使用 **`py -3.11 -m venv .venv`** 建立，確保 PyTorch CUDA 與 PyInstaller 相容性。 |
| **GPU 硬體** | NVIDIA RTX 4060 Ti (8GB VRAM, CUDA 12.1) | AMD Radeon 890M（無 NVIDIA GPU） | `GPUContext` 實作 **CUDA 優先、無 CUDA 自動降級至 CPU (FP32)** 機制；開發與自動化測試可於本機完整執行，並保留完整 CUDA FP16 / `empty_cache()` / VRAM 監控邏輯供 RTX 4060 Ti 目標機驗證。 |

---

## 2. 關鍵架構決策與風險預控

在實作前，針對 PyTorch 生態系與 PyInstaller 打包常見痛點，建議採用以下精簡且穩定的實作方案：

1. **Real-ESRGAN 推論引擎（避免 `basicsr` 相依炸彈）**
   * 官方 `realesrgan` / `basicsr` 套件在 `torchvision >= 0.17` 與 PyInstaller 打包時常發生相容性錯誤且相依龐大。
   * **建議方案：** 在 `core/super_resolver.py` 內直接內建精簡純 PyTorch `RRDBNet` 架構與 Tile 分塊推論（`tile=512`, `tile_pad=32`, `outscale=2.0/4.0`, `half=True`），直接載入官方 `RealESRGAN_x4plus.pth` 權重。無額外套件衝突、打包體積更小，且能精準回報逐塊進度百分比。
2. **浮水印自動文字偵測（已定案：PP-OCRv4 Det ONNX）**
   * `PaddleOCR` 需額外引入 `paddlepaddle`，與 PyTorch 共存於 PyInstaller 時容易造成 CUDA DLL 衝突與體積暴增。
   * **定案方案：** 採用 **PP-OCRv4 Det ONNX 輕量文字偵測模型（`weights/det_model/ch_PP-OCRv4_det_infer.onnx`，搭配 `onnxruntime`）**，模型僅約 ~4.5 MB、不引入 `paddlepaddle`、與 PyTorch CUDA DLL 完全零衝突，且單純載入 Detection 權重（不載入辨識模型），再透過 OpenCV 進行 DBNet 後處理與形態學擴張（Dilation `0~30 px`）產生二值化遮罩。
3. **LaMa 修復引擎（TorchScript 離線化）**
   * 直接使用 `torch.jit.load("weights/big-lama.pt")` 載入 TorchScript 權重，免除 `hydra` / `pytorch-lightning` 等龐大訓練框架相依。
   * 實作 **ROI 局部裁切（Mask 聯集外接框 + `128 px` Context Padding）** 與 **8 倍數邊界補齊（Modulo-8 Padding）**，確保高解析度影像修復速度與無縫貼回品質。
4. **單一模型常駐原則（`GPUContext` 單例）**
   * 集中管理目前載入的模型實例與名稱；切換模型前強制執行：移回 CPU $\rightarrow$ 解除參照 $\rightarrow$ `gc.collect()` $\rightarrow$ `torch.cuda.empty_cache()`。

---

## 3. 分階段開發里程碑（6 Phases）

```mermaid
flowchart LR
    P1["Phase 1\n專案骨架與環境"] --> P2["Phase 2\n核心基礎建設\nGPUContext & Config"]
    P2 --> P3["Phase 3\n四大核心引擎\nDet / LaMa / ESRGAN / Text"]
    P3 --> P4["Phase 4\nPySide6 互動介面\nCanvas & Widgets"]
    P4 --> P5["Phase 5\n單張與批次管線\nQThread & 匯出"]
    P5 --> P6["Phase 6\n測試、效能調校\n與 PyInstaller 打包"]
```

### Phase 1：專案初始化與依賴建置（預估 0.5 天）
* 於工作區根目錄 `c:\projects\ai_image_enhancer_studio\` 使用 `py -3.11 -m venv .venv` 建立獨立開發環境，設定 `requirements.txt`（區分 CUDA 12.1 PyTorch 安裝指令與核心套件 `PySide6`、`Pillow`、`numpy`、`opencv-python-headless`、`onnxruntime`、`pyclipper`、`shapely`、`pyinstaller` 等）。
* 依規格書第 3 節於子目錄 `ai_img_studio/` 建立標準專案結構：
  ```text
  c:\projects\ai_image_enhancer_studio\
  ├── .venv/                         # Python 3.11 虛擬環境（不納入版控）
  ├── docs/                          # 規格書文件
  ├── requirements.txt               # 相依套件清單
  ├── scripts/
  │   └── download_weights.py        # 輔助腳本：自動下載並校驗預訓練權重
  ├── tests/                         # 單元與整合測試
  └── ai_img_studio/                 # 應用程式主目錄
      ├── main.py
      ├── config/
      │   └── app_config.py
      ├── core/
      │   ├── gpu_context.py
      │   ├── watermark_detector.py
      │   ├── watermark_remover.py
      │   ├── super_resolver.py
      │   ├── watermark_adder.py
      │   └── pipeline_worker.py
      ├── ui/
      │   ├── main_window.py
      │   ├── interactive_canvas.py
      │   └── widgets/
      │       ├── grid_selector.py
      │       └── font_picker.py
      ├── weights/
      │   ├── RealESRGAN_x4plus.pth
      │   ├── big-lama.pt
      │   └── det_model/
      │       └── ch_PP-OCRv4_det_infer.onnx
      ├── logs/
      └── build_exe.spec
  ```
* 建立 `scripts/download_weights.py`，自動化下載並校驗 `RealESRGAN_x4plus.pth`、`big-lama.pt` 與 `ch_PP-OCRv4_det_infer.onnx`。

### Phase 2：基礎設施與系統框架（預估 0.5 天）
* **`config/app_config.py`**：實作 `get_resource_path()`（相容開發模式與 `sys._MEIPASS` 打包環境）、預設參數 dataclass、支援副檔名與輸出設定。
* **`core/gpu_context.py`**：實作單例 `GPUContext`：
  * 自動偵測裝置名稱與顯存容量（供頂部狀態列顯示，如 `RTX 4060 Ti (8GB)` 或 `CPU Mode`）。
  * 實作 `load_model(key, loader_fn)` 與 `release_current_model()`，嚴格執行單一模型常駐與 VRAM 清理。
  * 提供 `autocast` / FP16 工具函式（CUDA 啟用 FP16，CPU 自動降級 FP32）。
* **`main.py`**：初始化 `QApplication`、Windows 高 DPI 適配、全域 `sys.excepthook`（寫入 `logs/error.log` 並彈出友善錯誤視窗）。

### Phase 3：四大影像處理核心引擎（預估 2 ~ 3 天）
各模組皆獨立可單元測試（不依賴 UI），介面統一採用 NumPy RGB / PIL Image：

1. **模組 C：`core/watermark_adder.py`（純文字浮水印）**
   * 實作多行文字排版、字體大小（`12~300 pt`）、HEX 顏色、透明度（`0~100%`）。
   * 實作任意角度旋轉（`-180° ~ +180°`）與防裁切外接矩形計算。
   * 實作可選 Drop Shadow 陰影效果。
   * 實作九宮格錨點（3x3）與 `Margin X / Y`（預設 `24 px`）精準定位演算法。
2. **模組 A-1：`core/watermark_detector.py`（浮水印自動偵測）**
   * 載入輕量文字偵測模型，輸出 Bounding Box 多邊形並光柵化為二值化遮罩（`0` / `255`）。
   * 實作可調式 Dilation 膨脹半徑（`0 ~ 30 px`），支援即時調整擴張範圍而不需重複推論偵測。
3. **模組 A-2：`core/watermark_remover.py`（LaMa 修復引擎）**
   * 整合自動偵測遮罩與手動塗抹遮罩（支援聯集/覆寫）。
   * 實作 **ROI 局部裁切推論**（計算遮罩聯集 Bounding Box + `128 px` Context Padding + Modulo-8 補齊），推論完成後無縫貼回原圖。
4. **模組 B：`core/super_resolver.py`（Real-ESRGAN 2x / 4x 放大）**
   * 載入 `RealESRGAN_x4plus.pth`，實作 `tile=512`、`tile_pad=32`、`pre_pad=0`、`half=True` 分塊推論與邊緣無縫拼接。
   * 支援 `outscale=2.0`（4x 推論後高品質降採樣）與 `outscale=4.0`，並回報分塊進度回呼（Progress Callback）。

### Phase 4：PySide6 桌面介面與互動元件（預估 2.5 ~ 3 天）
依規格書第 5 節三欄式佈局實作：

* **`ui/widgets/grid_selector.py`**：`3 x 3` 九宮格視覺化互斥按鈕群組，回傳對應錨點 Enum。
* **`ui/widgets/font_picker.py`**：掃描 `C:\Windows\Fonts`（`.ttf` / `.otf` / `.ttc`），解析字型家族名稱並快取清單，提供搜尋/下拉選擇。
* **`ui/interactive_canvas.py`（核心互動畫布，基於 `QGraphicsView`）**：
  * 滑鼠滾輪以游標為中心縮放、滑鼠中鍵（或空白鍵+左鍵）拖曳平移、適配視窗縮放。
  * **Mask Layer（半透明紅色遮罩圖層）**：支援畫筆新增遮罩、橡皮擦清除遮罩、筆刷直徑（`5 ~ 150 px`）即時游標預覽、支援 Undo/Redo。
  * **Before / After 分割線對比模式**：可拖曳垂直分割線即時比較處理前後差異。
* **`ui/main_window.py`**：
  * **頂部工具列**：匯入圖片、匯入資料夾、模式切換（單張互動 / 批次處理）、GPU/裝置即時狀態顯示。
  * **左側面板**：圖片佇列清單（支援縮圖/檔名顯示、切換目前編輯圖片、移除項目）。
  * **右側參數面板**：摺疊/分區呈現「1. 移除浮水印」、「2. 提高解析度（含即時顯示輸入 $\rightarrow$ 預估輸出解析度）」、「3. 加上文字浮水印」與「匯出儲存設定（PNG / JPEG 品質 70~100% / WebP、保留 DPI、自訂檔名後綴 `_enhanced`）」。
  * **底部狀態列**：進度條與目前執行階段文字提示，支援取消執行。

### Phase 5：非同步任務排程與批次管線（預估 1 天）
* **`core/pipeline_worker.py`（`QThread` 背景調度器）**：
  * 單張互動模式：獨立執行單一模組（自動偵測 / AI 修復 / 2x-4x 放大 / 套用文字浮水印），完成後更新畫布狀態並支援保留歷史狀態以利 Before/After 對比。
  * 批次處理模式：對佇列中所有圖片依序執行勾選的管線步驟（`自動偵測 + LaMa 修復` $\rightarrow$ `2x/4x 超解析度` $\rightarrow$ `九宮格文字浮水印` $\rightarrow$ 自動匯出至目標資料夾）。
  * 批次效能優化：確保同階段或跨圖片切換時遵守 `GPUContext` 單一模型常駐原則，避免不必要的重複載入或 OOM。
  * 完整異常捕獲與取消（Cancellation）機制，確保 UI 永不卡死。

### Phase 6：整合測試、效能驗證與 Windows `.exe` 打包（預估 1 ~ 1.5 天）
* **自動化測試 (`tests/`)**：
  * 核心演算法單元測試（九宮格座標與防裁切旋轉、ROI 裁切貼回精度、Dilation 遮罩生成、Tile 分塊尺寸一致性、匯出 DPI 保留）。
  * `GPUContext` 模型互斥切換與記憶體釋放測試。
  * 無介面端對端管線煙霧測試（Smoke Test）。
* **PyInstaller 打包 (`build_exe.spec`)**：
  * 採用 `--onedir` + `--windowed` 模式，打包 `weights/` 權重與必要 DLL。
  * `excludes` 排除 `matplotlib`、`scipy`、`tkinter`、`pytest` 等無用套件以縮減體積。
  * 驗證打包後 `.exe` 的路徑解析（`sys._MEIPASS`）、字型掃描、圖片匯出與 `logs/error.log` 異常紀錄功能。
* **目標硬體（RTX 4060 Ti 8GB）驗收清單**：
  * 驗證 4K 輸出時 VRAM 峰值穩定在 `4.5GB ~ 6.0GB` 以內且無 OOM。
  * 驗證連續切換「文字偵測 $\rightarrow$ LaMa $\rightarrow$ Real-ESRGAN」與多張批次處理的顯存釋放穩定度。

---

## 4. 已定案項目摘要

| 決策項目 | 定案內容 |
| :--- | :--- |
| **Python 與硬體相容策略** | 使用 `py -3.11` 建立 `.venv`；`GPUContext` 採 CUDA FP16 優先、無 CUDA 環境自動降級 CPU FP32。 |
| **浮水印自動偵測引擎** | 採用 **PP-OCRv4 Det ONNX (`ch_PP-OCRv4_det_infer.onnx` + `onnxruntime`)**，避免 `paddlepaddle` 與 PyTorch CUDA DLL 衝突。 |
| **專案目錄結構** | 於工作區下建立 **`ai_img_studio/` 子目錄**存放主程式、權重、日誌與 `build_exe.spec`，開發輔助工具（`scripts/`、`tests/`、`requirements.txt`）置於工作區根目錄。 |

