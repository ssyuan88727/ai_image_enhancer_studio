# 待辦清單（TODO）

## 打包與發布

- [ ] **建立並發布 CUDA 版 PyTorch Windows 執行檔（NVIDIA GPU 加速）**
  - **現況**：`v0.1.0` 是在無 NVIDIA GPU 的開發機（`.venv` 安裝 `torch 2.15.0+cpu`）下打包，因此目前發布的 `AIImageEnhancerStudio-v0.1.0-win64-cpu.zip` 僅支援 CPU（FP32）推論。
  - **目標環境**：NVIDIA RTX 4060 Ti（8GB VRAM, CUDA 12.1）。
  - **待執行項目**：
    1. 於具備 NVIDIA GPU 的建置環境（或切換虛擬環境）安裝 CUDA 12.1 版 PyTorch：
       ```powershell
       pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
       ```
    2. 確認 `torch.cuda.is_available()` 為 `True`，並執行完整測試與實際影像推論驗證（FP16、VRAM 釋放、Real-ESRGAN / LaMa 效能）。
    3. 使用 `pyinstaller.exe ai_img_studio\build_exe.spec --noconfirm` 重新打包。
    4. 檢查壓縮後的 `.zip` 檔案大小是否超過 **GitHub Release 單一附件 2 GB 上限**（CUDA DLL 體積較大；若超過 2 GB，需評估改用分卷壓縮、安裝程式或將權重改為獨立附件下載）。
    5. 發布對應的 `win64-cuda121.zip` 並與 `win64-cpu.zip` 一併標註於 Release Notes。
