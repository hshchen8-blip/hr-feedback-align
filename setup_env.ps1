# RTX 4060 8GB (Windows + Python 3.12 + uv) 環境構築スクリプト
$ErrorActionPreference = "Stop"

Write-Host "=== 1. Python 3.12 仮想環境 (.venv) を作成 ===" -ForegroundColor Cyan
uv venv --python 3.12 .venv

Write-Host "=== 2. PyTorch (CUDA 12.4) をインストール ===" -ForegroundColor Cyan
uv pip install --python .venv\Scripts\python.exe torch torchvision --index-url https://download.pytorch.org/whl/cu124

Write-Host "=== 3. 学習・推論ライブラリをインストール ===" -ForegroundColor Cyan
uv pip install --python .venv\Scripts\python.exe -r requirements_train.txt

Write-Host "=== 4. GPU / bf16 / bitsandbytes 動作確認 ===" -ForegroundColor Cyan
.\.venv\Scripts\python.exe -c "import torch, bitsandbytes, trl, peft, duckdb; print('PyTorch:', torch.__version__, '| CUDA:', torch.cuda.is_available(), '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None', '| bf16:', torch.cuda.is_bf16_supported() if torch.cuda.is_available() else False)"

Write-Host "=== セットアップ完了 ===" -ForegroundColor Green
