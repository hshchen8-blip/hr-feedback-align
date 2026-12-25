---
title: HR Feedback Align (SFT + DPO)
emoji: ✨
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 5.12.0
app_file: app.py
pinned: false
---

# HR-Feedback-Align Live Space

`Qwen/Qwen2.5-3B-Instruct` に対し QLoRA SFT → DPO (`beta=0.1`) を適用した人事評価コメント改善モデルのライブ推論 Space です。

## デプロイ設定（Space Settings → Variables）
- `MODEL_REPO_ID`: Hugging Face Hub にアップロードしたあなたのモデル ID（例: `<username>/qwen25-3b-hr-feedback-dpo`）
- ハードウェア推奨: ZeroGPU（PRO）または T4 small（使うときだけ起動し、終わったら Pause すると費用を抑えられる）
