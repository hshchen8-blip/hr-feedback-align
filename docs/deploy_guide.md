# 公開手順（Streamlit Cloud と Hugging Face Spaces）

GPU のない PC からも見られるように、2 つの方法で公開できます。

---

## 1. Streamlit Community Cloud（保存済みの出力を見るページ）

1. [share.streamlit.io](https://share.streamlit.io/) へ GitHub でログイン
2. **Create app** → リポジトリ `hr-feedback-align` / Branch `main` / Main file path `app/frontend.py` を選択して **Deploy**
3. 自動的に軽量 `requirements.txt` のみがインストールされ、約 1 分で公開 URL が発行されます。
   - 無 GPU 環境では「手元の GPU で試す」が表示されず、保存済みの出力と学習・評価の記録だけを見るページになります。

---

## 2. Hugging Face Spaces（その場で文章を生成するページ、任意）

ブラウザから**任意テキストのリアルタイム変換**まで体験させたい場合：

1. Hugging Face アカウントを作成し、Write 権限の Access Token を取得してログイン：
   ```powershell
   .\.venv\Scripts\hf.exe auth login
   ```
2. 最終 SFT+DPO マージモデルを Hugging Face Hub へアップロード：
   ```powershell
   .\.venv\Scripts\python.exe scripts\push_model_to_hf.py --repo_id <あなたのHFユーザー名>/qwen25-3b-hr-feedback-dpo
   ```
3. [huggingface.co/spaces](https://huggingface.co/spaces) で新規 Space を作成（SDK: **Gradio**）し、`hf_space/` フォルダ内の 3 ファイル（`app.py`, `requirements.txt`, `README.md`）をアップロード
4. Space の **Settings → Variables** に以下を追加：
   - Name: `MODEL_REPO_ID`
   - Value: `<あなたのHFユーザー名>/qwen25-3b-hr-feedback-dpo`
5. ハードウェアは **ZeroGPU（PRO）** または **T4 small** を選択します。使うときだけ起動し、終わったら Pause すると費用を抑えられます。
