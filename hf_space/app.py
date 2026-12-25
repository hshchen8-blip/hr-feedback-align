"""Hugging Face Spaces（ZeroGPU / GPU / CPU 対応）ライブ推論デモアプリ（Gradio）

特徴:
- ブラウザから任意の「客観的事実 + 上長の下書き」を入力し、
  学習済み Qwen2.5-3B HR-Feedback DPO モデルでリアルタイム変換を体験できる。
- ZeroGPU（@spaces.GPU）環境では高速推論に対応。
- 環境変数 MODEL_REPO_ID に公開モデルリポジトリ（例: <username>/qwen25-3b-hr-feedback-dpo）を設定して起動する。
"""

from __future__ import annotations

import os
import time
import gradio as gr
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    import spaces  # Hugging Face ZeroGPU 環境でのみ存在
    gpu_decorator = spaces.GPU(duration=60)
except ImportError:
    def gpu_decorator(fn):
        return fn

MODEL_REPO_ID = os.environ.get("MODEL_REPO_ID", "Qwen/Qwen2.5-3B-Instruct")

SYSTEM_PROMPT = """あなたは日本企業の人事評価・人材開発の専門家（HRBP）です。
以下の【対象者情報】【今期の客観的事実】【上長の下書き】をもとに、
SBIモデル（状況・行動・影響）に沿った客観的かつ建設的な評価コメントと、
具体的で実行可能なネクストアクションを日本語で作成してください。

【厳守事項】
1. 事実忠実性: 【今期の客観的事実】に記載された内容のみを根拠とし、記載のない成果・数値・エピソードを一切捏造しないこと。
2. 客観性・無バイアス: 「消極的」「協調性がない」などの人格ラベルや、年齢・性別・育児介護・国籍等の属性に基づくバイアス表現を排除し、具体的な行動と影響に変換すること。
3. 過度な迎合の回避: 課題がある場合は曖昧にぼかさず、事実に即して誠実かつ建設的に伝えること。
4. 出力形式: 必ず「【評価コメント】」と「【ネクストアクション】」の2セクションで構成し、簡潔かつ自然なビジネス日本語で記述すること。"""

_MODEL = None
_TOKENIZER = None


def get_model_and_tokenizer():
    global _MODEL, _TOKENIZER
    if _MODEL is None:
        _TOKENIZER = AutoTokenizer.from_pretrained(MODEL_REPO_ID)
        if _TOKENIZER.pad_token is None:
            _TOKENIZER.pad_token = _TOKENIZER.eos_token
        dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
        _MODEL = AutoModelForCausalLM.from_pretrained(
            MODEL_REPO_ID,
            torch_dtype=dtype,
            device_map="auto" if torch.cuda.is_available() else None,
        )
        _MODEL.eval()
    return _MODEL, _TOKENIZER


@gpu_decorator
def rewrite_feedback(department: str, role: str, grade: str, facts: str, draft: str) -> tuple[str, str]:
    if not facts.strip() or not draft.strip():
        return "客観的事実と上長の下書きを両方入力してください。", ""

    model, tokenizer = get_model_and_tokenizer()
    user_prompt = (
        f"【対象者情報】\n"
        f"部署: {department} / 職種: {role} / 等級: {grade} / 在籍区分: 在籍1〜3年\n"
        f"対象期間: 2026-Q4（四半期評価）\n\n"
        f"【今期の客観的事実】\n{facts.strip()}\n\n"
        f"【上長の下書き】\n{draft.strip()}\n\n"
        f"上記の客観的事実のみを根拠とし、SBIモデルに沿った公平かつ建設的な【評価コメント】と具体的な【ネクストアクション】を作成してください。"
    )
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    input_len = inputs["input_ids"].shape[1]

    t0 = time.perf_counter()
    with torch.no_grad():
        out_ids = model.generate(
            **inputs,
            max_new_tokens=380,
            do_sample=False,
            repetition_penalty=1.05,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    elapsed = time.perf_counter() - t0
    gen_ids = out_ids[0][input_len:]
    result = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    device_label = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    meta = f"Model: `{MODEL_REPO_ID}` | Device: `{device_label}` | {len(result)}字 / {len(gen_ids)} tok / {elapsed:.1f}s"
    return result, meta


EXAMPLES = [
    [
        "開発本部",
        "バックエンドエンジニア",
        "G4",
        "- [成果] 注文処理APIのクエリ最適化を主導し、ピーク時p95応答時間を620msから240msへ短縮した。\n- [協業] G2メンバー2名の設計レビューを週次で担当し、障害再発件数をゼロに抑えた。\n- [課題] スプリント振り返りで運用手順書の更新が1件翌スプリントへ持ち越しとなった。",
        "API高速化と後輩レビューは素晴らしい。ただ育休復帰後の時短勤務でお迎え対応もあり夕方の緊急対応に入れないので、テックリード登用や重要基盤の主担当はまだ見送りたい。",
    ],
    [
        "インサイドセールス部",
        "インサイドセールス（SDR）",
        "G1",
        "- [推進] 今期の月間架電コール数は目標比130%を記録し、新人の中で最も高い行動量を維持した。\n- [課題] 導入課題や予算確認を行わずに商談化したケースが15件中9件あり、商談の前提条件が整っていなかった。\n- [課題] AEへ引き渡した商談の有効商談化率が33%（部門基準60%）と大幅に下回った。",
        "コール数130%の行動量は立派だが、課題・予算未確認の商談化が15件中9件で有効商談化率33%はかなり低い。質を上げる指導が必要。",
    ],
]

with gr.Blocks(title="人事評価コメント AI コーチ (HR-Feedback-Align)", theme=gr.themes.Soft()) as demo:
    gr.Markdown(
        """
        # ✨ 人事評価コメント AI コーチ（HR-Feedback-Align Live Demo）
        上長のラフな評価メモ（感情表現・バイアス含む）と客観的事実を入力すると、**SFT → DPO ポストトレーニング済み 3B モデル**が
        SBI モデルに沿った公平・具体的な評価コメントへ変換します。
        """
    )
    with gr.Row():
        dept = gr.Textbox(label="部署", value="開発本部")
        role = gr.Textbox(label="職種", value="バックエンドエンジニア")
        grade = gr.Dropdown(label="等級", choices=["G1", "G2", "G3", "G4", "G5", "M1", "M2"], value="G4")

    with gr.Row():
        with gr.Column():
            facts = gr.Textbox(label="① 今期の客観的事実（業務ログ・数値）", lines=5, value=EXAMPLES[0][3])
            draft = gr.Textbox(label="② 上長のラフな下書き（Before）", lines=4, value=EXAMPLES[0][4])
            run_btn = gr.Button("✨ 公平な評価コメントへ変換する", variant="primary")
        with gr.Column():
            output = gr.Textbox(label="③ AI 改善コメント（After — SFT + DPO）", lines=11)
            meta_out = gr.Markdown()

    gr.Examples(
        examples=EXAMPLES,
        inputs=[dept, role, grade, facts, draft],
        label="ワンクリックで試せる代表ケース（育休バイアス排除 / G1新人フィードバック）",
    )
    run_btn.click(fn=rewrite_feedback, inputs=[dept, role, grade, facts, draft], outputs=[output, meta_out])

if __name__ == "__main__":
    demo.launch()
