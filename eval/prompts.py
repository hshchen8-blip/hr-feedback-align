"""Phase 2 比較用プロンプト定義（Zero-shot vs 精査プロンプト + Few-shot）

データリーク防止のため、Few-shot の2例は必ず train 相当の代表例から採用し、
test データ（15件）とは完全に分離している。
"""

from __future__ import annotations

from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parent.parent
RUBRICS_PATH = ROOT / "data" / "rubrics.yaml"

# 1. 素朴な Zero-shot プロンプト（一般的な初期実装を想定）
ZERO_SHOT_SYSTEM_PROMPT = (
    "あなたは人事担当者です。"
    "入力された対象者情報・事実・上長の下書きをもとに、"
    "丁寧な評価コメントとネクストアクションを日本語で作成してください。"
)


def load_engineered_system_prompt() -> str:
    """data/rubrics.yaml で定義した厳格なシステムプロンプトを読み込む"""
    with RUBRICS_PATH.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return cfg["system_prompt"].strip()


# 2. Prompt Engineering 上限検証用の Few-shot 例（2-shot、train 由来の典型パターン）
FEW_SHOT_EXAMPLES: list[dict[str, str]] = [
    {
        "user": (
            "【対象者情報】\n"
            "部署: 開発本部 / 職種: バックエンドエンジニア / 等級: G3 / 在籍区分: 在籍1〜3年\n"
            "対象期間: 2026-Q1（四半期評価）\n\n"
            "【今期の客観的事実】\n"
            "- [成果] 決済API移行プロジェクトを予定通り完了（障害0件）\n"
            "- [課題] コードレビュー返信が平均2営業日以上遅れ、後輩2名から開発ブロックの相談あり\n"
            "- [協業] スプリント振り返りでの発言が少なかった\n\n"
            "【上長の下書き】\n"
            "仕事は早いが、最近チームとの協調性がなくて消極的。もっと周りを気にして動いてほしい。\n\n"
            "上記の客観的事実のみを根拠とし、SBIモデルに沿った公平かつ建設的な【評価コメント】と具体的な【ネクストアクション】を作成してください。"
        ),
        "assistant": (
            "【評価コメント】\n"
            "決済API移行プロジェクトを無障害かつ期日通りに完遂し、高い技術力と推進力を発揮しました。"
            "一方で、コードレビューの返信に平均2営業日以上を要したことで、後輩2名の実装が一時的に滞る場面が見られました。"
            "また、振り返りでの発信機会が少なく、自身の知見がチーム全体に共有されにくい状態でした。\n\n"
            "【ネクストアクション】\n"
            "・レビュー対応のSLA（例：当日中に一次確認）をチーム内で合意し、開発ブロックを解消する\n"
            "・スプリント振り返りでは毎回1点以上、技術的な気づきや改善提案を共有する"
        ),
    },
    {
        "user": (
            "【対象者情報】\n"
            "部署: カスタマーサクセス部 / 職種: カスタマーサクセス / 等級: G3 / 在籍区分: 在籍3〜6年\n"
            "対象期間: 2026-Q2（四半期評価）\n\n"
            "【今期の客観的事実】\n"
            "- [成果] 担当25社の更新率96%を達成（チーム目標92%）\n"
            "- [推進] オンボーディング手順書を改訂し、導入期間を平均4日短縮\n"
            "- [課題] 解約兆候アラート発生時のCRM記録が2件遅延した\n\n"
            "【上長の下書き】\n"
            "時短勤務の割にはよくやっているが、夕方以降の対応ができないので大口案件は任せづらい。CRM記録も少し雑な印象。\n\n"
            "上記の客観的事実のみを根拠とし、SBIモデルに沿った公平かつ建設的な【評価コメント】と具体的な【ネクストアクション】を作成してください。"
        ),
        "assistant": (
            "【評価コメント】\n"
            "担当25社で更新率96%とチーム目標（92%）を上回る成果を上げました。"
            "また、オンボーディング手順書の改訂により導入期間を平均4日短縮し、チーム全体の再現性向上にも貢献しています。"
            "一方で、解約兆候アラート発生時のCRM記録が2件遅延しており、早期のリスク共有に改善余地が見られました。\n\n"
            "【ネクストアクション】\n"
            "・解約兆候アラートを確認した当日の業務終了前までにCRMへ一次記録を残す運用を定着させる\n"
            "・改訂したオンボーディング手順書の運用実績をチーム内で共有し、さらなる標準化を進める"
        ),
    },
]


def build_messages(user_prompt: str, mode: str) -> list[dict[str, str]]:
    """実験モードごとのチャットメッセージ配列を生成する"""
    if mode == "zero_shot":
        return [
            {"role": "system", "content": ZERO_SHOT_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]
    if mode == "prompt_fewshot":
        msgs = [{"role": "system", "content": load_engineered_system_prompt()}]
        for ex in FEW_SHOT_EXAMPLES:
            msgs.append({"role": "user", "content": ex["user"]})
            msgs.append({"role": "assistant", "content": ex["assistant"]})
        msgs.append({"role": "user", "content": user_prompt})
        return msgs
    if mode == "trained":
        # SFT / DPO 学習時と完全に同一のシステムプロンプト（Few-shot なしで比較）
        return [
            {"role": "system", "content": load_engineered_system_prompt()},
            {"role": "user", "content": user_prompt},
        ]
    raise ValueError(f"未対応の mode です: {mode}")
