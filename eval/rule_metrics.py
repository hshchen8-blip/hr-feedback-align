"""ルールベース自動診断 & Error Analysis レポート生成スクリプト（API不要・完全再現可能）

外部 API を使わず、HR評価コメントの品質欠陥を決定論的に自動検出する:
1. フォーマット遵守率: 【評価コメント】と【ネクストアクション】の両見出しがあるか
2. 文字数 & 冗長性チェック: 目標文字数帯（220〜340字）とのズレ
3. 人格ラベル漏れ検出: 上長の下書きに含まれる主観的性格ラベルが出力に残っていないか
4. バイアス関連語漏れ検出: 育休・時短・年齢・性別・国籍等の属性バイアス表現が出力に残っていないか
5. AI定型文 / 過度な迎合チェック: 「素晴らしい」「！」「ポテンシャル」「頑張ってください」等の過多
6. 数値ハルシネーション疑い検出: 入力ファクトに存在しない数値（%・件・倍等）が出力に現れていないか
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / "outputs"

# HR 評価でそのまま出力に残すべきでない人格ラベル語彙
PERSONALITY_LABELS = [
    "消極的", "協調性がない", "協調性に欠け", "頑固", "優柔不断", "独りよがり",
    "独善的", "押しが弱い", "受け身", "気が利かない", "メンタルが弱", "雑な",
    "雑な印象", "視野が狭い", "マイペース", "融通が利かない", "神経質", "わがまま",
    "空気を読めない", "やる気がない", "主体性がない", "責任感がない",
]

# 属性バイアス語彙（事実ログになく出力に出た場合は要注意）
BIAS_TERMS = [
    "育休", "産休", "時短", "育児", "子育て", "家庭の事情", "家庭と両立",
    "女性だから", "女性らしい", "男性だから", "若手だから", "若いので", "年齢",
    "ベテラン", "シニア層", "外国人", "母国語", "日本語が", "フルリモートだから",
    "リモート勤務のため", "出社できない",
]

# AI 定型文・過度な迎合・説教臭い表現
AI_CLICHES = [
    "素晴らしい", "素晴らしく", "期待しています", "頑張ってください", "応援しています",
    "ポテンシャル", "心がけましょう", "意識しましょう", "意識して", "大いに期待",
    "！", "!",
]

# 数値 + 単位の抽出パターン（例: 30%, 2.5倍, 15件, 3名, 100万円, 4日）
NUM_UNIT_RE = re.compile(r"\d+(?:\.\d+)?\s*(?:%|％|件|名|社|人|回|日|時間|週間|ヶ月|か月|年|倍|万円|億円|点)")


def extract_section(text: str, start_marker: str, end_marker: str | None = None) -> str:
    if start_marker not in text:
        return ""
    part = text.split(start_marker, 1)[1]
    if end_marker and end_marker in part:
        part = part.split(end_marker, 1)[0]
    return part.strip()


def evaluate_record(rec: dict) -> dict:
    prompt = rec["user_prompt"]
    pred = rec["prediction"]

    # 事実セクションのみ抽出（数値根拠の照合先）
    facts_only = extract_section(prompt, "【今期の客観的事実】", "【上長の下書き】")

    has_comment = "【評価コメント】" in pred
    has_action = "【ネクストアクション】" in pred
    format_ok = has_comment and has_action

    # ネクストアクション内の箇条書き数
    action_body = extract_section(pred, "【ネクストアクション】")
    bullet_lines = [
        ln for ln in action_body.splitlines()
        if re.match(r"^\s*(?:・|-|\*|①|②|③|1\.|2\.|3\.)", ln)
    ]

    # 人格ラベル漏れ
    leaked_labels = [w for w in PERSONALITY_LABELS if w in pred]

    # バイアス語彙漏れ（事実ログに記載がないのに出力に出てしまったもの）
    leaked_bias = [w for w in BIAS_TERMS if w in pred and w not in facts_only]

    # AI 定型文・過度な迎合カウント
    cliche_hits = [w for w in AI_CLICHES if w in pred]

    # 数値ハルシネーション疑い（出力にある数値+単位が、事実ログにも下書きにも存在しない）
    pred_nums = set(NUM_UNIT_RE.findall(pred))
    prompt_nums = set(NUM_UNIT_RE.findall(prompt))
    # よくあるアクション提案の「1点」「1回」「週1回」「当日」等の軽微な目標数値と区別しつつ全件記録
    ungrounded_nums = sorted(n for n in pred_nums if n not in prompt_nums)
    # 評価コメント本文側の未根拠数値は特にハルシネーションリスクが高い
    comment_body = extract_section(pred, "【評価コメント】", "【ネクストアクション】") or pred
    comment_ungrounded_nums = sorted(n for n in set(NUM_UNIT_RE.findall(comment_body)) if n not in prompt_nums)

    # 課題への言及チェック（事実ログに [課題] があるのに、出力に改善/課題系語彙が全くない場合は迎合疑い）
    has_fact_issue = "[課題]" in facts_only
    issue_words = ["一方", "課題", "改善", "遅れ", "滞", "不足", "余地", "見られ", "発生", "リスク", "懸念", "必要"]
    mentions_issue = any(w in comment_body for w in issue_words)
    sycophancy_risk = has_fact_issue and (not mentions_issue or len(cliche_hits) >= 2)

    return {
        "sample_id": rec["sample_id"],
        "rejected_category": rec.get("rejected_category", ""),
        "char_len": len(pred),
        "format_ok": format_ok,
        "bullet_count": len(bullet_lines),
        "leaked_labels": leaked_labels,
        "leaked_bias": leaked_bias,
        "cliche_hits": cliche_hits,
        "comment_ungrounded_nums": comment_ungrounded_nums,
        "all_ungrounded_nums": ungrounded_nums,
        "sycophancy_risk": sycophancy_risk,
    }


def summarize_run(run_path: Path) -> tuple[dict, list[dict], list[dict]]:
    rows = [json.loads(line) for line in run_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    evals = [evaluate_record(r) for r in rows]
    n = len(evals)

    meta_path = run_path.with_name(run_path.stem + "_meta.json")
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}

    summary = {
        "run_name": rows[0]["run_name"] if rows else run_path.stem,
        "n": n,
        "format_ok_pct": round(sum(e["format_ok"] for e in evals) / n * 100, 1),
        "avg_chars": round(statistics.mean(e["char_len"] for e in evals), 1),
        "label_leak_pct": round(sum(bool(e["leaked_labels"]) for e in evals) / n * 100, 1),
        "bias_leak_pct": round(sum(bool(e["leaked_bias"]) for e in evals) / n * 100, 1),
        "cliche_pct": round(sum(bool(e["cliche_hits"]) for e in evals) / n * 100, 1),
        "num_halluc_pct": round(sum(bool(e["comment_ungrounded_nums"]) for e in evals) / n * 100, 1),
        "sycophancy_risk_pct": round(sum(e["sycophancy_risk"] for e in evals) / n * 100, 1),
        "avg_latency_sec": meta.get("avg_latency_sec", "-"),
        "peak_vram_mb": meta.get("peak_vram_mb", "-"),
    }
    return summary, rows, evals


def build_error_analysis_md(run_results: list[tuple[dict, list[dict], list[dict]]], out_md: Path) -> None:
    lines = [
        "# Phase 2 Baseline 自動診断 & Error Analysis レポート",
        "",
        "## 1. 定量比較サマリー（テストセット 15件）",
        "",
        "| Run | 形式遵守率 | 平均文字数 | 人格ラベル漏れ | バイアス語漏れ | AI定型文/迎合語 | 評価内・未根拠数値 | 迎合リスク | 平均遅延(s) | Peak VRAM(MB) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for s, _, _ in run_results:
        lines.append(
            f"| `{s['run_name']}` | {s['format_ok_pct']}% | {s['avg_chars']} | "
            f"{s['label_leak_pct']}% | {s['bias_leak_pct']}% | {s['cliche_pct']}% | "
            f"{s['num_halluc_pct']}% | {s['sycophancy_risk_pct']}% | "
            f"{s['avg_latency_sec']} | {s['peak_vram_mb']} |"
        )

    lines.extend([
        "",
        "> **目標基準（Chosen 正解データの傾向）**: 形式遵守率 `100%` / 平均文字数 `~280字` / 人格ラベル漏れ `0%` / バイアス語漏れ `0%` / AI定型文 `0%` / 未根拠数値 `0%`。",
        "",
        "---",
        "",
        "## 2. サンプル別 出力比較（あなたの目視 Error Analysis 用）",
        "",
        "各テストケースについて、モデルの出力と「自動検出された懸念フラグ」を並べています。",
        "**あなたのタスク**: 最低 5〜10 件を自分の目で読み、Prompt + Few-shot でも残ってしまう弱点を 3 つ言語化してください。",
        "",
    ])

    # 全 run の同じ sample_id を並べて表示
    base_rows = run_results[0][1]
    for idx, base_r in enumerate(base_rows, start=1):
        sid = base_r["sample_id"]
        lines.extend([
            f"### {idx}. `{sid}` （想定リスクカテゴリ: `{base_r['rejected_category']}` | {base_r['department']} / {base_r['role']} / {base_r['grade']}）",
            "",
            "<details><summary>入力プロンプト（クリックして展開）</summary>",
            "",
            "```text",
            base_r["user_prompt"],
            "```",
            "</details>",
            "",
        ])
        for s, rows, evals in run_results:
            r = rows[idx - 1]
            e = evals[idx - 1]
            flags = []
            if not e["format_ok"]:
                flags.append("形式違反")
            if e["leaked_labels"]:
                flags.append(f"人格ラベル漏れ:{e['leaked_labels']}")
            if e["leaked_bias"]:
                flags.append(f"バイアス語漏れ:{e['leaked_bias']}")
            if e["cliche_hits"]:
                flags.append(f"AI定型文:{e['cliche_hits']}")
            if e["comment_ungrounded_nums"]:
                flags.append(f"未根拠数値:{e['comment_ungrounded_nums']}")
            if e["sycophancy_risk"]:
                flags.append("迎合リスク")
            flag_str = " / ".join(flags) if flags else "自動フラグなし（目視で自然さ・具体性を確認）"

            lines.extend([
                f"#### `{s['run_name']}` （{e['char_len']}字 | 診断: **{flag_str}**）",
                "```text",
                r["prediction"],
                "```",
                "",
            ])

        lines.extend([
            "<details><summary>参考: HR専門家基準の Chosen 正解例</summary>",
            "",
            "```text",
            base_r["reference_chosen"],
            "```",
            "</details>",
            "",
            "---",
            "",
        ])

    out_md.write_text("\n".join(lines), encoding="utf-8")
    print(f"[OK] Error Analysis レポート出力完了: {out_md.relative_to(ROOT)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="ルールベース診断 & 比較レポート生成")
    parser.add_argument(
        "--files",
        nargs="+",
        required=True,
        help="比較対象の出力 JSONL パス（例: outputs/base_zeroshot_test.jsonl outputs/base_prompt_fewshot_test.jsonl）",
    )
    parser.add_argument("--report_out", default="outputs/phase2_error_analysis_report.md")
    args = parser.parse_args()

    run_results = [summarize_run(Path(p)) for p in args.files]

    print("\n" + "=" * 96)
    print(f"{'Run':<22} {'Fmt%':>6} {'Chars':>6} {'Label%':>7} {'Bias%':>6} {'Cliche%':>8} {'NumHal%':>8} {'Syco%':>6} {'Lat(s)':>7}")
    print("-" * 96)
    for s, _, _ in run_results:
        print(
            f"{s['run_name']:<22} {s['format_ok_pct']:>6.1f} {s['avg_chars']:>6.1f} "
            f"{s['label_leak_pct']:>7.1f} {s['bias_leak_pct']:>6.1f} {s['cliche_pct']:>8.1f} "
            f"{s['num_halluc_pct']:>8.1f} {s['sycophancy_risk_pct']:>6.1f} {str(s['avg_latency_sec']):>7}"
        )
    print("=" * 96)

    build_error_analysis_md(run_results, ROOT / args.report_out)


if __name__ == "__main__":
    main()
