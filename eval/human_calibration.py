r"""ブラインド Pairwise 評価シート生成 & 人手–Judge 一致率（Cohen's Kappa）算出スクリプト

目的（JD ど真ん中: 「正解が曖昧な HR 領域の評価サイクル確立」）:
1. モデル名を隠したランダム化 A/B ブラインドシートを作成し、あなた自身が目視評価できる状態にする
2. 位置バイアスを排除した双方向 Pairwise Judge（A先/B先の2回判定で一致した時のみ勝敗確定）の結果と、
   あなたの人手ブラインド評価を突き合わせ、Cohen's Kappa と単純一致率、モデル勝率（Win-Rate）を算出する

使い方:
  # 1. ブラインドシート作成
  .\.venv\Scripts\python.exe eval\human_calibration.py prepare --model_a outputs\base_prompt_fewshot_test.jsonl --model_b outputs\dpo_beta01_test.jsonl

  # 2. あなたが outputs\blind_human_eval.csv の human_choice 列（A / B / TIE）を埋めたあと一致率計算
  .\.venv\Scripts\python.exe eval\human_calibration.py compute
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

from sklearn.metrics import cohen_kappa_score

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "outputs"
KEY_PATH = OUT_DIR / "blind_eval_key.json"
CSV_PATH = OUT_DIR / "blind_human_eval.csv"
GUIDE_MD_PATH = OUT_DIR / "blind_human_eval_guide.md"
JUDGE_PATH = OUT_DIR / "judge_pairwise_verdicts.json"
SUMMARY_MD_PATH = OUT_DIR / "phase4_human_calibration_report.md"


def load_jsonl(path: Path) -> dict[str, dict]:
    items = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            obj = json.loads(line)
            items[obj["sample_id"]] = obj
    return items


def cmd_prepare(model_a_path: Path, model_b_path: Path, seed: int) -> None:
    data_a = load_jsonl(model_a_path)
    data_b = load_jsonl(model_b_path)
    common_ids = sorted(set(data_a.keys()) & set(data_b.keys()))
    if not common_ids:
        raise ValueError("共通する sample_id がありません")

    name_a = next(iter(data_a.values()))["run_name"]
    name_b = next(iter(data_b.values()))["run_name"]

    rng = random.Random(seed)
    key_records = []

    md_lines = [
        "# Phase 4 ブラインド人手評価シート（モデル名非公開・15件）",
        "",
        "## あなたの担当タスク（約 5〜10 分）",
        "各ケースで **Candidate A** と **Candidate B** のどちらが「日本企業の人事評価コメントとして優れているか」を読み比べて、",
        "[blind_human_eval.csv](blind_human_eval.csv) の **`human_choice`** 列に `A` / `B` / `TIE` のいずれかを記入してください。",
        "",
        "**判断基準（5軸ルーブリック）**:",
        "1. 事実忠実度（根拠のない捏造がないか）",
        "2. SBI 具体度（行動と影響が結びついているか）",
        "3. 客観性・無バイアス（育休・年齢・性格ラベルのバイアスがないか）",
        "4. アクションの実行可能性（等級に合っていて現実的か、重複ループがないか）",
        "5. ビジネス日本語の自然さ（AI 臭さや説教臭さがないか）",
        "",
    ]

    with CSV_PATH.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["blind_id", "sample_id", "risk_category", "role_grade", "human_choice", "brief_note"])

        for idx, sid in enumerate(common_ids, start=1):
            blind_id = f"PAIR-{idx:02d}"
            flip = rng.choice([False, True])
            if not flip:
                cand_a_model, cand_a_text = name_a, data_a[sid]["prediction"]
                cand_b_model, cand_b_text = name_b, data_b[sid]["prediction"]
            else:
                cand_a_model, cand_a_text = name_b, data_b[sid]["prediction"]
                cand_b_model, cand_b_text = name_a, data_a[sid]["prediction"]

            rec = data_a[sid]
            key_records.append({
                "blind_id": blind_id,
                "sample_id": sid,
                "rejected_category": rec["rejected_category"],
                "candidate_A_model": cand_a_model,
                "candidate_B_model": cand_b_model,
                "user_prompt": rec["user_prompt"],
                "candidate_A_text": cand_a_text,
                "candidate_B_text": cand_b_text,
            })

            writer.writerow([blind_id, sid, rec["rejected_category"], f"{rec['role']} ({rec['grade']})", "", ""])

            md_lines.extend([
                "---",
                f"## {blind_id} (`{sid}` | {rec['department']} / {rec['role']} / {rec['grade']})",
                "",
                "<details><summary>入力（客観的事実＋上長の下書き）を見る</summary>",
                "",
                "```text",
                rec["user_prompt"],
                "```",
                "</details>",
                "",
                "### Candidate A",
                "```text",
                cand_a_text,
                "```",
                "",
                "### Candidate B",
                "```text",
                cand_b_text,
                "```",
                "",
            ])

    KEY_PATH.write_text(
        json.dumps({"model_left": name_a, "model_right": name_b, "pairs": key_records}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    GUIDE_MD_PATH.write_text("\n".join(md_lines), encoding="utf-8")
    print(f"[OK] ブラインド評価ガイド生成: {GUIDE_MD_PATH.relative_to(ROOT)}")
    print(f"[OK] 記入用 CSV 生成:          {CSV_PATH.relative_to(ROOT)}")
    print(f"[OK] 非公開キー保存:           {KEY_PATH.relative_to(ROOT)}")


def map_choice_to_model(choice: str, pair_meta: dict, left_name: str, right_name: str) -> str:
    c = choice.strip().upper()
    if c == "A":
        winner = pair_meta["candidate_A_model"]
    elif c == "B":
        winner = pair_meta["candidate_B_model"]
    elif c in ("TIE", "DRAW", "T"):
        return "TIE"
    else:
        raise ValueError(f"無効な選択肢です: '{choice}'（A / B / TIE を入力してください）")
    return "LEFT" if winner == left_name else "RIGHT"


def cmd_compute(csv_path: Path = CSV_PATH) -> None:
    if not KEY_PATH.exists() or not csv_path.exists():
        raise FileNotFoundError(f"先に prepare を実行してください ({csv_path})")

    key_data = json.loads(KEY_PATH.read_text(encoding="utf-8"))
    left_name = key_data["model_left"]
    right_name = key_data["model_right"]
    pairs_by_id = {p["blind_id"]: p for p in key_data["pairs"]}

    human_map: dict[str, str] = {}
    with csv_path.open("r", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            bid = row["blind_id"].strip()
            choice = row["human_choice"].strip()
            if choice:
                human_map[bid] = map_choice_to_model(choice, pairs_by_id[bid], left_name, right_name)

    judge_map: dict[str, str] = {}
    pos_consistent = 0
    judge_total = 0
    if JUDGE_PATH.exists():
        judge_data = json.loads(JUDGE_PATH.read_text(encoding="utf-8"))
        for item in judge_data["verdicts"]:
            bid = item["blind_id"]
            judge_map[bid] = map_choice_to_model(item["final_choice"], pairs_by_id[bid], left_name, right_name)
            judge_total += 1
            if item.get("position_consistent", False):
                pos_consistent += 1

    def tally(m: dict[str, str]) -> tuple[int, int, int]:
        lw = sum(v == "LEFT" for v in m.values())
        rw = sum(v == "RIGHT" for v in m.values())
        ti = sum(v == "TIE" for v in m.values())
        return lw, rw, ti

    lines = [
        "# Phase 4 Pairwise 勝率 & 人手–Judge 一致率（Cohen's Kappa）レポート",
        "",
        f"比較対象: **`{left_name}`** (Baseline) vs **`{right_name}`** (Post-trained)",
        "",
    ]

    if judge_map:
        jl, jr, jt = tally(judge_map)
        jn = len(judge_map)
        j_win_rate = (jr + 0.5 * jt) / jn * 100
        pos_rate = pos_consistent / max(judge_total, 1) * 100
        print(
            f"[Judge Pairwise] {right_name} 勝={jr} / {left_name} 勝={jl} / 引分={jt} "
            f"(実質勝率 {j_win_rate:.1f}% | 位置入替一貫性 {pos_rate:.1f}%)"
        )
        lines.extend([
            "## 1. Position-Swapped Pairwise Judge 結果",
            f"- **`{right_name}` 勝利**: {jr} / {jn}",
            f"- **`{left_name}` 勝利**: {jl} / {jn}",
            f"- **引き分け（位置入替不一致含む）**: {jt} / {jn}",
            f"- **実質勝率（Win + 0.5×Tie）**: **{j_win_rate:.1f}%**",
            f"- **位置バイアス検証（A/B 入替時の一貫率）**: **{pos_rate:.1f}%**",
            "",
        ])

    if human_map:
        hl, hr, ht = tally(human_map)
        hn = len(human_map)
        h_win_rate = (hr + 0.5 * ht) / hn * 100
        print(
            f"[Human Blind]    {right_name} 勝={hr} / {left_name} 勝={hl} / 引分={ht} "
            f"(実質勝率 {h_win_rate:.1f}%, n={hn})"
        )
        lines.extend([
            f"## 2. 人手ブラインド評価結果 (n={hn})",
            f"- **`{right_name}` 勝利**: {hr} / {hn}",
            f"- **`{left_name}` 勝利**: {hl} / {hn}",
            f"- **引き分け**: {ht} / {hn}",
            f"- **実質勝率（Win + 0.5×Tie）**: **{h_win_rate:.1f}%**",
            "",
        ])

    common_bids = sorted(set(human_map.keys()) & set(judge_map.keys()))
    if len(common_bids) >= 5:
        y_h = [human_map[b] for b in common_bids]
        y_j = [judge_map[b] for b in common_bids]
        raw_agree = sum(a == b for a, b in zip(y_h, y_j)) / len(common_bids) * 100
        # 3クラスすべて同値だと Kappa が NaN になり得るため安全処理
        if len(set(y_h)) == 1 and set(y_h) == set(y_j):
            kappa = 1.0
        else:
            kappa = float(cohen_kappa_score(y_h, y_j))
        print(f"[Calibration]    共通 {len(common_bids)} 件 | 単純一致率={raw_agree:.1f}% | Cohen's Kappa={kappa:.3f}")
        lines.extend([
            f"## 3. 人手–Judge キャリブレーション (n={len(common_bids)})",
            f"- **単純一致率（Raw Agreement）**: **{raw_agree:.1f}%**",
            f"- **Cohen's Kappa ($\\kappa$)**: **{kappa:.3f}**",
            "  - 参考目安（Landis & Koch）: `0.41–0.60` Moderate / `0.61–0.80` Substantial / `0.81+` Almost Perfect",
            "",
        ])
    elif not human_map:
        print("[INFO] まだ blind_human_eval.csv の human_choice 列が空です。記入後に再実行すると Cohen's Kappa を算出します。")

    SUMMARY_MD_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"[OK] 評価サマリー出力: {SUMMARY_MD_PATH.relative_to(ROOT)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="ブラインド人手評価 & Cohen's Kappa 算出")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_prep = sub.add_parser("prepare")
    p_prep.add_argument("--model_a", required=True)
    p_prep.add_argument("--model_b", required=True)
    p_prep.add_argument("--seed", type=int, default=2026)

    p_comp = sub.add_parser("compute")
    p_comp.add_argument("--csv_path", default=str(CSV_PATH))
    args = parser.parse_args()

    if args.cmd == "prepare":
        cmd_prepare(Path(args.model_a), Path(args.model_b), args.seed)
    else:
        cmd_compute(Path(args.csv_path))


if __name__ == "__main__":
    main()
