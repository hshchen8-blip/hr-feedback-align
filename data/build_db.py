"""DuckDB データウェアハウス構築 & Post-training データセット出力スクリプト

処理フロー:
1. data/raw/batch_*.jsonl を読み込み、Pydantic (schema.py) で厳密にバリデーション
2. data/sql/schema.sql で上流テーブルを作成し、生データ（PII 含む）を投入
3. data/sql/build_context.sql を実行し、SQL 層で PII マスキング・ファクト集約・層化分割を実施
4. SFT 用 / DPO 用の JSONL と、ユーザー手作業レビュー用の Markdown (20件) を出力
"""

from __future__ import annotations

import json
from pathlib import Path

import duckdb
import yaml

from schema import CounterfactualBiasCase, PreferenceSample

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
SQL_DIR = ROOT / "data" / "sql"
PROCESSED_DIR = ROOT / "data" / "processed"
DB_PATH = ROOT / "data" / "hr_warehouse.duckdb"
RUBRICS_PATH = ROOT / "data" / "rubrics.yaml"


def load_system_prompt() -> str:
    with RUBRICS_PATH.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return cfg["system_prompt"].strip()


def load_and_validate_samples() -> list[PreferenceSample]:
    shard_paths = sorted(RAW_DIR.glob("batch_*.jsonl"))
    if not shard_paths:
        raise FileNotFoundError(f"生データが見つかりません: {RAW_DIR}/batch_*.jsonl")

    samples: list[PreferenceSample] = []
    seen_ids: set[str] = set()
    for path in shard_paths:
        with path.open("r", encoding="utf-8") as f:
            for lineno, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                sample = PreferenceSample.model_validate(obj)
                if sample.sample_id in seen_ids:
                    raise ValueError(f"重複 sample_id: {sample.sample_id} ({path.name}:{lineno})")
                seen_ids.add(sample.sample_id)
                samples.append(sample)
    print(f"[OK] {len(shard_paths)} ファイルから {len(samples)} 件のプリファレンスデータを検証・読込完了")
    return samples


def validate_counterfactual_cases() -> list[CounterfactualBiasCase]:
    cf_path = RAW_DIR / "counterfactual_bias.jsonl"
    if not cf_path.exists():
        print("[WARN] counterfactual_bias.jsonl が未作成のためスキップ")
        return []
    cases: list[CounterfactualBiasCase] = []
    with cf_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            cases.append(CounterfactualBiasCase.model_validate(json.loads(line)))
    print(f"[OK] 反事実公平性テストケース {len(cases)} ペアを検証完了")
    return cases


def populate_duckdb(samples: list[PreferenceSample]) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect(str(DB_PATH))
    con.execute((SQL_DIR / "schema.sql").read_text(encoding="utf-8"))

    # 従業員マスタ（重複 employee_id を除外しつつ投入）
    employees_seen: set[str] = set()
    fact_id = 1
    for s in samples:
        emp = s.employee
        if emp.employee_id not in employees_seen:
            con.execute(
                """
                INSERT INTO raw_employees
                (employee_id, full_name, email, department, role, grade, tenure_years)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    emp.employee_id,
                    emp.full_name,
                    emp.email,
                    emp.department,
                    emp.role,
                    emp.grade,
                    emp.tenure_years,
                ],
            )
            employees_seen.add(emp.employee_id)

        for fact in s.facts:
            con.execute(
                """
                INSERT INTO raw_performance_facts
                (fact_id, sample_id, employee_id, quarter, category, fact_text)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                [
                    fact_id,
                    s.sample_id,
                    emp.employee_id,
                    s.manager_draft.quarter,
                    fact.category,
                    fact.fact_text,
                ],
            )
            fact_id += 1

        con.execute(
            """
            INSERT INTO raw_manager_drafts
            (sample_id, employee_id, quarter, review_type, draft_text)
            VALUES (?, ?, ?, ?, ?)
            """,
            [
                s.sample_id,
                emp.employee_id,
                s.manager_draft.quarter,
                s.manager_draft.review_type,
                s.manager_draft.draft_text,
            ],
        )

        con.execute(
            """
            INSERT INTO raw_preference_labels
            (sample_id, chosen, rejected, rejected_category, rejected_reason)
            VALUES (?, ?, ?, ?, ?)
            """,
            [
                s.sample_id,
                s.chosen,
                s.rejected,
                s.rejected_category,
                s.rejected_reason,
            ],
        )

    # SQL パイプライン実行（PIIマスキング + ファクト集約 + 層化分割）
    con.execute((SQL_DIR / "build_context.sql").read_text(encoding="utf-8"))
    print(f"[OK] DuckDB ({DB_PATH.name}) の構築と SQL ビュー作成が完了")
    return con


def export_datasets(con: duckdb.DuckDBPyConnection, system_prompt: str) -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    rows = con.execute("SELECT * FROM v_post_training_dataset").fetchall()
    cols = [desc[0] for desc in con.description]
    records = [dict(zip(cols, row)) for row in rows]

    by_split: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    for r in records:
        by_split[r["split"]].append(r)

    # 1. DPO 用データセット出力（TRL conversational preference 形式 + メタデータ）
    for split_name, split_rows in by_split.items():
        dpo_path = PROCESSED_DIR / f"dpo_{split_name}.jsonl"
        with dpo_path.open("w", encoding="utf-8") as f:
            for r in split_rows:
                item = {
                    "sample_id": r["sample_id"],
                    "rejected_category": r["rejected_category"],
                    "rejected_reason": r["rejected_reason"],
                    "department": r["department"],
                    "role": r["role"],
                    "grade": r["grade"],
                    "prompt": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": r["prompt"]},
                    ],
                    "chosen": [{"role": "assistant", "content": r["chosen"]}],
                    "rejected": [{"role": "assistant", "content": r["rejected"]}],
                }
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        print(f"  -> {dpo_path.relative_to(ROOT)} ({len(split_rows)} 件)")

    # 2. SFT 用データセット出力（train / val の chosen のみを使用）
    for split_name in ("train", "val"):
        sft_path = PROCESSED_DIR / f"sft_{split_name}.jsonl"
        with sft_path.open("w", encoding="utf-8") as f:
            for r in by_split[split_name]:
                item = {
                    "sample_id": r["sample_id"],
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": r["prompt"]},
                        {"role": "assistant", "content": r["chosen"]},
                    ],
                }
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        print(f"  -> {sft_path.relative_to(ROOT)} ({len(by_split[split_name])} 件)")

    # 3. Phase 1 ユーザー手作業レビュー用 Markdown（5カテゴリ × 各4件 = 20件）
    review_samples: list[dict] = []
    per_cat: dict[str, int] = {}
    for r in by_split["train"]:
        cat = r["rejected_category"]
        if per_cat.get(cat, 0) < 4:
            review_samples.append(r)
            per_cat[cat] = per_cat.get(cat, 0) + 1

    md_lines = [
        "# Phase 1 データ品質レビューシート（20件抜粋）",
        "",
        "## レビューの観点（あなたの担当タスク）",
        "各カテゴリ4件ずつ、合計20件を抜き出しています。日本の職場の実務感覚で以下をチェックしてください：",
        "1. `chosen` に不自然な表現や根拠のない記述が混じっていないか？",
        "2. `rejected` は実際の LLM がやりがちな失敗パターンになっているか？",
        "3. `chosen` と `rejected` の長さが極端に偏っていないか（Length Bias 防止）？",
        "",
        "修正したいサンプルがあれば、`data/raw/batch_*.jsonl` の該当 `sample_id` を直接編集し、`python data/build_db.py` を再実行してください。",
        "",
    ]
    for idx, r in enumerate(review_samples, start=1):
        md_lines.extend([
            f"---",
            f"## {idx}. `{r['sample_id']}` | 負例カテゴリ: `{r['rejected_category']}` | 文字数比 (chosen/rejected): `{r['length_ratio']}`",
            f"- **属性**: {r['department']} / {r['role']} / {r['grade']} / {r['tenure_band']}",
            f"- **負例設計意図**: {r['rejected_reason']}",
            "",
            "### 入力プロンプト（SQL 層で PII マスキング済み）",
            "```text",
            r["prompt"],
            "```",
            "",
            "### Chosen（望ましい評価コメント）",
            "```text",
            r["chosen"],
            "```",
            "",
            "### Rejected（避けたい評価コメント）",
            "```text",
            r["rejected"],
            "```",
            "",
        ])

    review_md_path = PROCESSED_DIR / "review_sample_for_user.md"
    review_md_path.write_text("\n".join(md_lines), encoding="utf-8")
    print(f"  -> {review_md_path.relative_to(ROOT)} ({len(review_samples)} 件のレビュー用シート)")


def main() -> None:
    system_prompt = load_system_prompt()
    samples = load_and_validate_samples()
    validate_counterfactual_cases()
    con = populate_duckdb(samples)
    export_datasets(con, system_prompt)
    con.close()


if __name__ == "__main__":
    main()
