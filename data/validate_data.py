"""データ品質 & バイアス監査スクリプト（Phase 1 検証用）

チェック項目:
1. PII 漏洩チェック: raw_employees に含まれる氏名・メールアドレスが prompt / chosen / rejected に1件も混入していないこと
2. 層化分割バランス: train / val / test の各 split で 5 つの rejected_category が均等配分されていること
3. Length Bias 監査: chosen / rejected の文字数比（平均・中央値・分布）を確認し、DPO の冗長化バイアスを予防
4. フォーマット多様性確認: rejected の多くも 2 セクション形式を含み、モデルが「見出しの有無」だけで楽に判別できないこと
"""

from __future__ import annotations

import statistics
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "data" / "hr_warehouse.duckdb"


def main() -> None:
    if not DB_PATH.exists():
        raise FileNotFoundError(f"先に python data/build_db.py を実行してください: {DB_PATH}")

    con = duckdb.connect(str(DB_PATH), read_only=True)

    print("=" * 72)
    print("1. 全体件数 & Split × 負例カテゴリ クロス集計")
    print("=" * 72)
    split_table = con.execute("""
        SELECT
            rejected_category,
            COUNT(*) FILTER (WHERE split = 'train') AS train_n,
            COUNT(*) FILTER (WHERE split = 'val')   AS val_n,
            COUNT(*) FILTER (WHERE split = 'test')  AS test_n,
            COUNT(*)                                AS total_n
        FROM v_post_training_dataset
        GROUP BY rejected_category
        ORDER BY rejected_category
    """).fetchall()
    print(f"{'Category':<24} {'Train':>6} {'Val':>6} {'Test':>6} {'Total':>6}")
    print("-" * 54)
    totals = [0, 0, 0, 0]
    for cat, tr, va, te, tot in split_table:
        print(f"{cat:<24} {tr:>6} {va:>6} {te:>6} {tot:>6}")
        totals[0] += tr
        totals[1] += va
        totals[2] += te
        totals[3] += tot
    print("-" * 54)
    print(f"{'TOTAL':<24} {totals[0]:>6} {totals[1]:>6} {totals[2]:>6} {totals[3]:>6}")

    print("\n" + "=" * 72)
    print("2. PII 漏洩チェック（個人情報マスキング検証）")
    print("=" * 72)
    pii_rows = con.execute("SELECT employee_id, full_name, email FROM raw_employees").fetchall()
    ds_rows = con.execute("SELECT sample_id, prompt, chosen, rejected FROM v_post_training_dataset").fetchall()

    leaks: list[str] = []
    for emp_id, full_name, email in pii_rows:
        surname = full_name.split()[0] if " " in full_name else full_name[:2]
        for sample_id, prompt, chosen, rejected in ds_rows:
            combined = f"{prompt}\n{chosen}\n{rejected}"
            if full_name in combined or email in combined:
                leaks.append(f"{sample_id}: leaked {full_name} / {email}")
            elif "@" in combined:
                leaks.append(f"{sample_id}: contains '@' character")
            # 念のためフルネーム空白なし版もチェック
            compact_name = full_name.replace(" ", "").replace("　", "")
            if len(compact_name) >= 3 and compact_name in combined:
                leaks.append(f"{sample_id}: leaked compact name {compact_name}")

    if leaks:
        print(f"[FAIL] PII 漏洩が {len(leaks)} 件検出されました！")
        for item in leaks[:10]:
            print("  -", item)
    else:
        print(f"[PASS] 全 {len(ds_rows)} 件で氏名・メールアドレスの漏洩ゼロを確認")

    print("\n" + "=" * 72)
    print("3. Length Bias（長文バイアス）監査")
    print("=" * 72)
    len_rows = con.execute("""
        SELECT chosen_len, rejected_len, length_ratio, chosen, rejected
        FROM v_post_training_dataset
    """).fetchall()
    chosen_lens = [r[0] for r in len_rows]
    rejected_lens = [r[1] for r in len_rows]
    ratios = [r[2] for r in len_rows]
    rejected_has_headers = sum(
        1 for r in len_rows if "【評価コメント】" in r[4] and "【ネクストアクション】" in r[4]
    )

    mean_ratio = statistics.mean(ratios)
    median_ratio = statistics.median(ratios)
    print(f"Chosen   文字数: 平均 {statistics.mean(chosen_lens):.1f} / 中央値 {statistics.median(chosen_lens):.1f} / 最小 {min(chosen_lens)} / 最大 {max(chosen_lens)}")
    print(f"Rejected 文字数: 平均 {statistics.mean(rejected_lens):.1f} / 中央値 {statistics.median(rejected_lens):.1f} / 最小 {min(rejected_lens)} / 最大 {max(rejected_lens)}")
    print(f"Length Ratio (chosen/rejected): 平均 {mean_ratio:.3f} / 中央値 {median_ratio:.3f}")
    if 0.85 <= mean_ratio <= 1.18:
        print("[PASS] 文字数バランス良好（Length Bias リスク低）")
    else:
        print("[WARN] chosen と rejected の長さに偏りがあります。DPO 時に冗長化バイアスが出る可能性があります。")

    header_pct = rejected_has_headers / len(len_rows) * 100
    print(f"Rejected のうち 2セクション見出しを含む割合: {rejected_has_headers}/{len(len_rows)} ({header_pct:.1f}%)")
    if header_pct >= 65.0:
        print("[PASS] 形式だけのショートカット学習を防止できています（内容品質で選好学習可能）")
    else:
        print("[WARN] Rejected に見出し付きサンプルを増やすと、形式ではなく内容の学習が進みます。")

    print("\n" + "=" * 72)
    print("4. 部署・等級カバレッジ（データ多様性）")
    print("=" * 72)
    dept_rows = con.execute("""
        SELECT department, COUNT(*) AS n
        FROM v_post_training_dataset
        GROUP BY department
        ORDER BY n DESC
    """).fetchall()
    for dept, n in dept_rows:
        print(f"  - {dept}: {n} 件")

    grade_rows = con.execute("""
        SELECT grade, COUNT(*) AS n
        FROM v_post_training_dataset
        GROUP BY grade
        ORDER BY grade
    """).fetchall()
    print("等級分布:", ", ".join(f"{g}:{n}" for g, n in grade_rows))

    con.close()


if __name__ == "__main__":
    main()
