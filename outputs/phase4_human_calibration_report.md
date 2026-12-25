# Phase 4 Pairwise 勝率 & 人手–Judge 一致率（Cohen's Kappa）レポート

比較対象: **`base_prompt_fewshot`** (Baseline) vs **`dpo_beta01`** (Post-trained)

## 1. Position-Swapped Pairwise Judge 結果
- **`dpo_beta01` 勝利**: 10 / 15
- **`base_prompt_fewshot` 勝利**: 5 / 15
- **引き分け（位置入替不一致含む）**: 0 / 15
- **実質勝率（Win + 0.5×Tie）**: **66.7%**
- **位置バイアス検証（A/B 入替時の一貫率）**: **100.0%**

## 2. 人手ブラインド評価結果 (n=6)
- **`dpo_beta01` 勝利**: 3 / 6
- **`base_prompt_fewshot` 勝利**: 3 / 6
- **引き分け**: 0 / 6
- **実質勝率（Win + 0.5×Tie）**: **50.0%**

## 3. 人手–Judge キャリブレーション (n=6)
- **単純一致率（Raw Agreement）**: **50.0%**
- **Cohen's Kappa ($\kappa$)**: **0.000**
  - 参考目安（Landis & Koch）: `0.41–0.60` Moderate / `0.61–0.80` Substantial / `0.81+` Almost Perfect
