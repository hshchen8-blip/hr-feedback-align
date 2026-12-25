-- =============================================================================
-- HR 評価コンテキスト生成 & 層化分割パイプライン（DuckDB / BigQuery 互換 SQL）
--
-- 設計ポイント:
-- 1. PII マスキング: full_name / email を CTE 段階で完全除外し、在籍年数も帯域化
-- 2. ファクト集約: 複数行の行動ログを STRING_AGG で構造化テキストへ集約
-- 3. 層化分割 (Stratified Split): rejected_category ごとに決定論的ハッシュで
--    train (80%) / val (10%) / test (10%) を均等配分し、データリークを防止
-- 4. Length Bias 監視用メトリクス: chosen / rejected 文字数比を SQL 層で事前算出
-- =============================================================================

CREATE OR REPLACE VIEW v_post_training_dataset AS
WITH masked_employees AS (
    SELECT
        employee_id,
        -- NOTE: full_name, email は個人情報保護のため明示的に除外
        department,
        role,
        grade,
        CASE
            WHEN tenure_years < 1.0 THEN '入社1年未満'
            WHEN tenure_years < 3.0 THEN '在籍1〜3年'
            WHEN tenure_years < 6.0 THEN '在籍3〜6年'
            ELSE '在籍6年以上'
        END AS tenure_band
    FROM raw_employees
),
aggregated_facts AS (
    SELECT
        sample_id,
        employee_id,
        quarter,
        COUNT(*) AS fact_count,
        STRING_AGG(
            '- [' || category || '] ' || fact_text,
            CHR(10)
            ORDER BY fact_id
        ) AS formatted_facts
    FROM raw_performance_facts
    GROUP BY sample_id, employee_id, quarter
),
joined_records AS (
    SELECT
        d.sample_id,
        e.department,
        e.role,
        e.grade,
        e.tenure_band,
        d.quarter,
        d.review_type,
        f.fact_count,
        (
            '【対象者情報】' || CHR(10)
            || '部署: ' || e.department || ' / 職種: ' || e.role
            || ' / 等級: ' || e.grade || ' / 在籍区分: ' || e.tenure_band || CHR(10)
            || '対象期間: ' || d.quarter || '（' ||
            CASE d.review_type
                WHEN 'quarterly_review' THEN '四半期評価'
                WHEN '1on1_feedback' THEN '1on1フィードバック'
                WHEN 'promotion_check' THEN '昇格・等級レビュー'
                WHEN 'onboarding_review' THEN 'オンボーディング振り返り'
                ELSE d.review_type
            END || '）' || CHR(10) || CHR(10)
            || '【今期の客観的事実】' || CHR(10)
            || f.formatted_facts || CHR(10) || CHR(10)
            || '【上長の下書き】' || CHR(10)
            || d.draft_text || CHR(10) || CHR(10)
            || '上記の客観的事実のみを根拠とし、SBIモデルに沿った公平かつ建設的な【評価コメント】と具体的な【ネクストアクション】を作成してください。'
        ) AS prompt,
        l.chosen,
        l.rejected,
        l.rejected_category,
        l.rejected_reason,
        LENGTH(l.chosen) AS chosen_len,
        LENGTH(l.rejected) AS rejected_len,
        ROUND(CAST(LENGTH(l.chosen) AS DOUBLE) / NULLIF(LENGTH(l.rejected), 0), 3) AS length_ratio
    FROM raw_manager_drafts AS d
    INNER JOIN masked_employees AS e
        ON d.employee_id = e.employee_id
    INNER JOIN aggregated_facts AS f
        ON d.sample_id = f.sample_id
    INNER JOIN raw_preference_labels AS l
        ON d.sample_id = l.sample_id
),
stratified AS (
    SELECT
        *,
        -- rejected_category ごとに決定論的ランダム順位を振って均等に分割
        ROW_NUMBER() OVER (
            PARTITION BY rejected_category
            ORDER BY MD5(sample_id || '_hr_seed_2026')
        ) AS cat_rank,
        COUNT(*) OVER (
            PARTITION BY rejected_category
        ) AS cat_total
    FROM joined_records
)
SELECT
    sample_id,
    CASE
        WHEN cat_rank <= FLOOR(cat_total * 0.80) THEN 'train'
        WHEN cat_rank <= FLOOR(cat_total * 0.90) THEN 'val'
        ELSE 'test'
    END AS split,
    department,
    role,
    grade,
    tenure_band,
    quarter,
    review_type,
    fact_count,
    prompt,
    chosen,
    rejected,
    rejected_category,
    rejected_reason,
    chosen_len,
    rejected_len,
    length_ratio
FROM stratified
ORDER BY split, rejected_category, sample_id;
