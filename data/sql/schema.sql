-- HR データウェアハウス（DuckDB / BigQuery 互換分析用 SQL スキーマ）
-- 上流の業務テーブルと、下流の AI 学習・データフライホイール用テーブルを分離管理する

CREATE OR REPLACE TABLE raw_employees (
    employee_id VARCHAR PRIMARY KEY,
    full_name VARCHAR NOT NULL,       -- PII: 下流ビューで必ずマスキング
    email VARCHAR NOT NULL,           -- PII: 下流ビューで必ずマスキング
    department VARCHAR NOT NULL,
    role VARCHAR NOT NULL,
    grade VARCHAR NOT NULL,
    tenure_years DOUBLE NOT NULL
);

CREATE OR REPLACE TABLE raw_performance_facts (
    fact_id INTEGER PRIMARY KEY,
    sample_id VARCHAR NOT NULL,
    employee_id VARCHAR NOT NULL,
    quarter VARCHAR NOT NULL,
    category VARCHAR NOT NULL,
    fact_text VARCHAR NOT NULL
);

CREATE OR REPLACE TABLE raw_manager_drafts (
    sample_id VARCHAR PRIMARY KEY,
    employee_id VARCHAR NOT NULL,
    quarter VARCHAR NOT NULL,
    review_type VARCHAR NOT NULL,
    draft_text VARCHAR NOT NULL
);

CREATE OR REPLACE TABLE raw_preference_labels (
    sample_id VARCHAR PRIMARY KEY,
    chosen VARCHAR NOT NULL,
    rejected VARCHAR NOT NULL,
    rejected_category VARCHAR NOT NULL,
    rejected_reason VARCHAR NOT NULL
);

-- Phase 5 データフライホイール用テーブル:
-- 管理職が UI 上で AI 生成ドラフトを修正・確定した差分を自動蓄積する
CREATE TABLE IF NOT EXISTS feedback_flywheel_logs (
    log_id VARCHAR PRIMARY KEY,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    department VARCHAR NOT NULL,
    role VARCHAR NOT NULL,
    grade VARCHAR NOT NULL,
    prompt_text VARCHAR NOT NULL,
    ai_draft_rejected VARCHAR NOT NULL,
    manager_final_chosen VARCHAR NOT NULL,
    edit_distance_ratio DOUBLE NOT NULL,
    model_version VARCHAR NOT NULL,
    eligible_for_dpo BOOLEAN NOT NULL
);
