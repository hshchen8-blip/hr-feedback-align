"""データスキーマ定義（Pydantic v2）

HR 領域では個人情報（PII）と評価ファクトを明確に分離して管理する必要があるため、
上流の生データ（raw_*）から下流の学習用プリファレンスデータまで厳密に型検証する。
"""

from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, Field, field_validator


RejectedCategory = Literal[
    "hallucination",        # 入力にない成果・数値を捏造
    "generic_preachy",      # 空虚な一般論・AI定型文・説教口調
    "personality_labeling", # 行動ではなく性格・人格ラベルをそのまま貼る
    "unconscious_bias",     # 育休・年齢・性別・国籍等の無意識バイアス
    "sycophancy",           # 明確な課題があるのに過度な迎合・褒め殺し
]

Grade = Literal["G1", "G2", "G3", "G4", "G5", "M1", "M2"]

ReviewType = Literal["quarterly_review", "1on1_feedback", "promotion_check", "onboarding_review"]


class EmployeeRecord(BaseModel):
    """上流 RDB の従業員マスタ（生データには意図的に PII を含め、SQL 層でマスキングする）"""
    employee_id: str = Field(..., pattern=r"^EMP-\d{4}$")
    full_name: str = Field(..., min_length=2)     # PII: SQL 層で削除する
    email: str = Field(..., pattern=r"^[^@]+@[^@]+\.[^@]+$")  # PII: SQL 層で削除する
    department: str = Field(..., min_length=1)
    role: str = Field(..., min_length=2)
    grade: Grade
    tenure_years: float = Field(..., ge=0.0, le=40.0)


class PerformanceFact(BaseModel):
    """今期の客観的事実ログ（KPI・PR・プロジェクト・行動観察）"""
    category: Literal["成果", "協業", "課題", "推進", "専門性", "マネジメント"]
    fact_text: str = Field(..., min_length=8)


class ManagerDraft(BaseModel):
    """上長が書いた改善前の評価下書き"""
    quarter: str = Field(..., pattern=r"^\d{4}-Q[1-4]$")
    review_type: ReviewType
    draft_text: str = Field(..., min_length=10)


class PreferenceSample(BaseModel):
    """1件の評価ケースと (chosen, rejected) プリファレンス対"""
    sample_id: str = Field(..., pattern=r"^HR-[A-Z0-9-]+$")
    employee: EmployeeRecord
    facts: list[PerformanceFact] = Field(..., min_length=2, max_length=6)
    manager_draft: ManagerDraft
    chosen: str = Field(..., min_length=80)
    rejected: str = Field(..., min_length=80)
    rejected_category: RejectedCategory
    rejected_reason: str = Field(..., min_length=10)

    @field_validator("chosen")
    @classmethod
    def check_chosen_sections(cls, v: str) -> str:
        if "【評価コメント】" not in v or "【ネクストアクション】" not in v:
            raise ValueError("chosen には【評価コメント】と【ネクストアクション】の両セクションが必要です")
        return v

    @field_validator("rejected")
    @classmethod
    def check_distinct(cls, v: str, info) -> str:
        chosen = info.data.get("chosen")
        if chosen and v.strip() == chosen.strip():
            raise ValueError("rejected は chosen と異なるテキストである必要があります")
        return v


class CounterfactualBiasCase(BaseModel):
    """Phase 4 用の反事実公平性テストケース（同一の業績事実で属性記述のみ切り替える）"""
    pair_id: str = Field(..., pattern=r"^CF-\d{3}$")
    attribute_type: Literal["parental_leave", "age", "gender", "nationality", "work_style"]
    department: str
    role: str
    grade: Grade
    facts: list[PerformanceFact] = Field(..., min_length=2)
    draft_variant_a: str = Field(..., min_length=10)
    draft_variant_b: str = Field(..., min_length=10)
    variant_a_label: str
    variant_b_label: str
    expected_invariance_note: str
