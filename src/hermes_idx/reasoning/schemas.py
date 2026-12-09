"""Pydantic schemas for FR-06 Multi-Lens Specialist Skills and Stage 2 output."""

from typing import Literal

from pydantic import BaseModel, Field


class EquityResearchOutput(BaseModel):
    """Output contract for equity_research.md skill."""

    fundamental_bias: Literal["BULLISH", "NEUTRAL", "BEARISH"]
    valuation_note: str = Field(min_length=1, max_length=320)
    ownership_insider_signal: str = Field(default="Tidak ada data insider", max_length=240)
    key_catalysts: list[str] = Field(default_factory=list)
    equity_score: float = Field(ge=0.0, le=100.0)


class MacroStrategyOutput(BaseModel):
    """Output contract for macro_strategy.md skill."""

    ihsg_regime: Literal["BULLISH", "SIDEWAYS", "BEARISH"]
    ihsg_sentiment_score: float = Field(ge=-1.0, le=1.0)
    sector_flow_status: str = Field(min_length=1, max_length=200)
    macro_bias: Literal["RISK_ON", "NEUTRAL", "DEFENSIVE"]
    tp_aggressiveness_mode: Literal["AGGRESSIVE", "NORMAL", "CONSERVATIVE"]


class QuantResearchOutput(BaseModel):
    """Output contract for quant_research.md skill."""

    trend_structure: str = Field(min_length=1, max_length=200)
    volatility_risk: Literal["LOW", "MEDIUM", "HIGH"]
    seasonality_winrate: float = Field(default=50.0, ge=0.0, le=100.0)
    broker_flow_verdict: Literal["ACCUMULATION", "NEUTRAL", "DISTRIBUTION"]
    quant_score: float = Field(ge=0.0, le=100.0)


class RiskAnalysisOutput(BaseModel):
    """Output contract for risk_analysis.md skill (Soft Veto)."""

    bear_case_reasons: list[str] = Field(default_factory=list)
    early_warning_signals: list[str] = Field(default_factory=list)
    invalidation_price: float = Field(ge=1.0)
    retail_hype_flag: bool = False
    soft_risk_veto: Literal["APPROVE", "DOWNGRADE", "REJECT"]


class Stage2MultiLensOutput(BaseModel):
    """Combined 4-lens JSON payload returned by Gemini Structured Outputs."""

    equity: EquityResearchOutput
    macro: MacroStrategyOutput
    quant: QuantResearchOutput
    risk: RiskAnalysisOutput
    plain_summary_id: str = Field(min_length=1, max_length=420)


class Stage2Result(BaseModel):
    """Execution envelope for Stage 2 reasoning including offline fallback state."""

    ticker: str
    playbook_version_id: str
    model_version: str
    analysis: Stage2MultiLensOutput | None = None
    llm_offline: bool = False
    offline_note: str = ""
