"""Pydantic v2 and Pandera data contracts for IDX LQ45 market data, factor signals, and backtest outputs."""

from __future__ import annotations

from datetime import date
import math
from typing import Any, Dict, Iterable, List, Literal, Optional, Type

import numpy as np
import pandas as pd
import pandera.pandas as pa
from pandera.errors import SchemaError, SchemaErrors
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

SECTORS = (
    "Financials & Big Banks",
    "Consumer & Retail",
    "Telco & Digital",
    "Energy & Commodities",
    "Industrials & Basic Materials",
    "Infrastructure & Property",
)

LIQUIDITY_TIERS = (
    "Tier-1 Blue Chip",
    "Tier-2 Core Liquid",
    "Tier-3 Mid Liquid",
)

MARKET_REGIMES = (
    "Post-Pandemic Recovery",
    "BI Rate Hike & Commodity Boom",
    "Election & IDR Volatility",
    "Rate-Cut Rotation & Consolidation",
)

FACTORS = ("composite", "momentum", "low_vol", "liquidity")
REBALANCE_CADENCES = ("weekly", "monthly", "quarterly")
PORTFOLIO_MODES = ("tilted", "top-k", "quintile-long", "long-short")
MIN_ADTV_IDR = 5_000_000_000.0


class ContractValidationError(ValueError):
    """Raised when a DataFrame or output summary violates a data contract boundary."""


class SecurityMetadataContract(BaseModel):
    model_config = ConfigDict(extra="ignore")

    ticker: str = Field(pattern=r"^[A-Z]{4}$")
    company_name: str = Field(min_length=2)
    sector: Literal[
        "Financials & Big Banks",
        "Consumer & Retail",
        "Telco & Digital",
        "Energy & Commodities",
        "Industrials & Basic Materials",
        "Infrastructure & Property",
    ]
    liquidity_tier: Literal["Tier-1 Blue Chip", "Tier-2 Core Liquid", "Tier-3 Mid Liquid"]
    shares_outstanding: float = Field(gt=0.0)
    free_float_pct: float = Field(gt=0.0, le=1.0)
    base_cap_weight_hint: float = Field(ge=0.0, le=1.0)


class DailyPriceContract(BaseModel):
    model_config = ConfigDict(extra="ignore")

    trade_date: date
    ticker: str = Field(pattern=r"^[A-Z]{4}$")
    open_idr: float = Field(gt=0.0)
    high_idr: float = Field(gt=0.0)
    low_idr: float = Field(gt=0.0)
    close_idr: float = Field(gt=0.0)
    volume_shares: float = Field(ge=0.0)
    turnover_idr: float = Field(ge=0.0)
    free_float_mcap_idr: float = Field(gt=0.0)
    daily_return: Optional[float] = None

    @model_validator(mode="after")
    def _check_ohlc(self) -> "DailyPriceContract":
        if self.high_idr < self.low_idr:
            raise ValueError("high_idr must be >= low_idr")
        if not (self.low_idr <= self.close_idr <= self.high_idr):
            raise ValueError("close_idr must fall within [low_idr, high_idr]")
        if self.daily_return is not None and not math.isfinite(self.daily_return):
            raise ValueError("daily_return must be finite when present")
        return self


class BenchmarkContract(BaseModel):
    model_config = ConfigDict(extra="ignore")

    trade_date: date
    benchmark_level: float = Field(gt=0.0)
    benchmark_return: Optional[float] = None
    market_regime: Literal[
        "Post-Pandemic Recovery",
        "BI Rate Hike & Commodity Boom",
        "Election & IDR Volatility",
        "Rate-Cut Rotation & Consolidation",
    ]

    @field_validator("benchmark_return")
    @classmethod
    def _check_finite_ret(cls, v: Optional[float]) -> Optional[float]:
        if v is not None and not math.isfinite(v):
            raise ValueError("benchmark_return must be finite")
        return v


class FactorMartContract(BaseModel):
    model_config = ConfigDict(extra="ignore")

    trade_date: date
    ticker: str = Field(pattern=r"^[A-Z]{4}$")
    sector: Literal[
        "Financials & Big Banks",
        "Consumer & Retail",
        "Telco & Digital",
        "Energy & Commodities",
        "Industrials & Basic Materials",
        "Infrastructure & Property",
    ]
    liquidity_tier: Literal["Tier-1 Blue Chip", "Tier-2 Core Liquid", "Tier-3 Mid Liquid"]
    market_regime: Literal[
        "Post-Pandemic Recovery",
        "BI Rate Hike & Commodity Boom",
        "Election & IDR Volatility",
        "Rate-Cut Rotation & Consolidation",
    ]
    close_idr: float = Field(gt=0.0)
    daily_return: float
    benchmark_return: float
    lag_free_float_mcap_idr: float = Field(gt=0.0)
    adtv_20d_idr_lag: float = Field(ge=MIN_ADTV_IDR)
    vol_60d_lag: float = Field(gt=0.0)
    downside_dev_60d_lag: float = Field(ge=0.0)
    raw_mom_12_1: float
    raw_low_vol: float
    raw_liquidity: float
    z_momentum: float = Field(ge=-3.0, le=3.0)
    z_low_vol: float = Field(ge=-3.0, le=3.0)
    z_liquidity: float = Field(ge=-3.0, le=3.0)
    z_composite: float = Field(ge=-3.0, le=3.0)
    q_momentum: Literal[1, 2, 3, 4, 5]
    q_low_vol: Literal[1, 2, 3, 4, 5]
    q_liquidity: Literal[1, 2, 3, 4, 5]
    q_composite: Literal[1, 2, 3, 4, 5]
    is_week_start: Literal[0, 1]
    is_month_start: Literal[0, 1]
    is_quarter_start: Literal[0, 1]


class BacktestSummaryContract(BaseModel):
    model_config = ConfigDict(extra="ignore")

    factor: Literal["composite", "momentum", "low_vol", "liquidity"]
    mode: Literal["tilted", "top-k", "quintile-long", "long-short"]
    rebalance: Literal["weekly", "monthly", "quarterly"]
    cost_bps: float = Field(ge=0.0, le=500.0)
    trading_days: int = Field(ge=1)
    total_return: float
    annualized_return: float
    annualized_volatility: float = Field(gt=0.0)
    sharpe_ratio: float
    sortino_ratio: float
    calmar_ratio: float
    max_drawdown: float = Field(le=0.0, ge=-1.0)
    max_drawdown_duration_days: int = Field(ge=0)
    tracking_error: float = Field(ge=0.0)
    information_ratio: float
    annualized_turnover: float = Field(ge=0.0)
    annualized_cost_drag_bps: float = Field(ge=0.0)
    cumulative_cost_idr: float = Field(ge=0.0)
    final_nav_idr: float = Field(gt=0.0)

    @model_validator(mode="after")
    def _check_finite(self) -> "BacktestSummaryContract":
        numeric_fields = (
            self.total_return,
            self.annualized_return,
            self.annualized_volatility,
            self.sharpe_ratio,
            self.sortino_ratio,
            self.calmar_ratio,
            self.max_drawdown,
            self.tracking_error,
            self.information_ratio,
            self.annualized_turnover,
            self.annualized_cost_drag_bps,
            self.cumulative_cost_idr,
            self.final_nav_idr,
        )
        if not all(math.isfinite(x) for x in numeric_fields):
            raise ValueError("All summary performance metrics must be finite.")
        return self


METADATA_PANDERA_SCHEMA = pa.DataFrameSchema(
    {
        "ticker": pa.Column(str, pa.Check.str_matches(r"^[A-Z]{4}$"), unique=True, coerce=True),
        "company_name": pa.Column(str, pa.Check.str_length(min_value=2), coerce=True),
        "sector": pa.Column(str, pa.Check.isin(SECTORS), coerce=True),
        "liquidity_tier": pa.Column(str, pa.Check.isin(LIQUIDITY_TIERS), coerce=True),
        "shares_outstanding": pa.Column(float, pa.Check.gt(0.0), coerce=True),
        "free_float_pct": pa.Column(float, pa.Check.in_range(0.0001, 1.0), coerce=True),
        "base_cap_weight_hint": pa.Column(float, pa.Check.in_range(0.0, 1.0), coerce=True),
    },
    strict=False,
)

PRICES_PANDERA_SCHEMA = pa.DataFrameSchema(
    {
        "ticker": pa.Column(str, pa.Check.str_matches(r"^[A-Z]{4}$"), coerce=True),
        "open_idr": pa.Column(float, pa.Check.gt(0.0), coerce=True),
        "high_idr": pa.Column(float, pa.Check.gt(0.0), coerce=True),
        "low_idr": pa.Column(float, pa.Check.gt(0.0), coerce=True),
        "close_idr": pa.Column(float, pa.Check.gt(0.0), coerce=True),
        "volume_shares": pa.Column(float, pa.Check.ge(0.0), coerce=True),
        "turnover_idr": pa.Column(float, pa.Check.ge(0.0), coerce=True),
        "free_float_mcap_idr": pa.Column(float, pa.Check.gt(0.0), coerce=True),
    },
    strict=False,
)

BENCHMARK_PANDERA_SCHEMA = pa.DataFrameSchema(
    {
        "benchmark_level": pa.Column(float, pa.Check.gt(0.0), coerce=True),
        "market_regime": pa.Column(str, pa.Check.isin(MARKET_REGIMES), coerce=True),
    },
    strict=False,
)

FACTOR_MART_PANDERA_SCHEMA = pa.DataFrameSchema(
    {
        "ticker": pa.Column(str, pa.Check.str_matches(r"^[A-Z]{4}$"), coerce=True),
        "sector": pa.Column(str, pa.Check.isin(SECTORS), coerce=True),
        "liquidity_tier": pa.Column(str, pa.Check.isin(LIQUIDITY_TIERS), coerce=True),
        "market_regime": pa.Column(str, pa.Check.isin(MARKET_REGIMES), coerce=True),
        "close_idr": pa.Column(float, pa.Check.gt(0.0), coerce=True),
        "lag_free_float_mcap_idr": pa.Column(float, pa.Check.gt(0.0), coerce=True),
        "adtv_20d_idr_lag": pa.Column(float, pa.Check.ge(MIN_ADTV_IDR), coerce=True),
        "vol_60d_lag": pa.Column(float, pa.Check.gt(0.0), coerce=True),
        "downside_dev_60d_lag": pa.Column(float, pa.Check.ge(0.0), coerce=True),
        "z_momentum": pa.Column(float, pa.Check.in_range(-3.0, 3.0), coerce=True),
        "z_low_vol": pa.Column(float, pa.Check.in_range(-3.0, 3.0), coerce=True),
        "z_liquidity": pa.Column(float, pa.Check.in_range(-3.0, 3.0), coerce=True),
        "z_composite": pa.Column(float, pa.Check.in_range(-3.0, 3.0), coerce=True),
        "q_momentum": pa.Column(int, pa.Check.isin([1, 2, 3, 4, 5]), coerce=True),
        "q_low_vol": pa.Column(int, pa.Check.isin([1, 2, 3, 4, 5]), coerce=True),
        "q_liquidity": pa.Column(int, pa.Check.isin([1, 2, 3, 4, 5]), coerce=True),
        "q_composite": pa.Column(int, pa.Check.isin([1, 2, 3, 4, 5]), coerce=True),
        "is_week_start": pa.Column(int, pa.Check.isin([0, 1]), coerce=True),
        "is_month_start": pa.Column(int, pa.Check.isin([0, 1]), coerce=True),
        "is_quarter_start": pa.Column(int, pa.Check.isin([0, 1]), coerce=True),
    },
    strict=False,
)

BACKTEST_DAILY_PANDERA_SCHEMA = pa.DataFrameSchema(
    {
        "gross_return": pa.Column(float, nullable=False, coerce=True),
        "net_return": pa.Column(float, nullable=False, coerce=True),
        "benchmark_return": pa.Column(float, nullable=False, coerce=True),
        "one_way_turnover": pa.Column(float, pa.Check.ge(0.0), coerce=True),
        "cost_drag": pa.Column(float, pa.Check.ge(0.0), coerce=True),
        "wealth_gross": pa.Column(float, pa.Check.gt(0.0), coerce=True),
        "wealth_net": pa.Column(float, pa.Check.gt(0.0), coerce=True),
        "wealth_benchmark": pa.Column(float, pa.Check.gt(0.0), coerce=True),
        "drawdown_net": pa.Column(float, pa.Check.in_range(-1.0, 0.0), coerce=True),
        "drawdown_benchmark": pa.Column(float, pa.Check.in_range(-1.0, 0.0), coerce=True),
        "is_rebalance": pa.Column(int, pa.Check.isin([0, 1]), coerce=True),
    },
    strict=False,
)


def _check_required_columns(df: pd.DataFrame, required: Iterable[str], name: str) -> None:
    if df.empty:
        raise ContractValidationError(f"{name}: DataFrame is empty.")
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ContractValidationError(f"{name}: missing required columns {missing}.")


def _collect_failures(checks: Dict[str, pd.Series]) -> List[str]:
    errors: List[str] = []
    for label, ok_mask in checks.items():
        bad_count = int((~ok_mask.fillna(False)).sum())
        if bad_count > 0:
            errors.append(f"{label} ({bad_count} violating rows)")
    return errors


def _run_pandera(df: pd.DataFrame, schema: pa.DataFrameSchema, name: str) -> None:
    try:
        schema.validate(df, lazy=True)
    except (SchemaError, SchemaErrors) as exc:
        raise ContractValidationError(f"{name} Pandera schema failed: {exc}") from exc


def _validate_sample_with_pydantic(
    df: pd.DataFrame,
    model_cls: Type[BaseModel],
    name: str,
    sample_size: int = 100,
) -> None:
    sample_df = df.head(sample_size).copy()
    records = sample_df.to_dict(orient="records")
    for idx, rec in enumerate(records):
        clean_rec = {
            k: (None if (isinstance(v, float) and math.isnan(v)) or v is pd.NA else v)
            for k, v in rec.items()
        }
        try:
            model_cls.model_validate(clean_rec)
        except ValidationError as exc:
            raise ContractValidationError(f"{name}: Pydantic error at row {idx}: {exc}") from exc


def validate_clean_metadata(df: pd.DataFrame) -> pd.DataFrame:
    """Validate stg_security_metadata against SecurityMetadataContract."""
    required = list(SecurityMetadataContract.model_fields.keys())
    _check_required_columns(df, required, "stg_security_metadata")

    checks = {
        "ticker pattern": df["ticker"].astype(str).str.match(r"^[A-Z]{4}$"),
        "ticker unique": ~df["ticker"].duplicated(keep=False),
        "sector enum": df["sector"].isin(SECTORS),
        "liquidity_tier enum": df["liquidity_tier"].isin(LIQUIDITY_TIERS),
        "shares_outstanding > 0": df["shares_outstanding"] > 0.0,
        "free_float_pct in (0, 1]": (df["free_float_pct"] > 0.0) & (df["free_float_pct"] <= 1.0),
        "base_cap_weight_hint in [0, 1]": df["base_cap_weight_hint"].between(0.0, 1.0),
    }
    errors = _collect_failures(checks)
    if errors:
        raise ContractValidationError(f"stg_security_metadata contract failed: {'; '.join(errors)}")

    _run_pandera(df, METADATA_PANDERA_SCHEMA, "stg_security_metadata")
    _validate_sample_with_pydantic(df, SecurityMetadataContract, "stg_security_metadata")
    return df


def validate_clean_prices(df: pd.DataFrame) -> pd.DataFrame:
    """Validate stg_daily_prices against DailyPriceContract."""
    required = list(DailyPriceContract.model_fields.keys())
    _check_required_columns(df, required, "stg_daily_prices")

    non_null_ret = df["daily_return"].dropna()
    ret_finite_ok = pd.Series(
        np.isfinite(non_null_ret.to_numpy(dtype=float)),
        index=non_null_ret.index,
    )
    ret_check = pd.Series(True, index=df.index)
    ret_check.loc[non_null_ret.index] = ret_finite_ok

    checks = {
        "trade_date non-null": df["trade_date"].notna(),
        "ticker pattern": df["ticker"].astype(str).str.match(r"^[A-Z]{4}$"),
        "(trade_date, ticker) unique": ~df.duplicated(subset=["trade_date", "ticker"], keep=False),
        "open_idr > 0": df["open_idr"] > 0.0,
        "low_idr > 0": df["low_idr"] > 0.0,
        "high_idr >= low_idr": df["high_idr"] >= df["low_idr"],
        "close_idr in [low_idr, high_idr]": (df["close_idr"] >= df["low_idr"]) & (df["close_idr"] <= df["high_idr"]),
        "volume_shares >= 0": df["volume_shares"] >= 0.0,
        "turnover_idr >= 0": df["turnover_idr"] >= 0.0,
        "free_float_mcap_idr > 0": df["free_float_mcap_idr"] > 0.0,
        "daily_return finite when present": ret_check,
    }
    errors = _collect_failures(checks)
    if errors:
        raise ContractValidationError(f"stg_daily_prices contract failed: {'; '.join(errors)}")

    _run_pandera(df, PRICES_PANDERA_SCHEMA, "stg_daily_prices")
    _validate_sample_with_pydantic(df, DailyPriceContract, "stg_daily_prices")
    return df


def validate_clean_benchmark(df: pd.DataFrame) -> pd.DataFrame:
    """Validate stg_benchmark against BenchmarkContract."""
    required = list(BenchmarkContract.model_fields.keys())
    _check_required_columns(df, required, "stg_benchmark")

    non_null_ret = df["benchmark_return"].dropna()
    ret_check = pd.Series(True, index=df.index)
    ret_check.loc[non_null_ret.index] = np.isfinite(non_null_ret.to_numpy(dtype=float))

    checks = {
        "trade_date non-null & unique": df["trade_date"].notna() & ~df["trade_date"].duplicated(keep=False),
        "benchmark_level > 0": df["benchmark_level"] > 0.0,
        "market_regime enum": df["market_regime"].isin(MARKET_REGIMES),
        "benchmark_return finite when present": ret_check,
    }
    errors = _collect_failures(checks)
    if errors:
        raise ContractValidationError(f"stg_benchmark contract failed: {'; '.join(errors)}")

    _run_pandera(df, BENCHMARK_PANDERA_SCHEMA, "stg_benchmark")
    _validate_sample_with_pydantic(df, BenchmarkContract, "stg_benchmark")
    return df


def validate_factor_mart(df: pd.DataFrame) -> pd.DataFrame:
    """Validate mart_factor_panel against FactorMartContract."""
    required = list(FactorMartContract.model_fields.keys())
    _check_required_columns(df, required, "mart_factor_panel")

    null_counts = df[required].isna().sum()
    null_cols = [col for col, cnt in null_counts.items() if cnt > 0]
    if null_cols:
        raise ContractValidationError(f"mart_factor_panel contract failed: nulls in {null_cols}")

    finite_cols = (
        "daily_return",
        "benchmark_return",
        "raw_mom_12_1",
        "raw_low_vol",
        "raw_liquidity",
        "z_momentum",
        "z_low_vol",
        "z_liquidity",
        "z_composite",
    )
    finite_mask = np.ones(len(df), dtype=bool)
    for col in finite_cols:
        finite_mask &= np.isfinite(df[col].to_numpy(dtype=float))

    checks = {
        "(trade_date, ticker) unique": ~df.duplicated(subset=["trade_date", "ticker"], keep=False),
        "sector enum": df["sector"].isin(SECTORS),
        "liquidity_tier enum": df["liquidity_tier"].isin(LIQUIDITY_TIERS),
        "market_regime enum": df["market_regime"].isin(MARKET_REGIMES),
        "adtv_20d_idr_lag >= 5B": df["adtv_20d_idr_lag"] >= MIN_ADTV_IDR,
        "vol_60d_lag > 0": df["vol_60d_lag"] > 0.0,
        "downside_dev_60d_lag >= 0": df["downside_dev_60d_lag"] >= 0.0,
        "z_scores in [-3, 3]": (
            df["z_momentum"].between(-3.0, 3.0)
            & df["z_low_vol"].between(-3.0, 3.0)
            & df["z_liquidity"].between(-3.0, 3.0)
            & df["z_composite"].between(-3.0, 3.0)
        ),
        "quintiles in {1..5}": (
            df["q_momentum"].isin([1, 2, 3, 4, 5])
            & df["q_low_vol"].isin([1, 2, 3, 4, 5])
            & df["q_liquidity"].isin([1, 2, 3, 4, 5])
            & df["q_composite"].isin([1, 2, 3, 4, 5])
        ),
        "rebalance flags binary": (
            df["is_week_start"].isin([0, 1])
            & df["is_month_start"].isin([0, 1])
            & df["is_quarter_start"].isin([0, 1])
        ),
        "finite numeric factor signals": pd.Series(finite_mask, index=df.index),
    }
    errors = _collect_failures(checks)
    if errors:
        raise ContractValidationError(f"mart_factor_panel contract failed: {'; '.join(errors)}")

    _run_pandera(df, FACTOR_MART_PANDERA_SCHEMA, "mart_factor_panel")
    _validate_sample_with_pydantic(df, FactorMartContract, "mart_factor_panel")
    return df


def validate_backtest_output(daily_df: pd.DataFrame, summary_dict: Dict[str, Any]) -> None:
    """Validate daily portfolio return series and summary metrics against Backtest contracts."""
    required_daily = (
        "trade_date",
        "gross_return",
        "net_return",
        "benchmark_return",
        "one_way_turnover",
        "cost_drag",
        "wealth_gross",
        "wealth_net",
        "wealth_benchmark",
        "drawdown_net",
        "drawdown_benchmark",
        "is_rebalance",
    )
    _check_required_columns(daily_df, required_daily, "backtest_daily")

    dates = pd.to_datetime(daily_df["trade_date"])
    checks = {
        "trade_date unique": ~dates.duplicated(keep=False),
        "trade_date strictly increasing": pd.Series(
            dates.is_monotonic_increasing,
            index=daily_df.index,
        ),
        "finite returns": pd.Series(
            np.isfinite(daily_df["gross_return"].to_numpy(dtype=float))
            & np.isfinite(daily_df["net_return"].to_numpy(dtype=float))
            & np.isfinite(daily_df["benchmark_return"].to_numpy(dtype=float)),
            index=daily_df.index,
        ),
        "one_way_turnover >= 0": daily_df["one_way_turnover"] >= 0.0,
        "cost_drag >= 0": daily_df["cost_drag"] >= 0.0,
        "wealth > 0": (daily_df["wealth_gross"] > 0.0) & (daily_df["wealth_net"] > 0.0) & (daily_df["wealth_benchmark"] > 0.0),
        "drawdowns in [-1, 0]": daily_df["drawdown_net"].between(-1.0, 0.0) & daily_df["drawdown_benchmark"].between(-1.0, 0.0),
    }
    errors = _collect_failures(checks)
    if errors:
        raise ContractValidationError(f"backtest_daily contract failed: {'; '.join(errors)}")

    _run_pandera(daily_df, BACKTEST_DAILY_PANDERA_SCHEMA, "backtest_daily")

    try:
        BacktestSummaryContract.model_validate(summary_dict)
    except ValidationError as exc:
        raise ContractValidationError(f"backtest_summary Pydantic validation failed: {exc}") from exc
