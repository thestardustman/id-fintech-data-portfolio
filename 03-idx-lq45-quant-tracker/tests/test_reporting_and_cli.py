"""Tests for HTML tearsheet, high-DPI PNG assets, and CLI backtest/inspect commands."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest

PROJECT_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = PROJECT_DIR.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from src import cli

HTML_PATH = REPO_ROOT / "docs" / "03-idx-lq45-quant-tracker" / "index.html"
ASSETS_DIR = PROJECT_DIR / "assets"
SUMMARY_PATH = PROJECT_DIR / "data" / "backtest_summary.json"
DB_PATH = PROJECT_DIR / "data" / "idx_lq45_quant.duckdb"

EXPECTED_PNGS = (
    "wealth_drawdown_curves.png",
    "factor_quintiles_spread.png",
    "rolling_risk_and_regimes.png",
    "sector_attribution_and_cost_sensitivity.png",
)

BANNED_AI_FILLER = ("seamless", "leverage", "cutting-edge", "delve", "holistic", "empower")


def test_html_tearsheet_and_static_png_exports() -> None:
    assert DB_PATH.exists(), "DuckDB warehouse missing; run `python -m src.pipeline` first."
    assert SUMMARY_PATH.exists(), "backtest_summary.json missing; run `python -m src.pipeline` first."
    assert HTML_PATH.exists(), "HTML tearsheet missing at docs/03-idx-lq45-quant-tracker/index.html"

    html_text = HTML_PATH.read_text(encoding="utf-8")
    assert "cdn.plot.ly/plotly" in html_text
    assert "IBM Plex Sans" in html_text
    assert "IBM Plex Mono" in html_text
    assert "#F0EFEA" in html_text
    assert "LQ45 Benchmark" in html_text

    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    net_cagr_str = f"{summary['flagship_composite']['net_metrics']['annualized_return'] * 100:.2f}%"
    assert net_cagr_str in html_text

    lowered = html_text.lower()
    for word in BANNED_AI_FILLER:
        assert word not in lowered, f"Banned filler word '{word}' found in HTML tearsheet."

    for png_name in EXPECTED_PNGS:
        p = ASSETS_DIR / png_name
        assert p.exists(), f"Missing PNG figure: {p}"
        raw = p.read_bytes()
        assert raw[:8] == b"\x89PNG\r\n\x1a\n"
        assert len(raw) > 25_000


def test_cli_backtest_and_inspect_commands(capsys: pytest.CaptureFixture[str]) -> None:
    rc_bt = cli.main(
        [
            "backtest",
            "--factor",
            "composite",
            "--mode",
            "tilted",
            "--rebalance",
            "monthly",
            "--cost-bps",
            "25",
            "--db",
            str(DB_PATH),
            "--json",
        ]
    )
    assert rc_bt == 0
    bt_out = json.loads(capsys.readouterr().out)
    assert bt_out["config"]["factor"] == "composite"
    assert bt_out["net_metrics"]["trading_days"] > 900
    assert bt_out["gross_metrics"]["annualized_return"] > bt_out["net_metrics"]["annualized_return"]

    rc_topk = cli.main(
        [
            "backtest",
            "--factor",
            "momentum",
            "--mode",
            "top-k",
            "--top-k",
            "12",
            "--rebalance",
            "quarterly",
            "--cost-bps",
            "15",
            "--db",
            str(DB_PATH),
            "--json",
        ]
    )
    assert rc_topk == 0
    topk_out = json.loads(capsys.readouterr().out)
    assert topk_out["config"]["top_k"] == 12
    assert topk_out["config"]["rebalance"] == "quarterly"

    rc_ins = cli.main(
        [
            "inspect",
            "--factor",
            "composite",
            "--n-holdings",
            "6",
            "--db",
            str(DB_PATH),
            "--json",
        ]
    )
    assert rc_ins == 0
    ins_out = json.loads(capsys.readouterr().out)
    assert len(ins_out["top_holdings"]) == 6
    assert len(ins_out["sector_attribution"]) == 6
    assert ins_out["effective_n"] > 1.0
