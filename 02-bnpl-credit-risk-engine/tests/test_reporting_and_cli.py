"""Tests for static HTML validation report, PNG exports, Streamlit removal, and CLI scorer."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from src.cli import main as cli_main
from src.reporting import DEFAULT_ASSETS_DIR, DEFAULT_HTML_REPORT_PATH, SAMPLE_APPLICANTS


def test_streamlit_layer_removed() -> None:
    assert not (PROJECT_DIR / "app.py").exists()
    assert not (PROJECT_DIR / ".streamlit").exists()
    reqs = (PROJECT_DIR / "requirements.txt").read_text(encoding="utf-8").lower()
    assert "streamlit" not in reqs


def test_html_report_and_static_pngs_generated() -> None:
    assert DEFAULT_HTML_REPORT_PATH.exists(), "Missing docs/02-bnpl-credit-risk-engine/index.html"
    html_text = DEFAULT_HTML_REPORT_PATH.read_text(encoding="utf-8")
    html_lower = html_text.lower()
    assert "plotly" in html_lower
    assert "#f0efea" in html_lower
    assert "ibm plex sans" in html_lower
    assert "ibm plex mono" in html_lower
    assert "Rupiah Profit Curve" in html_text
    assert "Calibration Reliability" in html_text
    assert "Subgroup Slice Audit" in html_text
    assert "approve" in html_lower
    assert "manual review" in html_lower
    assert "reject" in html_lower

    expected_pngs = (
        "profit_npl_curve.png",
        "calibration_discrimination.png",
        "slice_audit_and_shap.png",
        "applicant_dossiers_shap.png",
    )
    for fname in expected_pngs:
        fpath = DEFAULT_ASSETS_DIR / fname
        assert fpath.exists(), f"Missing PNG asset: {fpath}"
        raw_bytes = fpath.read_bytes()
        assert raw_bytes.startswith(b"\x89PNG\r\n\x1a\n")
        assert len(raw_bytes) > 20_000


def test_cli_single_applicant_presets(capsys) -> None:
    expected_verdicts = {
        "prime": "APPROVE",
        "borderline": "MANUAL REVIEW",
        "high-risk": "REJECT",
    }
    for preset, expected_verdict in expected_verdicts.items():
        rc = cli_main(["score", "--preset", preset, "--json"])
        assert rc == 0
        out = capsys.readouterr().out
        payload = json.loads(out)
        assert 0.0 <= payload["calibrated_pd"] <= 1.0
        assert payload["verdict"] == expected_verdict
        assert len(payload["ojk_reason_codes"]) == 6


def test_cli_batch_csv_and_parquet(tmp_path: Path, capsys) -> None:
    batch_df = pd.DataFrame(
        [
            SAMPLE_APPLICANTS["prime"],
            SAMPLE_APPLICANTS["borderline"],
            SAMPLE_APPLICANTS["high-risk"],
        ]
    )

    in_csv = tmp_path / "apps.csv"
    out_csv = tmp_path / "scored.csv"
    batch_df.to_csv(in_csv, index=False)

    rc_csv = cli_main(["batch", "--input", str(in_csv), "--output", str(out_csv), "--json"])
    assert rc_csv == 0
    stats_csv = json.loads(capsys.readouterr().out)
    assert stats_csv["rows_scored"] == 3
    assert stats_csv["approve_count"] == 1
    assert stats_csv["manual_review_count"] == 1
    assert stats_csv["reject_count"] == 1

    scored_csv = pd.read_csv(out_csv)
    assert len(scored_csv) == 3
    for col in ("calibrated_pd", "verdict", "expected_pnl_idr", "top_risk_driver", "top_reason_codes"):
        assert col in scored_csv.columns
    assert scored_csv["calibrated_pd"].between(0.0, 1.0).all()

    in_pq = tmp_path / "apps.parquet"
    out_pq = tmp_path / "scored.parquet"
    batch_df.to_parquet(in_pq, index=False)
    rc_pq = cli_main(["batch", "--input", str(in_pq), "--output", str(out_pq)])
    assert rc_pq == 0
    _ = capsys.readouterr()
    scored_pq = pd.read_parquet(out_pq)
    assert len(scored_pq) == 3
    assert list(scored_pq["verdict"]) == ["APPROVE", "MANUAL REVIEW", "REJECT"]
