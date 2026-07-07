"""Tests for the engine validation-report generator (scripts/generate_validation_report.py)."""
import math
import os
import shutil
import tempfile
from pathlib import Path
import pytest

from scripts.generate_validation_report import black_scholes, render_markdown, run_validation


class TestAnalyticBSM:
    def test_matches_known_reference(self):
        result = black_scholes(100.0, 100.0, 1.0, 0.2, 0.1, 0.0, is_call=True)
        assert result["price"] == pytest.approx(13.26967658, abs=1e-6)

    def test_put_call_parity(self):
        s, k, t, sigma, r, q = 100.0, 110.0, 1.0, 0.5, 0.1, 0.0
        call = black_scholes(s, k, t, sigma, r, q, is_call=True)["price"]
        put = black_scholes(s, k, t, sigma, r, q, is_call=False)["price"]
        assert call - put == pytest.approx(s * math.exp(-q * t) - k * math.exp(-r * t), abs=1e-9)


class TestReportGeneration:
    # Class attributes to hold shared data
    artifacts_dir: Path = None

    # FIX: Use @classmethod to clean up warnings and capture the folder tracking path securely
    @pytest.fixture(scope="class", autouse=True)
    @classmethod
    def report(cls):
        # 1. Store the directory globally on the class so tests can look into it
        cls.artifacts_dir = Path(tempfile.mkdtemp(prefix="grail_val_"))
        
        old_val_out = os.environ.get("VALIDATION_OUT")
        os.environ["VALIDATION_OUT"] = str(cls.artifacts_dir)
        
        try:
            yield run_validation(quick=True)
        finally:
            if old_val_out is not None:
                os.environ["VALIDATION_OUT"] = old_val_out
            else:
                os.environ.pop("VALIDATION_OUT", None)
            
            shutil.rmtree(cls.artifacts_dir, ignore_errors=True)

    def test_rigorous_gates_pass(self, report):
        for gate in report["gates"]:
            assert report["gates"][gate] is True, f"gate {gate} regressed"
        assert report["passed"] is True

    def test_vega_validated_against_analytic(self, report):
        assert report["sections"]["accuracy"]["european_vs_analytic"]["max_abs_err"]["vega"] <= 2e-1

    def test_convergence_is_second_order(self, report):
        for key in report["sections"]["convergence"]:
            deriv_type = key["deriv_type"]
            min = report["tolerances"]["convergence_slope_min"][deriv_type]
            max = report["tolerances"]["convergence_slope_max"][deriv_type]
            assert min <= key["slope"] <= max

    def test_determinism_holds(self, report):
        assert report["sections"]["determinism"]["identical"] is True

    # FIX: Query the class-level artifacts directory instead of the broken local tmp_path
    def test_chart_artifacts_written(self, report):
        assert (self.artifacts_dir / "european-call-convergence.png").exists()
        assert (self.artifacts_dir / "european-put-convergence.png").exists()
        assert (self.artifacts_dir / "american-call-convergence.png").exists()
        assert (self.artifacts_dir / "american-put-convergence.png").exists()
        assert (self.artifacts_dir / "bermudan-call-convergence.png").exists()
        assert (self.artifacts_dir / "bermudan-put-convergence.png").exists()

    def test_markdown_renders(self, report):
        md = render_markdown(report)
        assert "# Grail Derivatives — Engine Validation Report" in md
        assert "European accuracy vs. closed-form Black–Scholes" in md
        assert "Appendix A — European accuracy, per scenario" in md
        assert "vega (fdm / analytic)" in md
        assert "Appendix B — American accuracy, per scenario" in md
        assert "Appendix C — Bermudan accuracy, per scenario" in md

    def test_samples_carry_vega(self, report):
        samples = report["sections"]["accuracy"]["european_vs_analytic"]["samples"]
        assert samples, "expected per-point European samples"
        for row in samples:
            assert {"fdm_vega", "analytic_vega", "vega_abs_err"} <= row.keys()
