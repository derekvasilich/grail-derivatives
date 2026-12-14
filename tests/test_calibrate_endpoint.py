import numpy as np
import pytest

from app.api import OptionGreeks
from app.routers.calibrate import evaluate_svi_annualized_vol

PREFIX = "/v1/pricing"


@pytest.fixture
def calibration_payload() -> dict:
    spot = 100.0
    rate = 0.03
    dividend = 0.01
    expiry = 0.5
    strikes = [90.0, 95.0, 100.0, 105.0, 110.0]
    forward_price = spot * np.exp((rate - dividend) * expiry)

    truth = {
        "a": 0.04,
        "b": 0.20,
        "rho": -0.30,
        "m": 0.0,
        "sigma_param": 0.15,
    }
    prices = [
        evaluate_svi_annualized_vol(
            np.log(strike / forward_price),
            truth["a"],
            truth["b"],
            truth["rho"],
            truth["m"],
            truth["sigma_param"],
            expiry,
        )
        * 100.0
        for strike in strikes
    ]

    return {
        "spot": spot,
        "rate": rate,
        "dividend": dividend,
        "expiry": expiry,
        "deriv_type": 0,
        "market_strikes": strikes,
        "market_prices": prices,
    }


def _patch_fdm_price_batch(monkeypatch):
    def fake_fdm_price_batch(configs, num_options, *args, **kwargs):
        assert num_options == len(configs)
        greeks = []
        for i in range(num_options):
            g = OptionGreeks()
            g.price = configs[i].sigma * 100.0
            g.delta = 0.0
            g.gamma = 0.0
            g.theta = 0.0
            g.vega = 0.0
            g.Tn = configs[i].Tn
            g.Xm = 0
            greeks.append(g)
        return 0, greeks

    monkeypatch.setattr("app.routers.calibrate.fdm_price_batch", fake_fdm_price_batch)


class TestCalibrateEndpoint:
    def test_success_returns_svi_parameter_set(self, client, calibration_payload, monkeypatch):
        _patch_fdm_price_batch(monkeypatch)

        resp = client.post(f"{PREFIX}/calibrate", json=calibration_payload)

        assert resp.status_code == 200
        body = resp.json()
        assert set(body) == {"a", "b", "rho", "m", "sigma"}
        assert isinstance(body["a"], float)
        assert isinstance(body["b"], float)
        assert isinstance(body["rho"], float)
        assert isinstance(body["m"], float)
        assert isinstance(body["sigma"], float)

        assert 0.0 < body["a"] <= 2.0
        assert 0.0 <= body["b"] <= 3.0
        assert -0.95 <= body["rho"] <= 0.95
        assert -2.0 <= body["m"] <= 2.0
        assert 1e-4 <= body["sigma"] <= 1.5

        assert np.isclose(body["a"], 0.04, atol=0.03)
        assert np.isclose(body["b"], 0.20, atol=0.10)
        assert np.isclose(body["rho"], -0.30, atol=0.20)
        assert np.isclose(body["m"], 0.0, atol=0.20)
        assert np.isclose(body["sigma"], 0.15, atol=0.05)

    def test_requires_auth(self, anon_client, calibration_payload):
        resp = anon_client.post(f"{PREFIX}/calibrate", json=calibration_payload)
        assert resp.status_code == 401

    def test_missing_required_field_is_422(self, client, calibration_payload):
        payload = calibration_payload.copy()
        payload.pop("expiry")

        resp = client.post(f"{PREFIX}/calibrate", json=payload)

        assert resp.status_code == 422
        assert "expiry" in resp.json()["detail"][0]["loc"]

    def test_non_numeric_field_is_422(self, client, calibration_payload):
        payload = calibration_payload.copy()
        payload["deriv_type"] = "not-an-int"

        resp = client.post(f"{PREFIX}/calibrate", json=payload)

        assert resp.status_code == 422
        error_loc = resp.json()["detail"][0]["loc"]
        assert "deriv_type" in error_loc

    def test_strike_and_price_length_mismatch_raises_assertion(self, client, calibration_payload, monkeypatch):
        _patch_fdm_price_batch(monkeypatch)
        payload = calibration_payload.copy()
        payload["market_prices"] = [payload["market_prices"][0]]

        resp = client.post(f"{PREFIX}/calibrate", json=payload)

        assert resp.status_code == 422
        assert "dimensions" in resp.json()["detail"].lower()

    def test_strike_and_price_length_min_raises_assertion(self, client, calibration_payload, monkeypatch):
        _patch_fdm_price_batch(monkeypatch)
        payload = calibration_payload.copy()
        payload["market_strikes"] = payload["market_strikes"][:4]
        payload["market_prices"] = payload["market_prices"][:4]

        resp = client.post(f"{PREFIX}/calibrate", json=payload)

        assert resp.status_code == 422
        assert "options" in resp.json()["detail"].lower()

    def test_optimizer_failure_raises_runtime_error(self, client, calibration_payload, monkeypatch):
        def fake_minimize(*args, **kwargs):
            class Result:
                success = False
                message = "failed to converge"

            return Result()

        monkeypatch.setattr("app.routers.calibrate.minimize", fake_minimize)

        with pytest.raises(RuntimeError, match="Optimizer failed to converge"):
            client.post(f"{PREFIX}/calibrate", json=calibration_payload)
