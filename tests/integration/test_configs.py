"""Schema guards for the YAML configuration files."""

import pytest

REQUIRED_KEYS = {
    "dataset.yaml": {"universe", "labels", "splits", "paths"},
    "factors.yaml": {"asset_factors", "context_factors", "normalization"},
    "model.yaml": {"model", "loss", "training", "alpha"},
    "backtest.yaml": {"rebalance", "costs", "optimizer", "metrics"},
    "tracking.yaml": {"tracking", "viz"},
}


@pytest.mark.parametrize(("filename", "required"), REQUIRED_KEYS.items())
def test_required_top_level_keys(load_config, filename, required):
    config = load_config(filename)
    assert required <= config.keys()


def test_purge_window_covers_label_horizon(load_config):
    dataset = load_config("dataset.yaml")
    assert dataset["splits"]["purge_days"] >= dataset["labels"]["horizon_days"]


def test_fee_tiers_stay_within_spec_bounds(load_config):
    costs = load_config("backtest.yaml")["costs"]
    assert 5 <= costs["fee_bps_liquid_etf"] <= 10
    assert 15 <= costs["fee_bps_equity"] <= 25


def test_portfolio_constraints_are_declared(load_config):
    optimizer = load_config("backtest.yaml")["optimizer"]
    assert optimizer["dollar_neutral"] is True
    assert optimizer["max_leverage"] > 0


def test_tracking_config_defaults(load_config):
    cfg = load_config("tracking.yaml")
    assert cfg["tracking"]["tracking_uri"]
    assert cfg["tracking"]["experiment_name"]
    assert cfg["viz"]["dpi"] > 0


def test_alpha_signal_and_confidence_defaults(load_config):
    alpha = load_config("model.yaml")["alpha"]
    signals = alpha["signals"]
    assert 0.0 < signals["top_quantile"] < 0.5
    assert 0.0 < signals["bottom_quantile"] < 0.5
    assert 0.0 <= signals["min_confidence"] <= 1.0
    assert alpha["confidence"]["method"]
