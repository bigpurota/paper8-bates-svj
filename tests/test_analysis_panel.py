from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from src.analysis_panel import build_analysis_panel, load_analysis_panel


CONFIG_PATH = Path(__file__).resolve().parents[1] / "docs" / "preregistration" / "config.yaml"
WEDNESDAY = "2025-01-08"
EXPIRY = "2025-03-28"


@pytest.fixture
def config():
    with CONFIG_PATH.open(encoding="utf-8") as source:
        config = yaml.safe_load(source)
    config["sample"]["moneyness"]["sigma_atm"] = {"BTC": 0.4, "ETH": 0.5}
    return config


def trade(tag, *, kind="option", day=WEDNESDAY, time="14:10", **fields):
    row = {
        "trade_id": tag,
        "currency": "BTC",
        "kind": kind,
        "date": day,
        "window": "14-17",
        "expiry": EXPIRY,
        "timestamp_utc": f"{day}T{time}Z",
        "strike": 100.0 if kind == "option" else None,
        "option_type": "C" if kind == "option" else None,
        "is_quarterly": True,
        "settlement": "inverse",
        "price": 0.05 if kind == "option" else 100.0,
        "index_price": 100.0,
        "iv": 40.0 if kind == "option" else None,
        "combo_id": None,
    }
    row.update(fields)
    return row


def fred(*observations):
    return pd.DataFrame(observations, columns=["date", "value"]).assign(series="DTB3")


def zero_rates():
    return fred(("2025-01-06", 0.0), ("2025-01-07", 0.0))


def losses(result):
    return result.audit.set_index("stage")["n_dropped"]


def test_primary_forward_is_session_and_contract_median(config):
    rows = [
        trade("opt", index_price=105.0, strike=115.0),
        trade("first", kind="future", time="14:00", price=54.0, index_price=60.0),
        trade("median", kind="future", time="16:00", price=132.0, index_price=120.0),
        trade("last", kind="future", time="16:59:59.999", price=160.0, index_price=100.0),
        trade("end_excluded", kind="future", time="17:00", price=500.0),
        trade("next_week", kind="future", day="2025-01-15", price=500.0),
        trade("other_expiry", kind="future", expiry="2025-06-27", price=500.0),
        trade("other_currency", kind="future", currency="ETH", price=500.0),
        trade("other_settlement", kind="future", settlement="linear", price=500.0),
        trade("other_window", kind="future", window="08-11", time="08:59", price=500.0),
        trade("combo", kind="future", combo_id="combo", price=500.0),
        trade("missing_index", kind="future", index_price=np.nan, price=500.0),
    ]
    rates = zero_rates()
    trades = pd.DataFrame(rows)
    result = build_analysis_panel(trades, rates, config)
    prefix = build_analysis_panel(trades.iloc[:4], rates, config)
    pd.testing.assert_frame_equal(result.panel, prefix.panel)
    option = result.panel.iloc[0]
    assert option["forward"] == pytest.approx(105 * 1.1)
    assert option["forward_basis"] == pytest.approx(1.1)
    assert option["strike_over_forward"] == pytest.approx(115 / (105 * 1.1))
    assert option["premium_over_forward"] == pytest.approx(0.05 / 1.1)
    assert option["normalized_tick"] == pytest.approx(0.0001 / 1.1)
    assert option["expiry"] == pd.Timestamp("2025-03-28T08:00Z")
    assert pd.isna(option["future_match_at"])
    assert option["available_at"] == pd.Timestamp("2025-11-26T17:00Z")


def test_nearest_forward_uses_five_minute_inclusive_tolerance(config):
    config["sample"]["moneyness"]["sigma_atm_calibration"]["final_wednesday_inclusive"] = "2024-12-25"
    trades = pd.DataFrame([
        trade("at_limit", window="08-11", time="08:55"),
        trade("outside_limit", window="08-11", time="08:54:59.999"),
        trade("tie", window="08-11", time="09:05"),
        trade("closer_after", window="08-11", time="09:09:59"),
        trade("far_expiry", window="08-11", time="08:57", expiry="2025-06-27"),
        trade("f0900", kind="future", window="08-11", time="09:00", price=101.0, index_price=80.0),
        trade("f0910", kind="future", window="08-11", time="09:10", price=102.0),
        trade("f0855_wrong_window", kind="future", time="08:55", price=90.0),
        trade("f0855_wrong_date", kind="future", day="2025-01-15", window="08-11", time="08:55"),
    ])
    result = build_analysis_panel(
        trades, zero_rates(), config, window="robustness",
        forward_method=config["sample"]["forward"]["robustness"],
    )
    panel = result.panel.set_index("trade_id")
    assert panel["forward"].to_dict() == {"at_limit": 101.0, "tie": 101.0, "closer_after": 102.0}
    assert panel.loc["at_limit", "future_match_at"] == pd.Timestamp(f"{WEDNESDAY}T09:00Z")
    assert panel.loc["closer_after", "available_at"] == pd.Timestamp(f"{WEDNESDAY}T09:14:59Z")
    assert losses(result)["missing_forward"] == 2


def test_rate_discount_basis_and_intraday_availability(config):
    trades = pd.DataFrame([trade("opt"), trade("future", kind="future")])
    observations = fred(
        ("2025-01-02", 3.0), ("2025-01-03", 4.5), ("2025-01-06", "."), ("2025-01-07", 5.0),
        (WEDNESDAY, 90.0), ("2025-01-09", 100.0),
    )
    mixed = pd.concat([observations, observations.tail(1).assign(series="EVZCLS", value=50)])
    panel = build_analysis_panel(trades, mixed, config).panel
    without_later = build_analysis_panel(trades, observations.iloc[:4], config).panel
    pd.testing.assert_frame_equal(panel, without_later)
    row = panel.iloc[0]
    assert row["rate_date"] == pd.Timestamp("2025-01-03T00:00Z")
    assert row["rate_available_date"] == pd.Timestamp("2025-01-07T00:00Z")
    assert row["dtb3_discount_pct"] == 4.5
    assert row["rate"] == pytest.approx(-np.log(1 - 0.045 * 91 / 360) * 365 / 91)
    negative = fred(("2025-01-06", -0.5), ("2025-01-07", 0.0))
    assert build_analysis_panel(trades, negative, config).panel.iloc[0]["rate"] < 0


@pytest.mark.parametrize("option_type, strike", [("C", 90.0), ("P", 130.0)])
def test_premium_and_arbitrage_tick_edges(config, option_type, strike):
    config["sample"]["moneyness"]["sigma_atm"] = 1.0
    rates = fred(("2025-01-06", 4.0), ("2025-01-07", 0.0))
    fwd = 110.0
    rate = -np.log(1 - 0.04 * 91 / 360) * 365 / 91
    maturity = (pd.Timestamp("2025-03-28T08:00Z") - pd.Timestamp(f"{WEDNESDAY}T14:10Z")).total_seconds()
    discount = np.exp(-rate * maturity / (365 * 86_400))
    lower = discount * abs(fwd - strike) / 100
    upper = discount * (fwd if option_type == "C" else strike) / 100
    tick = config["sample"]["filters"]["tick_underlying"]
    prices = {
        "lower_on": lower - tick,
        "lower_out": lower - tick - 1e-10,
        "upper_on": upper + tick,
        "upper_out": upper + tick + 1e-10,
    }
    rows = [trade(tag, option_type=option_type, strike=strike, price=price) for tag, price in prices.items()]
    rows.extend([
        trade("future", kind="future", price=fwd),
        trade("one_tick", strike=fwd, price=tick),
        trade("just_over_tick", strike=fwd, price=np.nextafter(tick, np.inf)),
    ])
    result = build_analysis_panel(pd.DataFrame(rows), rates, config)
    assert set(result.panel["trade_id"]) == {"lower_on", "upper_on", "just_over_tick"}
    assert losses(result)["premium_at_or_below_tick_threshold"] == 1
    assert losses(result)["arbitrage_violation"] == 2


@pytest.mark.parametrize("days", [7, 91, 183])
def test_expiry_boundaries_at_actual_delivery_time(config, days):
    expiry = pd.Timestamp("2025-12-26T08:00:00Z")
    instant = expiry - pd.Timedelta(days=days)
    day = instant.date().isoformat()
    config["sample"]["weekday"] = instant.day_name()
    config["sample"]["primary_window"] = ["07:00", "11:00"]
    rows = [trade("future", kind="future", day=day, window="07-11", expiry=expiry, time="08:00")]
    for tag, offset in [("before", -1), ("exact", 0), ("after", 1)]:
        timestamp = instant + pd.Timedelta(milliseconds=offset)
        rows.append(trade(tag, day=day, window="07-11", expiry=expiry, timestamp_utc=timestamp))
    result = build_analysis_panel(pd.DataFrame(rows), zero_rates(), config)
    panel = result.panel.set_index("trade_id")
    if days == 7:
        assert list(panel.index) == ["before"]
    elif days == 183:
        assert list(panel.index) == ["exact", "after"]
        assert panel.loc["exact", "maturity"] == 183 / 365
    else:
        assert panel["long_maturity"].to_dict() == {"before": True, "exact": False, "after": False}
        assert panel.loc["exact", "maturity"] == 91 / 365


def test_40_groups_and_utc_window(config):
    day = "2025-04-02"
    timestamp = pd.Timestamp(f"{day}T14:00Z")
    expiries = ["2025-06-27", "2025-09-26"]
    m_values = [-2.0, -0.9, -0.5, -0.3, -0.1, 0.0, 0.3, 0.5, 0.9, 2.0]
    rows = [trade("future", day=day, expiry=expiry, kind="future") for expiry in expiries]
    for side in ["C", "P"]:
        for expiry in expiries:
            delivery = pd.Timestamp(f"{expiry}T08:00Z")
            maturity = (delivery - timestamp) / pd.Timedelta(days=365)
            for i, m in enumerate(m_values):
                strike = 100 * np.exp(m * 0.4 * np.sqrt(maturity))
                intrinsic = (100 - strike) if side == "C" else (strike - 100)
                rows.append(trade(i, day=day, expiry=expiry, option_type=side, strike=strike,
                                  price=max(intrinsic / 100, 0) + 0.03,
                                  timestamp_utc=f"{day}T09:00:00-05:00"))
    rows.extend([
        trade("too_early", day=day, expiry=expiries[0], time="13:59:59.999"),
        trade("at_close", day=day, expiry=expiries[0], time="17:00"),
        trade("wrong_weekday", day="2025-04-03", expiry=expiries[0]),
        trade("wrong_expiry_day", day=day, expiry="2025-06-20"),
    ])
    result = build_analysis_panel(pd.DataFrame(rows), zero_rates(), config)
    panel = result.panel
    assert panel["group_id"].tolist() == list(range(40))
    assert panel["moneyness_bin"].tolist() == list(range(10)) * 4
    assert panel["m"].values == pytest.approx(m_values * 4)
    assert panel["timestamp_utc"].eq(timestamp).all()
    assert panel["date"].eq(timestamp.normalize()).all()
    assert losses(result)["outside_window_or_invalid_timestamp"] == 2
    assert losses(result)["outside_schedule"] == 1
    assert losses(result)["ineligible_contract"] == 1


def test_atm_calibration_uses_first_half_eligible_primary_window_per_currency(config):
    config["sample"]["moneyness"]["sigma_atm"] = None
    cutoff = "2025-11-26"
    later = "2025-12-03"
    rows = [
        trade("future", kind="future"),
        trade("atm", iv=35.0),
        trade("missing_iv", iv=None),
        trade("combo", iv=300, combo_id="combo"),
        trade("far", iv=300, strike=104.0),
        trade("cutoff_future", kind="future", day=cutoff, expiry="2025-12-26"),
        trade("cutoff_atm", day=cutoff, expiry="2025-12-26", iv=45.0),
        trade("other_window_atm", window="08-11", time="08:55", iv=80.0),
        trade("other_window_future", kind="future", window="08-11", time="08:59"),
        trade("eth_future", kind="future", currency="ETH"),
        trade("eth_atm", currency="ETH", iv=70.0),
    ]
    prefix = build_analysis_panel(pd.DataFrame(rows), zero_rates(), config)
    rows += [trade("later_atm", day=later, expiry="2025-12-26", iv=99.0),
             trade("later_future", day=later, expiry="2025-12-26", kind="future")]
    trades = pd.DataFrame(rows)
    full = build_analysis_panel(trades, zero_rates(), config)
    past = full.panel.loc[full.panel["trade_id"].ne("later_atm")].reset_index(drop=True)
    pd.testing.assert_frame_equal(past, prefix.panel)
    assert pd.isna(past.loc[past["trade_id"].eq("missing_iv"), "iv_decimal"]).all()
    assert (full.sigma_atm, full.calibration_n) == (0.4, 2)
    eth = build_analysis_panel(trades, zero_rates(), config, currency="ETH")
    assert (eth.sigma_atm, eth.calibration_n) == (0.7, 1)
    other = build_analysis_panel(trades, zero_rates(), config, window="robustness")
    assert list(other.panel["trade_id"]) == ["other_window_atm"]
    assert (other.sigma_atm, other.calibration_n) == (0.4, 2)


def test_missing_inputs_and_filter_losses_have_auditable_denominators(config):
    rows = [
        trade("no_rate", day="2024-12-04"), trade("future_first", kind="future", day="2024-12-04"),
        trade("no_forward", expiry="2025-06-27"), trade("future", kind="future"),
        trade("invalid", index_price=None), trade("combo", combo_trade_id="block-combo"),
        trade("outside_m", strike=300.0), trade("retained", iv=None),
    ]
    result = build_analysis_panel(pd.DataFrame(rows), zero_rates(), config)
    assert list(result.panel["trade_id"]) == ["retained"]
    expected_losses = {
        "combo_leg": 1, "invalid_trade_fields": 1, "missing_forward": 1,
        "missing_rate": 1, "outside_moneyness": 1,
    }
    assert losses(result).loc[lambda s: s > 0].to_dict() == expected_losses
    assert result.audit.iloc[0]["n_before"] == 6
    assert result.audit.iloc[-1]["n_after"] == 1
    assert result.audit["share_dropped_input"].sum() == pytest.approx(5 / 6)
    assert result.audit["n_before"].iloc[1:].tolist() == result.audit["n_after"].iloc[:-1].tolist()
    days = result.coverage.set_index("date")
    assert len(days) == 104
    assert set(days.index.day_of_week) == {2}
    assert days.loc["2024-12-04", "n_options_in_window"] == 1
    assert days.loc["2024-12-04", "n_retained"] == 0
    assert days.loc["2024-12-11", "n_options_in_window"] == 0
    assert days.loc[WEDNESDAY, "n_retained"] == 1
    assert days.loc[WEDNESDAY, "n_retained_with_iv"] == 0


def test_empty_and_uncalibratable_panels_keep_schema(config):
    rows = [trade("option_without_iv", iv=None), trade("future", kind="future")]
    trades = pd.DataFrame(rows).drop(columns="combo_id")
    config["sample"]["moneyness"]["sigma_atm"] = None
    result = build_analysis_panel(trades, zero_rates(), config)
    assert result.panel.empty
    assert result.sigma_atm is None
    assert result.calibration_n == 0
    assert losses(result)["missing_sigma_atm"] == 1
    empty = build_analysis_panel(
        trades.iloc[:0], fred(), config, forward_method=config["sample"]["forward"]["robustness"],
    )
    assert empty.panel.empty
    assert {"m", "group_id", "rate", "available_at"} <= set(empty.panel)
    assert empty.audit["n_dropped"].eq(0).all()
    assert empty.coverage["n_retained"].eq(0).all()


def test_load_from_wp0_parquet_schema(tmp_path, config):
    trades = pd.DataFrame([trade("option"), trade("future", kind="future")])
    trades["date"] = pd.to_datetime(trades["date"]).dt.date
    trades["expiry"] = pd.to_datetime(trades["expiry"]).dt.date
    trades["timestamp_utc"] = pd.to_datetime(trades["timestamp_utc"], utc=True).astype("datetime64[ms, UTC]")
    rates = zero_rates()
    rates["date"] = pd.to_datetime(rates["date"], utc=True).astype("datetime64[ns, UTC]")
    trades.to_parquet(tmp_path / "deribit_trades.parquet")
    rates.to_parquet(tmp_path / "fred.parquet")
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    result = load_analysis_panel(tmp_path, config_path)
    assert result.panel["trade_id"].tolist() == ["option"]
    assert result.panel.iloc[0]["rate"] == 0.0
    assert result.coverage.set_index("date").loc[WEDNESDAY, "n_retained_with_iv"] == 1
