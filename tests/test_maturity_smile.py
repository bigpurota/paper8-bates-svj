import pandas as pd

from src.maturity_smile import select_expiry


def test_declared_smile_selection_fixes_date_forward_and_order():
    date = pd.Timestamp("2026-12-02", tz="UTC")
    frame = pd.DataFrame({"date": [date, date, date, date, date - pd.Timedelta(days=7)],
                          "expiry": date + pd.to_timedelta([2, 14, 90, 30, 7], unit="D"),
                          "forward_source": ["cash_parity", *(["same_expiry_future"] * 4)],
                          "call_strikes": [50, 20, 20, 20, 100], "put_strikes": [50, 20, 20, 20, 100],
                          "both_wings_atm_sd": [4., 1.5, 2., 2., 8.]})
    chosen = select_expiry(frame, date)
    assert chosen.expiry == date + pd.Timedelta(days=30)
