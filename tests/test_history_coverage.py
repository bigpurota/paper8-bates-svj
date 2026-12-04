from datetime import date
from pathlib import Path

import pytest

from src.data_deribit import TRADE_METHOD, milliseconds
from src.history_coverage import (INSTRUMENT_SEQ, INSTRUMENT_TIME, Probe, instrument_trade_pages,
                                  plan, select_instruments)


class FakeDeribit:
    def __init__(self, *responses):
        self.responses = iter(responses)
        self.requests = []

    def get(self, base, method, params, path):
        self.requests.append((method, params))
        reply = next(self.responses)
        if isinstance(reply, Exception):
            raise reply
        return reply


def trade(stamp, seq=1):
    return dict(timestamp=stamp, instrument_name="BTC-PERPETUAL", trade_id=str(seq), trade_seq=seq)


def test_year_plan_preserves_distinct_windows_and_empty_provenance():
    report = {"trade_checks": [{"window": "2019-05-01/BTC/future/14-17", "status": "empty_unverified"}]}
    rows, summary = plan(date(2019, 3, 27), date(2019, 5, 8), report)
    assert len(rows) == 56
    assert summary["deribit_probe"] == {"unprobed": 55, "empty_unverified": 1}
    assert summary["tardis_access"] == {"before_documented_coverage": 8,
                                        "requires_entitlement": 40, "first_day_public_sample": 8}
    target = next(row for row in rows if row["deribit_probe"] == "empty_unverified")
    assert target["end_timestamp"] - target["start_timestamp"] == 3 * 60 * 60 * 1000 - 1
    assert target["start_timestamp"] == milliseconds(date(2019, 5, 1), 14)


def test_probe_separates_absence_witness_and_invalid_response(tmp_path):
    client = FakeDeribit(dict(trades=[], has_more=False), dict(trades=[trade(2500)], has_more=True),
                         dict(trades=[trade(2751)], has_more=False), OSError("upstream unreachable"),
                         dict(trades=[], has_more=True))
    checker = Probe(client, tmp_path)
    for _ in range(5):
        checker.trade("BTC", "future", TRADE_METHOD, 2500, 2750)
    summary = checker.summary()["series"]["BTC/future"][TRADE_METHOD]
    assert summary["statuses"] == {"empty_unverified": 1, "observed_trade": 1, "request_error": 3}
    assert summary["oldest_witness"]["timestamp"] == 2500
    assert summary["oldest_witness"]["instrument"] == "BTC-PERPETUAL"


def test_probe_catalog_uses_older_distinct_expiries_without_listing_equals_trade():
    instruments = [dict(instrument_name="BTC-29MAR19-3000-C", creation_timestamp=1530000000000),
                   dict(instrument_name="BTC-29MAR19-4000-C", creation_timestamp=1530000000001),
                   dict(instrument_name="BTC-28JUN19-4000-C"),
                   dict(instrument_name="BTC-28JUN24-4000-C")]
    selected = select_instruments(instruments, milliseconds(date(2016, 1, 1)),
                                  milliseconds(date(2019, 8, 1)), 4)
    assert selected[:2] == [instruments[0], instruments[2]]


def test_sequence_pagination_retrieves_same_millisecond_records():
    client = FakeDeribit(dict(trades=[trade(2500, 1), trade(2500, 2)], has_more=True),
                         dict(trades=[trade(2500, 3), trade(2500, 4)], has_more=False))
    pages = list(instrument_trade_pages(client, Path("unused"), "BTC-PERPETUAL", 2500, 2500, 2))
    assert [[row["trade_seq"] for row in page] for page in pages] == [[1, 2], [3, 4]]
    (first_method, first), (second_method, second) = client.requests
    assert first_method == INSTRUMENT_TIME and first["start_timestamp"] == 2500
    assert second_method == INSTRUMENT_SEQ and second["start_seq"] == 3
    assert "start_timestamp" not in second and second["end_timestamp"] == 2500


def test_sequence_pagination_rejects_repeated_cursor():
    client = FakeDeribit(dict(trades=[trade(2500, 1)], has_more=True),
                         dict(trades=[trade(2500, 1)], has_more=True))
    with pytest.raises(ValueError, match="repeated or out of order"):
        list(instrument_trade_pages(client, Path("unused"), "BTC-PERPETUAL", 2500, 2750, 1))
