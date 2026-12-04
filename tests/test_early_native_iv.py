import pandas as pd

from src import panel
from src.early_native_iv import SLICE_MS, evaluate, requests_for


def test_requests_are_targeted_and_include_nearby_arrival_slice():
    start = 1_577_887_200_000
    assert start % SLICE_MS == 0
    rows = pd.DataFrame(dict(eligible=[True, True, False, True],
                             instrument_name=["a", "b", "ignored", "missing_index"],
                             timestamp=[start + 5_000, start + SLICE_MS - 1, start + 5_000, start + 10_000],
                             index_price=[10., 10., 10., None]))
    result = [(int(when.timestamp() * 1000), symbols) for when, symbols in requests_for(rows)]
    assert result == [(start, ["a", "b"]), (start + SLICE_MS, ["b"])]


def test_native_check_distinguishes_coverage_ambiguity_and_exact_match():
    premium = float(panel.black76(1., .2, .60, 0., True))
    options = pd.DataFrame(dict(instrument_name=["a", "b", "c", "d"], timestamp=[100, 100, 100, 100],
                                index_price=[98., 98., 98., 98.], is_call=[True] * 4,
                                window=["14-17", "14-17", "14-17", "08-11"],
                                price=[premium] * 4, iv=[60.] * 4, strike=[100.] * 4,
                                years=[.2] * 4, eligible=[True] * 4))
    ticker = pd.DataFrame(dict(instrument_name=["a", "b", "b", "c", "d"], timestamp=[100] * 5,
                              index_price=[98., 98., 98., 98.001, 98.],
                              underlying_price=[100., 100., 101., 100., 110.]))
    primary, alternate = evaluate(options, ticker, .05)
    assert (primary["eligible"], primary["exact_covered"], primary["ambiguous"], primary["matches"]) == (3, 1, 1, 1)
    assert (alternate["exact_covered"], alternate["matches"]) == (1, 0)
    assert primary["agreement_per_exact"] == 1 and primary["agreement_per_eligible"] == 1 / 3
