from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from equityval import dcf
from equityval.equity_models import gordon_growth, h_model, multistage_ddm, residual_income
from equityval.multiples import implied_values

BASE = dcf.DCFInputs(revenue=1000, growth=(0.10, 0.08, 0.06, 0.05, 0.04), ebit_margin=(0.15,) * 5,
                     tax_rate=0.25, sales_to_capital=2.0, wacc=0.09, terminal_growth=0.025,
                     terminal_roic=0.12, net_debt=200, shares=100)


# DCF
def test_cost_of_capital():
    assert dcf.cost_of_equity(0.04, 1.2, 0.05) == pytest.approx(0.10)
    assert dcf.wacc(600, 400, 0.10, 0.06, 0.25) == pytest.approx(0.078)


def test_no_growth_firm_is_a_perpetuity():
    flat = replace(BASE, growth=(0.0,) * 5, terminal_growth=0.0)
    assert dcf.value(flat)["enterprise_value"] == pytest.approx(1000 * 0.15 * 0.75 / 0.09)


def test_terminal_growth_adds_nothing_when_roic_equals_wacc():
    values = [dcf.value(replace(BASE, terminal_roic=0.09, terminal_growth=g))["value_per_share"]
              for g in (0.0, 0.03)]
    # Growth is value-neutral apart from one year of growth in the first terminal cash flow.
    neutral = dcf.value(replace(BASE, terminal_roic=0.09, terminal_growth=0.0))
    pv_terminal = neutral["terminal_share_of_ev"] * neutral["enterprise_value"]
    assert (values[1] - values[0]) * BASE.shares == pytest.approx(pv_terminal * 0.03)


def test_first_year_by_hand():
    row = dcf.forecast(BASE).loc[1]
    assert row["FCFF"] == pytest.approx(1100 * 0.15 * 0.75 - 100 / 2)


def test_mid_year_convention_scales_enterprise_value():
    ratio = dcf.value(replace(BASE, mid_year=True))["enterprise_value"] / dcf.value(BASE)["enterprise_value"]
    assert ratio == pytest.approx(1.09**0.5)


def test_sensitivity_directions():
    grid = dcf.sensitivity(BASE, [0.08, 0.09, 0.10], [0.02, 0.025, 0.03])
    assert (grid.diff().dropna() < 0).all().all()
    assert (grid.diff(axis=1).iloc[:, 1:] > 0).all().all()
    assert grid.loc[0.09, 0.025] == pytest.approx(dcf.value(BASE)["value_per_share"])


def test_reverse_dcf_round_trip():
    steady = replace(BASE, growth=(0.07,) * 5)
    assert dcf.implied_growth(BASE, dcf.value(steady)["value_per_share"]) == pytest.approx(0.07)


def test_invalid_terminal_growth_is_rejected():
    with pytest.raises(ValueError):
        dcf.value(replace(BASE, terminal_growth=0.09))


# Dividend discount
def test_multistage_collapses_to_gordon():
    assert multistage_ddm(2.0, 0.09, [0.04] * 6, 0.04) == pytest.approx(gordon_growth(2.08, 0.09, 0.04))


def test_h_model_collapses_to_gordon():
    assert h_model(2.0, 0.09, 0.04, 0.04, 5) == pytest.approx(gordon_growth(2.08, 0.09, 0.04))


# Residual income
def test_value_equals_book_when_roe_equals_cost_of_equity():
    assert residual_income(50, 0.10, [0.10] * 5, [0.4] * 5) == pytest.approx(50)


def test_residual_income_agrees_with_dividend_discount():
    """With clean-surplus accounting the two models must give the same value."""
    r, g, book, roe = 0.10, 0.04, 40.0, 0.14
    payout, years = 1 - g / roe, 400
    ri = residual_income(book, r, [roe] * years, [payout] * years)
    assert ri == pytest.approx(gordon_growth(book * roe * payout, r, g), rel=1e-6)


def test_persistence_bounds():
    low, high = (residual_income(50, 0.10, [0.15] * 3, [1.0] * 3, w) for w in (0, 1))
    assert low < high
    assert high == pytest.approx(50 + 50 * 0.05 / 0.10)


# Multiples
def test_enterprise_bridge_and_exclusions():
    peers = pd.DataFrame({"EV/EBITDA": [8.0, 10.0, 12.0, -4.0, np.nan], "P/E": [10.0, 15.0, 20.0, 15.0, 15.0]})
    table = implied_values(peers, {"EV/EBITDA": 100, "P/E": 50}, net_debt=200, shares=10)
    assert table.loc["EV/EBITDA", "Peers used"] == 3
    assert table.loc["EV/EBITDA", "Median"] == pytest.approx((10 * 100 - 200) / 10)
    assert table.loc["P/E", "Median"] == pytest.approx(15 * 50 / 10)
