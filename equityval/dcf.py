"""Free cash flow to the firm (FCFF) discounted cash flow model."""

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd


def cost_of_equity(risk_free: float, beta: float, equity_premium: float, country_premium: float = 0.0) -> float:
    """CAPM cost of equity, with an optional country risk premium."""
    return risk_free + beta * equity_premium + country_premium


def wacc(equity_value: float, debt_value: float, equity_cost: float, debt_cost: float, tax_rate: float) -> float:
    """Weighted average cost of capital at market-value weights."""
    total = equity_value + debt_value
    return equity_value / total * equity_cost + debt_value / total * debt_cost * (1 - tax_rate)


@dataclass(frozen=True)
class DCFInputs:
    """Operating forecast and claims on the firm, in consistent currency units."""

    revenue: float              # last fiscal year
    growth: tuple               # revenue growth, one entry per forecast year
    ebit_margin: tuple          # one entry per forecast year
    tax_rate: float
    sales_to_capital: float     # revenue added per unit of net reinvestment
    wacc: float
    terminal_growth: float
    terminal_roic: float        # return on new capital after the forecast
    net_debt: float
    shares: float
    other_claims: float = 0.0   # minority interests, preferred stock, pensions
    mid_year: bool = False      # discount flows at mid-year


def forecast(inputs: DCFInputs) -> pd.DataFrame:
    """Year-by-year FCFF = after-tax EBIT less net reinvestment."""
    if len(inputs.growth) != len(inputs.ebit_margin):
        raise ValueError("growth and ebit_margin must have the same length")
    years = np.arange(1, len(inputs.growth) + 1)
    revenue = inputs.revenue * np.cumprod(1 + np.array(inputs.growth))
    nopat = revenue * np.array(inputs.ebit_margin) * (1 - inputs.tax_rate)
    reinvestment = np.diff(revenue, prepend=inputs.revenue) / inputs.sales_to_capital
    timing = years - 0.5 if inputs.mid_year else years
    table = pd.DataFrame({"Revenue": revenue, "NOPAT": nopat, "Reinvestment": reinvestment,
                          "FCFF": nopat - reinvestment,
                          "Discount factor": (1 + inputs.wacc) ** -timing.astype(float)},
                         index=pd.Index(years, name="Year"))
    table["Present value"] = table["FCFF"] * table["Discount factor"]
    return table


def value(inputs: DCFInputs) -> dict:
    """Enterprise value, equity value and value per share.

    Terminal reinvestment is growth / ROIC, so growth is never free: raising
    terminal growth adds value only if terminal ROIC exceeds the WACC.
    """
    if inputs.terminal_growth >= inputs.wacc:
        raise ValueError("terminal growth must be below the WACC")
    if inputs.terminal_growth > inputs.terminal_roic:
        raise ValueError("terminal growth cannot exceed terminal ROIC")
    table = forecast(inputs)
    next_nopat = table["NOPAT"].iloc[-1] * (1 + inputs.terminal_growth)
    terminal_fcff = next_nopat * (1 - inputs.terminal_growth / inputs.terminal_roic)
    terminal_value = terminal_fcff / (inputs.wacc - inputs.terminal_growth)
    pv_terminal = terminal_value * table["Discount factor"].iloc[-1]
    enterprise = table["Present value"].sum() + pv_terminal
    equity = enterprise - inputs.net_debt - inputs.other_claims
    return {"enterprise_value": enterprise, "equity_value": equity,
            "value_per_share": equity / inputs.shares,
            "terminal_share_of_ev": pv_terminal / enterprise, "forecast": table}


def sensitivity(inputs: DCFInputs, waccs, growths) -> pd.DataFrame:
    """Value per share across WACC and terminal growth."""
    return pd.DataFrame(
        [[value(replace(inputs, wacc=w, terminal_growth=g))["value_per_share"] for g in growths] for w in waccs],
        index=pd.Index(waccs, name="WACC"), columns=pd.Index(growths, name="Terminal growth"))


def implied_growth(inputs: DCFInputs, price: float, low: float = -0.5, high: float = 1.0) -> float:
    """Reverse DCF: the constant forecast growth rate that justifies a price.

    Judging whether this rate is plausible is often more informative than a
    single estimate of value.
    """
    years = len(inputs.growth)

    def gap(rate):
        return value(replace(inputs, growth=(rate,) * years))["value_per_share"] - price

    if gap(low) * gap(high) > 0:
        raise ValueError("no growth rate in the search range explains this price")
    for _ in range(200):
        middle = (low + high) / 2
        if gap(low) * gap(middle) <= 0:
            high = middle
        else:
            low = middle
    return (low + high) / 2
