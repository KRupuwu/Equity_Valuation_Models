"""Models that value equity directly: dividend discount and residual income."""

import numpy as np


def gordon_growth(next_dividend: float, cost_of_equity: float, growth: float) -> float:
    """Value of a dividend growing at a constant rate forever."""
    if growth >= cost_of_equity:
        raise ValueError("growth must be below the cost of equity")
    return next_dividend / (cost_of_equity - growth)


def h_model(dividend: float, cost_of_equity: float, initial_growth: float,
            long_run_growth: float, half_life: float) -> float:
    """H-model: growth fades linearly to its long-run rate over 2 x half_life years.

    dividend is the most recent annual dividend (D0). The result is an
    approximation that is most accurate when the fade is short.
    """
    if long_run_growth >= cost_of_equity:
        raise ValueError("long-run growth must be below the cost of equity")
    numerator = dividend * ((1 + long_run_growth) + half_life * (initial_growth - long_run_growth))
    return numerator / (cost_of_equity - long_run_growth)


def multistage_ddm(dividend: float, cost_of_equity: float, growth, terminal_growth: float) -> float:
    """Explicit dividend growth for each forecast year, then constant growth."""
    dividends = dividend * np.cumprod(1 + np.asarray(growth, dtype=float))
    discount = (1 + cost_of_equity) ** -np.arange(1, len(dividends) + 1, dtype=float)
    terminal = gordon_growth(dividends[-1] * (1 + terminal_growth), cost_of_equity, terminal_growth)
    return float(dividends @ discount + terminal * discount[-1])


def residual_income(book_value: float, cost_of_equity: float, roe, payout, persistence: float = 0.0) -> float:
    """Book value plus the present value of earnings above the cost of equity.

    roe, payout   one entry per forecast year, on beginning book value
    persistence   0 means residual income stops after the forecast; 1 means
                  the final year's residual income continues forever
    """
    if not 0 <= persistence <= 1:
        raise ValueError("persistence must be between 0 and 1")
    total, book = book_value, book_value
    factor, excess = 1.0, 0.0
    for year_roe, year_payout in zip(roe, payout, strict=True):
        factor /= 1 + cost_of_equity
        excess = (year_roe - cost_of_equity) * book
        total += excess * factor
        book += year_roe * book * (1 - year_payout)
    return total + excess * persistence / (1 + cost_of_equity - persistence) * factor
