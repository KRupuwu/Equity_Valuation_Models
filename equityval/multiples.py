"""Relative valuation: trading comparables and precedent transactions."""

import pandas as pd

ENTERPRISE_MULTIPLES = ("EV/EBITDA", "EV/Revenue")
EQUITY_MULTIPLES = ("P/E", "P/B")


def implied_values(peers: pd.DataFrame, metrics: dict, net_debt: float, shares: float,
                   control_premium: float = 0.0) -> pd.DataFrame:
    """Value per share implied by the peer quartiles of each multiple.

    peers     one row per company or transaction, one column per multiple
    metrics   the target's matching total, for example {"EV/EBITDA": ebitda}
    control_premium  optional uplift for trading multiples. Leave at zero for
                     precedent transactions, whose prices already include it.

    Enterprise multiples are converted to equity value by deducting net debt.
    Non-positive multiples carry no meaning and are excluded.
    """
    rows = {}
    for name, metric in metrics.items():
        if name not in ENTERPRISE_MULTIPLES + EQUITY_MULTIPLES:
            raise ValueError(f"unsupported multiple: {name}")
        if metric <= 0:
            continue  # the multiple is not meaningful for this target
        usable = peers[name].dropna()
        usable = usable[usable > 0]
        quartiles = usable.quantile([0.25, 0.50, 0.75])
        equity = quartiles * metric - (net_debt if name in ENTERPRISE_MULTIPLES else 0.0)
        low, median, high = equity * (1 + control_premium) / shares
        rows[name] = {"Peers used": len(usable), "Median multiple": quartiles[0.50],
                      "Low": low, "Median": median, "High": high}
    return pd.DataFrame(rows).T
