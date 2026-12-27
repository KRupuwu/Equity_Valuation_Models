"""Worked example. The company, its peers and the deals are hypothetical."""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from equityval import dcf  # noqa: E402
from equityval.equity_models import multistage_ddm, residual_income  # noqa: E402
from equityval.multiples import implied_values  # noqa: E402

PRICE = 17.50  # hypothetical asking price per share


def main():
    equity_cost = dcf.cost_of_equity(risk_free=0.0425, beta=1.10, equity_premium=0.045)
    capital_cost = dcf.wacc(1700, 300, equity_cost, 0.06, 0.25)
    print(f"Cost of equity {equity_cost:.2%} | WACC {capital_cost:.2%}\n")

    inputs = dcf.DCFInputs(
        revenue=1000, growth=(0.09, 0.08, 0.07, 0.05, 0.04), ebit_margin=(0.150, 0.155, 0.160, 0.160, 0.160),
        tax_rate=0.25, sales_to_capital=2.0, wacc=round(capital_cost, 4), terminal_growth=0.025,
        terminal_roic=0.12, net_debt=250, shares=100)
    result = dcf.value(inputs)
    print("1. DCF")
    print(result["forecast"].round(2).to_string())
    print(f"   Value per share {result['value_per_share']:.2f} | "
          f"terminal value is {result['terminal_share_of_ev']:.0%} of enterprise value\n")
    base = inputs.wacc
    print("   Sensitivity of value per share")
    print(dcf.sensitivity(inputs, [round(base - 0.01, 4), base, round(base + 0.01, 4)],
                          [0.02, 0.025, 0.03]).round(2).to_string())

    print(f"\n2. What does the asking price of {PRICE:.2f} assume?")
    print(f"   Revenue growth of {dcf.implied_growth(inputs, PRICE):.1%} a year for five years, against "
          f"{(result['forecast']['Revenue'].iloc[-1] / inputs.revenue) ** 0.2 - 1:.1%} in the base case\n")

    print("3. Equity models")
    print(f"   Multistage DDM   {multistage_ddm(0.62, equity_cost, [0.08, 0.08, 0.07, 0.06, 0.05], 0.035):.2f}")
    print(f"   Residual income  {residual_income(8.0, equity_cost, [0.15] * 5, [0.5] * 5, persistence=0.6):.2f}\n")

    metrics = {"EV/EBITDA": 195, "EV/Revenue": 1000, "P/E": 101}
    comparables = pd.DataFrame({"EV/EBITDA": [7.8, 8.9, 9.4, 10.6, 11.2], "EV/Revenue": [1.3, 1.6, 1.7, 2.0, 2.3],
                                "P/E": [12.5, 14.8, 15.9, 17.4, 19.6]})
    deals = pd.DataFrame({"EV/EBITDA": [9.8, 10.9, 12.4, 11.6], "EV/Revenue": [1.7, 1.9, 2.4, 2.1]})
    print("4. Trading comparables")
    print(implied_values(comparables, metrics, 250, 100).round(2).to_string())
    print("\n5. Precedent transactions")
    print(implied_values(deals, {k: metrics[k] for k in deals}, 250, 100).round(2).to_string())


if __name__ == "__main__":
    main()
