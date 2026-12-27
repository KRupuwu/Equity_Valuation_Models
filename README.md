# Equity Valuation Models

Intrinsic and relative valuation in Python, with a reverse DCF that asks what a given price already assumes.

| Module | Contents |
|---|---|
| [`dcf.py`](equityval/dcf.py) | CAPM and WACC, FCFF forecast, terminal value tied to ROIC, sensitivity table, reverse DCF |
| [`equity_models.py`](equityval/equity_models.py) | Gordon growth, H-model, multistage dividend discount, residual income with persistence |
| [`multiples.py`](equityval/multiples.py) | Trading comparables and precedent transactions, with the enterprise-to-equity bridge |

## Quick start

```bash
git clone https://github.com/KRupuwu/Equity_Valuation_Models.git
cd Equity_Valuation_Models
pip install -r requirements.txt
python examples/demo.py
pytest
```

The example values a hypothetical company. Its financials, peers and transactions are invented for illustration.

## Design choices

- **Growth is never free.** Forecast growth requires reinvestment through a sales-to-capital ratio, and terminal reinvestment equals growth divided by ROIC. Raising terminal growth therefore adds little value when ROIC is close to the cost of capital.
- **Judge the price as well as the value.** `implied_growth` solves for the revenue growth that justifies an asking price. In the example, a price of 17.50 needs 8.2% annual growth against 6.6% in the base case.
- **Terminal value is disclosed.** Its share of enterprise value is always reported.
- **Ranges, not points.** Multiples return the peer quartiles, and non-positive multiples are excluded as not meaningful.

## Validation

- Residual income and dividend discount give the same value under consistent assumptions
- Multistage and H-models collapse to Gordon growth when growth is constant
- A zero-growth DCF equals a perpetuity
- The reverse DCF recovers the growth rate used to set the price

## Limitations

- Operating forecasts are inputs. The code does not judge whether they are reasonable.
- WACC is held constant, which suits a stable capital structure
- Employee options, leases and non-operating assets must be reflected in `other_claims` or `net_debt`

## License

[MIT](LICENSE). For education only; not investment advice.
