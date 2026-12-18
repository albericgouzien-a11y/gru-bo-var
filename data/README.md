# Data

| Ticker | Asset | Source | Period | Days |
|---|---|---|---|---|
| `^GSPC` | S&P 500 index (tuning asset) | Yahoo Finance, adjusted close | 2005-01-04 – 2025-12-31 | 5,282 |
| `GLD` | SPDR Gold Shares ETF | Yahoo Finance, adjusted close | 2005-01-04 – 2025-12-31 | 5,282 |
| `TLT` | iShares 20+ Year Treasury Bond ETF | Yahoo Finance, adjusted close | 2005-01-04 – 2025-12-31 | 5,282 |
| `USO` | United States Oil Fund ETF | Yahoo Finance, adjusted close | 2006-04-11 – 2025-12-31 | 4,963 |

`raw/` holds one file per ticker, `<TICKER>_2005-01-01_2026-01-01.csv`, with the adjusted closes. They are downloaded with `yfinance` (`auto_adjust=True`) by `src/data.py::load_returns` the first time they are needed, then cached, so a later revision on Yahoo's side cannot change the results. The prices themselves are not committed because of Yahoo's terms of use; running `exp01` recreates them.

`processed/` holds `<TICKER>_returns.csv`: the price and the daily log return in percent, r_t = 100 ln(P_t / P_{t-1}).

The split is by date. The 2005–2019 history is used for training and tuning only, and the test sample runs from 2020-01-02 to 2025-12-31 (1,508 days); it was never used for any choice. I use ETFs rather than continuous futures because the WTI contract (CL=F) settled at a negative price on 20 April 2020, and a log return is simply undefined there.
