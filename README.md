# Co-integration analysis

## How to use

1. Add your price data as CSV files to the `data/` folder. Each pair file is named `TICKERA_TICKERB.csv` and has the columns `Date`, `log_TICKERA` and `log_TICKERB`.
2. List the pairs you want to analyse in `data/pairs.csv` (columns `ticker_a,ticker_b,group`).
3. Run the analysis:

   ```
   python run_analysis.py
   ```
