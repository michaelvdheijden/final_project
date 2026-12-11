"""Main script: every test in the plan, printed as a readable report.

    python run_analysis.py              # KO/PEP plus all pairs, no simulation
    python run_analysis.py --simulate   # also the Monte Carlo power study (about 1 minute)

Steps
1. Unit roots: ADF on log prices and on their daily changes (should be I(1)).
2. Hypothesis 1: Engle-Granger in both directions and the Johansen trace test
   for KO/PEP, on 2010-2024 and on the full sample.
3. The same tests for every pair in data/pairs.csv (same-industry vs controls).
4. Window length on real data: rolling windows of 1, 2, 3, 5 and 10 years.
5. Hypothesis 2 (with --simulate): power of Engle-Granger vs window length.
"""

import math
import sys

from engle_granger import check_hedge_ratio_identity, engle_granger_both_directions
from johansen import choose_var_lag_order_by_aic, johansen_trace_test
from load_data import list_pairs, load_pair
from unit_root_tests import order_of_integration_check
from window_length import (
    TRADING_DAYS_PER_YEAR,
    chi_square_test_equal_power,
    power_study,
    summarise_rolling_windows,
)

HYPOTHESIS_1_START = "2010-01-01"
HYPOTHESIS_1_END = "2024-12-31"


def heading(text):
    print()
    print(text)
    print("=" * len(text))


def describe_unit_root_checks(name, log_prices):
    levels_test, differences_test, classification = order_of_integration_check(log_prices)
    print(f"{name:>5}: levels tau = {levels_test.tau:7.3f} (p = {levels_test.p_value:.3f}, "
          f"5% cv {levels_test.critical_values[0.05]:.3f}),  "
          f"changes tau = {differences_test.tau:8.3f} (p = {differences_test.p_value:.3f})  ->  {classification}")


def describe_engle_granger(result):
    verdict = "co-integrated" if result.rejects_no_cointegration(0.05) else "not co-integrated"
    print(f"  EG {result.dependent_name} on {result.regressor_name}: beta_hat = {result.beta_hat:.4f}, "
          f"tau = {result.tau:.3f} (5% cv {result.critical_values[0.05]:.3f}, p = {result.p_value:.3f}), "
          f"lags = {result.number_of_lags}, half-life = {result.half_life_in_days:.1f} days  ->  {verdict}")


def describe_johansen(result):
    print(f"  Johansen (lagged changes = {result.number_of_lagged_changes}, T = {result.number_of_observations}): "
          f"eigenvalues = {result.eigenvalues[0]:.5f}, {result.eigenvalues[1]:.5f}")
    for rank_under_null, label in enumerate(["r = 0 ", "r <= 1"]):
        print(f"    H0 {label}: trace = {result.trace_statistics[rank_under_null]:7.3f}  "
              f"(5% cv {result.critical_values[rank_under_null][0.05]:.3f})")
    print(f"    estimated rank = {result.estimated_rank(0.05)}, Johansen hedge ratio = {result.hedge_ratio:.4f}")


def test_pair(first_ticker, second_ticker, start_date=None, end_date=None, show_unit_roots=True):
    dates, y, x = load_pair(first_ticker, second_ticker, start_date, end_date)
    print(f"{first_ticker}/{second_ticker}: {dates[0]} to {dates[-1]}, T = {len(y)} trading days")
    if show_unit_roots:
        describe_unit_root_checks(first_ticker, y)
        describe_unit_root_checks(second_ticker, x)

    y_on_x, x_on_y = engle_granger_both_directions(y, x, first_ticker, second_ticker)
    describe_engle_granger(y_on_x)
    describe_engle_granger(x_on_y)
    product_of_betas, r_squared = check_hedge_ratio_identity(y, x)
    print(f"  beta(y|x) * beta(x|y) = {product_of_betas:.4f} = R^2 = {r_squared:.4f}")

    var_lag_order = choose_var_lag_order_by_aic(y, x)
    johansen = johansen_trace_test(y, x, number_of_lagged_changes=max(var_lag_order - 1, 0))
    describe_johansen(johansen)
    return y_on_x, x_on_y, johansen


def window_length_on_real_data(first_ticker, second_ticker):
    _, y, x = load_pair(first_ticker, second_ticker)
    window_lengths = [years * TRADING_DAYS_PER_YEAR for years in (1, 2, 3, 5, 10)]
    print(f"{first_ticker} on {second_ticker}, windows moved forward one quarter (63 days) at a time")
    print(f"{'years':>6} {'windows':>8} {'rejected':>9} {'share':>7} {'median beta':>12}")
    for summary in summarise_rolling_windows(y, x, window_lengths):
        print(f"{summary.window_length_in_days / TRADING_DAYS_PER_YEAR:>6.0f} {summary.number_of_windows:>8} "
              f"{summary.number_rejected:>9} {summary.rejection_share:>7.2f} {summary.median_beta_hat:>12.3f}")


def simulated_power_study():
    window_lengths = [125, 250, 500, 1000, 2500]
    phis = [0.95, 0.98, 0.99]
    estimates_by_phi = power_study(window_lengths, phis, replications=200)
    for phi, estimates in estimates_by_phi.items():
        print(f"phi = {phi} (true half-life {-math.log(2) / math.log(phi):.0f} days)")
        for estimate in estimates:
            print(f"  N = {estimate.window_length_in_days:>5}: power = {estimate.power:.3f} "
                  f"[{estimate.wilson_lower:.3f}, {estimate.wilson_upper:.3f}]  "
                  f"({estimate.rejections}/{estimate.replications})")
        statistic, degrees_of_freedom, critical_value, rejects = chi_square_test_equal_power(estimates)
        print(f"  chi-square = {statistic:.2f}, df = {degrees_of_freedom}, 5% cv = {critical_value}  ->  "
              f"{'power differs between window lengths' if rejects else 'no evidence power differs'}")


def main():
    heading(f"Hypothesis 1: KO/PEP, {HYPOTHESIS_1_START[:4]}-{HYPOTHESIS_1_END[:4]}")
    test_pair("KO", "PEP", HYPOTHESIS_1_START, HYPOTHESIS_1_END)

    heading("KO/PEP, full sample")
    test_pair("KO", "PEP")

    heading("All pairs, full sample")
    for first_ticker, second_ticker, group in list_pairs():
        print(f"\n[{group}]")
        test_pair(first_ticker, second_ticker, show_unit_roots=False)

    heading("Window length on real data")
    window_length_on_real_data("KO", "PEP")

    if "--simulate" in sys.argv:
        heading("Hypothesis 2: Engle-Granger power vs window length (simulation)")
        simulated_power_study()


if __name__ == "__main__":
    main()
