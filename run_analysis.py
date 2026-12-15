"""
Main script:

Step 1. Unit roots: ADF on log prices and on their daily changes (should be I(1)).
Step 2. Hypothesis 1: Engle-Granger in both directions and the Johansen trace test
        for HD/LOW, on 2010-2024 and on the full sample.
Step 3. The same tests for every pair in data/pairs.csv (same-industry vs control).
Step 4. Window length on real data: rolling windows of 1, 2, 3, 5 and 10 years.
"""

from engle_granger import engle_granger_both_directions
from johansen import choose_var_lag_order_by_aic, johansen_trace_test
from load_data import list_pairs, load_pair
from unit_root_tests import order_of_integration_check
from window_length import TRADING_DAYS_PER_YEAR, summarise_rolling_windows

SIGNIFICANCE_LEVEL = 0.05
HYPOTHESIS_1_START = "2010-01-01"
HYPOTHESIS_1_END = "2024-12-31"


def heading(text):
    print()
    print(text)
    print("=" * len(text))


def print_test_line(test_name, values, conclusion):
    values_text = ", ".join(f"{name} = {value}" for name, value in values)
    print(f"  {test_name:<24} {values_text}  ->  {conclusion}")


def print_adf(name, test, what):
    values = [
        ("tau", f"{test.tau:.3f}"),
        ("p", f"{test.p_value:.3f}"),
        ("5% cv", f"{test.critical_values[SIGNIFICANCE_LEVEL]:.3f}"),
        ("lags", test.regression.number_of_lags),
    ]
    if test.rejects_unit_root(SIGNIFICANCE_LEVEL):
        conclusion = "reject H0: stationary"
    else:
        conclusion = "fail to reject H0: unit root"
    print_test_line(f"ADF {name} {what}", values, conclusion)


def print_unit_root_checks(name, log_prices):
    levels_test, differences_test, classification = order_of_integration_check(log_prices)
    print_adf(name, levels_test, "levels")
    print_adf(name, differences_test, "changes")
    print(f"  {'':<24} so {name} is {classification}")


def print_engle_granger(result):
    values = [
        ("beta", f"{result.beta_hat:.4f}"),
        ("tau", f"{result.tau:.3f}"),
        ("p", f"{result.p_value:.3f}"),
        ("5% cv", f"{result.critical_values[SIGNIFICANCE_LEVEL]:.3f}"),
        ("lags", result.number_of_lags),
        ("half-life", f"{result.half_life_in_days:.0f} days"),
    ]
    if result.rejects_no_cointegration(SIGNIFICANCE_LEVEL):
        conclusion = "reject H0: co-integrated"
    else:
        conclusion = "fail to reject H0: not co-integrated"
    print_test_line(f"EG {result.dependent_name} on {result.regressor_name}", values, conclusion)


def print_johansen(result, pair_name):
    values = [
        ("trace r=0", f"{result.trace_statistics[0]:.2f}"),
        ("5% cv", f"{result.critical_values[0][SIGNIFICANCE_LEVEL]:.2f}"),
        ("trace r<=1", f"{result.trace_statistics[1]:.2f}"),
        ("5% cv", f"{result.critical_values[1][SIGNIFICANCE_LEVEL]:.2f}"),
        ("lagged changes", result.number_of_lagged_changes),
        ("hedge ratio", f"{result.hedge_ratio:.4f}"),
    ]
    rank = result.estimated_rank(SIGNIFICANCE_LEVEL)
    if rank == 0:
        conclusion = "fail to reject H0 r=0: not co-integrated"
    elif rank == 1:
        conclusion = "reject H0 r=0, fail to reject H0 r<=1: co-integrated"
    else:
        conclusion = "reject both: both series look stationary"
    print_test_line(f"Johansen {pair_name}", values, conclusion)


def test_pair(first_ticker, second_ticker, start_date=None, end_date=None, show_unit_roots=True):
    dates, y, x = load_pair(first_ticker, second_ticker, start_date, end_date)
    pair_name = f"{first_ticker}/{second_ticker}"
    print(f"{pair_name}: {dates[0]} to {dates[-1]}, T = {len(y)} trading days")
    if show_unit_roots:
        print_unit_root_checks(first_ticker, y)
        print_unit_root_checks(second_ticker, x)

    y_on_x, x_on_y = engle_granger_both_directions(y, x, first_ticker, second_ticker)
    print_engle_granger(y_on_x)
    print_engle_granger(x_on_y)

    var_lag_order = choose_var_lag_order_by_aic(y, x)
    johansen = johansen_trace_test(y, x, number_of_lagged_changes=max(var_lag_order - 1, 0))
    print_johansen(johansen, pair_name)
    return y_on_x, x_on_y, johansen


def window_length_on_real_data(first_ticker, second_ticker):
    _, y, x = load_pair(first_ticker, second_ticker)
    window_lengths = [years * TRADING_DAYS_PER_YEAR for years in (1, 2, 3, 5, 10)]
    print(f"EG {first_ticker} on {second_ticker}, windows moved forward one quarter (63 days) at a time")
    for summary in summarise_rolling_windows(y, x, window_lengths):
        years = summary.window_length_in_days / TRADING_DAYS_PER_YEAR
        values = [
            ("windows", summary.number_of_windows),
            ("rejected", summary.number_rejected),
            ("median beta", f"{summary.median_beta_hat:.3f}"),
        ]
        print_test_line(f"{years:.0f}-year windows", values, f"{summary.rejection_share:.0%} co-integrated")


def main():
    heading(f"Hypothesis 1: HD/LOW, {HYPOTHESIS_1_START[:4]}-{HYPOTHESIS_1_END[:4]}")
    test_pair("HD", "LOW", HYPOTHESIS_1_START, HYPOTHESIS_1_END)

    heading("HD/LOW, full sample")
    test_pair("HD", "LOW")

    heading("All pairs, full sample")
    for first_ticker, second_ticker, group in list_pairs():
        print(f"\n[{group}]")
        test_pair(first_ticker, second_ticker, show_unit_roots=False)

    heading("Window length on real data")
    window_length_on_real_data("HD", "LOW")


if __name__ == "__main__":
    main()
