"""
How does the window length N affect whether co-integration is detected?

Slide windows of several lengths over a pair and count how often
Engle-Granger rejects H0 (no co-integration).
"""

from dataclasses import dataclass

from basic_statistics import median
from engle_granger import engle_granger_test

TRADING_DAYS_PER_YEAR = 252


@dataclass
class RollingWindowSummary:
    window_length_in_days: int
    number_of_windows: int
    number_rejected: int
    rejection_share: float
    median_beta_hat: float


def rolling_engle_granger(y, x, window_length_in_days, step_in_days=63, maximum_lag=None):
    """
    Engle-Granger (y on x) in every window of the given length, moving step_in_days at a time.
    """
    results = []
    start = 0
    while start + window_length_in_days <= len(y):
        end = start + window_length_in_days
        results.append(engle_granger_test(y[start:end], x[start:end], maximum_lag=maximum_lag))
        start += step_in_days
    return results


def summarise_rolling_windows(y, x, window_lengths_in_days, step_in_days=63, maximum_lag=None):
    summaries = []
    for window_length in window_lengths_in_days:
        results = rolling_engle_granger(y, x, window_length, step_in_days, maximum_lag)
        if not results:
            continue
        number_rejected = 0
        for result in results:
            if result.rejects_no_cointegration(0.05):
                number_rejected += 1
        summaries.append(
            RollingWindowSummary(
                window_length_in_days=window_length,
                number_of_windows=len(results),
                number_rejected=number_rejected,
                rejection_share=number_rejected / len(results),
                median_beta_hat=median([result.beta_hat for result in results]),
            )
        )
    return summaries
