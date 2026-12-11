"""How does the window length N affect whether co-integration is detected?

Two angles:
1. Real data: slide windows of several lengths over a pair and count how
   often Engle-Granger rejects H0 (no co-integration).
2. Monte Carlo power (Hypothesis 2): simulate pairs that ARE co-integrated,
       x_t = x_{t-1} + nu_t,  s_t = phi * s_{t-1} + eta_t,  y_t = alpha + beta * x_t + s_t,
   and estimate the power p_hat(N, phi) with a Wilson interval. A chi-square
   test then checks whether power differs between window lengths.
"""

import math
import random
from dataclasses import dataclass

from basic_statistics import median, total
from critical_values import CHI_SQUARE_CRITICAL_VALUES_5_PERCENT
from engle_granger import engle_granger_test

TRADING_DAYS_PER_YEAR = 252


# ---------------------------------------------------------------- real data

@dataclass
class RollingWindowSummary:
    window_length_in_days: int
    number_of_windows: int
    number_rejected: int
    rejection_share: float
    median_beta_hat: float


def rolling_engle_granger(y, x, window_length_in_days, step_in_days=63, maximum_lag=None):
    """Engle-Granger (y on x) in every window of the given length, moving step_in_days at a time."""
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


# ---------------------------------------------------------------- simulation

def standard_normal_draw(random_generator):
    """One N(0, 1) draw by the Box-Muller transform from two uniform draws."""
    first_uniform = 1.0 - random_generator.random()  # in (0, 1], so the log is finite
    second_uniform = random_generator.random()
    return math.sqrt(-2.0 * math.log(first_uniform)) * math.cos(2.0 * math.pi * second_uniform)


def simulate_cointegrated_pair(number_of_days, phi, random_generator,
                               alpha=0.5, beta=1.0, shock_size_x=0.01, shock_size_spread=0.01):
    """One simulated pair (y, x) that is co-integrated by construction when |phi| < 1."""
    x, y = [], []
    previous_x, previous_spread = 0.0, 0.0
    for _ in range(number_of_days):
        current_x = previous_x + shock_size_x * standard_normal_draw(random_generator)
        current_spread = phi * previous_spread + shock_size_spread * standard_normal_draw(random_generator)
        x.append(current_x)
        y.append(alpha + beta * current_x + current_spread)
        previous_x, previous_spread = current_x, current_spread
    return y, x


@dataclass
class PowerEstimate:
    window_length_in_days: int
    phi: float
    replications: int
    rejections: int
    power: float
    wilson_lower: float
    wilson_upper: float


def wilson_interval(successes, trials, normal_quantile=1.96):
    """Wilson score interval for a proportion (reference R10)."""
    p_hat = successes / trials
    q, M = normal_quantile, trials
    centre = p_hat + q * q / (2 * M)
    half_width = q * math.sqrt(p_hat * (1 - p_hat) / M + q * q / (4 * M * M))
    denominator = 1 + q * q / M
    return (centre - half_width) / denominator, (centre + half_width) / denominator


def estimate_power(window_length_in_days, phi, replications, random_generator, maximum_lag=None):
    """p_hat(N, phi): share of simulated co-integrated pairs where Engle-Granger rejects at 5%."""
    rejections = 0
    for _ in range(replications):
        y, x = simulate_cointegrated_pair(window_length_in_days, phi, random_generator)
        if engle_granger_test(y, x, maximum_lag=maximum_lag).rejects_no_cointegration(0.05):
            rejections += 1
    lower, upper = wilson_interval(rejections, replications)
    return PowerEstimate(window_length_in_days, phi, replications, rejections,
                         rejections / replications, lower, upper)


def chi_square_test_equal_power(power_estimates):
    """Chi-square test of H0: equal power across window lengths (a J x 2 table).

    Returns (statistic, degrees_of_freedom, 5% critical value, reject H0?).
    """
    observed_table = [
        [estimate.rejections, estimate.replications - estimate.rejections] for estimate in power_estimates
    ]
    row_totals = [total(row) for row in observed_table]
    column_totals = [total([row[column] for row in observed_table]) for column in range(2)]
    grand_total = total(row_totals)

    statistic = 0.0
    for row_index, row in enumerate(observed_table):
        for column_index, observed in enumerate(row):
            expected = row_totals[row_index] * column_totals[column_index] / grand_total
            if expected > 0:
                statistic += (observed - expected) ** 2 / expected

    degrees_of_freedom = len(observed_table) - 1
    critical_value = CHI_SQUARE_CRITICAL_VALUES_5_PERCENT[degrees_of_freedom]
    return statistic, degrees_of_freedom, critical_value, statistic > critical_value


def power_study(window_lengths_in_days, phis, replications=200, seed=2026, maximum_lag=None):
    """Power for every (N, phi) combination, plus a chi-square test per phi."""
    random_generator = random.Random(seed)
    estimates_by_phi = {}
    for phi in phis:
        estimates_by_phi[phi] = [
            estimate_power(window_length, phi, replications, random_generator, maximum_lag)
            for window_length in window_lengths_in_days
        ]
    return estimates_by_phi
