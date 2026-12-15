"""
Johansen trace test for two series

VECM:  Delta z_t = Pi z_{t-1} + sum_{i=1..k-1} Gamma_i Delta z_{t-i} + mu + eps_t,   z_t = (y_t, x_t)'

Step 1. Regress Delta z_t on a constant and the lagged changes; keep the residuals R0.
Step 2. Regress z_{t-1} on the same regressors; keep the residuals R1.
Step 3. Moment matrices S00 = R0'R0 / T, S11 = R1'R1 / T, S01 = R0'R1 / T, S10 = S01'.
Step 4. The eigenvalues lambda_1 >= lambda_2 of S11^-1 S10 S00^-1 S01 are the squared
        canonical correlations between the (cleaned) changes and the (cleaned) levels.
Step 5. Trace statistic: lambda_trace(r0) = -T * sum_{i = r0+1..2} ln(1 - lambda_i).
        Test H0: r = 0 first; only if that is rejected, test H0: r <= 1.
The eigenvector of lambda_1, scaled so its first entry is 1, is the
co-integrating vector (1, -beta), so it also gives a hedge ratio.
"""

import math
from dataclasses import dataclass

import numpy as np

from basic_statistics import first_differences
from critical_values import JOHANSEN_TRACE_CRITICAL_VALUES
from regression import constant_column, ordinary_least_squares

NUMBER_OF_SERIES = 2


@dataclass
class JohansenResult:
    number_of_lagged_changes: int
    number_of_observations: int
    eigenvalues: list
    trace_statistics: list          # index 0: H0 r = 0, index 1: H0 r <= 1
    critical_values: list           # matching dicts {0.10: c, 0.05: c, 0.01: c}
    cointegrating_vector: list      # normalised as (1, -beta)
    hedge_ratio: float

    def estimated_rank(self, significance_level=0.05):
        """
        First test H0: rank = 0, then H0: rank <= 1
        (Return 2 if both are rejected)
        """
        for rank_under_null in range(NUMBER_OF_SERIES):
            if self.trace_statistics[rank_under_null] <= self.critical_values[rank_under_null][significance_level]:
                return rank_under_null
        return NUMBER_OF_SERIES


def short_run_regressors(changes_by_series, number_of_lagged_changes, rows):
    """
    Builds matrix with columns: 1 vector plus Delta z_{t-1}, ..., Delta z_{t-k+1}
    for every series.
    """
    columns = [constant_column(len(rows))]
    for lag in range(1, number_of_lagged_changes + 1):
        for changes in changes_by_series:
            columns.append([changes[j - lag] for j in rows])
    return columns


def residuals_after_removing(dependent, regressor_columns):
    """
    Return residuals after removing linear effects of short-run momentum
    and the constant mu.
    """
    return ordinary_least_squares(dependent, regressor_columns).residuals


def moment_matrix(first_residual_series, second_residual_series):
    """
    residual_series: list of reseries ([residuals_for_y, residuals_for_x])
    S_ab = A^T * B / T, where A and B hold one residual series per column.

    Each entry is the sample covariance between a residual series from A and one from B,
    telling us how cleaned changes and cleaned levels move together across T
    observations.
    """
    A = np.column_stack(first_residual_series)
    B = np.column_stack(second_residual_series)
    T = A.shape[0]
    return A.T @ B / T


def johansen_trace_test(y, x, number_of_lagged_changes=1):
    """
    Johansen trace test for z_t = (y_t, x_t)'

    number_of_lagged_changes is k - 1 in the VECM
    (the lag order of the VAR in levels minus one).
    """
    levels_by_series = [y, x]
    changes_by_series = [first_differences(series) for series in levels_by_series]

    # changes[j] = level[j + 1] - level[j], so "yesterday's level" for row j is level[j].
    rows = range(number_of_lagged_changes, len(changes_by_series[0]))
    regressors = short_run_regressors(changes_by_series, number_of_lagged_changes, rows)

    # Remove short term momentum
    cleaned_changes = []
    cleaned_levels = []
    for changes, levels in zip(changes_by_series, levels_by_series):
        cleaned_changes.append(residuals_after_removing([changes[j] for j in rows], regressors))
        cleaned_levels.append(residuals_after_removing([levels[j] for j in rows], regressors))

    T = len(rows)
    S00 = moment_matrix(cleaned_changes, cleaned_changes)
    S11 = moment_matrix(cleaned_levels, cleaned_levels)
    S01 = moment_matrix(cleaned_changes, cleaned_levels)
    S10 = S01.T

    # Generalized eigenvalue problem
    eigen_matrix = np.linalg.inv(S11) @ S10 @ np.linalg.inv(S00) @ S01
    eigenvalues_unsorted, eigenvectors_unsorted = np.linalg.eig(eigen_matrix)
    order_largest_first = np.argsort(eigenvalues_unsorted.real)[::-1]
    eigenvalues = eigenvalues_unsorted.real[order_largest_first].tolist()
    eigenvectors = eigenvectors_unsorted.real[:, order_largest_first]

    trace_statistics = []
    critical_values = []
    for rank_under_null in range(NUMBER_OF_SERIES):
        statistic = 0.0
        for eigenvalue in eigenvalues[rank_under_null:]:
            statistic += -T * math.log(1.0 - eigenvalue)
        trace_statistics.append(statistic)
        critical_values.append(JOHANSEN_TRACE_CRITICAL_VALUES[NUMBER_OF_SERIES - rank_under_null])

    vector = eigenvectors[:, 0]
    cointegrating_vector = [1.0, float(vector[1] / vector[0])]

    return JohansenResult(
        number_of_lagged_changes=number_of_lagged_changes,
        number_of_observations=T,
        eigenvalues=eigenvalues,
        trace_statistics=trace_statistics,
        critical_values=critical_values,
        cointegrating_vector=cointegrating_vector,
        hedge_ratio=-cointegrating_vector[1],
    )


def choose_var_lag_order_by_aic(y, x, maximum_lag_order=10):
    """
    Lag order p of a VAR in levels, z_t = c + A_1 z_{t-1} + ... + A_p z_{t-p} + eps_t, by AIC.

    AIC(p) = T ln det(Sigma_hat) + 2 * (number of estimated coefficients),
    with Sigma_hat the residual covariance (divided by T). All p are fitted on
    the same rows. The VECM then uses p - 1 lagged changes (at least 0).
    """
    levels_by_series = [y, x]
    rows = range(maximum_lag_order, len(y))
    T = len(rows)

    best_order, best_aic = None, math.inf
    for order in range(1, maximum_lag_order + 1):
        regressors = [constant_column(T)]
        for lag in range(1, order + 1):
            for levels in levels_by_series:
                regressors.append([levels[t - lag] for t in rows])

        residuals_by_equation = [
            residuals_after_removing([levels[t] for t in rows], regressors) for levels in levels_by_series
        ]
        residual_covariance = moment_matrix(residuals_by_equation, residuals_by_equation)
        number_of_coefficients = NUMBER_OF_SERIES * len(regressors)
        aic = T * math.log(np.linalg.det(residual_covariance)) + 2 * number_of_coefficients
        if aic < best_aic:
            best_order, best_aic = order, aic
    return best_order
