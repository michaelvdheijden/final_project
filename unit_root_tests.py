"""
Augmented Dickey-Fuller (ADF) unit root test.

ADF regression (reference, eq. "ADF"):
    Delta w_t = [c] + gamma * w_{t-1} + sum_{i=1..k} delta_i * Delta w_{t-i} + e_t
H0: gamma = 0 (unit root, I(1))     H1: gamma < 0 (stationary, I(0))
Test statistic: tau = gamma_hat / se(gamma_hat), compared with Dickey-Fuller
(not Student t) critical values. The number of lags k is chosen by AIC.
"""

import math
from dataclasses import dataclass

from basic_statistics import first_differences
from critical_values import dickey_fuller_critical_values, dickey_fuller_p_value
from regression import constant_column, ordinary_least_squares, residual_sums_of_squares_for_nested_models


@dataclass
class DickeyFullerRegressionResult:
    tau: float
    gamma: float
    number_of_lags: int
    number_of_observations: int

    def persistence(self):
        """
        phi_hat = 1 + gamma_hat.
        """
        return 1.0 + self.gamma

    def half_life_in_days(self):
        """
        h_1/2 = -ln 2 / ln phi_hat; only meaningful when 0 < phi_hat < 1.
        """
        phi = self.persistence()
        if not 0.0 < phi < 1.0:
            return math.inf
        return -math.log(2.0) / math.log(phi)


@dataclass
class UnitRootTestResult:
    regression: DickeyFullerRegressionResult
    critical_values: dict
    p_value: float

    @property
    def tau(self):
        return self.regression.tau

    def rejects_unit_root(self, significance_level=0.05):
        return self.tau < self.critical_values[significance_level]


def schwert_maximum_lag(series_length, include_constant):
    """
    Largest lag tried: ceil(12 * (T/100)^(1/4)) (Schwert, 1989), as in statsmodels.
    """
    number_of_trend_terms = 1 if include_constant else 0
    rule_of_thumb = math.ceil(12.0 * (series_length / 100.0) ** 0.25)
    return min(series_length // 2 - number_of_trend_terms - 1, rule_of_thumb)


def build_adf_columns(series, number_of_lags, first_row):
    """
    Dependent variable and regressor columns of the ADF regression.

    changes[j] = series[j + 1] - series[j]. Row j of the regression explains
    changes[j] by the level series[j] (yesterday's level) and the earlier
    changes changes[j - 1], ..., changes[j - number_of_lags].
    Rows run from first_row to the last change, so every regression that uses
    the same first_row is fitted on exactly the same days.
    """
    changes = first_differences(series)
    rows = range(first_row, len(changes))

    dependent = [changes[j] for j in rows]
    yesterday_level = [series[j] for j in rows]
    lagged_changes = []
    for lag in range(1, number_of_lags + 1):
        lagged_changes.append([changes[j - lag] for j in rows])
    return dependent, yesterday_level, lagged_changes


def choose_number_of_lags_by_aic(series, include_constant, maximum_lag):
    """
    Fit k = 0, 1, ..., maximum_lag on the same rows and return the k with the lowest AIC.
    """
    dependent, yesterday_level, lagged_changes = build_adf_columns(series, maximum_lag, first_row=maximum_lag)
    leading_columns = [yesterday_level]
    if include_constant:
        leading_columns = [constant_column(len(dependent))] + leading_columns

    rss_by_model_size = residual_sums_of_squares_for_nested_models(dependent, leading_columns + lagged_changes)

    T = len(dependent)
    best_lag, best_aic = None, math.inf
    for lag in range(0, maximum_lag + 1):
        number_of_parameters = len(leading_columns) + lag
        aic = T * math.log(rss_by_model_size[number_of_parameters] / T) + 2 * number_of_parameters
        if aic < best_aic:
            best_lag, best_aic = lag, aic
    return best_lag


def dickey_fuller_regression(series, include_constant=True, maximum_lag=None, number_of_lags=None):
    """
    Run the ADF regression and return tau.

    If number_of_lags is given it is used as is. Otherwise lags are chosen by
    AIC from 0..maximum_lag, and the chosen model is then refitted on all
    rows it can use (the same procedure as statsmodels' adfuller).
    """
    if number_of_lags is None:
        if maximum_lag is None:
            maximum_lag = schwert_maximum_lag(len(series), include_constant)
        number_of_lags = choose_number_of_lags_by_aic(series, include_constant, maximum_lag)

    dependent, yesterday_level, lagged_changes = build_adf_columns(series, number_of_lags, first_row=number_of_lags)
    regressor_columns = [yesterday_level] + lagged_changes
    if include_constant:
        regressor_columns = regressor_columns + [constant_column(len(dependent))]

    fit = ordinary_least_squares(dependent, regressor_columns)
    gamma_position = 0
    return DickeyFullerRegressionResult(
        tau=fit.t_statistics[gamma_position],
        gamma=fit.coefficients[gamma_position],
        number_of_lags=number_of_lags,
        number_of_observations=fit.number_of_observations,
    )


def augmented_dickey_fuller_test(series, maximum_lag=None, number_of_lags=None):
    """
    ADF test with a constant on one observed series (for example log KO).

    Rejecting H0 (tau below the critical value) means the series looks stationary.
    """
    regression = dickey_fuller_regression(
        series, include_constant=True, maximum_lag=maximum_lag, number_of_lags=number_of_lags
    )
    return UnitRootTestResult(
        regression=regression,
        critical_values=dickey_fuller_critical_values(1, regression.number_of_observations),
        p_value=dickey_fuller_p_value(regression.tau, number_of_series=1),
    )


def order_of_integration_check(series, significance_level=0.05):
    """
    ADF on the levels and on the first differences.

    A series is classified I(1) when the levels keep their unit root but the
    differences reject it.
    """
    levels_test = augmented_dickey_fuller_test(series)
    differences_test = augmented_dickey_fuller_test(first_differences(series))
    if levels_test.rejects_unit_root(significance_level):
        classification = "I(0)"
    elif differences_test.rejects_unit_root(significance_level):
        classification = "I(1)"
    else:
        classification = "I(2) or higher"
    return levels_test, differences_test, classification
