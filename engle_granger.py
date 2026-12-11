"""Engle-Granger two-step co-integration test, written by hand.

Step 1: OLS  y_t = alpha + beta * x_t + s_t  gives the hedge ratio beta_hat
        and the estimated spread s_hat_t = y_t - alpha_hat - beta_hat * x_t.
Step 2: ADF regression on s_hat_t without a constant (OLS residuals already
        have mean zero):
            Delta s_hat_t = gamma * s_hat_{t-1} + sum delta_i * Delta s_hat_{t-i} + e_t
        H0: gamma = 0 (not co-integrated)   H1: gamma < 0 (co-integrated)
        tau is compared with Engle-Granger critical values (MacKinnon, N = 2),
        which are more negative than plain ADF ones because step 1 already
        made the residuals as stationary-looking as possible.
"""

from dataclasses import dataclass

from basic_statistics import correlation, mean
from critical_values import dickey_fuller_critical_values, dickey_fuller_p_value
from regression import constant_column, ordinary_least_squares
from unit_root_tests import dickey_fuller_regression


@dataclass
class EngleGrangerResult:
    dependent_name: str
    regressor_name: str
    alpha_hat: float
    beta_hat: float
    spread: list
    tau: float
    gamma_hat: float
    number_of_lags: int
    critical_values: dict
    p_value: float
    half_life_in_days: float

    def rejects_no_cointegration(self, significance_level=0.05):
        return self.tau < self.critical_values[significance_level]


def hedge_ratio_regression(y, x):
    """Step 1: alpha_hat, beta_hat and the spread s_hat_t, from the closed-form simple regression.

    beta_hat = sum (x_t - x_bar)(y_t - y_bar) / sum (x_t - x_bar)^2,  alpha_hat = y_bar - beta_hat * x_bar
    """
    x_bar, y_bar = mean(x), mean(y)
    sum_of_cross_deviations = 0.0
    sum_of_squared_x_deviations = 0.0
    for x_t, y_t in zip(x, y):
        sum_of_cross_deviations += (x_t - x_bar) * (y_t - y_bar)
        sum_of_squared_x_deviations += (x_t - x_bar) ** 2
    beta_hat = sum_of_cross_deviations / sum_of_squared_x_deviations
    alpha_hat = y_bar - beta_hat * x_bar
    spread = [y_t - alpha_hat - beta_hat * x_t for x_t, y_t in zip(x, y)]
    return alpha_hat, beta_hat, spread


def engle_granger_test(y, x, dependent_name="y", regressor_name="x", maximum_lag=None, number_of_lags=None):
    """Regress y on x, then test the spread for a unit root."""
    alpha_hat, beta_hat, spread = hedge_ratio_regression(y, x)
    adf_on_spread = dickey_fuller_regression(
        spread, include_constant=False, maximum_lag=maximum_lag, number_of_lags=number_of_lags
    )
    # MacKinnon's Engle-Granger surface is indexed by the sample size of the
    # levels regression minus one, which is also the statsmodels convention.
    critical_values = dickey_fuller_critical_values(number_of_series=2, number_of_observations=len(y) - 1)
    return EngleGrangerResult(
        dependent_name=dependent_name,
        regressor_name=regressor_name,
        alpha_hat=alpha_hat,
        beta_hat=beta_hat,
        spread=spread,
        tau=adf_on_spread.tau,
        gamma_hat=adf_on_spread.gamma,
        number_of_lags=adf_on_spread.number_of_lags,
        critical_values=critical_values,
        p_value=dickey_fuller_p_value(adf_on_spread.tau, number_of_series=2),
        half_life_in_days=adf_on_spread.half_life_in_days(),
    )


def engle_granger_both_directions(y, x, y_name="y", x_name="x", maximum_lag=None):
    """Run y on x and x on y. The two hedge ratios multiply to R^2, not to 1."""
    y_on_x = engle_granger_test(y, x, y_name, x_name, maximum_lag=maximum_lag)
    x_on_y = engle_granger_test(x, y, x_name, y_name, maximum_lag=maximum_lag)
    return y_on_x, x_on_y


def check_hedge_ratio_identity(y, x):
    """Returns (beta_y_on_x * beta_x_on_y, R^2); the two numbers should be equal."""
    _, beta_y_on_x, _ = hedge_ratio_regression(y, x)
    _, beta_x_on_y, _ = hedge_ratio_regression(x, y)
    return beta_y_on_x * beta_x_on_y, correlation(x, y) ** 2


def hedge_ratio_with_standard_ols(y, x):
    """Same step 1 through the general OLS routine (useful as a cross-check of the code).

    Its standard errors are NOT valid for I(1) regressors; see the reference, section on step 1.
    """
    fit = ordinary_least_squares(y, [constant_column(len(y)), x])
    return fit.coefficients[0], fit.coefficients[1]
