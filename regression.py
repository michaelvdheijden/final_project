"""
Ordinary least squares (OLS).

The estimate solves  (X'X) b = X'y,  so  b = (X'X)^-1 X'y.
"""

import math
from dataclasses import dataclass

import numpy as np


@dataclass
class RegressionResult:
    coefficients: list
    standard_errors: list
    t_statistics: list
    residuals: list
    residual_sum_of_squares: float
    number_of_observations: int
    number_of_parameters: int

    def akaike_information_criterion(self):
        """AIC = T ln(RSS / T) + 2P (the constant of the Gaussian likelihood is dropped)."""
        T = self.number_of_observations
        return T * math.log(self.residual_sum_of_squares / T) + 2 * self.number_of_parameters

    def bayesian_information_criterion(self):
        T = self.number_of_observations
        return T * math.log(self.residual_sum_of_squares / T) + self.number_of_parameters * math.log(T)


def constant_column(length):
    return [1.0] * length


def design_matrix(regressor_columns):
    """
    X: one column per regressor, one row per observation.
    """
    return np.column_stack(regressor_columns)


def ordinary_least_squares(dependent, regressor_columns):
    """
    Fit dependent = X b + error and return estimates, standard errors and residuals.
    """
    number_of_observations = len(dependent)
    number_of_parameters = len(regressor_columns)

    X = design_matrix(regressor_columns)
    y = np.array(dependent)

    inverse_of_xtx = np.linalg.inv(X.T @ X)
    coefficients = inverse_of_xtx @ (X.T @ y)

    residuals = y - X @ coefficients
    residual_sum_of_squares = residuals @ residuals

    error_variance = residual_sum_of_squares / (number_of_observations - number_of_parameters)
    standard_errors = [math.sqrt(error_variance * inverse_of_xtx[i, i]) for i in range(number_of_parameters)]
    t_statistics = [coefficient / error for coefficient, error in zip(coefficients, standard_errors)]

    return RegressionResult(
        coefficients=coefficients.tolist(),
        standard_errors=standard_errors,
        t_statistics=t_statistics,
        residuals=residuals.tolist(),
        residual_sum_of_squares=float(residual_sum_of_squares),
        number_of_observations=number_of_observations,
        number_of_parameters=number_of_parameters,
    )


def residual_sums_of_squares_for_nested_models(dependent, regressor_columns):
    """
    RSS of the models that use the first 1, 2, ..., all regressor columns.

    Used for lag selection, where we compare many regressions on the same rows
    that only differ by how many lag columns they include. Instead of building
    X'X again for each model, we build it once for the largest model; the
    smaller models' X'X is then its top-left corner. For any OLS fit,
    RSS = y'y - b'X'y, so no residuals are needed.

    Returns a dict {number_of_columns_used: RSS}.
    """
    X = design_matrix(regressor_columns)
    y = np.array(dependent)
    full_xtx = X.T @ X
    full_xty = X.T @ y
    yty = y @ y

    rss_by_model_size = {}
    for size in range(1, len(regressor_columns) + 1):
        xtx = full_xtx[:size, :size]
        xty = full_xty[:size]
        coefficients = np.linalg.inv(xtx) @ xty
        rss_by_model_size[size] = float(yty - coefficients @ xty)
    return rss_by_model_size
