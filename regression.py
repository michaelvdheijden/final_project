"""Ordinary least squares (OLS) by hand, via the normal equations.

The estimate solves  (X'X) b = X'y,  so  b = (X'X)^-1 X'y.
Regressors are passed as a list of columns, for example
    [constant_column, yesterday_level_column, lagged_change_column]
because building columns is how the time-series code thinks about them.
"""

import math
from dataclasses import dataclass

from basic_statistics import dot_product
from matrix_operations import invert_matrix, leading_block, matrix_vector_multiply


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


def cross_product_matrix(regressor_columns):
    """X'X: entry (i, j) is the dot product of column i and column j."""
    count = len(regressor_columns)
    cross_products = [[0.0] * count for _ in range(count)]
    for i in range(count):
        for j in range(i, count):
            value = dot_product(regressor_columns[i], regressor_columns[j])
            cross_products[i][j] = value
            cross_products[j][i] = value
    return cross_products


def cross_product_with_dependent(regressor_columns, dependent):
    """X'y: one dot product per regressor column."""
    return [dot_product(column, dependent) for column in regressor_columns]


def fitted_values(regressor_columns, coefficients):
    length = len(regressor_columns[0])
    fitted = [0.0] * length
    for column, coefficient in zip(regressor_columns, coefficients):
        for row in range(length):
            fitted[row] += coefficient * column[row]
    return fitted


def ordinary_least_squares(dependent, regressor_columns):
    """Fit dependent = X b + error and return estimates, standard errors and residuals."""
    number_of_observations = len(dependent)
    number_of_parameters = len(regressor_columns)

    inverse_of_xtx = invert_matrix(cross_product_matrix(regressor_columns))
    coefficients = matrix_vector_multiply(inverse_of_xtx, cross_product_with_dependent(regressor_columns, dependent))

    fitted = fitted_values(regressor_columns, coefficients)
    residuals = [observed - fit for observed, fit in zip(dependent, fitted)]
    residual_sum_of_squares = dot_product(residuals, residuals)

    error_variance = residual_sum_of_squares / (number_of_observations - number_of_parameters)
    standard_errors = [math.sqrt(error_variance * inverse_of_xtx[i][i]) for i in range(number_of_parameters)]
    t_statistics = [coefficient / error for coefficient, error in zip(coefficients, standard_errors)]

    return RegressionResult(
        coefficients=coefficients,
        standard_errors=standard_errors,
        t_statistics=t_statistics,
        residuals=residuals,
        residual_sum_of_squares=residual_sum_of_squares,
        number_of_observations=number_of_observations,
        number_of_parameters=number_of_parameters,
    )


def residual_sums_of_squares_for_nested_models(dependent, regressor_columns):
    """RSS of the models that use the first 1, 2, ..., all regressor columns.

    Used for lag selection, where we compare many regressions on the same rows
    that only differ by how many lag columns they include. Instead of building
    X'X again for each model, we build it once for the largest model; the
    smaller models' X'X is then its top-left corner. For any OLS fit,
    RSS = y'y - b'X'y, so no residuals are needed.

    Returns a dict {number_of_columns_used: RSS}.
    """
    full_xtx = cross_product_matrix(regressor_columns)
    full_xty = cross_product_with_dependent(regressor_columns, dependent)
    yty = dot_product(dependent, dependent)

    rss_by_model_size = {}
    for size in range(1, len(regressor_columns) + 1):
        xtx = leading_block(full_xtx, size)
        xty = full_xty[:size]
        coefficients = matrix_vector_multiply(invert_matrix(xtx), xty)
        rss_by_model_size[size] = yty - dot_product(coefficients, xty)
    return rss_by_model_size
