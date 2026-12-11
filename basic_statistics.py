"""Basic statistics written out by hand: sums, means, variances, differences.

Only the square root and the natural logarithm come from Python's built-in
math module; everything else is plain loops over lists.
"""

import math


def total(values):
    running_sum = 0.0
    for value in values:
        running_sum += value
    return running_sum


def mean(values):
    return total(values) / len(values)


def variance(values, degrees_of_freedom_lost=1):
    """Sample variance. Use degrees_of_freedom_lost=0 for the population version."""
    average = mean(values)
    sum_of_squared_deviations = 0.0
    for value in values:
        sum_of_squared_deviations += (value - average) ** 2
    return sum_of_squared_deviations / (len(values) - degrees_of_freedom_lost)


def standard_deviation(values, degrees_of_freedom_lost=1):
    return math.sqrt(variance(values, degrees_of_freedom_lost))


def covariance(first_values, second_values, degrees_of_freedom_lost=1):
    first_average = mean(first_values)
    second_average = mean(second_values)
    sum_of_products = 0.0
    for first, second in zip(first_values, second_values):
        sum_of_products += (first - first_average) * (second - second_average)
    return sum_of_products / (len(first_values) - degrees_of_freedom_lost)


def correlation(first_values, second_values):
    return covariance(first_values, second_values) / (
        standard_deviation(first_values) * standard_deviation(second_values)
    )


def dot_product(first_values, second_values):
    running_sum = 0.0
    for first, second in zip(first_values, second_values):
        running_sum += first * second
    return running_sum


def first_differences(values):
    """Delta w_t = w_t - w_{t-1}. The result is one element shorter than the input."""
    differences = []
    for position in range(1, len(values)):
        differences.append(values[position] - values[position - 1])
    return differences


def quantile(values, probability):
    """Quantile with linear interpolation between the two nearest order statistics."""
    sorted_values = sorted(values)
    position = probability * (len(sorted_values) - 1)
    lower_index = int(position)
    upper_index = min(lower_index + 1, len(sorted_values) - 1)
    weight_of_upper = position - lower_index
    return (1 - weight_of_upper) * sorted_values[lower_index] + weight_of_upper * sorted_values[upper_index]


def median(values):
    return quantile(values, 0.5)


def standard_normal_cdf(z):
    """P(Z <= z) for a standard normal Z.

    Uses the polynomial approximation 26.2.17 from Abramowitz and Stegun (1964),
    Handbook of Mathematical Functions, accurate to about 7.5e-8.
    """
    if z < 0:
        return 1.0 - standard_normal_cdf(-z)
    p = 0.2316419
    b1, b2, b3, b4, b5 = 0.319381530, -0.356563782, 1.781477937, -1.821255978, 1.330274429
    t = 1.0 / (1.0 + p * z)
    density = math.exp(-z * z / 2.0) / math.sqrt(2.0 * math.pi)
    polynomial = t * (b1 + t * (b2 + t * (b3 + t * (b4 + t * b5))))
    return 1.0 - density * polynomial
