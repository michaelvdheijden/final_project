"""Hard-coded critical values and p-value approximations from published tables.

Sources
-------
* ADF and Engle-Granger critical values: MacKinnon, J. G. (2010),
  "Critical Values for Cointegration Tests", Queen's Economics Department
  Working Paper No. 1227, Table 2 (response surfaces, "constant, no trend").
* ADF and Engle-Granger p-values: MacKinnon, J. G. (1994), "Approximate
  Asymptotic Distribution Functions for Unit-Root and Cointegration Tests",
  Journal of Business & Economic Statistics 12(2), 167-176, Table 3.
* Johansen trace test: MacKinnon, J. G., Haug, A. A. and Michelis, L. (1999),
  "Numerical Distribution Functions of Likelihood Ratio Tests for
  Cointegration", Journal of Applied Econometrics 14(5), 563-577
  (unrestricted constant). These are the values statsmodels uses; the older
  Osterwald-Lenum (1992) Table 1 values are very close (15.41 and 3.76 at 5%).
* Chi-square: standard table of the upper 5% points.

In the tables below, "number_of_series" is MacKinnon's N: 1 for a plain ADF
test on one series, 2 for an Engle-Granger test on the residuals of a
regression of one series on one other.
"""

from basic_statistics import standard_normal_cdf

SIGNIFICANCE_LEVELS = (0.01, 0.05, 0.10)

# Response surface c(T) = b_inf + b1 / T + b2 / T^2 + b3 / T^3, case "constant, no trend".
MACKINNON_2010_RESPONSE_SURFACE_WITH_CONSTANT = {
    1: {
        0.01: (-3.43035, -6.5393, -16.786, -79.433),
        0.05: (-2.86154, -2.8903, -4.234, -40.040),
        0.10: (-2.56677, -1.5384, -2.809, 0.0),
    },
    2: {
        0.01: (-3.89644, -10.9519, -22.527, 0.0),
        0.05: (-3.33613, -6.1101, -6.823, 0.0),
        0.10: (-3.04445, -4.2412, -2.720, 0.0),
    },
}


def dickey_fuller_critical_values(number_of_series, number_of_observations):
    """Finite-sample critical values {0.01: c, 0.05: c, 0.10: c} for the ADF / Engle-Granger tau."""
    T = number_of_observations
    critical_values = {}
    for level in SIGNIFICANCE_LEVELS:
        b_infinity, b1, b2, b3 = MACKINNON_2010_RESPONSE_SURFACE_WITH_CONSTANT[number_of_series][level]
        critical_values[level] = b_infinity + b1 / T + b2 / T ** 2 + b3 / T ** 3
    return critical_values


# MacKinnon (1994): p = Phi(polynomial in tau). One polynomial for the left tail
# (tau <= tau_switch) and a cubic for the rest. Beyond tau_min / tau_max the
# p-value is set to 0 / 1. Case "constant, no trend".
MACKINNON_1994_P_VALUE_TABLE_WITH_CONSTANT = {
    1: {
        "tau_min": -18.83,
        "tau_max": 2.74,
        "tau_switch": -1.61,
        "left_tail_coefficients": (2.1659, 1.4412, 0.038269),
        "right_part_coefficients": (1.7339, 0.93202, -0.12745, -0.010368),
    },
    2: {
        "tau_min": -18.86,
        "tau_max": 0.92,
        "tau_switch": -2.62,
        "left_tail_coefficients": (2.92, 1.5012, 0.039796),
        "right_part_coefficients": (2.1945, 0.64695, -0.29198, -0.042377),
    },
}


def evaluate_polynomial(coefficients, x):
    """coefficients[0] + coefficients[1] * x + coefficients[2] * x^2 + ..."""
    result = 0.0
    for power, coefficient in enumerate(coefficients):
        result += coefficient * x ** power
    return result


def dickey_fuller_p_value(tau, number_of_series):
    table = MACKINNON_1994_P_VALUE_TABLE_WITH_CONSTANT[number_of_series]
    if tau <= table["tau_min"]:
        return 0.0
    if tau >= table["tau_max"]:
        return 1.0
    if tau <= table["tau_switch"]:
        coefficients = table["left_tail_coefficients"]
    else:
        coefficients = table["right_part_coefficients"]
    return standard_normal_cdf(evaluate_polynomial(coefficients, tau))


# Johansen trace test, two series, unrestricted constant.
# Key: number of series minus the rank under H0 (2 for H0: r = 0, 1 for H0: r <= 1).
JOHANSEN_TRACE_CRITICAL_VALUES = {
    2: {0.10: 13.4294, 0.05: 15.4943, 0.01: 19.9349},
    1: {0.10: 2.7055, 0.05: 3.8415, 0.01: 6.6349},
}

# Upper 5% points of the chi-square distribution, by degrees of freedom.
CHI_SQUARE_CRITICAL_VALUES_5_PERCENT = {
    1: 3.841, 2: 5.991, 3: 7.815, 4: 9.488, 5: 11.070,
    6: 12.592, 7: 14.067, 8: 15.507, 9: 16.919, 10: 18.307,
}
