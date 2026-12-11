"""Compare the hand-written tests with statsmodels (only used here, never in the analysis).

    pip install statsmodels numpy
    python check_against_statsmodels.py

Each line prints our number, the statsmodels number and their difference.
Differences should be at rounding level (1e-6 or smaller).
"""

import numpy as np
from statsmodels.tsa.stattools import adfuller, coint
from statsmodels.tsa.vector_ar.vecm import coint_johansen

from engle_granger import engle_granger_test
from johansen import johansen_trace_test
from load_data import load_pair
from unit_root_tests import augmented_dickey_fuller_test


def compare(label, ours, theirs):
    print(f"{label:<45} ours = {ours:12.6f}   statsmodels = {theirs:12.6f}   difference = {ours - theirs:.2e}")


def check_pair(first_ticker, second_ticker, start_date=None, end_date=None):
    _, y, x = load_pair(first_ticker, second_ticker, start_date, end_date)
    print(f"\n{first_ticker}/{second_ticker} {start_date or 'start'} to {end_date or 'end'}")

    for name, series in [(first_ticker, y), (second_ticker, x)]:
        ours = augmented_dickey_fuller_test(series)
        tau, p_value, used_lag, nobs, critical_values, _ = adfuller(np.array(series), regression="c", autolag="AIC")
        compare(f"ADF {name} tau", ours.tau, tau)
        compare(f"ADF {name} p-value", ours.p_value, p_value)
        compare(f"ADF {name} lags", ours.regression.number_of_lags, used_lag)
        compare(f"ADF {name} 5% critical value", ours.critical_values[0.05], critical_values["5%"])

    for dependent_name, dependent, regressor in [(first_ticker, y, x), (second_ticker, x, y)]:
        ours = engle_granger_test(dependent, regressor)
        tau, p_value, critical_values = coint(np.array(dependent), np.array(regressor), trend="c", autolag="aic")
        compare(f"Engle-Granger {dependent_name} on other: tau", ours.tau, tau)
        compare(f"Engle-Granger {dependent_name} on other: p-value", ours.p_value, p_value)
        compare(f"Engle-Granger {dependent_name} on other: 5% cv", ours.critical_values[0.05], critical_values[1])

    for lagged_changes in (0, 1, 5):
        ours = johansen_trace_test(y, x, number_of_lagged_changes=lagged_changes)
        theirs = coint_johansen(np.column_stack([y, x]), det_order=0, k_ar_diff=lagged_changes)
        compare(f"Johansen k-1={lagged_changes}: trace r=0", ours.trace_statistics[0], theirs.lr1[0])
        compare(f"Johansen k-1={lagged_changes}: trace r<=1", ours.trace_statistics[1], theirs.lr1[1])
        compare(f"Johansen k-1={lagged_changes}: largest eigenvalue", ours.eigenvalues[0], theirs.eig[0])
        their_vector = theirs.evec[:, 0]
        compare(f"Johansen k-1={lagged_changes}: hedge ratio", ours.hedge_ratio, -their_vector[1] / their_vector[0])


if __name__ == "__main__":
    check_pair("KO", "PEP", "2010-01-01", "2024-12-31")
    check_pair("KO", "PEP")
    check_pair("XOM", "MSFT")
