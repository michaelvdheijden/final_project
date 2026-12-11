"""Read a pair file from data/pairs/ with the csv module."""

import csv
import os

DATA_FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")


def load_pair(first_ticker, second_ticker, start_date=None, end_date=None):
    """Dates and log adjusted closes of one pair, for example load_pair("KO", "PEP").

    Dates are ISO strings (YYYY-MM-DD), so they can be compared as text.
    start_date and end_date are inclusive and optional.
    """
    path = os.path.join(DATA_FOLDER, "pairs", f"{first_ticker}_{second_ticker}.csv")
    dates, first_log_prices, second_log_prices = [], [], []
    with open(path, newline="") as file:
        for row in csv.DictReader(file):
            date = row["Date"]
            if start_date is not None and date < start_date:
                continue
            if end_date is not None and date > end_date:
                continue
            dates.append(date)
            first_log_prices.append(float(row[f"log_{first_ticker}"]))
            second_log_prices.append(float(row[f"log_{second_ticker}"]))
    return dates, first_log_prices, second_log_prices


def list_pairs():
    """All pairs in data/pairs.csv as (first_ticker, second_ticker, group)."""
    path = os.path.join(DATA_FOLDER, "pairs.csv")
    with open(path, newline="") as file:
        return [(row["ticker_a"], row["ticker_b"], row["group"]) for row in csv.DictReader(file)]
