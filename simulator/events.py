"""Small helpers shared by the simulator.

One event = one future row of transactions.parquet. Time is kept as seconds since
start_date while simulating and turned into a real timestamp at the end.
"""
import numpy as np

DAY = 24 * 60 * 60  # seconds in a day
HOUR = 60 * 60


def make_event(t, txn_type, device, city, amount=None, frac=None, category="none",
               recipient="none", scenario="none", attack_id=-1, anomaly="none"):
    """Either `amount` (fixed money) or `frac` (this share of the balance at that moment).

    Fraud uses `frac` because "almost the whole balance" depends on what is on the account
    when the attack happens. The real amount is computed later, in generate.apply_balance().
    """
    return {
        "t": int(t),
        "txn_type": txn_type,
        "merchant_category": category,
        "recipient_id": recipient,
        "device_id": device,
        "city": city,
        "amount": amount,
        "frac": frac,
        "is_fraud": int(scenario != "none"),
        "fraud_scenario": scenario,
        "attack_id": attack_id,
        "normal_anomaly": anomaly,
    }


def times_in_windows(rng, windows, n):
    """n random seconds-of-day inside active-hour windows, e.g. [[7, 9], [18, 23]].

    A longer window gets proportionally more operations.
    """
    starts = np.array([s for s, _ in windows], dtype=float)
    lengths = np.array([e - s for s, e in windows], dtype=float)
    which = rng.choice(len(windows), size=n, p=lengths / lengths.sum())
    seconds = (starts[which] + rng.random(n) * lengths[which]) * HOUR
    return np.minimum(seconds.astype(int), DAY - 1)


def lognormal(rng, median, sigma, n=None):
    """Money amounts: most are near the median, a few are much bigger (long right tail)."""
    return median * np.exp(sigma * rng.standard_normal(n))


def other_city(rng, cities, home):
    """A random city that is not the user's home city."""
    options = [c for c in cities if c != home]
    return str(options[rng.integers(len(options))])
