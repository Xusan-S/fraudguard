"""Small helpers shared by the simulator.

One event = one future row of transactions.parquet. Time is kept as seconds since
start_date while simulating and turned into a real timestamp at the end.
"""
import numpy as np

DAY = 24 * 60 * 60  # seconds in a day
HOUR = 60 * 60

# Card payments in these categories are made online / in an app, so they have a network.
# Other categories are paid at a card terminal (network "none").
ONLINE_CATEGORIES = {"online_shop", "utilities", "taxi", "games"}
APP = "app"  # placeholder: the user's usual network is filled in later by assign_networks()


def default_network(txn_type, category):
    if txn_type == "p2p_transfer":
        return APP
    if txn_type == "card_payment" and category in ONLINE_CATEGORIES:
        return APP
    return "none"


def make_event(t, txn_type, device, city, amount=None, frac=None, category="none",
               recipient="none", scenario="none", attack_id=-1, anomaly="none",
               network=None, cap_frac=None):
    """Either `amount` (fixed money) or `frac` (this share of the balance at that moment).

    Fraud uses `frac` because "almost the whole balance" depends on what is on the account
    when the attack happens. `cap_frac` = fixed amount, but never more than this share of
    the balance. The real amount is computed later, in generate.apply_balance().
    """
    return {
        "t": int(t),
        "txn_type": txn_type,
        "merchant_category": category,
        "recipient_id": recipient,
        "device_id": device,
        "city": city,
        "network": network if network is not None else default_network(txn_type, category),
        "amount": amount,
        "frac": frac,
        "cap_frac": cap_frac,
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


def pick(rng, options):
    return options[int(rng.integers(len(options)))]


def other_city(rng, cities, home):
    """A random city that is not the user's home city."""
    return str(pick(rng, [c for c in cities if c != home]))
