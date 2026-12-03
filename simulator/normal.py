"""Honest behavior: incomes, everyday payments, transfers, cash, and "normal anomalies"."""
import numpy as np
import pandas as pd

from simulator.events import DAY, HOUR, lognormal, make_event, other_city, times_in_windows
from simulator.users import MERCHANTS_PER_CATEGORY, merchant_id, new_merchants, new_recipient

P_USUAL_MERCHANT = 0.9    # 10% of payments go to some other merchant: novelty alone is not fraud
P_USUAL_RECIPIENT = 0.95
P_MAIN_DEVICE = 0.85      # if the user has 2 devices, the second one is used sometimes


def _incomes(user, persona, cfg, rng):
    days = cfg["days"]
    day_of_month = pd.date_range(cfg["start_date"], periods=days, freq="D").day.to_numpy()
    events = []
    for inc in persona["income"]:
        if "days_of_month" in inc:
            pay_days = np.flatnonzero(np.isin(day_of_month, inc["days_of_month"]))
        else:  # irregular income, e.g. entrepreneur
            pay_days = np.flatnonzero(rng.random(days) < inc["prob_per_day"])
        for d in pay_days:
            t = d * DAY + int(rng.integers(9 * HOUR, 18 * HOUR))
            amount = float(lognormal(rng, inc["median"], inc["sigma"]))
            # Incoming money does not come from the user's device, so device_id = "none"
            events.append(make_event(t, "income", "none", user.home_city, amount=amount,
                                     category=inc["kind"]))
    return events


def _spending(user, rate, median, sigma, persona, cfg, rng):
    """How many operations each day (Poisson), at what time and for how much."""
    days = cfg["days"]
    counts = rng.poisson(rate, size=days)
    n = int(counts.sum())
    if n == 0:
        return None
    day_idx = np.repeat(np.arange(days), counts)
    t = day_idx * DAY + times_in_windows(rng, persona["active_hours"], n)
    amounts = lognormal(rng, median, sigma, n)
    use_second = (len(user.devices) > 1) & (rng.random(n) > P_MAIN_DEVICE)
    devices = np.where(use_second, user.devices[-1], user.devices[0])
    return n, t, amounts, devices


def normal_events(user, persona, cfg, rng):
    events = _incomes(user, persona, cfg, rng)
    city = user.home_city

    for category, (rate, median, sigma) in persona["payments"].items():
        out = _spending(user, rate, median, sigma, persona, cfg, rng)
        if out is None:
            continue
        n, t, amounts, devices = out
        usual = user.merchants[category]
        usual_pick = rng.integers(len(usual), size=n)
        random_pick = rng.integers(MERCHANTS_PER_CATEGORY, size=n)
        is_usual = rng.random(n) < P_USUAL_MERCHANT
        for i in range(n):
            merchant = usual[usual_pick[i]] if is_usual[i] else merchant_id(category, random_pick[i])
            events.append(make_event(t[i], "card_payment", devices[i], city, amount=float(amounts[i]),
                                     category=category, recipient=merchant))

    rate, median, sigma = persona["p2p"]
    out = _spending(user, rate, median, sigma, persona, cfg, rng)
    if out is not None:
        n, t, amounts, devices = out
        usual_pick = rng.integers(len(user.recipients), size=n)
        is_usual = rng.random(n) < P_USUAL_RECIPIENT
        for i in range(n):
            recipient = user.recipients[usual_pick[i]] if is_usual[i] else new_recipient(rng)
            events.append(make_event(t[i], "p2p_transfer", devices[i], city, amount=float(amounts[i]),
                                     recipient=recipient))

    rate, median, sigma = persona["cash"]
    out = _spending(user, rate, median, sigma, persona, cfg, rng)
    if out is not None:
        n, t, amounts, devices = out
        for i in range(n):
            events.append(make_event(t[i], "cash_withdrawal", devices[i], city, amount=float(amounts[i])))

    return events


def add_normal_anomalies(events, user, persona, cfg, rng):
    """Honest clients doing suspicious-looking things. Only after the warmup period.

    Each anomaly is marked in the `normal_anomaly` column, so evaluation can count
    how many honest travellers / big buyers a model blocks for nothing.
    """
    probs = cfg["normal_anomaly_probs"]
    warm, days = cfg["warmup_days"], cfg["days"]
    cities = list(cfg["cities"])

    def random_day():
        return int(rng.integers(warm, days - 5))

    def daytime(d):
        return d * DAY + int(rng.integers(10 * HOUR, 20 * HOUR))

    if rng.random() < probs["travel"]:
        d0 = random_day()
        t0, t1 = d0 * DAY, (d0 + int(rng.integers(2, 5))) * DAY
        trip_city = other_city(rng, cities, user.home_city)
        for e in events:
            if t0 <= e["t"] < t1 and e["txn_type"] != "income":
                e["city"] = trip_city
                e["normal_anomaly"] = "travel"
        hotel = new_merchants(rng, user, "hotel", 1)[0]
        events.append(make_event(t0 + 15 * HOUR, "card_payment", user.own_device(t0), trip_city,
                                 amount=float(lognormal(rng, 600000, 0.4)), category="hotel",
                                 recipient=hotel, anomaly="travel"))

    if rng.random() < probs["big_purchase"]:
        t = daytime(random_day())
        shop = new_merchants(rng, user, "electronics", 1)[0]
        events.append(make_event(t, "card_payment", user.own_device(t), user.home_city,
                                 frac=float(rng.uniform(0.3, 0.7)), category="electronics",
                                 recipient=shop, anomaly="big_purchase"))

    if rng.random() < probs["night_transfer"]:
        t = random_day() * DAY + int(rng.integers(0, 5 * HOUR))
        amount = persona["p2p"][1] * float(rng.uniform(2, 5))
        relative = user.recipients[int(rng.integers(len(user.recipients)))]
        events.append(make_event(t, "p2p_transfer", user.own_device(t), user.home_city,
                                 amount=amount, recipient=relative, anomaly="night_transfer"))

    if rng.random() < probs["new_merchant"]:
        t = daytime(random_day())
        category = list(persona["payments"])[int(rng.integers(len(persona["payments"])))]
        shop = new_merchants(rng, user, category, 1)[0]
        amount = persona["payments"][category][1] * float(rng.uniform(1.0, 2.5))
        events.append(make_event(t, "card_payment", user.own_device(t), user.home_city,
                                 amount=amount, category=category, recipient=shop,
                                 anomaly="new_merchant"))

    # New phone goes last: from that moment every own operation uses the new device
    if rng.random() < probs["new_device"]:
        t0 = random_day() * DAY
        new_dev = user.new_device()
        user.phone_change = (t0, new_dev)
        marked = 0
        for e in sorted(events, key=lambda e: e["t"]):
            if e["t"] >= t0 and e["device_id"] != "none":
                e["device_id"] = new_dev
                if marked < 3 and e["normal_anomaly"] == "none":  # first operations from the new phone
                    e["normal_anomaly"] = "new_device"
                    marked += 1
    return events
