"""Honest behavior: incomes, everyday payments, transfers, cash, and "normal anomalies"."""
import numpy as np
import pandas as pd

from simulator.events import (APP, DAY, HOUR, lognormal, make_event, other_city, pick,
                              times_in_windows)
from simulator.geo import DATACENTERS, TRAVEL_ABROAD
from simulator.users import MERCHANTS_PER_CATEGORY, merchant_id, new_merchants, new_recipient

P_USUAL_MERCHANT = 0.9    # 10% of payments go to some other merchant: novelty alone is not fraud
P_USUAL_RECIPIENT = 0.95
P_MAIN_DEVICE = 0.85      # if the user has 2 devices, the second one is used sometimes
SESSION_CATEGORIES = {"cafe", "groceries", "online_shop", "restaurant", "pharmacy", "taxi"}
# Categories bought both in shops and online: this share of payments is made in the app.
# Without honest online electronics, "electronics + VPN / datacenter" would only ever mean fraud
# (attackers cash out by buying phones online).
PARTLY_ONLINE = {"electronics": 0.5}
FLIGHT_GAP = 5 * HOUR     # no operations while the user is on the way to another city
DEVICE_ANOMALIES = ("new_device", "second_device", "borrowed_device")


def _windows(user, persona):
    windows = list(persona["active_hours"])
    if user.night_owl and windows != [[0, 24]]:
        windows.append([0, 2])
    return windows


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
            amount = float(lognormal(rng, inc["median"], inc["sigma"])) * user.spend
            # Incoming money does not come from the user's device, so device_id = "none"
            events.append(make_event(t, "income", "none", user.home_city, amount=amount,
                                     category=inc["kind"]))
    return events


def _spending(user, rate, median, sigma, persona, cfg, rng):
    """How many operations each day (Poisson), at what time and for how much."""
    days = cfg["days"]
    counts = rng.poisson(rate * user.activity, size=days)
    n = int(counts.sum())
    if n == 0:
        return None
    day_idx = np.repeat(np.arange(days), counts)
    t = day_idx * DAY + times_in_windows(rng, _windows(user, persona), n)
    amounts = lognormal(rng, median, sigma, n) * user.spend
    use_second = (len(user.devices) > 1) & (rng.random(n) > P_MAIN_DEVICE)
    devices = np.where(use_second, user.devices[-1], user.devices[0])
    return n, t, amounts, devices


def _pay(user, category, rng):
    usual = user.merchants.get(category)
    if usual and rng.random() < P_USUAL_MERCHANT:
        return usual[int(rng.integers(len(usual)))]
    return merchant_id(category, rng.integers(MERCHANTS_PER_CATEGORY))


def normal_events(user, persona, cfg, rng):
    events = _incomes(user, persona, cfg, rng)
    city = user.home_city

    for category, (rate, median, sigma) in persona["payments"].items():
        out = _spending(user, rate, median, sigma, persona, cfg, rng)
        if out is None:
            continue
        n, t, amounts, devices = out
        online_share = PARTLY_ONLINE.get(category)
        for i in range(n):
            network = None
            if online_share is not None:
                network = APP if rng.random() < online_share else "none"
            events.append(make_event(t[i], "card_payment", devices[i], city, amount=float(amounts[i]),
                                     category=category, recipient=_pay(user, category, rng),
                                     network=network))

    rate, median, sigma = persona["p2p"]
    out = _spending(user, rate, median, sigma, persona, cfg, rng)
    if out is not None:
        n, t, amounts, devices = out
        for i in range(n):
            usual = rng.random() < P_USUAL_RECIPIENT
            recipient = pick(rng, user.recipients) if usual else new_recipient(rng)
            events.append(make_event(t[i], "p2p_transfer", devices[i], city, amount=float(amounts[i]),
                                     recipient=recipient))

    rate, median, sigma = persona["cash"]
    out = _spending(user, rate, median, sigma, persona, cfg, rng)
    if out is not None:
        n, t, amounts, devices = out
        for i in range(n):
            events.append(make_event(t[i], "cash_withdrawal", devices[i], city, amount=float(amounts[i])))

    events += _bursts(user, persona, cfg, rng)
    return events


def _bursts(user, persona, cfg, rng):
    """Honest bursts of activity: shopping sessions and paying friends back after dinner.

    Without them only card testing would ever make several operations within minutes.
    """
    noise = cfg["honest_noise"]
    days, events = cfg["days"], []
    windows = _windows(user, persona)
    categories = [c for c in persona["payments"] if c in SESSION_CATEGORIES]

    n_sessions = rng.poisson(noise["shopping_sessions_per_week"] / 7 * days * user.activity)
    for _ in range(n_sessions if categories else 0):
        t0 = int(rng.integers(days)) * DAY + int(times_in_windows(rng, windows, 1)[0])
        times = t0 + np.sort(rng.integers(0, int(rng.integers(20, 41)) * 60, size=int(rng.integers(3, 7))))
        for t in times:
            category = pick(rng, categories)
            amount = persona["payments"][category][1] * user.spend * float(rng.uniform(0.5, 1.5))
            events.append(make_event(t, "card_payment", user.devices[0], user.home_city, amount=amount,
                                     category=category, recipient=_pay(user, category, rng)))

    n_payback = rng.poisson(noise["p2p_bursts_per_month"] / 30 * days)
    for _ in range(n_payback):
        t0 = int(rng.integers(days)) * DAY + int(times_in_windows(rng, windows, 1)[0])
        times = t0 + np.sort(rng.integers(0, 15 * 60, size=int(rng.integers(2, 5))))
        for t in times:
            recipient = pick(rng, user.recipients) if rng.random() < 0.7 else new_recipient(rng)
            amount = persona["p2p"][1] * user.spend * float(rng.uniform(0.3, 1.0))
            events.append(make_event(t, "p2p_transfer", user.devices[0], user.home_city,
                                     amount=amount, recipient=recipient))
    return events


def _relocate(events, start, end, city, label):
    """The user is in `city` from `start` to `end`. While travelling there and back
    (FLIGHT_GAP before each move) the user makes no operations."""
    kept = []
    for e in events:
        t = e["t"]
        if e["txn_type"] != "income":
            if start - FLIGHT_GAP <= t < start or end - FLIGHT_GAP <= t < end:
                continue  # on the way
            if start <= t < end - FLIGHT_GAP:
                e["city"] = city
                e["normal_anomaly"] = label
        kept.append(e)
    events[:] = kept


def add_normal_anomalies(events, user, persona, cfg, rng):
    """Honest clients doing suspicious-looking things. Only after the warmup period.

    Each anomaly is marked in the `normal_anomaly` column, so evaluation can count
    how many honest travellers / big buyers a model blocks for nothing.
    All random numbers are drawn even when an anomaly does not happen, so one anomaly
    never changes the others.
    """
    probs = cfg["normal_anomaly_probs"]
    warm, days = cfg["warmup_days"], cfg["days"]
    cities = list(cfg["cities"])

    def happens(name):
        return rng.random() < probs[name]

    def random_day():
        return int(rng.integers(warm, days - 8))

    def daytime(d):
        return d * DAY + int(rng.integers(10 * HOUR, 20 * HOUR))

    if happens("travel"):  # 2-4 days in another city of Uzbekistan
        d0 = random_day()
        start, end = d0 * DAY + 14 * HOUR, (d0 + int(rng.integers(2, 5))) * DAY + 14 * HOUR
        trip_city = other_city(rng, cities, user.home_city)
        _relocate(events, start, end, trip_city, "travel")
        hotel = new_merchants(rng, user, "hotel", 1)[0]
        events.append(make_event(start + 2 * HOUR, "card_payment", user.own_device(start), trip_city,
                                 amount=float(lognormal(rng, 600000, 0.4)), category="hotel",
                                 recipient=hotel, anomaly="travel"))

    if happens("travel_abroad"):  # 3-7 days abroad: new country, but the speed is normal
        d0 = random_day()
        start, end = d0 * DAY + 14 * HOUR, (d0 + int(rng.integers(3, 8))) * DAY + 14 * HOUR
        abroad = pick(rng, TRAVEL_ABROAD)
        _relocate(events, start, end, abroad, "travel_abroad")
        hotel = new_merchants(rng, user, "hotel", 1)[0]
        events.append(make_event(start + 3 * HOUR, "card_payment", user.own_device(start), abroad,
                                 amount=float(lognormal(rng, 1500000, 0.4)) * user.spend, category="hotel",
                                 recipient=hotel, anomaly="travel_abroad"))

    if happens("big_purchase"):
        t = daytime(random_day())
        shop = new_merchants(rng, user, "electronics", 1)[0]
        events.append(make_event(t, "card_payment", user.own_device(t), user.home_city,
                                 frac=float(rng.uniform(0.3, 0.7)), category="electronics",
                                 recipient=shop, anomaly="big_purchase"))

    if happens("large_new_recipient"):  # rent deposit, buying a used car part, ...
        t = daytime(random_day())
        events.append(make_event(t, "p2p_transfer", user.own_device(t), user.home_city,
                                 frac=float(rng.uniform(0.2, 0.5)), recipient=new_recipient(rng),
                                 anomaly="large_new_recipient"))

    if happens("night_transfer"):
        t = random_day() * DAY + int(rng.integers(0, 5 * HOUR))
        amount = persona["p2p"][1] * user.spend * float(rng.uniform(2, 5))
        events.append(make_event(t, "p2p_transfer", user.own_device(t), user.home_city,
                                 amount=amount, recipient=pick(rng, user.recipients),
                                 anomaly="night_transfer"))

    if happens("new_merchant"):
        t = daytime(random_day())
        category = pick(rng, list(persona["payments"]))
        shop = new_merchants(rng, user, category, 1)[0]
        amount = persona["payments"][category][1] * user.spend * float(rng.uniform(1.0, 2.5))
        events.append(make_event(t, "card_payment", user.own_device(t), user.home_city,
                                 amount=amount, category=category, recipient=shop,
                                 anomaly="new_merchant"))

    if happens("own_loan"):
        # The client takes a micro-loan himself. Often he spends it at once, like a fraudster
        # would, so time alone does not separate them; WHERE the money goes does:
        #   45% - within minutes to a known person (repays family, helps a relative),
        #         sometimes (20% of these) to a new person (pays a private seller)
        #   30% - within an hour on a purchase in a shop / online shop
        #   25% - later (3 h - 3 days) on a purchase
        t0 = daytime(random_day())
        loan = float(lognormal(rng, 5_000_000, 0.5)) * user.spend
        events.append(make_event(t0, "income", "none", user.home_city, amount=loan,
                                 category="microloan", anomaly="own_loan"))
        how = rng.random()
        to_new_person = rng.random() < 0.2
        delay_now = int(rng.integers(5 * 60, 60 * 60))
        delay_later = int(rng.integers(3 * HOUR, 3 * DAY))
        share = float(rng.uniform(0.5, 0.95))
        shop = new_merchants(rng, user, "electronics", 1)[0]
        online = rng.random() < 0.4
        if how < 0.45:
            t1 = t0 + delay_now
            recipient = new_recipient(rng) if to_new_person else pick(rng, user.recipients)
            events.append(make_event(t1, "p2p_transfer", user.own_device(t1), user.home_city,
                                     amount=loan * share, cap_frac=0.95, recipient=recipient,
                                     anomaly="own_loan"))
        else:
            t1 = t0 + (delay_now if how < 0.75 else delay_later)
            events.append(make_event(t1, "card_payment", user.own_device(t1), user.home_city,
                                     amount=loan * share, cap_frac=0.95, category="electronics",
                                     recipient=shop, network="app" if online else "none",
                                     anomaly="own_loan"))

    if happens("small_online_burst"):  # games, subscriptions: looks like card testing
        t0 = daytime(random_day())
        n = int(rng.integers(3, 7))
        shops = new_merchants(rng, user, "games", 2) + user.merchants.get("online_shop", [])[:1]
        for t in t0 + np.sort(rng.integers(0, int(rng.integers(2, 9)) * 60, size=n)):
            events.append(make_event(t, "card_payment", user.own_device(t), user.home_city,
                                     amount=float(rng.uniform(5000, 50000)), category="games",
                                     recipient=pick(rng, shops), anomaly="small_online_burst"))

    if happens("borrowed_device"):  # phone died, one operation from a friend's phone
        t = daytime(random_day())
        recipient = pick(rng, user.recipients) if rng.random() < 0.5 else new_recipient(rng)  # e.g. paying a seller
        events.append(make_event(t, "p2p_transfer", user.new_device(), user.home_city,
                                 amount=persona["p2p"][1] * user.spend * float(rng.uniform(1, 4)),
                                 recipient=recipient, anomaly="borrowed_device"))

    # Device changes go last: from that moment on, own operations use the new device
    second_on = happens("second_device")
    d_second = random_day() * DAY
    phone_on = happens("new_device")
    t_phone = random_day() * DAY
    if second_on:  # tablet / web login, used for a quarter of app operations
        tablet = user.new_device()
        marked = 0
        for e in sorted(events, key=lambda e: e["t"]):
            if e["t"] >= d_second and e["network"] == APP and e["device_id"] in user.devices and rng.random() < 0.25:
                e["device_id"] = tablet
                if marked < 3 and e["normal_anomaly"] == "none":
                    e["normal_anomaly"] = "second_device"
                    marked += 1

    if phone_on:  # new phone for good
        new_dev = user.new_device()
        old = user.own_device(t_phone)
        user.phone_change = (t_phone, new_dev)
        marked = 0
        for e in sorted(events, key=lambda e: e["t"]):
            if e["t"] >= t_phone and e["device_id"] == old:
                e["device_id"] = new_dev
                if marked < 3 and e["normal_anomaly"] == "none":
                    e["normal_anomaly"] = "new_device"
                    marked += 1
    return events


def assign_networks(events, user, cfg, rng):
    """Fill in the network of app operations from the user's habits.

    VPN users send part of their app operations through a VPN: the bank then sees the
    operation in the VPN's city (e.g. Frankfurt) minutes after one in Tashkent. That is an
    honest "impossible travel", marked as normal_anomaly = "vpn".
    Corporate proxy users send part of their app operations from a datacenter IP
    (normal_anomaly = "corporate_proxy"), so a datacenter network is not proof of fraud.
    """
    warmup_end = cfg["warmup_days"] * DAY

    # Corporate proxy / cloud VPN users: honest operations from a datacenter IP (office proxy,
    # remote desktop). Without them, network = datacenter would only ever mean fraud.
    # Drawn here, from the network random stream, so no other part of the data moves.
    is_proxy_user = rng.random() < cfg["normal_anomaly_probs"].get("corporate_proxy", 0.0)
    proxy_share = float(rng.uniform(0.2, 0.6))
    proxy_cities = ["Tashkent"] + DATACENTERS  # local cloud or abroad
    proxy_city = str(proxy_cities[int(rng.integers(len(proxy_cities)))])
    if not (cfg["normal_anomalies"] and is_proxy_user):
        proxy_share = 0.0

    for e in events:
        if e["network"] != APP:
            continue
        e["network"] = ["mobile", "home_wifi", "public_wifi"][rng.choice(3, p=user.net_probs)]
        if e["city"] != user.home_city and e["normal_anomaly"] in ("travel", "travel_abroad"):
            e["network"] = "mobile"  # roaming / local SIM while travelling
        # A VPN / proxy user keeps it on with a new phone, a tablet or a friend's phone too.
        # Without this, "new device + VPN / datacenter" would only ever mean fraud.
        # Those operations keep their device label (new_device, ...), the others get vpn / corporate_proxy.
        can_hide = (not e["is_fraud"] and e["t"] >= warmup_end
                    and e["normal_anomaly"] in ("none",) + DEVICE_ANOMALIES)
        vpn = rng.random() < user.vpn_share
        if vpn and can_hide:
            e["network"] = "vpn"
            e["city"] = user.vpn_city
            if e["normal_anomaly"] == "none":
                e["normal_anomaly"] = "vpn"
        elif rng.random() < proxy_share and can_hide:
            e["network"] = "datacenter"  # corporate proxy / cloud VPN: honest datacenter IP
            e["city"] = proxy_city
            if e["normal_anomaly"] == "none":
                e["normal_anomaly"] = "corporate_proxy"
    return events
