"""Fraud scenarios. Each function returns the events of ONE attack on one user.

Schemes follow publicly described fraud patterns (Central Bank of Uzbekistan, Ministry of
Internal Affairs cases, UK Finance typology), not any bank's internal rules.
Sources: docs/data_design.md.

Seen in training:    ato_cashout, card_testing, sim_swap, loan_in_your_name
Only in test_unseen: slow_drain, social_engineering, investment_scam
"""
import numpy as np

from simulator.events import APP, DAY, HOUR, make_event, other_city, pick, times_in_windows
from simulator.geo import DATACENTERS, VPN_EXITS
from simulator.users import new_merchants, new_recipient


def _start_day(rng, cfg, length_days=1):
    """A day after warmup, leaving room for the whole attack before the data ends."""
    return int(rng.integers(cfg["warmup_days"], cfg["days"] - length_days))


def _uniform(rng, lo_hi):
    return float(rng.uniform(*lo_hi))


def _int(rng, lo_hi):
    return int(rng.integers(lo_hi[0], lo_hi[1] + 1))


def _choice(rng, probs):
    """probs: {name: probability} -> one name."""
    names = list(probs)
    p = np.array([probs[n] for n in names], dtype=float)
    return names[rng.choice(len(names), p=p / p.sum())]


def _sequential_fracs(rng, n, total):
    """Split `total` (share of the starting balance) into n transfers.

    make_event's frac is a share of the balance at that moment, which shrinks after each
    transfer, so share s_i of the start balance becomes s_i / (what is left) at step i.
    """
    shares = rng.dirichlet(np.ones(n)) * total
    left, fracs = 1.0, []
    for s in shares:
        fracs.append(float(s / left))
        left -= s
    return fracs


def _times_after(rng, t0, n, window_sec):
    """n sorted moments in [t0, t0 + window]."""
    return t0 + np.sort(rng.integers(0, max(1, int(window_sec)), size=n))


def _after_income(rng, cfg, events, max_delay_hours=3):
    """A moment 0-3 h after the salary / pension came in (the trojan sees the SMS about it),
    or None if there was no income after warmup."""
    warm, days = cfg["warmup_days"], cfg["days"]
    paydays = [e["t"] for e in events if e["txn_type"] == "income" and not e["is_fraud"]
               and e["merchant_category"] != "microloan" and warm * DAY <= e["t"] < (days - 1) * DAY]
    if not paydays:
        return None
    return pick(rng, paydays) + int(rng.integers(5 * 60, max_delay_hours * HOUR))


def _attacker_network(rng, user, cfg, probs):
    """Where the attacker's connection comes from -> (network, city the bank sees)."""
    network = _choice(rng, probs)
    if network == "vpn":
        return network, pick(rng, VPN_EXITS)
    if network == "datacenter":
        return network, pick(rng, DATACENTERS)
    city = user.home_city if rng.random() < 0.5 else other_city(rng, list(cfg["cities"]), user.home_city)
    return network, city


def ato_cashout(user, persona, p, cfg, rng, attack_id, events):
    """Account takeover, e.g. after a malicious APK from Telegram stole the SMS codes.

    How the attacker gets in (method):
      new_device     - logs in from his own phone / server
      remote_access  - controls the victim's own phone (the trojan), so the device is old
      sleeper        - his device first appears days earlier with a tiny payment
    Cash-out: transfers to 1-3 new recipients, or an expensive phone bought online to resell.
    When: right after the salary / pension came in, or minutes after the user's own operation in
    Uzbekistan while the attacker connects from abroad (the bank sees an impossible travel), or random.
    """
    warm, days = cfg["warmup_days"], cfg["days"]
    when = _choice(rng, p["timing_probs"])
    own_ops = [e["t"] for e in events if warm * DAY <= e["t"] < (days - 1) * DAY
               and e["txn_type"] != "income" and e["city"] == user.home_city and not e["is_fraud"]]
    t_income = _after_income(rng, cfg, events)
    if when == "after_income" and t_income is not None:
        t0 = t_income
    elif when == "after_user_op" and own_ops:
        t0 = pick(rng, own_ops) + int(rng.integers(10 * 60, 40 * 60))
    else:
        d = _start_day(rng, cfg)
        night = rng.random() < p["night_prob"]
        t0 = d * DAY + int(rng.integers(0, 5 * HOUR) if night else rng.integers(8 * HOUR, 22 * HOUR))

    method = _choice(rng, p["method_probs"])
    attack = []
    if method == "remote_access":
        device, network, city = user.own_device(t0), APP, user.home_city
    else:
        device = user.new_device()
        network, city = _attacker_network(rng, user, cfg, p["network_probs"])
        if method == "sleeper":
            t_sleep = t0 - int(rng.integers(1 * DAY, 5 * DAY))
            if t_sleep < warm * DAY:  # never in warmup, and not glued to its last second
                t_sleep = warm * DAY + int(rng.integers(HOUR, 12 * HOUR))
            shop = new_merchants(rng, user, "online_shop", 1)[0]
            if t_sleep < t0 - HOUR:
                attack.append(make_event(t_sleep, "card_payment", device, city, amount=_uniform(rng, [5000, 30000]),
                                         category="online_shop", recipient=shop, network=network,
                                         scenario="ato_cashout", attack_id=attack_id))

    if rng.random() < p["phone_cashout_prob"]:
        shop = new_merchants(rng, user, "electronics", 1)[0]
        net = APP if network == APP else network
        attack.append(make_event(t0, "card_payment", device, city, frac=_uniform(rng, p["balance_frac"]),
                                 category="electronics", recipient=shop, network=net,
                                 scenario="ato_cashout", attack_id=attack_id))
        return attack

    n = _int(rng, p["n_recipients"])
    fracs = _sequential_fracs(rng, n, _uniform(rng, p["balance_frac"]))
    window = p["window_min"] * 60 * (1 if rng.random() > p["slow_prob"] else int(rng.integers(2, 4)))
    for t, f in zip(_times_after(rng, t0, n, window), fracs):
        attack.append(make_event(t, "p2p_transfer", device, city, frac=f, recipient=new_recipient(rng),
                                 network=network, scenario="ato_cashout", attack_id=attack_id))
    return attack


def card_testing(user, persona, p, cfg, rng, attack_id, events):
    """Stolen card details: tiny payments in unknown online shops, then a big purchase."""
    d = _start_day(rng, cfg)
    t0 = d * DAY + int(rng.integers(0, DAY - 3 * HOUR))
    device = user.new_device()
    network, city = _attacker_network(rng, user, cfg, p["network_probs"])
    n = _int(rng, p["n_tests"])
    slow = rng.random() < p["slow_prob"]
    window = (rng.integers(30, 121) if slow else p["window_min"]) * 60
    times = _times_after(rng, t0, n, window)
    shops = new_merchants(rng, user, "online_shop", n)
    events_ = [make_event(t, "card_payment", device, city, amount=_uniform(rng, p["test_amount"]),
                          category="online_shop", recipient=shops[i % len(shops)], network=network,
                          scenario="card_testing", attack_id=attack_id)
               for i, t in enumerate(times)]
    delay = rng.integers(HOUR, 6 * HOUR) if rng.random() < p["late_big_prob"] else rng.integers(60, 600)
    big_shop = new_merchants(rng, user, "electronics", 1)[0]
    events_.append(make_event(int(times[-1]) + int(delay), "card_payment", device, city,
                              frac=_uniform(rng, p["big_balance_frac"]), category="electronics",
                              recipient=big_shop, network=network,
                              scenario="card_testing", attack_id=attack_id))
    return events_


def sim_swap(user, persona, p, cfg, rng, attack_id, events):
    """SIM swap: the attacker gets the victim's number on a new SIM, logs in from a new device,
    sends a series of transfers and takes cash, often in another city."""
    d = _start_day(rng, cfg)
    t0 = d * DAY + int(rng.integers(0, 16 * HOUR))
    t_income = _after_income(rng, cfg, events)
    if rng.random() < p["after_income_prob"] and t_income is not None:
        t0 = t_income
    device = user.new_device()
    cities = list(cfg["cities"])
    network = "vpn" if rng.random() < p["vpn_prob"] else "mobile"
    city = pick(rng, VPN_EXITS) if network == "vpn" else user.home_city
    n = _int(rng, p["n_transfers"])
    fracs = _sequential_fracs(rng, n, _uniform(rng, p["balance_frac"]))
    window = p["window_min"] * 60 * (1 if rng.random() > p["slow_prob"] else int(rng.integers(2, 5)))
    times = _times_after(rng, t0, n, window)
    one_mule = rng.random() < p["one_mule_prob"]  # all transfers to the same account
    mule = new_recipient(rng)
    events_ = [make_event(t, "p2p_transfer", device, city, frac=f,
                          recipient=mule if one_mule else new_recipient(rng),
                          network=network, scenario="sim_swap", attack_id=attack_id)
               for t, f in zip(times, fracs)]
    lo, hi = p["cash_delay_hours"]
    t_cash = int(times[-1]) + int(rng.integers(lo * HOUR, hi * HOUR))
    cash_city = other_city(rng, cities, user.home_city) if rng.random() < p["cash_other_city_prob"] else user.home_city
    events_.append(make_event(t_cash, "cash_withdrawal", device, cash_city,
                              frac=_uniform(rng, p["cash_balance_frac"]),
                              scenario="sim_swap", attack_id=attack_id))
    return events_


def slow_drain(user, persona, p, cfg, rng, attack_id, events):
    """Old device, one small transfer a day to ONE new recipient for several days.

    Every single transfer looks normal; only the history shows the pattern.
    """
    n_days = _int(rng, p["n_days"])
    d0 = _start_day(rng, cfg, length_days=n_days + 1)
    mule = new_recipient(rng)
    p2p_median = persona["p2p"][1] * user.spend
    seconds = times_in_windows(rng, persona["active_hours"], n_days)
    attack = []
    for k in range(n_days):
        t = (d0 + k) * DAY + int(seconds[k])
        attack.append(make_event(t, "p2p_transfer", user.own_device(t), user.home_city,
                                 amount=p2p_median * _uniform(rng, p["amount_x_p2p_median"]),
                                 recipient=mule, scenario="slow_drain", attack_id=attack_id))
    return attack


def social_engineering(user, persona, p, cfg, rng, attack_id, events):
    """The client is talked into sending money himself. Own device, own network, home city:
    the persuasion is not in the data. Variants:
      safe_account - a caller 'from the bank' says the money is in danger: 1-2 big transfers
      loan         - '...someone is taking a loan in your name, take it yourself first and send it
                     to a safe account': the client takes a micro-loan and sends it out within minutes
      invoice      - entrepreneurs only: a 'supplier' sends new bank details, the client pays a usual
                     supplier-size sum to a new account
    """
    variant = _choice(rng, p["variant_probs_entrepreneur"] if user.persona == "entrepreneur" else p["variant_probs"])
    d = _start_day(rng, cfg)
    t0 = d * DAY + int(rng.integers(p["hours"][0] * HOUR, p["hours"][1] * HOUR))
    safe_account = new_recipient(rng)

    if variant == "loan":
        loan = float(rng.lognormal(np.log(p["loan_median"]), 0.5)) * user.spend
        t1 = t0 + int(rng.integers(5 * 60, 30 * 60))
        return [make_event(t0, "income", "none", user.home_city, amount=loan, category="microloan",
                           scenario="social_engineering", attack_id=attack_id),
                make_event(t1, "p2p_transfer", user.own_device(t1), user.home_city,
                           amount=loan * _uniform(rng, [0.9, 1.3]), cap_frac=0.98, recipient=safe_account,
                           scenario="social_engineering", attack_id=attack_id)]

    if variant == "invoice":
        n = _int(rng, [1, 2])
        amount = persona["p2p"][1] * user.spend * _uniform(rng, p["invoice_x_p2p_median"])
        return [make_event(t, "p2p_transfer", user.own_device(t), user.home_city, amount=amount / n,
                           cap_frac=0.9, recipient=safe_account,
                           scenario="social_engineering", attack_id=attack_id)
                for t in _times_after(rng, t0, n, 2 * HOUR)]

    n = _int(rng, p["n_transfers"])
    fracs = _sequential_fracs(rng, n, _uniform(rng, p["balance_frac"]))
    return [make_event(t, "p2p_transfer", user.own_device(t), user.home_city, frac=f,
                       recipient=safe_account, scenario="social_engineering", attack_id=attack_id)
            for t, f in zip(_times_after(rng, t0, n, 30 * 60), fracs)]


def investment_scam(user, persona, p, cfg, rng, attack_id, events):
    """Fake trader / pyramid: the client himself sends growing sums to ONE new recipient
    every few days ('your profit is growing, invest more'). Each transfer alone looks like
    an ordinary transfer; the growth over time is the signal."""
    n = _int(rng, p["n_transfers"])
    gaps = rng.integers(p["gap_days"][0], p["gap_days"][1] + 1, size=n - 1)
    span = int(gaps.sum())
    d0 = _start_day(rng, cfg, length_days=span + 1)
    trader = new_recipient(rng)
    base = persona["p2p"][1] * user.spend * _uniform(rng, p["first_x_p2p_median"])
    growth = _uniform(rng, p["growth"])
    days = d0 + np.concatenate([[0], np.cumsum(gaps)])
    attack = []
    for k, d in enumerate(days):
        t = int(d) * DAY + int(rng.integers(10 * HOUR, 20 * HOUR))
        attack.append(make_event(t, "p2p_transfer", user.own_device(t), user.home_city,
                                 amount=base * growth ** k, cap_frac=0.9, recipient=trader,
                                 scenario="investment_scam", attack_id=attack_id))
    return attack


def loan_in_your_name(user, persona, p, cfg, rng, attack_id, events):
    """With the victim's stolen data the attacker takes an online micro-loan in his name.
    The loan arrives, and 5-30 min later almost all of it leaves to new recipients.
    The money taken is the loan, not the user's own balance."""
    d = _start_day(rng, cfg)
    t0 = d * DAY + int(rng.integers(0, DAY - 2 * HOUR))
    loan = float(rng.lognormal(np.log(p["loan_median"]), 0.5)) * user.spend
    attack = [make_event(t0, "income", "none", user.home_city, amount=loan, category="microloan",
                         scenario="loan_in_your_name", attack_id=attack_id)]
    if rng.random() < p["remote_access_prob"]:
        device, network, city = user.own_device(t0), APP, user.home_city
    else:
        device = user.new_device()
        network, city = _attacker_network(rng, user, cfg, p["network_probs"])
    n = _int(rng, p["n_transfers"])
    shares = rng.dirichlet(np.ones(n)) * _uniform(rng, p["loan_share_out"])
    times = _times_after(rng, t0 + int(rng.integers(5 * 60, 30 * 60)), n, 20 * 60)
    for t, share in zip(times, shares):
        attack.append(make_event(t, "p2p_transfer", device, city, amount=loan * float(share), cap_frac=0.98,
                                 recipient=new_recipient(rng), network=network,
                                 scenario="loan_in_your_name", attack_id=attack_id))
    return attack


SCENARIOS = {
    "ato_cashout": ato_cashout,
    "card_testing": card_testing,
    "sim_swap": sim_swap,
    "slow_drain": slow_drain,
    "social_engineering": social_engineering,
    "investment_scam": investment_scam,
    "loan_in_your_name": loan_in_your_name,
}
