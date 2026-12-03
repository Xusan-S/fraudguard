"""Fraud scenarios. Each function returns the events of ONE attack on one user.

Schemes are based on publicly described fraud patterns (news, bank and regulator reports),
not on any bank's internal rules. Sources: see simulator/README.md.

Seen in training:    ato_cashout, card_testing, sim_swap
Only in test_unseen: slow_drain, social_engineering
"""
import numpy as np

from simulator.events import DAY, HOUR, make_event, other_city, times_in_windows
from simulator.users import new_merchants, new_recipient


def _start_day(rng, cfg, length_days=1):
    """A day after warmup, leaving room for the whole attack before the data ends."""
    return int(rng.integers(cfg["warmup_days"], cfg["days"] - length_days))


def _uniform(rng, lo_hi):
    return float(rng.uniform(*lo_hi))


def _int(rng, lo_hi):
    return int(rng.integers(lo_hi[0], lo_hi[1] + 1))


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
    return t0 + np.sort(rng.integers(0, window_sec, size=n))


def ato_cashout(user, persona, p, cfg, rng, attack_id):
    """Account takeover: new device, then most of the balance to 1-3 new recipients within an hour."""
    d = _start_day(rng, cfg)
    if rng.random() < p["night_prob"]:
        t0 = d * DAY + int(rng.integers(0, 5 * HOUR))
    else:
        t0 = d * DAY + int(rng.integers(8 * HOUR, 22 * HOUR))
    device = user.new_device()
    city = user.home_city if rng.random() < p["same_city_prob"] else other_city(rng, list(cfg["cities"]), user.home_city)
    n = _int(rng, p["n_recipients"])
    fracs = _sequential_fracs(rng, n, _uniform(rng, p["balance_frac"]))
    times = _times_after(rng, t0, n, p["window_min"] * 60)
    return [make_event(t, "p2p_transfer", device, city, frac=f, recipient=new_recipient(rng),
                       scenario="ato_cashout", attack_id=attack_id)
            for t, f in zip(times, fracs)]


def card_testing(user, persona, p, cfg, rng, attack_id):
    """Stolen card details: 3-10 tiny payments in unknown online shops within minutes, then a big one."""
    d = _start_day(rng, cfg)
    t0 = d * DAY + int(rng.integers(0, DAY - HOUR))
    device = user.new_device()
    city = other_city(rng, list(cfg["cities"]), user.home_city) if rng.random() < p["other_city_prob"] else user.home_city
    n = _int(rng, p["n_tests"])
    times = _times_after(rng, t0, n, p["window_min"] * 60)
    shops = new_merchants(rng, user, "online_shop", n)
    events = [make_event(t, "card_payment", device, city, amount=_uniform(rng, p["test_amount"]),
                         category="online_shop", recipient=shops[i % len(shops)],
                         scenario="card_testing", attack_id=attack_id)
              for i, t in enumerate(times)]
    t_big = int(times[-1]) + int(rng.integers(60, 10 * 60))
    big_shop = new_merchants(rng, user, "electronics", 1)[0]
    events.append(make_event(t_big, "card_payment", device, city, frac=_uniform(rng, p["big_balance_frac"]),
                             category="electronics", recipient=big_shop,
                             scenario="card_testing", attack_id=attack_id))
    return events


def sim_swap(user, persona, p, cfg, rng, attack_id):
    """SIM swap: new device, a series of fast p2p transfers, then cash in another city."""
    d = _start_day(rng, cfg)
    t0 = d * DAY + int(rng.integers(0, 16 * HOUR))
    device = user.new_device()
    cities = list(cfg["cities"])
    n = _int(rng, p["n_transfers"])
    fracs = _sequential_fracs(rng, n, _uniform(rng, p["balance_frac"]))
    times = _times_after(rng, t0, n, p["window_min"] * 60)
    events = [make_event(t, "p2p_transfer", device, user.home_city, frac=f, recipient=new_recipient(rng),
                         scenario="sim_swap", attack_id=attack_id)
              for t, f in zip(times, fracs)]
    t_cash = int(times[-1]) + int(rng.integers(p["cash_delay_hours"][0] * HOUR, p["cash_delay_hours"][1] * HOUR))
    events.append(make_event(t_cash, "cash_withdrawal", device, other_city(rng, cities, user.home_city),
                             frac=_uniform(rng, p["cash_balance_frac"]),
                             scenario="sim_swap", attack_id=attack_id))
    return events


def slow_drain(user, persona, p, cfg, rng, attack_id):
    """Old device, one small transfer a day to ONE new recipient for several days.

    Every single transfer looks normal; only the history shows the pattern.
    """
    n_days = _int(rng, p["n_days"])
    d0 = _start_day(rng, cfg, length_days=n_days + 1)
    mule = new_recipient(rng)
    p2p_median = persona["p2p"][1]
    seconds = times_in_windows(rng, persona["active_hours"], n_days)
    events = []
    for k in range(n_days):
        t = (d0 + k) * DAY + int(seconds[k])
        events.append(make_event(t, "p2p_transfer", user.own_device(t), user.home_city,
                                 amount=p2p_median * _uniform(rng, p["amount_x_p2p_median"]),
                                 recipient=mule, scenario="slow_drain", attack_id=attack_id))
    return events


def social_engineering(user, persona, p, cfg, rng, attack_id):
    """'Safe account' scam: the client sends a big sum himself, own device, daytime, home city."""
    d = _start_day(rng, cfg)
    t0 = d * DAY + int(rng.integers(p["hours"][0] * HOUR, p["hours"][1] * HOUR))
    n = _int(rng, p["n_transfers"])
    fracs = _sequential_fracs(rng, n, _uniform(rng, p["balance_frac"]))
    times = _times_after(rng, t0, n, 30 * 60)
    safe_account = new_recipient(rng)
    return [make_event(t, "p2p_transfer", user.own_device(t), user.home_city, frac=f,
                       recipient=safe_account, scenario="social_engineering", attack_id=attack_id)
            for t, f in zip(times, fracs)]


SCENARIOS = {
    "ato_cashout": ato_cashout,
    "card_testing": card_testing,
    "sim_swap": sim_swap,
    "slow_drain": slow_drain,
    "social_engineering": social_engineering,
}
