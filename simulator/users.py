"""Users: persona, home city, devices, usual merchants and usual recipients."""
from dataclasses import dataclass, field

import numpy as np

MERCHANTS_PER_CATEGORY = 40  # size of the merchant pool in each category


@dataclass
class User:
    idx: int
    user_id: str
    persona: str
    home_city: str
    start_balance: float
    devices: list = field(default_factory=list)      # 1-2 own devices, devices[0] is the main one
    merchants: dict = field(default_factory=dict)    # category -> usual merchant ids
    recipients: list = field(default_factory=list)   # usual p2p recipients (friends, family)
    phone_change: tuple = None                       # (time, new_device) if the user buys a new phone
    n_devices_made: int = 0

    def new_device(self):
        """A device id this user has never used. Ids say nothing about who owns the device."""
        self.n_devices_made += 1
        return f"d{self.idx:05d}{self.n_devices_made:02d}"

    def own_device(self, t):
        """The user's main device at time t (changes after a new phone)."""
        if self.phone_change is not None and t >= self.phone_change[0]:
            return self.phone_change[1]
        return self.devices[0]


def new_recipient(rng):
    """A random account id. Mules and friends use the same id format on purpose."""
    return f"p{rng.integers(10**7):07d}"


def merchant_id(category, k):
    return f"m_{category}_{int(k):03d}"


def new_merchants(rng, user, category, n):
    """n different merchants of this category that the user has never paid before."""
    known = set(user.merchants.get(category, []))
    pool = [merchant_id(category, k) for k in range(MERCHANTS_PER_CATEGORY)]
    unknown = [m for m in pool if m not in known]
    picked = rng.choice(len(unknown), size=min(n, len(unknown)), replace=False)
    return [unknown[i] for i in picked]


def make_user(idx, persona_name, persona, cfg, rng):
    cities = list(cfg["cities"])
    probs = np.array(list(cfg["cities"].values()), dtype=float)
    home = str(cities[rng.choice(len(cities), p=probs / probs.sum())])

    lo, hi = persona["start_balance"]
    user = User(idx=idx, user_id=f"u{idx:05d}", persona=persona_name, home_city=home,
                start_balance=float(round(rng.uniform(lo, hi), -2)))

    n_devices = 1 if rng.random() < 0.6 else 2
    user.devices = [user.new_device() for _ in range(n_devices)]

    for category in persona["payments"]:
        k = int(rng.integers(2, 7))  # 2-6 usual places per category
        picked = rng.choice(MERCHANTS_PER_CATEGORY, size=k, replace=False)
        user.merchants[category] = [merchant_id(category, i) for i in picked]

    lo, hi = persona["n_regular_recipients"]
    user.recipients = [new_recipient(rng) for _ in range(int(rng.integers(lo, hi + 1)))]
    return user
