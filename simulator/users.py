"""Users: persona, home city, devices, usual merchants, usual recipients and network habits."""
from dataclasses import dataclass, field

import numpy as np

from simulator.geo import DATACENTERS, VPN_EXITS

MERCHANTS_PER_CATEGORY = 40  # size of the merchant pool in each category


@dataclass
class User:
    idx: int
    user_id: str
    persona: str
    home_city: str
    start_balance: float
    activity: float = 1.0      # this user does x times more operations than the persona median
    spend: float = 1.0         # and pays x times more per operation (income scales too)
    night_owl: bool = False    # active until 02:00
    devices: list = field(default_factory=list)      # 1-2 own devices, devices[0] is the main one
    merchants: dict = field(default_factory=dict)    # category -> usual merchant ids
    recipients: list = field(default_factory=list)   # usual p2p recipients (friends, family)
    net_probs: tuple = (0.6, 0.35, 0.05)             # mobile, home_wifi, public_wifi
    vpn_share: float = 0.0     # share of app operations made through a VPN (0 = no VPN)
    vpn_city: str = "Frankfurt"
    proxy_share: float = 0.0   # share of app operations through a corporate proxy (network = datacenter)
    proxy_city: str = "Tashkent"
    phone_change: tuple = None  # (time, new_device) if the user buys a new phone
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
    var = cfg["user_variation"]

    lo, hi = persona["start_balance"]
    user = User(idx=idx, user_id=f"u{idx:05d}", persona=persona_name, home_city=home,
                start_balance=float(round(rng.uniform(lo, hi), -2)))
    user.activity = float(np.exp(var["activity_sigma"] * rng.standard_normal()))
    user.spend = float(np.exp(var["spend_sigma"] * rng.standard_normal()))
    user.night_owl = bool(rng.random() < persona.get("night_owl_share", 0.0))

    n_devices = 1 if rng.random() < 0.6 else 2
    user.devices = [user.new_device() for _ in range(n_devices)]

    for category in persona["payments"]:
        k = int(rng.integers(2, 7))  # 2-6 usual places per category
        picked = rng.choice(MERCHANTS_PER_CATEGORY, size=k, replace=False)
        user.merchants[category] = [merchant_id(category, i) for i in picked]

    lo, hi = persona["n_regular_recipients"]
    user.recipients = [new_recipient(rng) for _ in range(int(rng.integers(lo, hi + 1)))]

    # Network habits: some people live on mobile data, some on home Wi-Fi
    user.net_probs = tuple(rng.dirichlet([6, 3.5, 0.5]))
    # VPN users: draw the numbers always, so turning anomalies off changes nothing else
    is_vpn_user = rng.random() < cfg["normal_anomaly_probs"]["vpn"]
    vpn_share, vpn_city = float(rng.uniform(0.1, 0.4)), str(VPN_EXITS[int(rng.integers(len(VPN_EXITS)))])
    if cfg["normal_anomalies"] and is_vpn_user:
        user.vpn_share, user.vpn_city = vpn_share, vpn_city
    # Corporate proxy / cloud VPN: honest operations from a datacenter IP (office proxy, remote desktop).
    # Without this, network = datacenter would only ever mean fraud (a free hint for the models).
    is_proxy_user = rng.random() < cfg["normal_anomaly_probs"].get("corporate_proxy", 0.0)
    proxy_share = float(rng.uniform(0.2, 0.6))
    proxy_cities = ["Tashkent"] + DATACENTERS  # local cloud or abroad
    proxy_city = str(proxy_cities[int(rng.integers(len(proxy_cities)))])
    if cfg["normal_anomalies"] and is_proxy_user:
        user.proxy_share, user.proxy_city = proxy_share, proxy_city
    return user
