"""Cities the bank can see an operation in: by IP for app operations, by terminal for card / ATM.

Shared by the simulator and by features/ (distance and impossible travel).
"""
import math

# city -> (country, latitude, longitude)
CITY_INFO = {
    # Uzbekistan: home cities
    "Tashkent": ("UZ", 41.31, 69.28),
    "Samarkand": ("UZ", 39.65, 66.96),
    "Bukhara": ("UZ", 39.77, 64.42),
    "Namangan": ("UZ", 41.00, 71.67),
    "Andijan": ("UZ", 40.78, 72.34),
    "Fergana": ("UZ", 40.39, 71.78),
    "Nukus": ("UZ", 42.46, 59.60),
    # abroad: trips, VPN exits, attackers' servers
    "Almaty": ("KZ", 43.24, 76.89),
    "Moscow": ("RU", 55.76, 37.62),
    "Istanbul": ("TR", 41.01, 28.98),
    "Dubai": ("AE", 25.20, 55.27),
    "Urumqi": ("CN", 43.83, 87.62),
    "Frankfurt": ("DE", 50.11, 8.68),
    "Amsterdam": ("NL", 52.37, 4.90),
}

VPN_EXITS = ["Frankfurt", "Amsterdam", "Moscow"]                      # where VPN servers usually are
DATACENTERS = ["Frankfurt", "Amsterdam", "Moscow", "Urumqi", "Istanbul"]  # attackers' rented servers
TRAVEL_ABROAD = ["Istanbul", "Dubai", "Moscow", "Almaty", "Urumqi"]   # where people from Uzbekistan travel (Urumqi: traders buying goods)

NETWORKS = ["mobile", "home_wifi", "public_wifi", "vpn", "datacenter"]  # "none" = card terminal / ATM


def country(city):
    return CITY_INFO[city][0] if city in CITY_INFO else "unknown"


def distance_km(city_a, city_b):
    """Great-circle distance between two cities (haversine formula)."""
    if city_a == city_b or city_a not in CITY_INFO or city_b not in CITY_INFO:
        return 0.0
    _, lat1, lon1 = CITY_INFO[city_a]
    _, lat2, lon2 = CITY_INFO[city_b]
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * 6371.0 * math.asin(math.sqrt(a))
