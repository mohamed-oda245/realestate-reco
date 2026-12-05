"""A fictional listing catalogue, generated from a fixed seed.

Every listing here is invented. The generator's parameters (price bands per
neighbourhood, size ranges) are arbitrary demo values, not market data: they
exist to make the ranker's tradeoffs visible, not to describe any real market.
"""

import random

NEIGHBOURHOODS = [
    # name, price band per m2 (demo units), typical size range
    ("New Cairo", 26000, (90, 220)),
    ("Sheikh Zayed", 30000, (100, 240)),
    ("6th of October", 15000, (80, 180)),
    ("Maadi", 24000, (85, 200)),
    ("Nasr City", 17000, (80, 190)),
    ("Zamalek", 55000, (70, 160)),
    ("Rehab", 19000, (95, 200)),
    ("Madinaty", 18000, (95, 210)),
]

TYPES = ["apartment", "duplex", "townhouse", "villa", "penthouse", "studio"]
TYPE_SIZE = {  # rough size multiplier per type
    "apartment": 1.0,
    "duplex": 1.15,
    "townhouse": 1.3,
    "villa": 1.8,
    "penthouse": 1.1,
    "studio": 0.55,
}

FINISHING = ["core", "semi", "finished", "lux"]
FINISH_MULT = {"core": 0.88, "semi": 0.95, "finished": 1.0, "lux": 1.15}
DELIVERY = ["ready", "2026", "2027"]
DELIVERY_MULT = {"ready": 1.0, "2026": 0.97, "2027": 0.93}

FEATURES = [
    "garden", "roof", "pool", "elevator", "parking",
    "security", "gym", "balcony", "furnished", "maid_room",
]

COMPOUNDS = ["Palm", "Cedar", "Nile", "Sunrise", "Orchid", "Sapphire", "Olive",
             "Marina", "Granite", "Jasmine", "Aurora", "Tulip", "Crystal",
             "Emerald", "Harbor", "Lotus"]


def _one(rng, neighbourhood, nbh_price, size_range, idx):
    kind = rng.choices(TYPES, weights=[52, 12, 9, 6, 12, 9])[0]
    base = rng.randint(*size_range)
    size = int(round(base * TYPE_SIZE[kind] / 5.0) * 5)
    if kind == "studio":
        beds = 1
    elif kind == "villa":
        beds = rng.choice([4, 5, 6])
    else:
        beds = rng.choice([2, 2, 3, 3, 3, 4])
    baths = max(1, min(5, beds - 1 + rng.choice([0, 0, 1])))
    finishing = rng.choices(FINISHING, weights=[22, 30, 34, 14])[0]
    delivery = rng.choices(DELIVERY, weights=[55, 27, 18])[0]
    price = int(size * nbh_price * FINISH_MULT[finishing] * DELIVERY_MULT[delivery]
                * rng.uniform(0.94, 1.08) / 10000) * 10000
    feats = sorted(rng.sample(FEATURES, rng.choice([2, 3, 3, 4, 4, 5])))
    if kind == "villa" and "garden" not in feats:
        feats = sorted(feats + ["garden"])
    if kind == "penthouse" and "roof" not in feats:
        feats = sorted(feats + ["roof"])
    if finishing == "lux" and "security" not in feats:
        feats = sorted(feats + ["security"])
    return {
        "id": f"L{idx:03d}",
        "name": f"{rng.choice(COMPOUNDS)} {rng.choice(['Residence', 'Gardens', 'Heights', 'Park', 'Plaza'])}",
        "neighbourhood": neighbourhood,
        "type": kind,
        "beds": beds,
        "baths": baths,
        "size_m2": size,
        "price_egp": price,
        "finishing": finishing,
        "delivery": delivery,
        "features": feats,
    }


def listings(count=240, seed=20261205):
    rng = random.Random(seed)
    out = []
    for i in range(1, count + 1):
        name, per_m2, size_range = NEIGHBOURHOODS[(i - 1) % len(NEIGHBOURHOODS)]
        out.append(_one(rng, name, per_m2, size_range, i))
    return out


if __name__ == "__main__":
    rows = listings()
    print(len(rows), "listings")
    for r in rows[:5]:
        print(r)
