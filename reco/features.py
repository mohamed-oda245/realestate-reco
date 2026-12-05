"""Feature encoders: one for a listing (the item tower's input), one for a
buyer's stated criteria (the user tower's input).

Both are fixed, hand-written encodings. Nothing here is learned; the towers
learn what to do with the numbers.
"""

import math

import numpy as np

from .catalogue import DELIVERY, FEATURES, FINISHING, NEIGHBOURHOODS, TYPES

NBH = [n[0] for n in NEIGHBOURHOODS]
NBH_INDEX = {n: i for i, n in enumerate(NBH)}
TYPE_INDEX = {t: i for i, t in enumerate(TYPES)}
FIN_INDEX = {f: i for i, f in enumerate(FINISHING)}
DEL_INDEX = {d: i for i, d in enumerate(DELIVERY)}
FEAT_INDEX = {f: i for i, f in enumerate(FEATURES)}

ITEM_DIM = len(NBH) + len(TYPES) + len(FINISHING) + len(DELIVERY) + 4 + len(FEATURES)
USER_DIM = 3 + len(NBH) + (len(TYPES) + 1) + len(FEATURES) + 2

_PRICE_LO, _PRICE_SPAN = 5.8, 1.5


def _scaled_log_price(price):
    return (math.log10(max(price, 1)) - _PRICE_LO) / _PRICE_SPAN


def item_vector(listing):
    v = np.zeros(ITEM_DIM, dtype=np.float64)
    i = 0
    v[i + NBH_INDEX[listing["neighbourhood"]]] = 1.0
    i += len(NBH)
    v[i + TYPE_INDEX[listing["type"]]] = 1.0
    i += len(TYPES)
    v[i + FIN_INDEX[listing["finishing"]]] = 1.0
    i += len(FINISHING)
    v[i + DEL_INDEX[listing["delivery"]]] = 1.0
    i += len(DELIVERY)
    v[i] = _scaled_log_price(listing["price_egp"])
    v[i + 1] = listing["beds"] / 6.0
    v[i + 2] = listing["baths"] / 5.0
    v[i + 3] = listing["size_m2"] / 400.0
    i += 4
    for f in listing["features"]:
        v[i + FEAT_INDEX[f]] = 1.0
    return v


def user_vector(criteria):
    """criteria keys: budget, beds, min_size, neighbourhoods, type, must_haves,
    finishing_min, delivery_max. Missing keys mean "no preference"."""
    v = np.zeros(USER_DIM, dtype=np.float64)
    budget = criteria.get("budget")
    v[0] = _scaled_log_price(budget) if budget else 0.0
    v[1] = (criteria.get("beds") or 0) / 6.0
    v[2] = (criteria.get("min_size") or 0) / 400.0
    i = 3
    nbh = criteria.get("neighbourhoods") or []
    for n in nbh:
        if n not in NBH_INDEX:
            raise ValueError(f"unknown neighbourhood: {n}")
        v[i + NBH_INDEX[n]] = 1.0
    if not nbh:
        pass
    i += len(NBH)
    t = criteria.get("type")
    if t is None:
        v[i + len(TYPES)] = 1.0
    else:
        v[i + TYPE_INDEX[t]] = 1.0
    i += len(TYPES) + 1
    for f in criteria.get("must_haves") or []:
        v[i + FEAT_INDEX[f]] = 1.0
    i += len(FEATURES)
    fm = criteria.get("finishing_min")
    v[i] = FIN_INDEX[fm] / 3.0 if fm else 0.0
    i += 1
    dm = criteria.get("delivery_max")
    v[i] = DEL_INDEX[dm] / 2.0 if dm else 0.0
    return v


def item_matrix(rows):
    return np.stack([item_vector(r) for r in rows])


def match_features(listing, criteria):
    """Interpretable fit terms. These are what the reason lines are read from,
    and they are the same facts the encoders above express, named."""
    out = []
    budget = criteria.get("budget")
    if budget:
        if listing["price_egp"] <= budget:
            out.append(("price", 1.0, f"{listing['price_egp']/1e6:.2f}M, inside the {budget/1e6:.2f}M budget"))
        else:
            over = (listing["price_egp"] - budget) / budget
            if over >= 0.5:
                said = f"{listing['price_egp']/1e6:.2f}M, {1 + over:.1f}x the {budget/1e6:.2f}M budget"
            else:
                said = f"{listing['price_egp']/1e6:.2f}M, {over*100:.0f}% over the {budget/1e6:.2f}M budget"
            out.append(("price", max(0.0, 1.0 - 4 * over), said))
    beds = criteria.get("beds")
    if beds:
        gap = abs(listing["beds"] - beds)
        out.append(("beds", max(0.0, 1.0 - 0.5 * gap),
                    f"{listing['beds']} bedrooms, asked for {beds}"))
    ms = criteria.get("min_size")
    if ms:
        ok = listing["size_m2"] >= ms
        out.append(("size", 1.0 if ok else max(0.0, 1.0 - 2 * (ms - listing["size_m2"]) / ms),
                    f"{listing['size_m2']} m2, asked for {ms}+"))
    nbh = criteria.get("neighbourhoods") or []
    if nbh:
        hit = listing["neighbourhood"] in nbh
        out.append(("area", 1.0 if hit else 0.0,
                    f"in {listing['neighbourhood']}" + ("" if hit else f", asked for {', '.join(nbh)}")))
    t = criteria.get("type")
    if t:
        out.append(("type", 1.0 if listing["type"] == t else 0.0,
                    f"{listing['type']}, asked for {t}"))
    must = criteria.get("must_haves") or []
    if must:
        have = [f for f in must if f in listing["features"]]
        out.append(("must", len(have) / len(must),
                    ("has " + ", ".join(have)) if have else "none of the must-haves"))
        missing = [f for f in must if f not in listing["features"]]
        if missing:
            out.append(("missing", -len(missing) / len(must),
                        "missing " + ", ".join(missing)))
    return out
