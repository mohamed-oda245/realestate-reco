"""Ranking a catalogue against a buyer's criteria, with a reason per match."""

import numpy as np

from . import features


def _hard_ok(listing, criteria):
    budget = criteria.get("budget")
    if budget and listing["price_egp"] > budget:
        return False
    beds = criteria.get("beds")
    if beds and abs(listing["beds"] - beds) > 1:
        return False
    kind = criteria.get("type")
    if kind and listing["type"] != kind:
        return False
    areas = criteria.get("neighbourhoods") or []
    if areas and listing["neighbourhood"] not in areas:
        return False
    for f in criteria.get("must_haves") or []:
        if f not in listing["features"]:
            return False
    return True


def _delivery_ok(listing, criteria):
    dm = criteria.get("delivery_max")
    if not dm:
        return True
    order = {"ready": 0, "2026": 1, "2027": 2}
    return order[listing["delivery"]] <= order[dm]


def fits(listing, criteria):
    return _hard_ok(listing, criteria) and _delivery_ok(listing, criteria)


def reasons(listing, criteria, limit=3):
    """The fit terms, strongest first. Where a listing misses something, the
    miss is shown too, so a near miss says what it is missing."""
    scored = list(features.match_features(listing, criteria))
    scored.sort(key=lambda t: -t[1])
    return [text for _, _, text in scored[:limit]]


def rank(model, rows, criteria, k=5):
    """Returns dict(fits, results, closest).

    `fits` is True when at least one listing clears everything the buyer stated
    as a requirement: budget, area, bedrooms, type, must-haves and delivery.
    Those filter; the towers order what is left. When nothing
    does, results is empty and `closest` carries the two nearest misses, so the
    lane can say so instead of showing a match that is not one.
    """
    items = model.embed_items(features.item_matrix(rows))
    u = model.embed_users(features.user_vector(criteria)[None, :])
    scores = (u @ items.T)[0]
    order = np.argsort(-scores)
    by_id = {r["id"]: i for i, r in enumerate(rows)}
    good = [rows[i] for i in order if fits(rows[i], criteria)]
    if good:
        results = []
        for listing in good[:k]:
            i = by_id[listing["id"]]
            results.append({"id": listing["id"], "listing": listing,
                            "score": round(float(scores[i]), 4), "fits": True,
                            "why": reasons(listing, criteria)})
        return {"fits": True, "results": results, "closest": []}
    closest = []
    for i in order[:2]:
        listing = rows[i]
        closest.append({"id": listing["id"], "listing": listing,
                        "score": round(float(scores[i]), 4),
                        "why": reasons(listing, criteria, limit=2)})
    return {"fits": False, "results": [], "closest": closest}
