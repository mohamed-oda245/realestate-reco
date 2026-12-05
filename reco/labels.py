"""Buyer profiles and the candidate sets I hand-ranked.

The criteria come from the kind of message a real-estate agent actually gets.
The ranking in `ranked` is my own judgement, made by reading the ten
candidates against the stated ask. It is a stand-in for click or enquiry data,
which does not exist for this catalogue: it proves the model learns and
generalises from the attributes, not that it matches a real buyer population.

Profiles p01-p14 are the training set, p15-p20 the test set, and the test
profiles draw their candidates from 40 listings that never appear in training.
"""

import random

TRAIN_PROFILES = [
    dict(id="p01", ask="3 beds in New Cairo, up to 4M, ready to move, parking",
         criteria=dict(budget=4_000_000, beds=3, neighbourhoods=["New Cairo"],
                       must_haves=["parking"], delivery_max="ready")),
    dict(id="p02", ask="studio for one person, under 1.2M",
         criteria=dict(budget=1_200_000, beds=1, type="studio")),
    dict(id="p03", ask="family villa, 5 beds, garden, up to 12M, Sheikh Zayed",
         criteria=dict(budget=12_000_000, beds=5, type="villa",
                       neighbourhoods=["Sheikh Zayed"], must_haves=["garden"])),
    dict(id="p04", ask="2 beds in Maadi, around 2.5M, semi finished is fine",
         criteria=dict(budget=2_500_000, beds=2, neighbourhoods=["Maadi"],
                       finishing_min="semi")),
    dict(id="p05", ask="cheapest place in 6th of October, under 2M",
         criteria=dict(budget=2_000_000, neighbourhoods=["6th of October"])),
    dict(id="p06", ask="penthouse with a roof, Nasr City, around 3.5M",
         criteria=dict(budget=3_500_000, type="penthouse", neighbourhoods=["Nasr City"],
                       must_haves=["roof"])),
    dict(id="p07", ask="3 beds in Rehab or Madinaty, 3M, security and gym",
         criteria=dict(budget=3_000_000, beds=3, neighbourhoods=["Rehab", "Madinaty"],
                       must_haves=["security", "gym"])),
    dict(id="p08", ask="big duplex, 4 beds, up to 6M, New Cairo, finished",
         criteria=dict(budget=6_000_000, beds=4, type="duplex",
                       neighbourhoods=["New Cairo"], finishing_min="finished")),
    dict(id="p09", ask="small furnished flat in Zamalek, 2 beds, 6M",
         criteria=dict(budget=6_000_000, beds=2, neighbourhoods=["Zamalek"],
                       must_haves=["furnished"])),
    dict(id="p10", ask="first home, 2.5M max, 2 beds, anywhere with a lift",
         criteria=dict(budget=2_500_000, beds=2, must_haves=["elevator"])),
    dict(id="p11", ask="4 bed townhouse in 6th of October, 5M, ready",
         criteria=dict(budget=5_000_000, beds=4, type="townhouse",
                       neighbourhoods=["6th of October"], delivery_max="ready")),
    dict(id="p12", ask="luxury villa with a pool, up to 15M, Sheikh Zayed",
         criteria=dict(budget=15_000_000, type="villa", neighbourhoods=["Sheikh Zayed"],
                       must_haves=["pool"], finishing_min="lux")),
    dict(id="p13", ask="3 beds, 200 m2 or more, Maadi, 5M",
         criteria=dict(budget=5_000_000, beds=3, min_size=200, neighbourhoods=["Maadi"])),
    dict(id="p14", ask="cheap studio near Nasr City, 800k",
         criteria=dict(budget=800_000, type="studio", neighbourhoods=["Nasr City"])),
]

TEST_PROFILES = [
    dict(id="p15", ask="3 bed apartment, New Cairo, 4.5M, parking, 2026 delivery ok",
         criteria=dict(budget=4_500_000, beds=3, type="apartment",
                       neighbourhoods=["New Cairo"], must_haves=["parking"],
                       delivery_max="2026")),
    dict(id="p16", ask="villa, 4 beds or more, 9M, Madinaty, garden",
         criteria=dict(budget=9_000_000, beds=4, type="villa",
                       neighbourhoods=["Madinaty"], must_haves=["garden"])),
    dict(id="p17", ask="2 beds, 150 m2+, Rehab, 2.8M, finished or better",
         criteria=dict(budget=2_800_000, beds=2, min_size=150,
                       neighbourhoods=["Rehab"], finishing_min="finished")),
    dict(id="p18", ask="penthouse, 3 beds, 4M, 6th of October, with a lift",
         criteria=dict(budget=4_000_000, beds=3, type="penthouse",
                       neighbourhoods=["6th of October"], must_haves=["elevator"])),
    dict(id="p19", ask="studio, 60 m2+, 1.5M, Maadi, furnished",
         criteria=dict(budget=1_500_000, type="studio", min_size=60,
                       neighbourhoods=["Maadi"], must_haves=["furnished"])),
    dict(id="p20", ask="townhouse, 3 beds, 4.5M, Sheikh Zayed, security",
         criteria=dict(budget=4_500_000, beds=3, type="townhouse",
                       neighbourhoods=["Sheikh Zayed"], must_haves=["security"])),
]

CANDIDATES = 10


def split_listings(rows, holdout=40, seed=99):
    rng = random.Random(seed)
    ids = [r["id"] for r in rows]
    rng.shuffle(ids)
    return set(ids[:holdout]), set(ids[holdout:])


def candidates_for(profile, rows, pool, seed=0):
    """Ten listings for one profile, drawn in three strata so the ranking is a
    real judgement: close matches, partial matches, and distractors."""
    rng = random.Random(f"{profile['id']}-{seed}")
    c = profile["criteria"]
    budget = c.get("budget")
    nbh = set(c.get("neighbourhoods") or [])
    kind = c.get("type")
    beds = c.get("beds")
    avail = [r for r in rows if r["id"] in pool]
    in_budget = [r for r in avail if not budget or r["price_egp"] <= budget]
    over = [r for r in avail if budget and r["price_egp"] > budget]

    def close(r):
        score = 0
        if nbh and r["neighbourhood"] in nbh:
            score += 2
        if kind and r["type"] == kind:
            score += 2
        if beds and abs(r["beds"] - beds) <= 1:
            score += 1
        if c.get("min_size") and r["size_m2"] >= c["min_size"]:
            score += 1
        return score

    ranked = sorted(in_budget, key=lambda r: (-close(r), r["id"]))
    picked = []
    for r in ranked[:4]:
        picked.append(r)
    pool_rest = [r for r in in_budget if r not in picked]
    rng.shuffle(pool_rest)
    picked += pool_rest[:2]
    rng.shuffle(over)
    picked += over[:CANDIDATES - len(picked)]
    if len(picked) < CANDIDATES:
        rest = [r for r in avail if r not in picked]
        picked += rest[:CANDIDATES - len(picked)]
    rng.shuffle(picked)
    return [r["id"] for r in picked]


def all_profiles():
    return TRAIN_PROFILES + TEST_PROFILES


# My ranking of each profile's ten candidates, best first, as positions in the
# candidate list (0-9). Written by reading each candidate against the ask:
# budget and area first, then the stated must-haves, then type, size, finishing
# and delivery. Where two options were equally defensible I ordered them by the
# attribute the buyer named explicitly.
ORDERS = {
    "p01": [9, 0, 2, 7, 5, 1, 3, 8, 6, 4],
    "p02": [3, 6, 5, 0, 9, 8, 1, 2, 4, 7],
    "p03": [2, 6, 3, 7, 9, 4, 5, 0, 8, 1],
    "p04": [7, 3, 9, 8, 6, 0, 2, 4, 5, 1],
    "p05": [9, 2, 8, 7, 4, 6, 0, 3, 5, 1],
    "p06": [1, 3, 9, 6, 0, 5, 8, 2, 4, 7],
    "p07": [3, 0, 1, 5, 2, 4, 9, 6, 7, 8],
    "p08": [9, 7, 2, 6, 1, 3, 4, 5, 8, 0],
    "p09": [2, 0, 7, 4, 6, 3, 1, 9, 5, 8],
    "p10": [2, 0, 9, 1, 5, 3, 8, 7, 6, 4],
    "p11": [9, 8, 1, 2, 3, 5, 0, 4, 6, 7],
    "p12": [8, 1, 6, 7, 3, 4, 9, 0, 2, 5],
    "p13": [6, 3, 1, 0, 7, 5, 9, 8, 2, 4],
    "p14": [0, 8, 4, 2, 9, 1, 7, 6, 3, 5],
    "p15": [0, 3, 2, 1, 6, 9, 8, 7, 5, 4],
    "p16": [1, 5, 2, 7, 9, 6, 0, 3, 4, 8],
    "p17": [3, 7, 9, 6, 5, 1, 0, 8, 4, 2],
    "p18": [0, 4, 3, 1, 7, 5, 6, 9, 2, 8],
    "p19": [3, 1, 6, 5, 2, 8, 0, 7, 9, 4],
    "p20": [8, 5, 2, 1, 0, 3, 7, 6, 4, 9],
}


def pool_for(profile, hold, train_pool):
    return hold if profile["id"] in {q["id"] for q in TEST_PROFILES} else train_pool


def ranked_ids(profile, rows, pool):
    cands = candidates_for(profile, rows, pool)
    order = ORDERS[profile["id"]]
    assert sorted(order) == list(range(CANDIDATES)), f"{profile['id']} is not a permutation"
    return [cands[i] for i in order], cands


def constraints(rows, profiles, hold, train_pool):
    """Every (criteria, better listing, worse listing) my rankings imply."""
    by_id = {r["id"]: r for r in rows}
    out = []
    for p in profiles:
        ranked, _ = ranked_ids(p, rows, pool_for(p, hold, train_pool))
        for i in range(len(ranked)):
            for j in range(i + 1, len(ranked)):
                out.append((p["criteria"], by_id[ranked[i]], by_id[ranked[j]]))
    return out
