"""Checks for the recommender. Run: python3 -m tests.test_all"""

import json
import os
import sys

import numpy as np

from reco import catalogue, export, features, labels, rank, train
from reco.towers import TwoTower

PASSED, FAILED = 0, 0
FAILURES = []


def check(name, condition):
    global PASSED, FAILED
    if condition:
        PASSED += 1
    else:
        FAILED += 1
        FAILURES.append(name)


def main():
    rows = catalogue.listings()
    by_id = {r["id"]: r for r in rows}
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data = os.path.join(here, "data")
    model = TwoTower.load(os.path.join(data, "towers.npz"))

    # --- gradients: analytic against finite differences on a tiny model
    rng = np.random.default_rng(0)
    small = TwoTower(6, 5, hidden=4, out_dim=3)
    U = rng.normal(size=(4, 6))
    I = rng.normal(size=(7, 5))
    pos = np.array([0, 1, 2, 3])
    neg = np.array([4, 5, 6, 3])

    def loss():
        return small.loss_and_grads(U, I, pos, neg, l2=1e-3)[0]

    _, gu, gi = small.loss_and_grads(U, I, pos, neg, l2=1e-3)
    eps = 1e-6
    for tower_name, tower, grads in (("user", small.user, gu), ("item", small.item, gi)):
        for key, idx in (("W1", (0, 0)), ("W2", (1, 2)), ("b1", (0,)), ("b2", (1,))):
            p = tower.params()[key]
            orig = p[idx]
            p[idx] = orig + eps
            a = loss()
            p[idx] = orig - eps
            b = loss()
            p[idx] = orig
            numeric = (a - b) / (2 * eps)
            check(f"gradient {tower_name}.{key} matches finite differences",
                  abs(numeric - grads[key][idx]) < 1e-6)

    # --- towers
    emb = model.embed_items(features.item_matrix(rows))
    check("item embeddings are unit length",
          np.allclose(np.linalg.norm(emb, axis=1), 1.0, atol=1e-6))
    u = model.embed_users(features.user_vector({"budget": 3_000_000})[None, :])
    check("user embeddings are unit length", abs(float(np.linalg.norm(u)) - 1.0) < 1e-6)

    # --- catalogue
    check("catalogue has 240 listings", len(rows) == 240)
    check("listing ids are unique", len({r["id"] for r in rows}) == len(rows))
    check("every price is positive", all(r["price_egp"] > 0 for r in rows))
    check("every feature name is known",
          all(f in features.FEATURES for r in rows for f in r["features"]))
    check("catalogue is deterministic",
          [r["id"] for r in catalogue.listings()] == [r["id"] for r in rows])

    # --- the hand-written rankings
    check("every profile has a full ranking",
          all(sorted(o) == list(range(labels.CANDIDATES)) for o in labels.ORDERS.values()))
    hold, train_pool = labels.split_listings(rows)
    constraints = labels.constraints(rows, labels.TRAIN_PROFILES, hold, train_pool)
    check("training constraints are 630 pairs", len(constraints) == 630)
    check("no held-out listing appears in training",
          not any(b["id"] in hold or w["id"] in hold for _, b, w in constraints))

    # --- metrics on disk match a fresh evaluation of the shipped weights
    with open(os.path.join(data, "metrics.json"), encoding="utf-8") as fh:
        metrics = json.load(fh)
    fresh = train.evaluate(model, rows, labels.TEST_PROFILES, hold, train_pool)
    check("metrics.json test MRR matches the shipped weights",
          abs(fresh["mrr"] - metrics["test"]["mrr"]) < 1e-9)
    check("metrics.json test hit rate matches the shipped weights",
          abs(fresh["top3_hit_rate"] - metrics["test"]["top3_hit_rate"]) < 1e-9)
    check("metrics.json records how the hyperparameters were chosen",
          metrics["tuning"]["validation_profiles"] == ["p03", "p06", "p10", "p13"])

    # --- ranking behaviour
    crit = dict(budget=4_000_000, beds=3, neighbourhoods=["New Cairo"],
                must_haves=["parking"], delivery_max="ready")
    out = rank.rank(model, rows, crit, k=5)
    check("a normal ask returns matches", out["fits"] and 1 <= len(out["results"]) <= 5)
    check("every returned match meets the stated budget",
          all(r["listing"]["price_egp"] <= 4_000_000 for r in out["results"]))
    check("every returned match is in the stated area",
          all(r["listing"]["neighbourhood"] == "New Cairo" for r in out["results"]))
    check("every returned match has the must-have",
          all("parking" in r["listing"]["features"] for r in out["results"]))
    check("every match carries at least two reasons",
          all(len(r["why"]) >= 2 for r in out["results"]))
    check("reasons name the budget", any("budget" in w for w in out["results"][0]["why"]))
    check("matches are ordered by score",
          all(out["results"][i]["score"] >= out["results"][i + 1]["score"]
              for i in range(len(out["results"]) - 1)))

    impossible = dict(budget=300_000, type="studio", neighbourhoods=["Zamalek"])
    miss = rank.rank(model, rows, impossible, k=5)
    check("an impossible ask reports that nothing fits", miss["fits"] is False)
    check("nothing-fits returns no matches", miss["results"] == [])
    check("nothing-fits offers two near misses", len(miss["closest"]) == 2)

    # --- the exported bundle and the JavaScript reference fixtures
    with open(os.path.join(data, "bundle.json"), encoding="utf-8") as fh:
        bundle = json.load(fh)
    with open(os.path.join(data, "reference.json"), encoding="utf-8") as fh:
        reference = json.load(fh)
    check("bundle carries the encoded item matrix",
          len(bundle["item_matrix"]) == 240 and len(bundle["item_matrix"][0]) == features.ITEM_DIM)
    check("bundle carries both towers",
          set(bundle["user_tower"]) == {"W1", "b1", "W2", "b2"}
          and set(bundle["item_tower"]) == {"W1", "b1", "W2", "b2"})
    check("bundle lists every listing", len(bundle["listings"]) == 240)
    check("reference fixtures cover three asks", len(reference) == 3)
    for ref in reference:
        mine = features.user_vector(ref["criteria"]).round(6).tolist()
        check(f"reference user vector for {ref['criteria'].get('type') or 'flat'} matches",
              np.allclose(mine, ref["user_vector"], atol=1e-6))

    print(f"{PASSED} checks passed, {FAILED} failed")
    if FAILURES:
        print("\nfailures:")
        for f in FAILURES:
            print("  -", f)
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
