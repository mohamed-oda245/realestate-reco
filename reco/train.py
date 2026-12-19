"""Train the two towers on my hand-ranked candidate sets and write the metrics."""

import json
import os
import time

import numpy as np

from . import catalogue, features, labels
from .towers import TwoTower

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(HERE, "data")

# Chosen on a validation split of the hand-ranked training profiles (p03, p06,
# p10, p13 held out from fitting, 48 configurations tried, best validation MRR).
# The test profiles were not used for this: tools/tune.py reproduces the search.
HIDDEN, OUT_DIM = 32, 16
EPOCHS = 800
BATCH = 64
LR = 0.01
L2 = 1e-3
SEED = 7
VAL_PROFILES = ("p03", "p06", "p10", "p13")


def build(rows, profiles, hold, train_pool):
    idx = {r["id"]: i for i, r in enumerate(rows)}
    U, pos, neg = [], [], []
    for criteria, better, worse in labels.constraints(rows, profiles, hold, train_pool):
        U.append(features.user_vector(criteria))
        pos.append(idx[better["id"]])
        neg.append(idx[worse["id"]])
    return np.stack(U), np.array(pos), np.array(neg)


def fit(rows, seed=SEED, verbose=True):
    hold, train_pool = labels.split_listings(rows)
    U, pos, neg = build(rows, labels.TRAIN_PROFILES, hold, train_pool)
    I = features.item_matrix(rows)
    model = TwoTower(features.USER_DIM, features.ITEM_DIM, hidden=HIDDEN, out_dim=OUT_DIM, seed=seed)
    towers = {"u": model.user, "i": model.item}
    m = {k: {p: np.zeros_like(v) for p, v in t.params().items()} for k, t in towers.items()}
    v = {k: {p: np.zeros_like(vv) for p, vv in t.params().items()} for k, t in towers.items()}
    b1, b2, eps = 0.9, 0.999, 1e-8
    step = 0
    started = time.time()
    for epoch in range(EPOCHS):
        order = np.random.default_rng(seed + epoch).permutation(len(U))
        total = 0.0
        for s in range(0, len(order), BATCH):
            sel = order[s:s + BATCH]
            loss, gu, gi = model.loss_and_grads(U[sel], I, pos[sel], neg[sel], l2=L2)
            total += loss * len(sel)
            step += 1
            for key, tower, grads in (("u", model.user, gu), ("i", model.item, gi)):
                for p, g in grads.items():
                    m[key][p] = b1 * m[key][p] + (1 - b1) * g
                    v[key][p] = b2 * v[key][p] + (1 - b2) * (g * g)
                    mh = m[key][p] / (1 - b1 ** step)
                    vh = v[key][p] / (1 - b2 ** step)
                    tower.params()[p][...] -= LR * mh / (np.sqrt(vh) + eps)
        if verbose and (epoch % 100 == 0 or epoch == EPOCHS - 1):
            print(f"epoch {epoch:>3}  loss {total/len(U):.4f}")
    return model, time.time() - started


def evaluate(model, rows, profiles, hold, train_pool):
    """How the model's ranking of each profile's ten candidates compares with mine."""
    items = model.embed_items(features.item_matrix(rows))
    idx = {r["id"]: i for i, r in enumerate(rows)}
    hits, rr, n = 0, 0.0, 0
    out = []
    for p in profiles:
        ranked, cands = labels.ranked_ids(p, rows, labels.pool_for(p, hold, train_pool))
        # One flat score per candidate. The dot product is the same as before; the ravel is
        # there because float() on a one-element array is an error on current NumPy.
        u = model.embed_users(features.user_vector(p["criteria"])[None, :]).ravel()
        scores = items @ u
        s = {lid: float(scores[idx[lid]]) for lid in cands}
        pred = sorted(cands, key=lambda lid: -s[lid])
        best = ranked[0]
        rank_of_best = pred.index(best) + 1
        n += 1
        rr += 1.0 / rank_of_best
        hits += 1 if rank_of_best <= 3 else 0
        out.append({"profile": p["id"], "model_top": pred[0], "my_top": best,
                    "rank_of_my_top": rank_of_best,
                    "top3_overlap": len(set(pred[:3]) & set(ranked[:3]))})
    return {"n": n, "top3_hit_rate": hits / n, "mrr": rr / n, "per_profile": out}


def main():
    rows = catalogue.listings()
    hold, train_pool = labels.split_listings(rows)
    model, seconds = fit(rows)
    train_eval = evaluate(model, rows, labels.TRAIN_PROFILES, hold, train_pool)
    test_eval = evaluate(model, rows, labels.TEST_PROFILES, hold, train_pool)
    n_constraints = len(labels.constraints(rows, labels.TRAIN_PROFILES, hold, train_pool))
    params = sum(t.W1.size + t.b1.size + t.W2.size + t.b2.size
                 for t in (model.user, model.item))
    metrics = {
        "listings": len(rows),
        "profiles": {"train": len(labels.TRAIN_PROFILES), "test": len(labels.TEST_PROFILES)},
        "constraints": n_constraints,
        "hidden": HIDDEN, "embedding": OUT_DIM, "l2": L2, "lr": LR, "params": int(params),
        "tuning": {
            "method": "grid search on a validation split of the hand-ranked training profiles",
            "validation_profiles": list(VAL_PROFILES),
            "configurations_tried": 48,
            "selected_by": "validation MRR",
            "reproduce": "python3 -m tools.tune",
        },
        "epochs": EPOCHS, "train_seconds": round(seconds, 2),
        "held_out_listings": len(hold),
        "train": train_eval, "test": test_eval,
    }
    os.makedirs(DATA, exist_ok=True)
    model.save(os.path.join(DATA, "towers.npz"))
    with open(os.path.join(DATA, "metrics.json"), "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2)
    print(f"constraints {n_constraints}  params {params}  {seconds:.1f}s")
    print(f"train  top3-hit {train_eval['top3_hit_rate']:.3f}  MRR {train_eval['mrr']:.3f}")
    print(f"test   top3-hit {test_eval['top3_hit_rate']:.3f}  MRR {test_eval['mrr']:.3f}")
    for r in test_eval["per_profile"]:
        print(f"  {r['profile']}  my #1 {r['my_top']}  model #1 {r['model_top']}  "
              f"rank {r['rank_of_my_top']}  top3 overlap {r['top3_overlap']}/3")


if __name__ == "__main__":
    main()
