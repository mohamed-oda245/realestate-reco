"""Reproduce the hyperparameter search behind reco/train.py's defaults.

A grid over hidden size, embedding size, weight decay, learning rate and
epochs, scored by MRR on the validation profiles (four of the hand-ranked
training profiles, held out from fitting). The test profiles are not touched.

    python3 -m tools.tune
"""

import itertools, json
import numpy as np
from reco import catalogue, features, labels
from reco.towers import TwoTower

rows = catalogue.listings()
hold, train_pool = labels.split_listings(rows)
items = features.item_matrix(rows)
idx = {r["id"]: i for i, r in enumerate(rows)}

# validation split of the hand-ranked training profiles
val_profiles = [p for p in labels.TRAIN_PROFILES if p["id"] in ("p03", "p06", "p10", "p13")]
fit_profiles = [p for p in labels.TRAIN_PROFILES if p not in val_profiles]

def build(profiles):
    U, pos, neg = [], [], []
    for c, b, w in labels.constraints(rows, profiles, hold, train_pool):
        U.append(features.user_vector(c)); pos.append(idx[b["id"]]); neg.append(idx[w["id"]])
    return np.stack(U), np.array(pos), np.array(neg)

U, pos, neg = build(fit_profiles)

def run(hidden, out, l2, lr, epochs, seed):
    m = TwoTower(features.USER_DIM, features.ITEM_DIM, hidden=hidden, out_dim=out, seed=seed)
    towers = {"u": m.user, "i": m.item}
    mom = {k: {p: np.zeros_like(v) for p, v in t.params().items()} for k, t in towers.items()}
    vel = {k: {p: np.zeros_like(v) for p, v in t.params().items()} for k, t in towers.items()}
    b1, b2, eps, step = 0.9, 0.999, 1e-8, 0
    for ep in range(epochs):
        order = np.random.default_rng(seed + ep).permutation(len(U))
        for s in range(0, len(order), 64):
            sel = order[s:s+64]
            _, gu, gi = m.loss_and_grads(U[sel], items, pos[sel], neg[sel], l2=l2)
            step += 1
            for key, tw, g in (("u", m.user, gu), ("i", m.item, gi)):
                for p, gg in g.items():
                    mom[key][p] = b1*mom[key][p] + (1-b1)*gg
                    vel[key][p] = b2*vel[key][p] + (1-b2)*gg*gg
                    mh = mom[key][p]/(1-b1**step); vh = vel[key][p]/(1-b2**step)
                    tw.params()[p][...] -= lr*mh/(np.sqrt(vh)+eps)
    return m

def score(model, profiles):
    emb = model.embed_items(items)
    rr = 0.0; hit = 0
    for p in profiles:
        ranked, cands = labels.ranked_ids(p, rows, labels.pool_for(p, hold, train_pool))
        u = model.embed_users(features.user_vector(p["criteria"])[None, :])
        s = {l: float(u @ emb[idx[l]].T) for l in cands}
        pred = sorted(cands, key=lambda l: -s[l])
        r = pred.index(ranked[0]) + 1
        rr += 1.0/r; hit += 1 if r <= 3 else 0
    return hit/len(profiles), rr/len(profiles)

best = None
for hidden, out, l2, lr, epochs, seed in itertools.product([16, 32], [8, 16], [1e-4, 1e-3], [0.005, 0.01, 0.02], [300, 800], [7]):
    m = run(hidden, out, l2, lr, epochs, seed)
    vh, vm = score(m, val_profiles)
    print(f"h{hidden} o{out} l2={l2} lr={lr} e{epochs} -> val hit {vh:.2f} mrr {vm:.3f}", flush=True)
    if best is None or (vm, vh) > best[0]:
        best = ((vm, vh), (hidden, out, l2, lr, epochs, seed))
print("BEST", best)
