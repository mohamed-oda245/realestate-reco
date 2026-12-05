import sys
from reco import catalogue, labels

rows = catalogue.listings()
by_id = {r["id"]: r for r in rows}
hold, train_pool = labels.split_listings(rows)
profiles = labels.all_profiles()
only = sys.argv[1:] or None
for p in profiles:
    if only and p["id"] not in only:
        continue
    pool = hold if p["id"] in {q["id"] for q in labels.TEST_PROFILES} else train_pool
    cands = labels.candidates_for(p, rows, pool)
    print(f"== {p['id']} | {p['ask']} | criteria={p['criteria']}")
    for i, lid in enumerate(cands):
        r = by_id[lid]
        feats = ",".join(r["features"])
        print(f"  {i:2d} {lid} {r['neighbourhood']:<14} {r['type']:<10} {r['beds']}b {r['baths']}ba "
              f"{r['size_m2']:>3}m2 {r['price_egp']/1e6:>6.2f}M {r['finishing']:<8} {r['delivery']:<5} {feats}")
