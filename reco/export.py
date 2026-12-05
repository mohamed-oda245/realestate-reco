"""Write everything a JavaScript client needs to score listings without Python:
the encoded listing matrix, both towers' weights, and the feature spec.
"""

import json
import os

import numpy as np

from . import catalogue, features, labels
from .towers import TwoTower

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(HERE, "data")


def bundle(rows, model):
    return {
        "spec": {
            "neighbourhoods": features.NBH,
            "types": features.TYPES,
            "finishing": features.FINISHING,
            "delivery": features.DELIVERY,
            "features": features.FEATURES,
            "item_dim": features.ITEM_DIM,
            "user_dim": features.USER_DIM,
            "price_log_lo": features._PRICE_LO,
            "price_log_span": features._PRICE_SPAN,
            "price_log_base": 10.0,
        },
        "item_matrix": features.item_matrix(rows).round(6).tolist(),
        "listings": rows,
        "user_tower": {k: np.asarray(v).round(6).tolist() for k, v in model.user.params().items()},
        "item_tower": {k: np.asarray(v).round(6).tolist() for k, v in model.item.params().items()},
    }


def reference(rows, model):
    """Three criteria, the user vectors Python builds for them, and the ids
    Python ranks on top. The JavaScript port is tested against this."""
    samples = [
        dict(budget=4_000_000, beds=3, neighbourhoods=["New Cairo"], must_haves=["parking"], delivery_max="ready"),
        dict(budget=1_200_000, beds=1, type="studio"),
        dict(budget=12_000_000, beds=5, type="villa", neighbourhoods=["Sheikh Zayed"], must_haves=["garden"]),
    ]
    items = model.embed_items(features.item_matrix(rows))
    out = []
    for c in samples:
        u = model.embed_users(features.user_vector(c)[None, :])
        scores = (u @ items.T)[0]
        order = np.argsort(-scores)
        out.append({
            "criteria": c,
            "user_vector": features.user_vector(c).round(6).tolist(),
            "top_ids": [rows[i]["id"] for i in order[:5]],
            "top_scores": [round(float(scores[i]), 6) for i in order[:5]],
        })
    return out


def main():
    rows = catalogue.listings()
    model = TwoTower.load(os.path.join(DATA, "towers.npz"))
    with open(os.path.join(DATA, "bundle.json"), "w", encoding="utf-8") as fh:
        json.dump(bundle(rows, model), fh)
    with open(os.path.join(DATA, "reference.json"), "w", encoding="utf-8") as fh:
        json.dump(reference(rows, model), fh, indent=2)
    print("wrote data/bundle.json and data/reference.json")


if __name__ == "__main__":
    main()
