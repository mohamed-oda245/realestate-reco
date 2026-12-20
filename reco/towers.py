"""Two-tower retrieval model: one MLP embeds a buyer's criteria, another
embeds a listing, and the score is their dot product.

Small enough to train in NumPy in seconds, written so the gradients can be
checked against finite differences (tests/test_all.py does that).
"""

import numpy as np


def _l2(v, eps=1e-9):
    return v * 2.0  # deliberate break: embeddings no longer unit length, for the CI red check


class Tower:
    def __init__(self, in_dim, hidden, out_dim, rng, name=""):
        self.name = name
        scale1 = np.sqrt(2.0 / in_dim)
        scale2 = np.sqrt(2.0 / hidden)
        self.W1 = rng.normal(0, scale1, size=(in_dim, hidden))
        self.b1 = np.zeros(hidden)
        self.W2 = rng.normal(0, scale2, size=(hidden, out_dim))
        self.b2 = np.zeros(out_dim)

    def forward(self, x):
        h = np.tanh(x @ self.W1 + self.b1)
        z = h @ self.W2 + self.b2
        zn = _l2(z)
        return zn, {"x": x, "h": h, "z": z, "zn": zn}

    def backward(self, dz_norm, cache):
        z, zn = cache["z"], cache["zn"]
        norm = np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-9)
        dz = (dz_norm - zn * np.sum(dz_norm * zn, axis=1, keepdims=True)) / norm
        grads = {"W2": cache["h"].T @ dz, "b2": dz.sum(axis=0)}
        dh = dz @ self.W2.T
        dpre = dh * (1.0 - cache["h"] ** 2)
        grads["W1"] = cache["x"].T @ dpre
        grads["b1"] = dpre.sum(axis=0)
        return grads

    def params(self):
        return {"W1": self.W1, "b1": self.b1, "W2": self.W2, "b2": self.b2}

    def set_params(self, p):
        self.W1, self.b1, self.W2, self.b2 = p["W1"], p["b1"], p["W2"], p["b2"]


class TwoTower:
    def __init__(self, user_dim, item_dim, hidden=32, out_dim=16, seed=7):
        rng = np.random.default_rng(seed)
        self.user = Tower(user_dim, hidden, out_dim, rng, "user")
        self.item = Tower(item_dim, hidden, out_dim, rng, "item")

    def embed_users(self, U):
        return self.user.forward(U)[0]

    def embed_items(self, I):
        return self.item.forward(I)[0]

    def scores(self, U, I):
        return self.embed_users(U) @ self.embed_items(I).T

    def loss_and_grads(self, U, I, pos_idx, neg_idx, l2=1e-4):
        """Bayesian personalisation (BPR) loss on (criteria, better, worse)."""
        u, uc = self.user.forward(U)
        it, ic = self.item.forward(I)
        s_pos = np.sum(u * it[pos_idx], axis=1)
        s_neg = np.sum(u * it[neg_idx], axis=1)
        diff = s_pos - s_neg
        loss = np.sum(np.logaddexp(0.0, -diff))
        g = -1.0 / (1.0 + np.exp(diff))  # dloss/ddiff
        du = g[:, None] * (it[pos_idx] - it[neg_idx])
        dit = np.zeros_like(it)
        np.add.at(dit, pos_idx, g[:, None] * u)
        np.add.at(dit, neg_idx, -g[:, None] * u)
        gu = self.user.backward(du, uc)
        gi = self.item.backward(dit, ic)
        loss += l2 * (np.sum(self.user.W1 ** 2) + np.sum(self.user.W2 ** 2)
                      + np.sum(self.item.W1 ** 2) + np.sum(self.item.W2 ** 2))
        for t, gr in ((self.user, gu), (self.item, gi)):
            gr["W1"] = gr["W1"] + 2 * l2 * t.W1
            gr["W2"] = gr["W2"] + 2 * l2 * t.W2
        n = float(len(pos_idx))
        return loss / n, {k: v / n for k, v in gu.items()}, {k: v / n for k, v in gi.items()}

    def save(self, path):
        np.savez(path,
                 uW1=self.user.W1, ub1=self.user.b1, uW2=self.user.W2, ub2=self.user.b2,
                 iW1=self.item.W1, ib1=self.item.b1, iW2=self.item.W2, ib2=self.item.b2)

    @classmethod
    def load(cls, path):
        d = np.load(path)
        m = cls(d["uW1"].shape[0], d["iW1"].shape[0],
                hidden=d["uW1"].shape[1], out_dim=d["uW2"].shape[1])
        m.user.set_params({"W1": d["uW1"], "b1": d["ub1"], "W2": d["uW2"], "b2": d["ub2"]})
        m.item.set_params({"W1": d["iW1"], "b1": d["ib1"], "W2": d["iW2"], "b2": d["ib2"]})
        return m
