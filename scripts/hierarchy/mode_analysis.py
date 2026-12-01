#!/usr/bin/env python3
"""Further mode sets from the arrays saved by mode_study.py (no electronic structure needed).

    python mode_analysis.py runs/modes/LiF_1.60_m9 [more prefixes]

For each pair: where the loss of the nine modes comes from (electrostatic or exchange drive), and what one more
pattern in a single channel buys, per mode added.
"""
import sys

import numpy as np

KJ = 2625.499639


def span(M, tol=1e-7):
    if M.shape[1] == 0:
        return M
    u, s, _ = np.linalg.svd(M, full_matrices=False)
    return u[:, s > tol * s[0]]


class Site:
    def __init__(self, z, k):
        self.K = z[f"f{k}_K"]
        self.chan = {}
        self.probe = {}
        for key in z.files:
            if key.startswith(f"f{k}_chan_L"):
                L, kind = key[len(f"f{k}_chan_L"):].split("_")
                self.chan[int(L), kind] = z[key]
            if key.startswith(f"f{k}_probe_L"):
                L, w = key[len(f"f{k}_probe_L"):].split("_")
                self.probe[int(L), w] = z[key]

    def block(self, L, weights):
        """Modes of channel L from the listed probe weights; weights = None gives the whole channel."""
        V = self.chan.get((L, "nat"))
        if V is None:
            return np.zeros((self.K.shape[0], 0))
        if weights is None:
            return V
        G = np.concatenate([self.probe[L, w] for w in weights], axis=1)
        G = V @ (V.T @ G)
        keep = np.linalg.norm(G, axis=0) > 1e-8 * max(np.linalg.norm(G), 1e-300)
        return span(np.linalg.solve(self.K, G[:, keep])) if keep.any() else np.zeros((self.K.shape[0], 0))

    def basis(self, spec):
        """spec: {L: weights}"""
        cols = [self.block(L, w) for L, w in spec.items()]
        cols = [c for c in cols if c.shape[1]]
        return span(np.concatenate(cols, axis=1)) if cols else np.zeros((self.K.shape[0], 0))


def load(prefix):
    z = np.load(prefix + ".modes.npz", allow_pickle=True)
    sites = [Site(z, k) for k in range(len(z["n_pol"]))]
    return z, sites


def projector(n_pol, bases):
    Pm = np.zeros((int(sum(n_pol)), sum(b.shape[1] for b in bases)))
    r = c = 0
    for n, b in zip(n_pol, bases):
        Pm[r:r + n, c:c + b.shape[1]] = b
        r, c = r + n, c + b.shape[1]
    return Pm


def loss(K, g, Pm):
    """0.5 r K^-1 r with r the gradient left by the modes; equals E(modes) - E(all rotations)."""
    d, K4 = Pm.T @ g, Pm.T @ K @ Pm
    r = g - K @ (Pm @ np.linalg.lstsq(K4, d, rcond=1e-12)[0])
    return 0.5 * float(r @ np.linalg.solve(K, r)) * KJ, r


NINE = {0: ("reg",), 1: ("reg",), 2: ("reg",)}


def analyse(prefix):
    z, sites = load(prefix)
    K, g, ges, n_pol, sym = z["K_pol"], z["g_pol"], z["g_es_pol"], z["n_pol"], list(z["sites"])
    e3 = -0.5 * float(g @ np.linalg.solve(K, g)) * KJ
    Pm = projector(n_pol, [s.basis(NINE) for s in sites])
    l9, r = loss(K, g, Pm)
    _, r_es = loss(K, ges, Pm)
    _, r_x = loss(K, g - ges, Pm)
    q = lambda a, b: 0.5 * float(a @ np.linalg.solve(K, b)) * KJ
    print(f"{prefix.split('/')[-1]}: level 3 {e3:.2f}; nine modes lose {l9:.2f} = electrostatic drive {q(r_es, r_es):.2f} "
          f"+ exchange drive {q(r_x, r_x):.2f} + cross {2 * q(r_es, r_x):.2f}")
    e_es = -0.5 * float(ges @ np.linalg.solve(K, ges)) * KJ
    print(f"   (second-order energy of the electrostatic drive alone {e_es:.2f})")
    out = {"level3": e3, "nine": l9, "es": q(r_es, r_es), "x": q(r_x, r_x), "cross": 2 * q(r_es, r_x)}
    for k, s in enumerate(sites):
        full = [np.eye(n) for n in n_pol]
        base = list(full)
        base[k] = s.basis(NINE)
        l0 = loss(K, g, projector(n_pol, base))[0]
        line = [f"   {sym[k]:2s} nine {l0:6.2f}"]
        for label, spec in (("+2nd L0", {**NINE, 0: ("reg", "r2")}), ("+2nd L1", {**NINE, 1: ("reg", "r2")}),
                            ("+2nd L2", {**NINE, 2: ("reg", "r2")}), ("+L3", {**NINE, 3: ("reg",)}),
                            ("+2nd L0,L1", {**NINE, 0: ("reg", "r2"), 1: ("reg", "r2")}),
                            ("L0 all", {**NINE, 0: None}), ("L1 all", {**NINE, 1: None}), ("L2 all", {**NINE, 2: None}),
                            ("L0,L1 all", {**NINE, 0: None, 1: None})):
            b = list(full)
            b[k] = s.basis(spec)
            line.append(f"{label} {loss(K, g, projector(n_pol, b))[0]:6.2f}[{b[k].shape[1]}]")
        print("  ".join(line))
    return out


if __name__ == "__main__":
    for p in sys.argv[1:]:
        analyse(p)


# ---- candidate mode sets: anion compressed with the listed set, cation with the nine -----------------------
ANION_SETS = {
    "9": NINE,
    "12 (+ r2 x)": {**NINE, 1: ("reg", "r2")},
    "12i (+ x/r3)": {**NINE, 1: ("reg", "int")},
    "15 (+ r2 x, x/r3)": {**NINE, 1: ("reg", "r2", "int")},
    "16 (+ octupole)": {**NINE, 3: ("reg",)},
    "19 (+ r2 x, octupole)": {**NINE, 1: ("reg", "r2"), 3: ("reg",)},
    "20 (+ r4)": {**NINE, 0: ("reg", "r2"), 1: ("reg", "r2"), 3: ("reg",)},
    "25 (+ r2 Q)": {**NINE, 0: ("reg", "r2"), 1: ("reg", "r2"), 2: ("reg", "r2"), 3: ("reg",)},
    "22 (19 + x/r3)": {**NINE, 1: ("reg", "r2", "int"), 3: ("reg",)},
}
CATION_SETS = {"9": NINE, "4 (dipole, breathing)": {0: ("reg",), 1: ("reg",)}, "3 (dipole)": {1: ("reg",)}}
ANIONS = {"F", "Cl", "Br", "I"}


def candidates(prefix):
    z, sites = load(prefix)
    K, g, n_pol, sym = z["K_pol"], z["g_pol"], z["n_pol"], list(z["sites"])
    e3 = -0.5 * float(g @ np.linalg.solve(K, g)) * KJ
    out = {"level3": e3, "anion_sets": {}, "cation_sets": {}}
    for name, spec in ANION_SETS.items():
        bases = [s.basis(spec if sym[k] in ANIONS else NINE) for k, s in enumerate(sites)]
        out["anion_sets"][name] = loss(K, g, projector(n_pol, bases))[0]
    for name, spec in CATION_SETS.items():
        bases = [s.basis(ANION_SETS["19 (+ r2 x, octupole)"] if sym[k] in ANIONS else spec) for k, s in enumerate(sites)]
        out["cation_sets"][name] = loss(K, g, projector(n_pol, bases))[0]
    return out
