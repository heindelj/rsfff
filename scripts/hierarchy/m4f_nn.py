#!/usr/bin/env python3
"""First network on top of the closed-form level-4 model: the many-body part of the exchange drive.

    python m4f_nn.py runs/cluster_pieces --out runs/m4f_nn [--base exact|closed] [--epochs 3000]

Per site i the encoder of cmm (rsfff.ff.cmm.encoder.Encoder: FiLM trunk on a species embedding, z = phi(x) - phi(0),
zero-initialised readout) takes the overlap-weighted three-body channels T^ab_L / S (rsfff.ff.cmm.channels; the
two-body columns are left out), which are exactly zero when a site has one neighbour. Its readouts are log-factors

    u_i[kind]   on the drive that reaches site i, per kind of mode (dipole, quadrupole, breathing, r2dipole, octupole)
    v_i         on the drive that site i causes on its neighbours

    d_x,i = sum_j exp(u_i[kind] + v_j) d_x(i <- j)          =>      d_mb,i = sum_j (exp(u_i + v_j) - 1) d_x(i <- j)

with d_x(i <- j) the pair exchange drive of j on i. The pair model is untouched (factors exactly 1 for a pair) and
the network is trained on the strictly many-body part d_mb = d(cluster) - sum of pair drives (cluster_targets.py)
in the K_on^-1 metric (the energy a drive error costs on a free ion).

--base ao:     d_x(i <- j) from the all-order pair expression (m4f_allorder on each pair alone): the model's pair drive
--base closed: d_x(i <- j) from the first-order closure of m4f.py
--base exact:  d_x(i <- j) = exact pair drive - closed-form classical drive  (isolates the many-body problem)
--centroid-term: adds  sum_j o2(i <- j) (c1 exp(a_i) Delta_a + c2 exp(b_i) Delta_b), c1, c2 per ordered species pair and
               kind of mode (zero at the start): the pair's overlap factor times the frozen potential (penetration
               included) of the third sites at the centroid of the pair's density overlap, relative to its value at
               site i (Delta_a) and at site j (Delta_b). --linear: these coefficients alone, no network.
--closed-many-body: the closed-form all-order many-body drive (m4f_allorder.py) is subtracted from the target first,
                so the network learns what that leaves
"""
import argparse
import glob
import json
import os

import numpy as np
import torch
from torch import nn

from rsfff.ff.cmm.channels import THREE_BODY_COLS
from rsfff.ff.cmm.encoder import Encoder

KJ = 2625.4996
KINDS = ("dipole", "quadrupole", "breathing", "r2dipole", "octupole")
CHARGE = {"Li": 1, "Na": 1, "K": 1, "Rb": 1, "Cs": 1, "F": -1, "Cl": -1, "Br": -1, "I": -1}
BOHR = 0.52917721092
SPECIES = ("Li", "Na", "K", "Rb", "Cs", "F", "Cl", "Br", "I", "He", "Ne", "Ar", "Kr", "Xe")


def third_body_potentials(z):
    """(n, n) phi3_i[i, j], phi3_j[i, j]: point-charge potential energy of an electron at i, and at j, from the sites
    other than i and j."""
    X = z["coords"] / BOHR
    n = len(X)
    q = np.array([CHARGE.get(str(s), 0) for s in z["symbols"]], float)
    R = np.linalg.norm(X[:, None] - X[None], axis=-1) + np.eye(n)
    pot = -(q[None, :] / R) * (1 - np.eye(n))
    phi = pot.sum(1)
    return phi[:, None] - pot, phi[None, :] - pot.T


def model_stiffness(z, gnet):
    """(N, N) stiffness of a frame from its pieces: the learned one (g_learn) or, without a network, the all-order
    static closed form."""
    import m4f_model as mm
    p = mm.pieces_from_file(z)
    kind = mm.kinds_of(z["labels"], z["off"], z["des_pair"].shape[2])
    sp = torch.as_tensor([SPECIES.index(str(s)) for s in z["symbols"]])
    with torch.no_grad():
        if gnet is not None:
            return mm.stiffness_learned(p, kind, sp, gnet).numpy()
        return mm.stiffness(p, [CHARGE.get(str(s), 0) for s in z["symbols"]], "all-order").numpy()


def load_frames(folder, base="exact", subtract_closed=False, inputs="channels", exclude=(), gnet=None, energy=False):
    frames = []
    for f in sorted(glob.glob(f"{folder}/*.npz")):
        if os.path.basename(f)[:-4] in exclude:
            continue
        z = np.load(f, allow_pickle=True)
        if "cen_a" not in z.files or "dxao_pair" not in z.files:      # pieces file from before the centroid features
            continue
        off, sym = z["off"], [str(s) for s in z["symbols"]]
        n, nmax = len(sym), z["dxao_pair"].shape[2]
        kind = np.full((n, nmax), -1)
        for i in range(n):
            for m, lab in enumerate(z["labels"][off[i]:off[i + 1]]):
                kind[i, m] = KINDS.index(str(lab).split("/")[1])
        dxb = {"ao": lambda: z["dxao_pair"], "closed": lambda: z["dx_pair"], "exact": lambda: z["d_pair"] - z["des_pair"]}[base]()
        eye = np.eye(n, dtype=bool)
        dxb = np.where(eye[:, :, None], 0.0, dxb)
        Kinv = np.zeros((n, nmax, nmax))
        for i in range(n):
            k = off[i + 1] - off[i]
            Kinv[i, :k, :k] = np.linalg.inv(z["K_on"][off[i]:off[i + 1], off[i]:off[i + 1]])
        pad = lambda v: np.stack([np.pad(v[off[i]:off[i + 1]], (0, nmax - (off[i + 1] - off[i]))) for i in range(n)])
        mb2 = z["mb_ao"] if "mb_ao" in z.files else np.zeros_like(z["dxao_pair"][:, 0])
        p3i, p3j = third_body_potentials(z)
        cen = np.stack([z["cen_a"], z["cen_b"]], -1) if "cen_a" in z.files else np.zeros((n, n, 2))
        x_in = z["channels"][:, list(THREE_BODY_COLS)]
        if inputs == "bounded":
            # intensive inputs that stay in range as the coordination grows: the three-body channels of the overlap
            # weights per pair of neighbours, T^ww_L / S^w^2, and overlap-weighted means / rms of the centroid Delta's
            Sw = z["channels"][:, 0]
            ok = Sw > 1e-12
            tw = np.where(ok[:, None], z["channels"][:, 2:7] / np.where(ok, Sw, 1.0)[:, None], 0.0)
            wgt = z["w"] * (1 - np.eye(n))
            wn = wgt / np.maximum(wgt.sum(1, keepdims=True), 1e-300)
            mean = np.einsum("ij,ijk->ik", wn, cen)
            rms = np.sqrt(np.einsum("ij,ijk->ik", wn, cen ** 2))
            x_in = np.concatenate([tw, mean, rms], axis=1) * (n > 2)
        extra = {}
        if energy:               # padded inverse of the cluster stiffness and the exact drive, for the energy term
            Kc = np.zeros((n * nmax, n * nmax))
            idx = np.concatenate([i * nmax + np.arange(off[i + 1] - off[i]) for i in range(n)])
            Kc[np.ix_(idx, idx)] = np.linalg.inv(model_stiffness(z, gnet))
            dfull = np.zeros((n, nmax))
            for i in range(n):
                dfull[i, :off[i + 1] - off[i]] = z["d"][off[i]:off[i + 1]]
            extra = dict(Kc=Kc, d_exact=dfull)
        frames.append(dict(**extra, o2=z["o2_pair"], p3i=p3i, p3j=p3j, cen=cen, name=os.path.basename(f)[:-4], sym=sym, n=n, off=off, kind=kind, base=dxb, Kinv=Kinv, mb2=mb2,
                           d_mb_full=pad(z["d_mb"]), d_mb=pad(z["d_mb"]) - (mb2 if subtract_closed else 0.0), x=x_in,
                           species=np.array([SPECIES.index(s) for s in sym]), file=f))
    return frames


class ManyBodyDrive(nn.Module):
    """overlap_term: adds  sum_j o2(i <- j) (c1 exp(a_i) phi3_i + c2 exp(b_i) phi3_j)  with c1, c2 per ordered species
    pair (zero at the start) and a, b two more readouts: the pair's overlap factor tau s in the point-charge potential
    of the other sites, the form the first- and second-order three-body terms of the overlap expansion reduce to."""

    def __init__(self, scale, latent=6, hidden=32, depth=2, emb=8, overlap_term=False, cap=1.0, sat=3.0,
                 centroid_term=False, linear=False, no_pair_factors=False):
        super().__init__()
        self.no_pair_factors = no_pair_factors
        self.cap, self.sat = cap, sat
        self.centroid_term, self.linear = centroid_term, linear
        if centroid_term:                       # coefficients per ordered species pair, kind of mode, and (Delta_a, Delta_b)
            self.cc = nn.Parameter(torch.zeros(len(SPECIES), len(SPECIES), len(KINDS) + 1, 2))
        self.register_buffer("scale", torch.as_tensor(scale))
        self.overlap_term = overlap_term
        self.emb = nn.Embedding(len(SPECIES), emb)
        self.encoder = Encoder(len(scale), latent=latent, hidden=hidden, depth=depth, cond_dim=emb)
        self.encoder.readout = nn.Linear(latent, len(KINDS) + 1 + 2 * overlap_term + 2 * centroid_term, bias=False)
        nn.init.zeros_(self.encoder.readout.weight)
        if overlap_term:
            self.c = nn.Parameter(torch.zeros(len(SPECIES), len(SPECIES), 2))

    def factors(self, x, species):
        """(n, len(KINDS)) receiving log-factors u, (n,) source log-factors v, (n, 2) log-factors of the overlap term."""
        x = torch.asinh(x / self.scale)
        out = self.encoder(self.sat * torch.tanh(x / self.sat), self.emb(species))        # inputs saturate at +-sat
        out = self.cap * torch.tanh(out / self.cap)                                         # log-factors within +-cap
        if self.linear:                                                                     # fitted coefficients only
            out = torch.zeros_like(out)
        nk = len(KINDS)
        return out[:, :nk], out[:, nk], out[:, nk + 1:]

    def forward(self, fr):
        """(..., n, nmax) many-body drive of a frame, or of a stack of frames with the same number of sites."""
        x, sp = fr["x"], fr["species"]
        u, v, ab = self.factors(x.reshape(-1, x.shape[-1]), sp.reshape(-1))
        lead = x.shape[:-1]
        u, v, ab = u.reshape(*lead, -1), v.reshape(lead), ab.reshape(*lead, -1)
        uk = torch.gather(torch.cat([u, torch.zeros_like(u[..., :1])], -1), -1, fr["kind"])           # (..., n, nmax)
        f = torch.expm1(uk[..., :, None, :] + v[..., None, :, None])                                    # (..., i, j, mode)
        d = (f * fr["base"]).sum(-2) * (0.0 if self.no_pair_factors else 1.0)
        if self.overlap_term:
            c = self.c[sp[..., :, None], sp[..., None, :]] * torch.exp(ab[..., :2])[..., :, None, :]    # (..., i, j, 2)
            d = d + (fr["o2"] * (c[..., :1] * fr["p3i"][..., None] + c[..., 1:] * fr["p3j"][..., None])).sum(-2)
        if self.centroid_term:
            # sum_j o2(i <- j) (c1 exp(a_i) Delta_a + c2 exp(b_i) Delta_b): the pair's overlap factor times the frozen
            # potential of the third sites at the overlap centroid relative to its value at i (Delta_a) and at j (Delta_b)
            cc = self.cc[sp[..., :, None], sp[..., None, :]]                                            # (..., i, j, kind, 2)
            ck = torch.gather(cc, -2, fr["kind"][..., :, None, :, None].expand(*cc.shape[:-2], fr["kind"].shape[-1], 2))
            f2 = (ck * torch.exp(ab[..., -2:])[..., :, None, None, :] * fr["cen"][..., :, :, None, :]).sum(-1)   # (..., i, j, mode)
            d = d + (fr["o2"] * f2).sum(-2)
        return d


def collate(frames):
    """Stacks of frames with the same number of sites and modes (one batch each)."""
    groups = {}
    for f in frames:
        groups.setdefault((f["n"], f["base"].shape[-1]), []).append(f)
    keys = ("base", "Kinv", "d_mb", "d_mb_full", "mb2", "x", "o2", "p3i", "p3j", "cen", "kind", "species") + (("Kc", "d_exact") if "Kc" in frames[0] else ())
    return [{k: torch.stack([f[k] for f in g]) for k in keys} for g in groups.values()]


def to_torch(fr):
    out = dict(fr)
    for k in ("base", "Kinv", "d_mb", "d_mb_full", "mb2", "x", "o2", "p3i", "p3j", "cen") + (("Kc", "d_exact") if "Kc" in fr else ()):
        out[k] = torch.as_tensor(fr[k], dtype=torch.float64)
    out["kind"] = torch.as_tensor(np.where(fr["kind"] < 0, len(KINDS), fr["kind"]))
    out["species"] = torch.as_tensor(fr["species"])
    return out


def metric(fr, d):
    """d^T K_on^-1 d summed over the sites: twice the energy (Hartree) the drive d is worth on free ions."""
    return torch.einsum("...im,...imn,...in->", d, fr["Kinv"], d)


def energy_error(fr, delta):
    """(batch,) change of the level-4 energy (Hartree) of each frame when the drive error delta (.., n, nmax) is added
    to the exact drive, with the model stiffness: -delta K^-1 d - 1/2 delta K^-1 delta."""
    dl = delta.reshape(*delta.shape[:-2], -1)
    de = fr["d_exact"].reshape(*delta.shape[:-2], -1)
    Kd = torch.einsum("...ab,...b->...a", fr["Kc"], dl)
    return -(Kd * de).sum(-1) - 0.5 * (Kd * dl).sum(-1)


def split(frames, seed=0, test_fraction=0.2, mix=False, train_max=4):
    """Train / test among the clusters of up to train_max sites and the larger ones held out; mix: all sizes in both."""
    rng = np.random.default_rng(seed)
    small = [k for k, f in enumerate(frames) if f["n"] <= train_max or mix]
    rng.shuffle(small)
    nt = int(round(test_fraction * len(small)))
    return sorted(small[nt:]), sorted(small[:nt]), [k for k, f in enumerate(frames) if f["n"] > train_max and not mix]


def train(frames, idx_train, epochs=3000, lr=3e-3, seed=0, wd=1e-4, log=None, energy_weight=0.0, **kw):
    torch.manual_seed(seed)
    torch.set_default_dtype(torch.float64)
    X = np.concatenate([frames[k]["x"] for k in idx_train])
    scale = np.maximum(np.abs(X).mean(0), 1e-12)
    model = ManyBodyDrive(scale, **kw).double()
    data = collate([to_torch(frames[k]) for k in idx_train])
    norm = sum(float(metric(f, f["d_mb"])) for f in data)
    if energy_weight:            # squared energy error per ion, relative to having no many-body drive at all
        nsite = lambda f: f["base"].shape[-3]
        enorm = sum(float(((energy_error(f, -f["d_mb"]) / nsite(f)) ** 2).sum()) for f in data)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    for ep in range(epochs):
        opt.zero_grad()
        pred = [model(f) for f in data]
        loss = sum(metric(f, p - f["d_mb"]) for f, p in zip(data, pred)) / norm
        if energy_weight:
            loss = loss + energy_weight * sum(((energy_error(f, p - f["d_mb"]) / nsite(f)) ** 2).sum() for f, p in zip(data, pred)) / enorm
        loss.backward()
        opt.step()
        sched.step()
        if log and (ep % max(1, epochs // 10) == 0 or ep == epochs - 1):
            log(f"   epoch {ep:5d}  loss {float(loss):.4f}")
    return model


def evaluate(model, frames, idx):
    """Unexplained fraction of the full many-body drive (K_on^-1 metric; 1 = no model) over a set, and per-frame rows.
    The model's prediction is added to whatever closed-form part was subtracted from its target."""
    num = den = 0.0
    rows = []
    with torch.no_grad():
        for k in idx:
            f = to_torch(frames[k])
            fixed = f["d_mb_full"] - f["d_mb"]
            pred = fixed + (model(f) if model is not None else 0.0)
            a, b = float(metric(f, pred - f["d_mb_full"])), float(metric(f, f["d_mb_full"]))
            num, den = num + a, den + b
            rows.append({"name": f["name"], "n": f["n"], "many_body": 0.5 * b * KJ, "residual": 0.5 * a * KJ})
    return num / max(den, 1e-300), rows


def energy_check(model, frames):
    """Level-4 energies (kJ/mol) of the frames that have the exact stiffness: exact drive, pair drives only, pair
    drives + the model's many-body drive."""
    rows = []
    for fr in frames:
        z = np.load(fr["file"], allow_pickle=True)
        if "K4" not in z.files:
            continue
        f = to_torch(fr)
        with torch.no_grad():
            pred = (f["d_mb_full"] - f["d_mb"] + model(f)).numpy()
        off = z["off"]
        mb = np.concatenate([pred[i, :off[i + 1] - off[i]] for i in range(fr["n"])])
        e = lambda d: -0.5 * float(d @ np.linalg.solve(z["K4"], d)) * KJ
        rows.append({"name": fr["name"], "exact": e(z["d"]), "pair drives": e(z["d_pairsum"]), "pair drives + network": e(z["d_pairsum"] + mb)})
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pieces")
    ap.add_argument("--out", default="runs/m4f_nn")
    ap.add_argument("--base", default="ao", choices=("ao", "exact", "closed"))
    ap.add_argument("--epochs", type=int, default=3000)
    ap.add_argument("--latent", type=int, default=6)
    ap.add_argument("--hidden", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mix", action="store_true", help="clusters of every size in the training and the test set")
    ap.add_argument("--cap", type=float, default=1.0)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--overlap-term", action="store_true", help="add the overlap-factor term in the third-body potentials")
    ap.add_argument("--centroid-term", action="store_true",
                    help="add the overlap factor times the third sites' potential at the overlap centroid relative to the sites")
    ap.add_argument("--inputs", default="channels", choices=("channels", "bounded"),
                    help="encoder inputs: the three-body Steinhardt channels, or intensive ones that do not grow with coordination")
    ap.add_argument("--no-pair-factors", action="store_true",
                    help="the network modulates the centroid (and overlap) term only, not the pair drive itself")
    ap.add_argument("--linear", action="store_true", help="no network: fitted coefficients of the added terms only")
    ap.add_argument("--train-max", type=int, default=4, help="largest cluster in the training set (unless --mix)")
    ap.add_argument("--closed-many-body", action="store_true",
                    help="subtract the closed-form all-order many-body drive (m4f_allorder.py, mb_ao) from the target")
    ap.add_argument("--energy-weight", type=float, default=0.0,
                    help="add the squared error of the level-4 energy (model stiffness, exact drive + the network's error) to the loss")
    ap.add_argument("--gnet", help="stiffness network for the energy term (default: the all-order static closed form)")
    ap.add_argument("--tag", default="")
    ap.add_argument("--exclude", help="json list of frame names kept out of training and testing (end-to-end test frames)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    gnet = None
    if a.gnet:
        import m4f_model
        gnet = m4f_model.load_g(a.gnet)
    frames = load_frames(a.pieces, a.base, a.closed_many_body, a.inputs, set(json.load(open(a.exclude))) if a.exclude else (), gnet, a.energy_weight > 0)
    tag = a.base + ("_cmb" if a.closed_many_body else "") + ("_ovl" if a.overlap_term else "") + ("_cen" if a.centroid_term else "") + ("_lin" if a.linear else "") + ("_bnd" if a.inputs == "bounded" else "") + ("_npf" if a.no_pair_factors else "") + (f"_cap{a.cap:g}" if a.cap != 0.7 else "") + ("_mix" if a.mix else "") + a.tag
    tr, te, big = split(frames, a.seed, mix=a.mix, train_max=a.train_max)
    print(f"{len(frames)} frames: {len(tr)} train, {len(te)} test (3-4 sites), {len(big)} larger clusters held out")
    model = train(frames, tr, a.epochs, seed=a.seed, latent=a.latent, hidden=a.hidden, overlap_term=a.overlap_term, centroid_term=a.centroid_term, linear=a.linear, no_pair_factors=a.no_pair_factors, cap=a.cap, wd=a.wd, log=print, energy_weight=a.energy_weight)
    res = {}
    for name, idx in (("train", tr), ("test", te), ("larger", big)):
        frac, _ = evaluate(None, frames, idx)
        res[name + ", no network"] = {"unexplained": frac}
        print(f"{name:7s} without the network {frac:.3f}")
    for name, idx in (("train", tr), ("test", te), ("larger", big)):
        frac, rows = evaluate(model, frames, idx)
        res[name] = {"unexplained": frac, "frames": rows}
        ratio = [r["residual"] / r["many_body"] for r in rows if r["many_body"] > 0.05]
        res[name]["median_frame_ratio"] = float(np.median(ratio)) if ratio else None
        res[name]["frames_worse_than_no_model"] = int(sum(v > 1 for v in ratio))
        print(f"{name:7s} unexplained fraction of the many-body drive {frac:.3f}   median per frame {np.median(ratio) if ratio else float('nan'):.3f}   "
              f"worse than no model: {sum(v > 1 for v in ratio)} of {len(ratio)}   ({len(idx)} frames)")
    for lo, hi in ((3, 3), (4, 4), (5, 6), (7, 8), (10, 12)):                       # held-out frames by size
        idx = [k for k in te + big if lo <= frames[k]["n"] <= hi]
        if idx:
            frac, rows = evaluate(model, frames, idx)
            res[f"held out, {lo}-{hi} sites"] = {"unexplained": frac, "n": len(idx)}
            print(f"   held out, {lo}-{hi} sites: {frac:.3f}  ({len(idx)} frames)")
    res["energies"] = energy_check(model, frames)
    held = set(frames[k]["name"] for k in te + big)
    for r in res["energies"]:
        print(f"   {r['name']:32s} exact {r['exact']:8.2f}  pair drives {r['pair drives']:8.2f}  + network {r['pair drives + network']:8.2f}"
              f"  {'(held out)' if r['name'] in held else ''}")
    torch.save({"state": model.state_dict(), "scale": model.scale, "base": a.base, "overlap_term": a.overlap_term, "centroid_term": a.centroid_term, "linear": a.linear, "inputs": a.inputs, "latent": a.latent, "hidden": a.hidden, "cap": a.cap, "no_pair_factors": a.no_pair_factors,
                "train": [frames[k]["name"] for k in tr], "test": [frames[k]["name"] for k in te]}, f"{a.out}/model_{tag}.pt")
    json.dump(res, open(f"{a.out}/results_{tag}.json", "w"), indent=1)
