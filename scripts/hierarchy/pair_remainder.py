#!/usr/bin/env python3
"""Network for what the closed-form pair drive leaves: the non-additive remainder of each pair.

    python pair_remainder.py runs/cluster_pieces --out runs/pair_remainder [--scans species_dir fits_dir runs/pairs/*.npz]

Target, per ordered pair (i <- j) of every stored cluster: r = exact pair drive - classical drive - all-order exchange
drive (the potential of the overlap density and the change of the semilocal exchange-correlation potential, which
no order of the overlap expansion contains). By the axial symmetry of a pair, r is parallel, kind of mode by kind
of mode, to the classical drive of j on i, so it is one signed amplitude per kind:

    r[kind] = e[kind] * ( alpha_k * (dxao . e) + beta_k * (o2 . e) + gamma_k * w ),      e = des[kind] / |des[kind]|

alpha, beta, gamma (bounded) come from a small network on the two species embeddings, log10 of the density overlap w
of the frozen shells and the pair's frozen electrostatic energy; all of it is switched off with the overlap as in
cmm, so the remainder is exactly zero for non-overlapping ions. No distance enters and nothing is tabulated.

Loss: (r_model - r)^T K_on^-1 (r_model - r) over the ordered pairs of the training frames (split by frame).
--scans: level-4 energies of the stored pair scans (exact stiffness) without and with the remainder.
"""
import argparse
import glob
import json
import os

import numpy as np
import torch
from torch import nn

from rsfff.ff.cmm.channels import overlap_switch

KJ, BOHR = 2625.4996, 0.52917721092
KINDS = ("dipole", "quadrupole", "breathing", "r2dipole", "octupole")
SPECIES = ("Li", "Na", "K", "Rb", "Cs", "F", "Cl", "Br", "I", "He", "Ne", "Ar", "Kr", "Xe")
NK = len(KINDS)
NM = 19                                                      # largest number of modes on a site (rows are padded to it)


def pair_rows(z, name=""):
    """One row per ordered pair of a pieces file (or of a two-site pieces dict)."""
    off, sym = z["off"], [str(s) for s in z["symbols"]]
    n, nm_ = len(sym), z["des_pair"].shape[2]
    nmax = NM
    pad = lambda v: np.pad(v[:nm_], (0, nmax - min(nm_, len(v))))
    rows = []
    for i in range(n):
        k = off[i + 1] - off[i]
        lab = [str(l).split("/")[1] for l in z["labels"][off[i]:off[i + 1]]]
        Kinv = np.zeros((nmax, nmax))
        Kinv[:k, :k] = np.linalg.inv(z["K_on"][off[i]:off[i + 1], off[i]:off[i + 1]])
        for j in range(n):
            if i == j:
                continue
            des, dx, o2 = pad(z["des_pair"][i, j]), pad(z["dxao_pair"][i, j]), pad(z["o2_pair"][i, j])
            E = np.zeros((nmax, NK))                               # unit vector of each kind (classical drive direction)
            for kk, kind in enumerate(KINDS):
                ix = [a for a, l in enumerate(lab) if l == kind]
                v = des[ix]
                if ix and v @ v > 1e-30:
                    E[ix, kk] = v / np.sqrt(v @ v)
            r = pad(z["d_pair"][i, j]) - des - dx if "d_pair" in z else np.zeros(nmax)
            rows.append(dict(frame=name, i=i, j=j, si=SPECIES.index(sym[i]), sj=SPECIES.index(sym[j]), E=E, r=r, Kinv=Kinv,
                             pdx=E.T @ dx, po2=E.T @ o2, w=float(z["w"][i, j]), e=float(z["e_elst"][i, j])))
    return rows


def collate(rows):
    f = lambda k: torch.as_tensor(np.array([r[k] for r in rows]), dtype=torch.float64)
    return dict(si=torch.as_tensor([r["si"] for r in rows]), sj=torch.as_tensor([r["sj"] for r in rows]), E=f("E"), r=f("r"),
                Kinv=f("Kinv"), pdx=f("pdx"), po2=f("po2"), w=f("w"), e=f("e"))


def species_table(path="species_inputs.json"):
    """(len(SPECIES), 6) physical inputs per species: charge, outer-shell exponent and population, log dipole and
    breathing polarizability, HOMO energy (from the shell fits and the species files; species_inputs.json)."""
    here = os.path.join(os.path.dirname(os.path.abspath(__file__)), path)
    t = json.load(open(here))
    out = np.zeros((len(SPECIES), 6))
    for k, s in enumerate(SPECIES):
        if s in t:
            v = t[s]
            out[k] = [v["q"], v["b_out"] / 3.0, v["n_out"] / 8.0, np.log10(v["alpha_dip"]), np.log10(max(v["alpha_breath"], 1e-3)) / 3.0,
                      v["eps_homo"]]
    return out


class PairRemainder(nn.Module):
    """species: 'embedding' (learned vector per species), 'physical' (species_table), 'none' (pair quantities only).
    bounded: amplitude = alpha (pdx) + beta (po2) with |alpha|, |beta| <= cap, so the remainder can never exceed cap
    times the pair's own exchange-drive scale; otherwise the first version, with a third term gamma w."""

    def __init__(self, emb=6, hidden=24, cap=2.0, wscale=1e-3, species="embedding", bounded=False):
        super().__init__()
        self.cap, self.wscale, self.species, self.bounded = cap, wscale, species, bounded
        if species == "embedding":
            self.emb = nn.Embedding(len(SPECIES), emb)
            nsp = emb
        elif species == "physical":
            self.register_buffer("table", torch.as_tensor(species_table()))
            nsp = self.table.shape[1]
        else:
            nsp = 0
        self.net = nn.Sequential(nn.Linear(2 * nsp + 2 + 2 * NK, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(),
                                 nn.Linear(hidden, 3 * NK))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, b):
        w = b["w"].clamp(min=1e-30)
        x = [(torch.log10(w)[:, None] + 3.0) / 3.0, torch.asinh(b["e"] / 0.1)[:, None],
             torch.asinh(b["pdx"] / 1e-3), torch.asinh(b["po2"] / 1e-3)]
        if self.species == "embedding":
            x += [self.emb(b["si"]), self.emb(b["sj"])]
        elif self.species == "physical":
            x += [self.table[b["si"]], self.table[b["sj"]]]
        c = self.cap * torch.tanh(self.net(torch.cat(x, 1)) / self.cap).reshape(-1, 3, NK)
        amp = c[:, 0] * b["pdx"] + c[:, 1] * b["po2"]
        if not self.bounded:
            amp = amp + c[:, 2] * (b["w"] / self.wscale)[:, None]
        return torch.einsum("bmk,bk->bm", b["E"], amp * overlap_switch(b["w"])[:, None])


def metric(b, d):
    return torch.einsum("bm,bmn,bn->b", d, b["Kinv"], d)


def train(rows, epochs=4000, lr=3e-3, wd=1e-4, seed=0, cap=2.0, log=None, **kw):
    torch.manual_seed(seed)
    torch.set_default_dtype(torch.float64)
    b = collate(rows)
    model = PairRemainder(cap=cap, **kw).double()
    norm = float(metric(b, b["r"]).sum())
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    for ep in range(epochs):
        opt.zero_grad()
        loss = metric(b, model(b) - b["r"]).sum() / norm
        loss.backward()
        opt.step()
        sched.step()
        if log and (ep % max(1, epochs // 8) == 0 or ep == epochs - 1):
            log(f"   epoch {ep:5d}  loss {float(loss):.4f}")
    return model


def evaluate(model, rows):
    b = collate(rows)
    with torch.no_grad():
        res, tot = metric(b, model(b) - b["r"]).numpy(), metric(b, b["r"]).numpy()
    by = {}
    for r, a, t in zip(rows, res, tot):
        key = f"{SPECIES[r['si']]} <- {SPECIES[r['sj']]}"
        v = by.setdefault(key, [0.0, 0.0, 0])
        v[0] += a
        v[1] += t
        v[2] += 1
    return float(res.sum() / tot.sum()), {k: (v[0] / max(v[1], 1e-300), 0.5 * v[1] * KJ / v[2], v[2]) for k, v in by.items()}


def scans(model, species_dir, fits_dir, files):
    """Level-4 energy of stored pair scans with the exact stiffness: exact, all-order pair drive, + remainder."""
    import exchange_terms as et
    import m4f
    import m4f_allorder as ao
    import m4f_cluster as mc
    import pair_targets as pt
    import slater_kernels as sk
    ao.OCC_BLOCK = "fit"
    cfg = json.load(open(f"{species_dir}/species.json"))["config"]
    fits = json.load(open(f"{fits_dir}/shells.json"))["species"]
    species = sk.load(f"{fits_dir}/shells.json")
    sides, out = {}, []
    for path in files:
        name = os.path.basename(path)[:-4]
        syms = name.rsplit("_", 1)[0]
        x = next(s for s in sorted(fits, key=len, reverse=True) if syms.startswith(s))
        y = syms[len(x):]
        if {x, y} & m4f.ECP or x not in SPECIES or y not in SPECIES:
            continue
        for s in (x, y):
            if s not in sides:
                sides[s] = pt.load_side(species_dir, fits_dir, fits, s)
                et.monomer_matrices(cfg, sides[s])
        z = np.load(path, allow_pickle=True)
        coords = np.array([(0.0, 0.0, 0.0), (0.0, 0.0, float(z["R"]) * BOHR)])
        nA = int(z["nA"])
        off = np.array([0, nA, len(z["d"])])
        des, T, dx, G, o2, dxao = mc.pieces(cfg, sides, species, [x, y], coords, off)
        C, W, E = mc.channels(species, [x, y], coords)
        zz = dict(off=off, symbols=np.array([x, y]), labels=z["labels"], K_on=z["K_on"], des_pair=des, dxao_pair=dxao, o2_pair=o2, w=W, e_elst=E)
        rows = pair_rows(zz)
        with torch.no_grad():
            rm = model(collate(rows)).numpy()
        flat = lambda v: np.concatenate([v[0, 1, :nA], v[1, 0, :len(z["d"]) - nA]])
        d0 = flat(des + dxao)
        d1 = d0 + np.concatenate([rm[0][:nA], rm[1][:len(z["d"]) - nA]])
        K4 = z["K_on"] + z["T"] + z["G"]
        e = lambda d: -0.5 * float(d @ np.linalg.solve(K4, d)) * KJ
        Ki = np.linalg.inv(z["K_on"])
        w_ = lambda v: float(np.sqrt(v @ Ki @ v))
        out.append({"name": name, "pair": f"{x}-{y}", "R": float(z["R"]) * BOHR, "exact": e(z["d"]), "all orders": e(d0),
                    "all orders + remainder": e(d1), "rel before": w_(d0 - z["d"]) / w_(z["d_x"]), "rel after": w_(d1 - z["d"]) / w_(z["d_x"])})
        r = out[-1]
        print(f"   {r['pair']:6s} {r['R']:5.2f}  exact {r['exact']:8.2f}  all orders {r['all orders']:8.2f} ({r['rel before']:.2f})  "
              f"+ remainder {r['all orders + remainder']:8.2f} ({r['rel after']:.2f})", flush=True)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pieces", nargs="+", help="folders of pieces files (clusters, pair scans)")
    ap.add_argument("--out", default="runs/pair_remainder")
    ap.add_argument("--epochs", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--hold-out", default="", help="species pairs left out of the training entirely, e.g. K-Cl,Na-F")
    ap.add_argument("--cap", type=float, default=2.0)
    ap.add_argument("--species", default="embedding", choices=("embedding", "physical", "none"))
    ap.add_argument("--bounded", action="store_true", help="remainder bounded by cap times the pair's exchange-drive scale")
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--cv", action="store_true", help="leave each species pair out in turn; print the left-out errors")
    ap.add_argument("--cv-ions", action="store_true", help="with --cv: leave out only the pairs of two ions (noble-gas pairs stay in training)")
    ap.add_argument("--scans", nargs="+", help="species_dir fits_dir pair files")
    ap.add_argument("--exclude", help="json list of frame names kept out entirely (end-to-end test frames)")
    ap.add_argument("--hold-out-species", default="", help="species left out of the training entirely (all their pairs), e.g. K")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    skip = set(json.load(open(a.exclude))) if a.exclude else set()
    files = sorted(f for folder in a.pieces for f in glob.glob(f"{folder}/*.npz") if os.path.basename(f)[:-4] not in skip)
    rng = np.random.default_rng(a.seed)
    test_frames = set(rng.permutation(len(files))[:len(files) // 5].tolist())
    tr, te = [], []
    for k, f in enumerate(files):
        z = np.load(f, allow_pickle=True)
        if "dxao_pair" not in z.files:
            continue
        rows = pair_rows(z, os.path.basename(f)[:-4])
        (te if k in test_frames else tr).extend(rows)
    out_rows = []
    if a.hold_out or a.hold_out_species:
        held = {frozenset(SPECIES.index(s) for s in p.split("-")) for p in a.hold_out.split(",") if p}
        out_sp = {SPECIES.index(s) for s in a.hold_out_species.split(",") if s}
        is_held = lambda r: frozenset((r["si"], r["sj"])) in held or r["si"] in out_sp or r["sj"] in out_sp
        out_rows = [r for r in tr + te if is_held(r)]
        tr, te = [r for r in tr if not is_held(r)], [r for r in te if not is_held(r)]
    print(f"{len(tr)} ordered pairs in training, {len(te)} held out")
    kw = dict(species=a.species, bounded=a.bounded, wd=a.wd)
    if a.cv:
        allrows = tr + te
        pairs = sorted({tuple(sorted((r["si"], r["sj"]))) for r in allrows})
        table = {}
        for p in pairs:
            if a.cv_ions and max(p) >= SPECIES.index("He"):
                continue
            inside = [r for r in allrows if tuple(sorted((r["si"], r["sj"]))) == p]
            tot = sum(float(v) for v in metric(collate(inside), collate(inside)["r"]))
            if 0.5 * tot * KJ / len(inside) < 0.005:                  # nothing to learn (cation-cation)
                continue
            m = train([r for r in tr if tuple(sorted((r["si"], r["sj"]))) != p], a.epochs, seed=a.seed, cap=a.cap, **kw)
            frac, _ = evaluate(m, inside)
            # the same with the correction switched off is 1; energy scale of the remainder for reference
            table[f"{SPECIES[p[0]]}-{SPECIES[p[1]]}"] = {"left out": frac, "pairs": len(inside), "remainder kJ/mol per pair": 0.5 * tot * KJ / len(inside)}
            print(f"   left out {SPECIES[p[0]]}-{SPECIES[p[1]]:3s} unexplained {frac:8.3f}   ({len(inside)} ordered pairs, remainder "
                  f"{0.5 * tot * KJ / len(inside):.3f} kJ/mol per pair)", flush=True)
        tag = f"cv_{a.species}{'_bounded' if a.bounded else ''}_cap{a.cap:g}"
        json.dump(table, open(f"{a.out}/{tag}.json", "w"), indent=1)
        raise SystemExit
    model = train(tr, a.epochs, seed=a.seed, cap=a.cap, log=print, **kw)
    res = {}
    for name, rows in (("train", tr), ("held out", te)) + ((("left-out species pairs", out_rows),) if out_rows else ()):
        frac, by = evaluate(model, rows)
        res[name] = {"unexplained": frac, "by pair": by}
        print(f"{name:9s} unexplained fraction of the pair remainder {frac:.3f}")
        for k, v in sorted(by.items()):
            print(f"      {k:10s} unexplained {v[0]:.3f}   remainder {v[1]:.3f} kJ/mol per pair   ({v[2]} pairs)")
    tag = f"_{a.species}{'_bounded' if a.bounded else ''}" + ("_no_" + a.hold_out.replace(",", "_") if a.hold_out else "") + ("_without_" + a.hold_out_species.replace(",", "_") if a.hold_out_species else "")
    if a.scans:
        res["scans"] = scans(model, a.scans[0], a.scans[1], a.scans[2:])
        S = res["scans"]
        for lab, sel in (("cation-anion", lambda r: r["pair"].split("-")[0] != r["pair"].split("-")[1]),
                         ("like pairs", lambda r: r["pair"].split("-")[0] == r["pair"].split("-")[1])):
            R = [r for r in S if sel(r)]
            if R:
                f = lambda c: (np.mean([abs(r[c] - r["exact"]) for r in R]), np.max([abs(r[c] - r["exact"]) for r in R]))
                print(f"{lab}: {len(R)} geometries, mean / max abs energy error: all orders {f('all orders')[0]:.2f} / {f('all orders')[1]:.2f}"
                      f"   + remainder {f('all orders + remainder')[0]:.2f} / {f('all orders + remainder')[1]:.2f}")
    torch.save({"state": model.state_dict(), "cap": a.cap, "species": a.species, "bounded": a.bounded}, f"{a.out}/model{tag}.pt")
    json.dump(res, open(f"{a.out}/results{tag}.json", "w"), indent=1)
