#!/usr/bin/env python3
"""The whole level-4 model in one place: closed-form pair pieces + the two networks, energy and forces.

    python m4f_model.py --pair runs/pair_remainder4/model_physical_bounded.pt --mb runs/m4f_nn4/model_ao_cen_bnd.pt \\
        --energies runs/pieces_t/clusters --k4 runs/cluster_k4 [--names e2e_frames.json] [--out runs/e2e.json]
    python m4f_model.py --pair ... --mb ... --forces species_dir fits_dir runs/pieces_t/clusters/NAME.npz ...

    d_i   = sum_j [ d_es(i <- j) + d_x^all-order(i <- j) + r(i <- j) ] + d_mb,i
            r: pair remainder (pair_remainder.PairRemainder), d_mb: many-body drive (m4f_nn.ManyBodyDrive)
    K     = K_on + T + sum_j G(i <- j)            (first-order on-site G of each pair; no many-body part)
    E4    = -1/2 d^T K^-1 d

--energies: for stored pieces files with the exact stiffness of the cluster (cluster_stiffness.py), the level-4 energy
with exact and model drive / stiffness in every combination. --forces: the same energy from the positions through
m4f_torch.Pieces (autograd), checked against the stored pieces and against finite differences.
"""
import argparse
import glob
import json
import os
import time

import numpy as np
import torch

import m4f_nn as mn
import pair_remainder as prm

KJ, BOHR = 2625.4996, 0.52917721092
KINDS, SPECIES, NK, NM = prm.KINDS, prm.SPECIES, prm.NK, prm.NM
T = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float64)


def load_pair(path):
    c = torch.load(path, weights_only=False)
    m = prm.PairRemainder(cap=c["cap"], species=c["species"], bounded=c["bounded"]).double()
    m.load_state_dict(c["state"])
    return m.eval()


def load_mb(path):
    c = torch.load(path, weights_only=False)
    m = mn.ManyBodyDrive(c["scale"], latent=c["latent"], hidden=c["hidden"], overlap_term=c["overlap_term"], centroid_term=c["centroid_term"],
                         linear=c["linear"], cap=c.get("cap", 1.0), no_pair_factors=c.get("no_pair_factors", False)).double()
    m.load_state_dict(c["state"])
    assert c["inputs"] == "bounded" and c["base"] == "ao"
    return m.eval()


def kinds_of(labels, off, nmax):
    n = len(off) - 1
    kind = np.full((n, nmax), NK)
    for i in range(n):
        for m, lab in enumerate(labels[off[i]:off[i + 1]]):
            kind[i, m] = KINDS.index(str(lab).split("/")[1])
    return torch.as_tensor(kind)


def pieces_from_file(z):
    """The dict m4f_torch.Pieces returns, from a stored pieces file, with the stored features."""
    off = z["off"]
    p = dict(des=T(z["des_pair"]), dxao=T(z["dxao_pair"]), o2=T(z["o2_pair"]), T=T(z["T"]), e=T(z["e_elst"]), w=T(z["w"]), off=off,
             K_on=T(z["K_on"]), nm=list(np.diff(off)), cen=T(np.stack([z["cen_a"], z["cen_b"]], -1)), channels=T(z["channels"]))
    if "G_pair" in z:
        p["G"] = T(z["G_pair"])
    if "Ges_pair" in z:
        p["Ges"] = T(z["Ges_pair"])
    if "Gao_pair" in z:
        p["Gao"], p["Goff"] = T(z["Gao_pair"]), T(z["Goff"])
    return p


def pair_remainder(model, p, kind, species):
    """(n, nmax) sum over the neighbours of the pair remainder on each site."""
    n, nmax = p["des"].shape[0], p["des"].shape[2]
    ii, jj = torch.nonzero(~torch.eye(n, dtype=torch.bool), as_tuple=True)
    des, dx, o2 = p["des"][ii, jj], p["dxao"][ii, jj], p["o2"][ii, jj]
    onehot = (kind[ii][:, :, None] == torch.arange(NK)[None, None, :]).to(des.dtype)          # (P, nmax, NK)
    v = des[:, :, None] * onehot
    n2 = (v * v).sum(1)
    ok = n2 > 1e-30
    E = v / torch.sqrt(torch.where(ok, n2, torch.ones_like(n2)))[:, None, :] * ok[:, None, :]
    b = dict(si=species[ii], sj=species[jj], E=E, pdx=torch.einsum("bmk,bm->bk", E, dx), po2=torch.einsum("bmk,bm->bk", E, o2),
             w=p["w"][ii, jj], e=p["e"][ii, jj])
    r = model(b)
    return torch.zeros(n, nmax, dtype=des.dtype).index_add(0, ii, r)


def many_body(model, p, kind, species):
    n = p["des"].shape[0]
    C, cen = p["channels"], p["cen"]
    Sw = C[:, 0]
    ok = Sw > 1e-12
    tw = torch.where(ok[:, None], C[:, 2:7] / torch.where(ok, Sw, torch.ones_like(Sw))[:, None], torch.zeros_like(C[:, 2:7]))
    wgt = p["w"] * (1 - torch.eye(n, dtype=C.dtype))
    wn = wgt / wgt.sum(1, keepdim=True).clamp(min=1e-300)
    mean = torch.einsum("ij,ijk->ik", wn, cen)
    rms = torch.sqrt(torch.einsum("ij,ijk->ik", wn, cen ** 2) + 1e-60)
    x = torch.cat([tw, mean, rms], 1) * float(n > 2)
    fr = dict(x=x, species=species, kind=kind, base=p["dxao"], o2=p["o2"], cen=cen)
    return model(fr)


def drive(p, kind, species, pair=None, mb=None):
    """(N,) model drive; the networks are optional."""
    d = (p["des"] + p["dxao"]).sum(1)
    if pair is not None:
        d = d + pair_remainder(pair, p, kind, species)
    if mb is not None and d.shape[0] > 2:
        d = d + many_body(mb, p, kind, species)
    return torch.cat([d[i, :p["nm"][i]] for i in range(d.shape[0])])


G_MODE = "es-like"


def stiffness(p, q, mode=None):
    """K_on + T + on-site G. mode (default G_MODE):
        'es-like'  first-order G of pairs of opposite charge; for like pairs only its electrostatic part (the fitted
                   second-order densities in the neighbour's frozen potential)
        'all'      the first-order G of every pair       'unlike'  of pairs of opposite charge only
        'es'       electrostatic part for every pair      'none'
    For anion-anion pairs the three overlap terms of the first-order G are each large and cancel in the exact
    stiffness; their first-order sum does not (Cl-Cl at 3.2 A, lowest eigenvalue relative to K_on: exact 0.70,
    first-order G 0.30, no G 0.80), which makes K indefinite in clusters of 12 ions. The electrostatic part alone
    follows the exact on-site block of like pairs closely."""
    mode = mode or G_MODE
    K = p["K_on"] + p["T"]
    if mode == "none":
        return K
    if mode in ("all-order", "all-order on-site"):  # static G to all orders in the pair overlap + electrostatic part
        G = (p["Ges"] + p["Gao"]).sum(1)
        K = K + torch.block_diag(*[G[i, :p["nm"][i], :p["nm"][i]] for i in range(len(p["nm"]))])
        return K + p["Goff"] if mode == "all-order" else K
    q = torch.as_tensor(q, dtype=K.dtype)
    unlike = (q[:, None] * q[None, :] < 0).to(K.dtype)[:, :, None, None]
    if mode == "unlike":
        G = (p["G"] * unlike).sum(1)
    elif mode == "es-like":                      # like pairs: the electrostatic part of G alone
        G = (p["G"] * unlike + p["Ges"] * (1 - unlike)).sum(1)
    elif mode == "es":
        G = p["Ges"].sum(1)
    else:
        G = p["G"].sum(1)
    return K + torch.block_diag(*[G[i, :p["nm"][i], :p["nm"][i]] for i in range(len(p["nm"]))])


def load_g(path):
    import g_learn
    c = torch.load(path, weights_only=False)
    m = g_learn.StiffnessNet(cap=c["cap"], env=c["env"]).double()
    m.load_state_dict(c["state"])
    return m.eval()


def stiffness_learned(p, kind, species, gnet):
    """K_on + T + the closed-form blocks (electrostatic G, all-order static G on-site and between sites) with the
    bounded factors of g_learn.StiffnessNet."""
    n, nm = len(p["nm"]), p["nm"]
    off = np.concatenate([[0], np.cumsum(nm)])
    N = int(off[-1])
    gk = torch.cat([kind[i, :nm[i]] for i in range(n)])
    site = torch.cat([torch.full((int(nm[i]),), i) for i in range(n)])

    def pad(G):
        out = torch.zeros(n, n, N, N, dtype=G.dtype)
        for i in range(n):
            out[i, :, off[i]:off[i + 1], off[i]:off[i + 1]] = G[i, :, :nm[i], :nm[i]]
        return out

    fr = dict(n=n, w=p["w"], e=p["e"], species=species, gk=gk, site=site, K0=p["K_on"] + p["T"], Tm=p["T"], Ges=pad(p["Ges"]),
              Gao=pad(p["Gao"]), Goff=p["Goff"])
    return gnet(fr)


def e4(K, d):
    return -0.5 * d @ torch.linalg.solve(K, d)


class Model:
    """Energy (Hartree) as a function of the positions (bohr)."""

    def __init__(self, species_dir, fits_dir, pair=None, mb=None, gnet=None):
        import m4f_torch as mt
        self.P, self.pair, self.mb, self.gnet = mt.Pieces(species_dir, fits_dir), pair, mb, gnet

    def pieces(self, symbols, X):
        p = self.P(symbols, X)
        p["cen"] = self.P.centroid_features(symbols, X, p)
        p["channels"] = self.P.channels(X, p)
        return p

    def energy(self, symbols, X):
        p = self.pieces(symbols, X)
        labels = [l for s in symbols for l in self.P.sp[s].labels]
        kind = kinds_of(labels, p["off"], p["des"].shape[2])
        species = torch.as_tensor([SPECIES.index(s) for s in symbols])
        K = stiffness(p, [mn.CHARGE.get(s, 0) for s in symbols]) if self.gnet is None else stiffness_learned(p, kind, species, self.gnet)
        return e4(K, drive(p, kind, species, self.pair, self.mb))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pair", help="pair-remainder model (.pt)")
    ap.add_argument("--mb", help="many-body model (.pt)")
    ap.add_argument("--energies", help="folder of pieces files")
    ap.add_argument("--k4", default="runs/cluster_k4")
    ap.add_argument("--names", help="json list of frame names (default: every frame with a file in --k4)")
    ap.add_argument("--out")
    ap.add_argument("--forces", nargs="+", help="species_dir fits_dir pieces files")
    ap.add_argument("--gnet", help="stiffness network (g_learn.py); replaces --g")
    ap.add_argument("--g", default="es-like", choices=("all-order", "all-order on-site", "unlike", "es-like", "es", "all", "none"), help="pairs whose first-order G enters the stiffness")
    ap.add_argument("--xyz", nargs="+", help="species_dir fits_dir file.xyz [number of frames]: level-4 energy and forces of extxyz frames")
    a = ap.parse_args()
    G_MODE = a.g
    pair = load_pair(a.pair) if a.pair else None
    mb = load_mb(a.mb) if a.mb else None
    gnet = load_g(a.gnet) if a.gnet else None
    if a.energies:
        names = json.load(open(a.names)) if a.names else [os.path.basename(f)[:-4] for f in sorted(glob.glob(f"{a.k4}/*.npz"))]
        rows = []
        for name in names:
            if not (os.path.exists(f"{a.k4}/{name}.npz") and os.path.exists(f"{a.energies}/{name}.npz")):
                continue
            z, k = np.load(f"{a.energies}/{name}.npz", allow_pickle=True), np.load(f"{a.k4}/{name}.npz")
            p = pieces_from_file(z)
            kind = kinds_of(z["labels"], z["off"], z["des_pair"].shape[2])
            sp = torch.as_tensor([SPECIES.index(str(s)) for s in z["symbols"]])
            with torch.no_grad():
                q = [mn.CHARGE.get(str(s), 0) for s in z["symbols"]]
                Km, Kx, dx = stiffness(p, q), T(k["K4"]), T(k["d"])
                Ka, Kn = stiffness(p, q, "all"), stiffness(p, q, "none")
                d0, d1, d2 = drive(p, kind, sp), drive(p, kind, sp, pair), drive(p, kind, sp, pair, mb)
                if gnet is not None:
                    Km = stiffness_learned(p, kind, sp, gnet)
                extra = {}
                if "Ges" in p:
                    for md in ("unlike", "es-like", "es") + (("all-order", "all-order on-site") if "Gao" in p else ()):
                        Kv = stiffness(p, q, md)
                        extra[f"exact drive, G {md}"] = float(e4(Kv, dx)) * KJ
                        extra[f"model, G {md}"] = float(e4(Kv, d2)) * KJ
                f = lambda K, d: float(e4(K, d)) * KJ
                low = lambda K: float(torch.linalg.eigvalsh(torch.linalg.solve(torch.linalg.cholesky(p["K_on"]), torch.linalg.solve(torch.linalg.cholesky(p["K_on"]), K).T)).min())
                rows.append({"name": name, "n": len(z["symbols"]), "exact": f(Kx, dx),
                             "closed form, no networks": f(Km, d0), "closed form + pair network": f(Km, d1), "model": f(Km, d2),
                             "model drive, exact stiffness": f(Kx, d2), "exact drive, model stiffness": f(Km, dx),
                             "no networks, exact stiffness": f(Kx, d0), "pair network, exact stiffness": f(Kx, d1),
                             "exact drive, G of all pairs": f(Ka, dx), "exact drive, no G": f(Kn, dx), "model, G of all pairs": f(Ka, d2), **extra,
                             "lowest eigenvalue": {"exact": low(Kx), "model": low(Km), "G of all pairs": low(Ka), "no G": low(Kn),
                                                   **({"all-order": low(stiffness(p, q, "all-order"))} if "Gao" in p else {})}})
            r = rows[-1]
            print(f"{name:34s} exact {r['exact']:9.2f}   model {r['model']:9.2f}   (no networks {r['closed form, no networks']:9.2f}, + pair network "
                  f"{r['closed form + pair network']:9.2f};  model drive + exact stiffness {r['model drive, exact stiffness']:9.2f}, "
                  f"exact drive + model stiffness {r['exact drive, model stiffness']:9.2f})", flush=True)
        cols = [c for c in rows[0] if c not in ("name", "n", "exact", "lowest eigenvalue")]
        print("\nmean / max absolute error against the exact level-4 energy (kJ/mol), and the mean per ion")
        summary = {}
        for lo, hi in ((3, 3), (4, 4), (5, 8), (3, 8)):
            R = [r for r in rows if lo <= r["n"] <= hi]
            if not R:
                continue
            summary[f"{lo}-{hi}"] = {"frames": len(R), "mean |exact|": float(np.mean([abs(r["exact"]) for r in R]))}
            print(f"  {lo}-{hi} sites, {len(R)} frames, mean |E4| {summary[f'{lo}-{hi}']['mean |exact|']:.1f}")
            for c in cols:
                err = np.array([abs(r[c] - r["exact"]) for r in R])
                per = np.array([abs(r[c] - r["exact"]) / r["n"] for r in R])
                summary[f"{lo}-{hi}"][c] = {"mean": float(err.mean()), "max": float(err.max()), "mean per ion": float(per.mean())}
                print(f"     {c:32s} {err.mean():6.2f} / {err.max():6.2f}    per ion {per.mean():.3f}")
        if a.out:
            json.dump({"rows": rows, "summary": summary}, open(a.out, "w"), indent=1)
    if a.forces:
        M = Model(a.forces[0], a.forces[1], pair, mb, gnet)
        for path in a.forces[2:]:
            z = np.load(path, allow_pickle=True)
            sym = [str(s) for s in z["symbols"]]
            X = T(z["coords"] / BOHR).requires_grad_(True)
            t0 = time.time()
            E = M.energy(sym, X)
            g, = torch.autograd.grad(E, X)
            t1 = time.time()
            # the same energy from the stored pieces
            p = pieces_from_file(z)
            kind = kinds_of(z["labels"], z["off"], z["des_pair"].shape[2])
            sp = torch.as_tensor([SPECIES.index(s) for s in sym])
            with torch.no_grad():
                Ks_ = stiffness(p, [mn.CHARGE.get(s, 0) for s in sym]) if gnet is None else stiffness_learned(p, kind, sp, gnet)
                Es = float(e4(Ks_, drive(p, kind, sp, pair, mb)))
                h, num = 1e-3, np.zeros((len(sym), 3))
                for i in range(len(sym)):
                    for k in range(3):
                        Xp, Xm = X.detach().clone(), X.detach().clone()
                        Xp[i, k] += h
                        Xm[i, k] -= h
                        num[i, k] = float(M.energy(sym, Xp) - M.energy(sym, Xm)) / (2 * h)
            gn = g.detach().numpy()
            print(f"{os.path.basename(path)[:-4]:34s} E4 {float(E) * KJ:9.3f} kJ/mol (from the stored pieces {Es * KJ:9.3f})   max |gradient| "
                  f"{np.abs(gn).max():.2e}   max |autograd - finite difference| {np.abs(gn - num).max():.1e} Hartree/bohr   net force "
                  f"{np.abs(gn.sum(0)).max():.1e}   [{t1 - t0:.1f} s energy + forces]", flush=True)
    if a.xyz:
        M = Model(a.xyz[0], a.xyz[1], pair, mb, gnet)
        lines = open(a.xyz[2]).read().splitlines()
        nmax_, k, done = int(a.xyz[3]) if len(a.xyz) > 3 else 3, 0, 0
        while k < len(lines) and done < nmax_:
            n = int(lines[k])
            rows = [l.split() for l in lines[k + 2:k + 2 + n]]
            sym, X = [r[0] for r in rows], T(np.array([[float(v) for v in r[1:4]] for r in rows]) / BOHR).requires_grad_(True)
            F_ref = np.array([[float(v) for v in r[4:7]] for r in rows]) if len(rows[0]) >= 7 else None
            t0 = time.time()
            E = M.energy(sym, X)
            g, = torch.autograd.grad(E, X)
            F4 = -g.numpy() * 27.211386 / BOHR                               # eV / Angstrom
            ref = f"   rms of the file's total forces {np.sqrt((F_ref ** 2).mean()):.3f}" if F_ref is not None else ""
            print(f"frame {done:3d}  {n:3d} sites  E4 {float(E) * KJ:10.2f} kJ/mol   rms level-4 force {np.sqrt((F4 ** 2).mean()):.3f} eV/A{ref}   "
                  f"net force {np.abs(F4.sum(0)).max():.1e}   [{time.time() - t0:.1f} s]", flush=True)
            k += n + 2
            done += 1
