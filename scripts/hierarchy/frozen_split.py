#!/usr/bin/env python3
"""Exact split of the frozen energy beyond the closed form (no SCF; species files only).

The pieces the model trains on (es, ecp, x, orthjk, jk2, s_xc, the drive targets) are also in the library, as
rsfff.qcgen.frozen_split, which is what ct_model's frozen-split workflow runs; this script is the diagnostic version
(it also writes the F_add split orth1 / dv1 and the density-overlap measures) and must be kept in step with it.

    python frozen_split.py species_dir pairs frozen_pairs.json [--pairs Na-Cl,Cl-Cl] [--out runs/frozen_split_pairs.json]
    python frozen_split.py species_dir clusters cluster_frames.json --rows 3,17 [--out runs/frozen_split_clusters.json]

With D_sum = sum_A D_A (free-ion densities, not orthogonalized), D_0 = 2 C sigma^-1 C^T, dD = D_0 - D_sum:

    E_frz - sum E_A = [E(D_sum) - sum E_A] + [E(D_0) - E(D_sum)]
    E(D_sum) - sum E_A = es + x + xc_nadd          es: Coulomb; x: exact (range-separated) exchange between ions;
                                                   xc_nadd = Exc[rho_sum] - sum Exc[rho_A] (semilocal part)
    E(D_0) - E(D_sum)  = orth1 + dv1 + second      orth1 = tr[dD F_add] (F_add: sum of the ions' own operators)
                                                   dv1   = tr[dD (vxc[rho_sum] - sum vxc[rho_A])]
                                                   second = 2nd and higher order in dD = j2 + k2 + xc2
Also written: vsum1 = tr[dD vxc[rho_sum]], vadd1 = tr[dD sum vxc[rho_A]] (dv1 = vsum1 - vadd1; orth1 - vadd1 is the
first-order term without any semilocal potential), xc_tot = Exc[rho_0] - sum Exc[rho_A]; for pairs s_rho = int rho_A rho_B
and lda_nadd = int (rho_A + rho_B)^(4/3) - rho_A^(4/3) - rho_B^(4/3) (atomic units).
In clusters vadd1 (and so orth1, dv1 separately) is not reliable: an ion's own semilocal potential far out in its tail,
between other ions' functions, is ill-conditioned for this functional. Only orth1 + dv1 is meaningful there.
The model's own partition (m4f_torch: an ion's semilocal potential acts only on its own orbitals, W_O carries Coulomb,
exact exchange and kinetic terms of the neighbours):

    E_frz - sum E_A = es + x + orthjk + jk2 + s_xc
    orthjk = orth1 + dv1 - dvx        what the closed-form E_orth (ef1, ef_cluster) approximates
    dvx    = 2 tr[(sigma^-1 - 1) C^T (vxc[rho_sum] - vxc[rho_x]) C_x]
    jk2    = j2 + k2                  Coulomb and exchange of dD with itself
    s_xc   = xc_nadd + dvx + xc2      everything semilocal
All in kJ/mol. `grid` = change of the ions' own Exc between the cluster grid and the monomer grid (in the target).
Clusters: the same for every pair at the cluster's coordinates (kept per pair under `pairs`); mb_<piece> = cluster - sum of pairs.
"""
import argparse, itertools, json, os, time
import numpy as np
import hierarchy as hy

KJ = hy.KJ
_mono = {}


def species(sdir, sym):
    z = np.load(f"{sdir}/m22i/{sym}.npz")
    return dict(sym=sym, q=int(z["charge"]), C=z["C_occ"], E=float(z["energy"]))


def mono_exc(cfg, X):
    """Semilocal Exc of the free ion on its own grid (as in the stored energy)."""
    if X["sym"] not in _mono:
        mol = hy.make_mol([(X["sym"], (0.0, 0.0, 0.0))], {0}, X["q"], cfg)
        eng = hy.Engine(mol, cfg)
        _mono[X["sym"]] = float(eng.mf._numint.nr_rks(mol, eng.mf.grids, eng.mf.xc, 2 * X["C"] @ X["C"].T)[1])
    return _mono[X["sym"]]


def split(cfg, sides, coords):
    mol = hy.make_mol([(X["sym"], tuple(map(float, c))) for X, c in zip(sides, coords)], set(range(len(sides))),
                      sum(X["q"] for X in sides), cfg)
    eng = hy.Engine(mol, cfg)
    ni, grids, xc = eng.mf._numint, eng.mf.grids, eng.mf.xc
    sl = mol.aoslice_by_atom()[:, 2:]
    DA, cols = [], []
    for k, X in enumerate(sides):
        C = np.zeros((mol.nao, X["C"].shape[1]))
        C[sl[k, 0]:sl[k, 1]] = X["C"]
        cols.append(C)
        DA.append(2 * C @ C.T)
    DA = np.array(DA)
    C0 = np.concatenate(cols, axis=1)
    Dsum = DA.sum(0)
    D0 = 2 * C0 @ np.linalg.inv(C0.T @ eng.S @ C0) @ C0.T
    dD = D0 - Dsum
    Fs, Es = eng.fock(Dsum)
    F0, E0 = eng.fock(D0)
    xcs = ni.nr_rks(mol, grids, xc, Dsum)
    xc0 = ni.nr_rks(mol, grids, xc, D0)
    xca = [ni.nr_rks(mol, grids, xc, D) for D in DA]
    KA = eng.kx(DA)
    eA = sum(X["E"] for X in sides)
    x = -0.25 * (np.sum(Dsum * KA.sum(0)) - sum(np.sum(D * K) for D, K in zip(DA, KA)))
    xc_nadd = xcs[1] - sum(a[1] for a in xca)
    grid = sum(a[1] for a in xca) - sum(mono_exc(cfg, X) for X in sides)
    dv = xcs[2] - sum(a[2] for a in xca)
    dv1 = np.sum(dD * dv)
    orth1 = np.sum(dD * (Fs - dv))
    second = E0 - Es - np.sum(dD * Fs)
    j2 = 0.5 * np.sum(dD * eng.j(dD)[0])
    k2 = -0.25 * np.sum(dD * eng.kx(dD)[0])
    extra = {}
    if len(sides) == 2:                       # overlap measures of the two free-ion densities (atomic units)
        ao = ni.eval_ao(mol, grids.coords)
        ra, rb = [np.clip(np.einsum("gi,ij,gj->g", ao, D, ao), 0, None) for D in DA]
        extra = dict(s_rho=float(grids.weights @ (ra * rb)) / KJ,
                     lda_nadd=float(grids.weights @ ((ra + rb) ** (4 / 3) - ra ** (4 / 3) - rb ** (4 / 3))) / KJ)
    Mo = np.linalg.inv(C0.T @ eng.S @ C0) - np.eye(C0.shape[1])
    dvx = 2.0 * np.sum(Mo * (C0.T @ np.concatenate([(xcs[2] - a_[2]) @ C for a_, C in zip(xca, cols)], axis=1)))
    out = dict(**extra, dvx=dvx, orthjk=orth1 + dv1 - dvx, jk2=j2 + k2, s_xc=xc_nadd + dvx + (second - j2 - k2), vsum1=np.sum(dD * xcs[2]), vadd1=np.sum(dD * sum(a[2] for a in xca)),
               xc_tot=xc0[1] - sum(a[1] for a in xca), frozen=E0 - eA, es=Es - eA - x - xc_nadd - grid, x=x, xc_nadd=xc_nadd, grid=grid, orth1=orth1, dv1=dv1,
               second=second, j2=j2, k2=k2, xc2=second - j2 - k2,
               xc2_direct=xc0[1] - xcs[1] - np.sum(dD * xcs[2]))
    return {k: float(v) * KJ for k, v in out.items()}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("species_dir"); ap.add_argument("mode", choices=("pairs", "clusters")); ap.add_argument("frames")
    ap.add_argument("--pairs", default=""); ap.add_argument("--rows", default=""); ap.add_argument("--out", default="")
    ap.add_argument("--every", type=int, default=1); ap.add_argument("--max-memory", type=int, default=4000)
    a = ap.parse_args()
    cfg = json.load(open(f"{a.species_dir}/species.json"))["config"]
    cfg["method"]["max_memory"] = a.max_memory
    out = a.out or f"frozen_split_{a.mode}.json"
    done = json.load(open(out)) if os.path.exists(out) else []
    have = {r["name"] for r in done}
    sp = {}
    get = lambda s: sp.setdefault(s, species(a.species_dir, s))
    if a.mode == "pairs":
        rows = json.load(open(a.frames))
        want = set(a.pairs.split(",")) if a.pairs else None
        cnt = {}
        for r in rows:
            key = "-".join(r["sym"])
            if want and key not in want and "-".join(r["sym"][::-1]) not in want:
                continue
            cnt[key] = cnt.get(key, 0) + 1
            if (cnt[key] - 1) % a.every or r["name"] in have:
                continue
            t0 = time.time()
            s = split(cfg, [get(x) for x in r["sym"]], [(0, 0, 0), (0, 0, r["R"])])
            s.update(name=r["name"], sym=r["sym"], R=r["R"], cf_frozen=r["frozen"], cf_es=r["es"], cf_x=r["x"], cf_orth=r["orth"])
            done.append(s)
            json.dump(done, open(out, "w"), indent=1)
            print(f"{r['name']:22s} R {r['R']:.2f} frz {s['frozen']:9.2f} (stored {r['frozen']:9.2f}) es {s['es']:9.2f}/{r['es']:9.2f} x {s['x']:8.2f}/{r['x']:8.2f} "
                  f"orth1 {s['orth1']:8.2f}/{r['orth']:8.2f} | xc_nadd {s['xc_nadd']:8.2f} dv1 {s['dv1']:8.2f} second {s['second']:7.2f} "
                  f"(j {s['j2']:.2f} k {s['k2']:.2f} xc {s['xc2']:.2f}) grid {s['grid']:.3f} [{time.time() - t0:.0f} s]", flush=True)
    else:
        frames = json.load(open(a.frames))
        for i in map(int, a.rows.split(",")):
            f = frames[i]
            name = f"{i:03d}_{f['set']}_{''.join(f['symbols'])}"
            if name in have:
                continue
            t0 = time.time()
            sides = [get(x) for x in f["symbols"]]
            c = split(cfg, sides, f["coords"])
            ps, plist = {k: 0.0 for k in c}, []
            for u, v in itertools.combinations(range(len(sides)), 2):
                p = split(cfg, [sides[u], sides[v]], [f["coords"][u], f["coords"][v]])
                plist.append(dict(i=u, j=v, **p))       # per-pair exact pieces at the cluster's geometry (training targets)
                for k in ps:
                    ps[k] += p[k]
            row = dict(name=name, sym=f["symbols"], n=len(sides), **c, **{f"mb_{k}": c[k] - ps[k] for k in c}, pairs=plist)
            done.append(row)
            json.dump(done, open(out, "w"), indent=1)
            print(f"{name:34s} frz {c['frozen']:9.2f} | cluster: x {c['x']:8.2f} xc_nadd {c['xc_nadd']:8.2f} orth1 {c['orth1']:8.2f} dv1 {c['dv1']:8.2f} "
                  f"second {c['second']:7.2f} | many-body: es {row['mb_es']:.3f} x {row['mb_x']:.3f} xc_nadd {row['mb_xc_nadd']:7.2f} orth1 {row['mb_orth1']:7.2f} "
                  f"dv1 {row['mb_dv1']:7.2f} second {row['mb_second']:7.2f} [{time.time() - t0:.0f} s]", flush=True)
