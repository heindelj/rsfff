#!/usr/bin/env python3
"""How large must the site space and the mode set be, and does it need radial functions or angular momentum?

For a stored ct_model run (geometry and level 0 are taken from it) the pair is recomputed with several site sets,

    m9     s' p' d'                       (dipole, quadrupole, breathing probes)
    m18r   two radial functions each      (more radial)
    m16f   m9 + f' from the octupole      (higher angular momentum)
    mi13   m9 + s', p' from interior probes
    m25    two radial functions each + f'
    m22i   two radial functions each + s', p' from interior probes
    full   all virtual orbitals of each ion

and in each site space the polarization rotations of every ion are sorted by total angular momentum L and parity
(eigenvectors of L^2 and of the inversion acting on |target><valence|).  Rotations of parity (-1)^L can be driven by
a local potential and are the candidates for moments; the others cannot.  Mode sets are then built channel by
channel from local probes Y_Lm w(r),

    reg   w = r^L        (the multipole moment; r^2 for L = 0)
    int   w = r^-(L+1)   (interior harmonic)
    r2    w = r^(L+2)

and the second-order polarization energy in each mode set is set against that of all rotations (level 3).

    python mode_study.py runs/ct_model/NaCl_2.40_m9 [--sets m9,m18r,...] [--out runs/modes]
"""
import argparse
import json
import os
import time

import numpy as np
from pyscf import dft
from scipy.special import sph_harm_y

import ct_model_frames as cf
import hierarchy as hy

BOHR, KJ = 0.52917721092, hy.KJ
BASE = ["dipole", "quadrupole", "breathing"]
SITE_SETS = {
    "m9": {"radial": {"default": {"s": 1, "p": 1, "d": 1}}},
    "m18r": {"radial": {"default": {"s": 2, "p": 2, "d": 2}}},
    "m16f": {"extra_probes": ["octupole"], "extra_radial": {"default": {"f": 1}}},
    "mi13": {"extra_probes": ["coulomb", "ifield", "igradient"], "extra_radial": {"default": {"s": 1, "p": 1}}},
    "m25": {"radial": {"default": {"s": 2, "p": 2, "d": 2}}, "extra_probes": ["octupole"],
            "extra_radial": {"default": {"f": 1}}},
    "m22i": {"radial": {"default": {"s": 2, "p": 2, "d": 2}}, "extra_probes": ["coulomb", "ifield", "igradient"],
             "extra_radial": {"default": {"s": 1, "p": 1}}},
    "full": {"response": "full"},
}
LMAX = 4
RADIAL = {"1": ("reg",), "2i": ("reg", "int"), "2r": ("reg", "r2"), "3": ("reg", "int", "r2"), "all": None}


def real_harmonics(L, x):
    r = np.linalg.norm(x, axis=1)
    th = np.arccos(np.clip(x[:, 2] / np.maximum(r, 1e-300), -1, 1))
    ph = np.arctan2(x[:, 1], x[:, 0])
    out = []
    for m in range(-L, L + 1):
        Y = sph_harm_y(L, abs(m), th, ph)
        out.append(Y.real if m == 0 else np.sqrt(2) * (Y.real if m > 0 else Y.imag))
    return np.array(out), r


def local_probe_gradients(f):
    """{(L, weight): G (nrot, 2L+1)} for the single atom of fragment f."""
    mol = f.mol
    grids = dft.gen_grid.Grids(mol)
    grids.level = 5
    grids.build()
    ao = dft.numint.eval_ao(mol, grids.coords)
    aoT, aoV = ao @ f.T, ao @ f.C_val
    x = grids.coords - mol.atom_coord(0)
    out = {}
    for L in range(LMAX + 1):
        Y, r = real_harmonics(L, x)
        rs = np.maximum(r, 1e-6)
        weights = {"reg": rs ** (L if L else 2), "int": rs ** (-(L + 1)), "r2": rs ** (L + 2 if L else 4)}
        for wname, w in weights.items():
            out[L, wname] = np.array([4.0 * ((aoT * (grids.weights * w * y)[:, None]).T @ aoV).ravel() for y in Y]).T
    return out


def channels(f):
    """Orthonormal bases of the rotations of fragment f by (L, natural parity)."""
    mol, S = f.mol, f.eng.S
    with mol.with_common_orig(mol.atom_coord(0)):
        lx = mol.intor("int1e_cg_irxp", comp=3)                       # r x nabla, real antisymmetric
    par = np.concatenate([[(-1.0) ** mol.bas_angular(b)] * (mol.bas_nctr(b) * (2 * mol.bas_angular(b) + 1))
                          for b in range(mol.nbas)])
    nt, nv = f.nt, f.nval
    L2 = np.zeros((nt * nv, nt * nv))
    for k in range(3):
        A = np.kron(f.T.T @ lx[k] @ f.T, np.eye(nv)) - np.kron(np.eye(nt), (f.C_val.T @ lx[k] @ f.C_val).T)
        L2 += A.T @ A
    P = np.kron(f.T.T @ (S * par) @ f.T, f.C_val.T @ (S * par) @ f.C_val)
    f.gen = np.array([np.kron(f.T.T @ lx[k] @ f.T, np.eye(nv)) - np.kron(np.eye(nt), (f.C_val.T @ lx[k] @ f.C_val).T)
                      for k in range(3)])                             # generators of rotations about x, y, z
    w, v = np.linalg.eigh(0.5 * (L2 + L2.T))
    Lval = np.rint(0.5 * (-1 + np.sqrt(1 + 4 * np.clip(w, 0, None)))).astype(int)
    closure = float(np.abs(w - Lval * (Lval + 1)).max())
    out = {}
    for L in sorted(set(Lval)):
        vL = v[:, Lval == L]
        pw, pv = np.linalg.eigh(vL.T @ P @ vL)
        for sign, name in ((1, "nat"), (-1, "unnat")):
            sel = np.abs(pw - sign * (-1) ** L) < 1e-3
            if sel.any():
                out[int(L), name] = vL @ pv[:, sel]
    return out, closure


def span(M, tol=1e-7):
    if M.shape[1] == 0:
        return M
    u, s, _ = np.linalg.svd(M, full_matrices=False)
    return u[:, s > tol * s[0]]


def mode_basis(f, lmax, radial, with_unnatural=False):
    cols = []
    for (L, kind), V in f.chan.items():
        if kind == "unnat":
            if with_unnatural:
                cols.append(V)
            continue
        if L > lmax:
            continue
        if RADIAL[radial] is None:
            cols.append(V)
        else:
            G = np.concatenate([f.probeG[L, w] for w in RADIAL[radial]], axis=1)
            G = V @ (V.T @ G)
            keep = np.linalg.norm(G, axis=0) > 1e-8 * max(np.linalg.norm(G), 1e-300)
            if keep.any():
                cols.append(span(np.linalg.solve(f.K, G[:, keep])))
    return span(np.concatenate(cols, axis=1)) if cols else np.zeros((f.nt * f.nval, 0))


def energy(K, g, idx, bases):
    n = sum(b.shape[1] for b in bases)
    Pm = np.zeros((len(g), n))
    off = 0
    for i, b in zip(idx, bases):
        Pm[i, off:off + b.shape[1]] = b
        off += b.shape[1]
    d, K4 = Pm.T @ g, Pm.T @ K @ Pm
    return -0.5 * float(d @ np.linalg.lstsq(K4, d, rcond=1e-12)[0]), n


def study(prefix, set_name, out, scale=1.0, level1=True):
    c = np.load(prefix + ".npz", allow_pickle=True)
    meta = json.load(open(prefix + ".json"))
    stored = meta["energies_kjmol"]
    sym = [ln.split()[0] for ln in meta["config"]["system"]["atoms"].strip().splitlines()]   # atom_numbers are ECP charges
    name = os.path.basename(prefix).rsplit("_", 1)[0]
    pre = f"{out}/{name}_{set_name}" + (f"_x{scale:.2f}" if scale != 1.0 else "")
    cfg = cf.config(sym, c["atom_coords"] * BOHR * scale, pre, "m9", level0=False, level1=level1, level2=False,
                    vv10=False, dispersion=False)
    cfg = hy.deep_update(cfg, {"site": SITE_SETS[set_name]})
    t0 = time.time()
    with open(pre + ".log", "w") as fh:
        res, arr, frags = hy.run(cfg, out=fh)
    t_run = time.time() - t0
    E = {k: v * KJ for k, v in res["energies"].items()}
    K, g, rcls, rtf = arr["K"], arr["g"], arr["rot_class"], arr["rot_target_fragment"]
    idx = [np.nonzero((rcls == 0) & (rtf == f.index))[0] for f in frags]
    info = {"name": name, "site_set": set_name, "sites": sym, "seconds": t_run, "rotations": int(len(g)),
            "site_functions": [int(f.nt) for f in frags], "pol_rotations": [int(len(i)) for i in idx]}
    for f in frags:
        f.chan, closure = channels(f)
        f.probeG = local_probe_gradients(f)
        comm = max(float(np.abs(V.T @ f.K @ W).max()) for a, V in f.chan.items() for b, W in f.chan.items() if a != b) \
            if len(f.chan) > 1 else 0.0
        info.setdefault("channels", []).append({f"L{L}_{kind}": int(V.shape[1]) for (L, kind), V in f.chan.items()})
        info.setdefault("checks", []).append({"L2_eigenvalue_error": closure, "K_between_channels": comm})
    e3 = E["level3_pol"]
    full = energy(K, g, idx, [np.eye(len(i)) for i in idx])[0] * KJ
    info["energies_kjmol"] = {k: E[k] for k in ("frozen", "level1_pol", "level1_all", "level3_pol", "level3_all") if k in E}
    info["scale"] = scale
    info["energies_kjmol"]["level0_stored"] = stored["level0_interaction"] if scale == 1.0 else float("nan")
    if "level1_all" in E and scale == 1.0:
        info["energies_kjmol"]["relaxation"] = stored["level0_interaction"] - E["frozen"]
        info["energies_kjmol"]["d01_site_space"] = stored["level0_interaction"] - E["frozen"] - E["level1_all"]
    info["level3_pol_recomputed"] = full
    table = {}
    for lmax in range(1, LMAX + 1):
        for rad in RADIAL:
            e, n = energy(K, g, idx, [mode_basis(f, lmax, rad) for f in frags])
            table[f"L{lmax}/{rad}"] = {"modes": n, "energy": e * KJ, "loss": e * KJ - e3, "fraction": e * KJ / e3}
    e, n = energy(K, g, idx, [mode_basis(f, LMAX, "all") for f in frags])
    table["natural/all"] = {"modes": n, "energy": e * KJ, "loss": e * KJ - e3, "fraction": e * KJ / e3}
    info["mode_sets"] = table
    # which ion carries the loss of the nine modes: compress one ion, keep all rotations of the other
    per_site = {}
    for k, f in enumerate(frags):
        bases = [mode_basis(h, 2, "1") if h is f else np.eye(len(idx[j])) for j, h in enumerate(frags)]
        per_site[sym[k]] = energy(K, g, idx, bases)[0] * KJ - e3
    info["nine_mode_loss_by_site"] = per_site
    # the same ladder for one ion at a time (the other keeps all its rotations)
    ladder = {}
    for k, f in enumerate(frags):
        for key in ("L2/1", "L3/1", "L2/2i", "L2/2r", "L2/all", "L3/all", "L4/all", "natural/all"):
            lm, rad = key.split("/")
            lm = LMAX if lm == "natural" else int(lm[1:])
            bases = [mode_basis(h, lm, rad) if h is f else np.eye(len(idx[j])) for j, h in enumerate(frags)]
            e, n = energy(K, g, idx, bases)
            ladder.setdefault(sym[k], {})[key] = {"modes": int(bases[k].shape[1]), "loss": e * KJ - e3}
    info["ladder_by_site"] = ladder
    json.dump(info, open(pre + ".modes.json", "w"), indent=1)
    # everything needed to try other mode sets without repeating the calculation
    ipol = np.concatenate(idx)
    save = {"K_pol": K[np.ix_(ipol, ipol)], "g_pol": g[ipol], "g_es_pol": arr["g_es"][ipol],
            "n_pol": np.array([len(i) for i in idx]), "sites": np.array(sym), "level3_pol": e3,
            "theta3_pol": arr["theta_level3_pol"][ipol]}
    for k, f in enumerate(frags):
        save[f"f{k}_K"] = f.K
        save[f"f{k}_shape"] = np.array([f.nt, f.nval])
        save[f"f{k}_T"], save[f"f{k}_Cval"], save[f"f{k}_S"], save[f"f{k}_gen"] = f.T, f.C_val, f.eng.S, f.gen
        for (L, kind), V in f.chan.items():
            save[f"f{k}_chan_L{L}_{kind}"] = V
        for (L, w), G in f.probeG.items():
            save[f"f{k}_probe_L{L}_{w}"] = G
    np.savez_compressed(pre + ".modes.npz", **save)
    return info


def show(info):
    E = info["energies_kjmol"]
    print(f"{info['name']} [{info['site_set']}]  site functions {info['site_functions']}  rotations {info['rotations']} "
          f"(pol {info['pol_rotations']})  {info['seconds']:.0f} s")
    print("  channels: " + " | ".join(str(c) for c in info["channels"]))
    print("  checks: " + " | ".join(f"L2 {c['L2_eigenvalue_error']:.1e} K {c['K_between_channels']:.1e}" for c in info["checks"]))
    print("  " + "  ".join(f"{k} {v:.2f}" for k, v in E.items()))
    print(f"  level 3 pol {E['level3_pol']:.2f} (recomputed {info['level3_pol_recomputed']:.2f}); nine-mode loss by site "
          + ", ".join(f"{k} {v:.2f}" for k, v in info["nine_mode_loss_by_site"].items()))
    print("  loss (kJ/mol) [modes]      " + "".join(f"{r:>14s}" for r in RADIAL))
    for lmax in range(1, LMAX + 1):
        print(f"    L <= {lmax}                 " + "".join(
            f"{info['mode_sets'][f'L{lmax}/{r}']['loss']:8.2f} [{info['mode_sets'][f'L{lmax}/{r}']['modes']:3d}]" for r in RADIAL))
    t = info["mode_sets"]["natural/all"]
    print(f"    all natural-parity rotations: {t['loss']:.2f} [{t['modes']}]")
    for s, lad in info["ladder_by_site"].items():
        print(f"    {s:2s} alone: " + "  ".join(f"{k} {v['loss']:.2f}[{v['modes']}]" for k, v in lad.items()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("prefix", nargs="+")
    ap.add_argument("--sets", default="m9")
    ap.add_argument("--out", default="runs/modes")
    ap.add_argument("--scale", default="1.0", help="comma-separated factors on the stored geometry (level 1 is skipped for factors other than 1)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for p in a.prefix:
        for s in a.sets.split(","):
            for x in map(float, a.scale.split(",")):
                show(study(p, s, a.out, x, level1=(x == 1.0)))
