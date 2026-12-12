#!/usr/bin/env python3
"""Monomer stage for a list of species: the response spaces of every level, written once per species.

    python species.py configs/species_wb97mv.toml [--only Na Cl ...]

For each species and each site set of the config ([sets.<name>]: overrides of the [site] table) it writes
<out>/<set>/<symbol>.npz (site functions, on-site stiffness K, inverse mass A-B, probes, modes, spectra) and one
table <out>/species.json / species.md with what each level keeps:

    all electrons, full virtual space      coupled polarizability of the method (the reference)
    valence shell, full virtual space      what freezing the inner shells costs
    valence shell, site functions          levels 1-3 (the site space)
    modes                                  level 4 (same static polarizabilities; one frequency per moment)
"""
import argparse
import json
import os
import time
import tomllib

import numpy as np

import hierarchy as hy

DEFAULT_SPECIES = {"Li": 1, "Na": 1, "K": 1, "Rb": 1, "Cs": 1, "F": -1, "Cl": -1, "Br": -1, "I": -1,
                   "He": 0, "Ne": 0, "Ar": 0, "Kr": 0, "Xe": 0}


def stage(sym, charge, cfg, over, log):
    c = hy.deep_update(cfg, over)
    c["fragment"] = []
    return hy.prepare_fragment(0, {"atoms": [0], "charge": charge}, [(sym, (0.0, 0.0, 0.0))], c, log)


def moments(fr):
    """Dipole, quadrupole and breathing polarizabilities of the mode set (diagonal means)."""
    out = {}
    for kind in ("dipole", "quadrupole", "breathing", "r2dipole", "octupole"):
        idx = [i for i, lab in enumerate(fr.mode_labels) if lab[1] == kind]
        if idx:
            out[kind] = float(np.mean(np.diag(fr.Pi)[idx]))
    return out


def one_species(sym, charge, cfg, sets, out, log, mode_sets=None):
    t0 = time.time()
    # moments per species: [mode_sets] cation / anion / neutral / <symbol> (default: the config's [modes] probes)
    ms_ = mode_sets or {}
    kind_ = "cation" if charge > 0 else "anion" if charge < 0 else "neutral"
    probes = ms_.get(sym, ms_.get(kind_, ms_.get("default", cfg["modes"]["probes"])))
    row = {"symbol": sym, "charge": charge}
    # references: all electrons and the valence shell, each in the full virtual space of the atom
    fa = stage(sym, charge, cfg, {"site": {"valence": "all", "response": "full", "acceptor": "none"}}, lambda *_: None)
    fv = stage(sym, charge, cfg, {"site": {"response": "full", "acceptor": "none"}}, lambda *_: None)
    row.update(energy=fa.e_tot, nao=int(fa.mol.nao), n_occupied=int(fa.nocc), n_valence=int(fv.nval),
               alpha_all=float(np.trace(fa.alpha) / 3), alpha_valence=float(np.trace(fv.alpha) / 3),
               C6_valence=float(fv.C6), valence_full=moments(fv), rotations_full=int(fv.K.shape[0]),
               lowest_excitation=float(np.sqrt(max(fv.w2.min(), 0.0))))
    if cfg["levels"]["kernel"] == "full" and fv.eng.is_dft:
        fj = stage(sym, charge, cfg, {"site": {"response": "full", "acceptor": "none"}, "levels": {"kernel": "jk"}},
                   lambda *_: None)
        row["alpha_valence_jk_kernel"] = float(np.trace(fj.alpha) / 3)
    row["sets"] = {}
    for name, over in sets.items():
        fr = stage(sym, charge, cfg, {"site": over, "modes": {"probes": list(probes)}}, lambda *_: None)
        m = moments(fr)
        london = 4 * fr.C6 / (3 * (np.trace(fr.alpha) / 3) ** 2) if fr.C6 > 0 else float("nan")
        dip = [i for i, lab in enumerate(fr.mode_labels) if lab[1] == "dipole"]
        quad = [i for i, lab in enumerate(fr.mode_labels) if lab[1] == "quadrupole"]
        # one frequency per moment: restricted oscillator (Cauchy ratio) for the dipole and the quadrupole modes
        ks, ms = fr.Bz.T @ (fr.K / 4) @ fr.Bz, fr.Bz.T @ np.linalg.solve(fr.AmB, fr.Bz)
        w_dip = float(np.sqrt(np.mean([ks[i, i] / ms[i, i] for i in dip]))) if dip else float("nan")
        w_quad = float(np.sqrt(np.mean([ks[i, i] / ms[i, i] for i in quad]))) if quad else float("nan")
        row["sets"][name] = dict(
            alpha_novv10=float(np.trace(fr.alpha_novv10) / 3), energy_vv10=float(fr.e_nlc),
            n_response=int(sum(k == "resp" for k in fr.tkind)), n_acceptor=int(sum(k == "vv" for k in fr.tkind)),
            rotations=int(fr.K.shape[0]), n_modes=int(fr.nmode), alpha=float(np.trace(fr.alpha) / 3),
            alpha_retained=float(np.trace(fr.alpha) / np.trace(fv.alpha)), moments=m, C6=float(fr.C6),
            C6_retained=float(fr.C6 / fv.C6) if fv.C6 > 0 else float("nan"),
            w_dipole_mode=w_dip, w_quadrupole_mode=w_quad, w_london=float(london),
            C6_one_pole=float(0.75 * (np.trace(fr.alpha) / 3) ** 2 * w_dip) if dip else float("nan"),
            K_min=float(np.linalg.eigvalsh(fr.K).min()), AmB_min=float(np.linalg.eigvalsh(fr.AmB).min()))
        os.makedirs(f"{out}/{name}", exist_ok=True)
        np.savez_compressed(
            f"{out}/{name}/{sym}.npz", symbol=sym, charge=charge, energy=fr.e_tot,
            basis=cfg["method"]["basis"], xc=cfg["method"]["xc"], kernel=cfg["levels"]["kernel"],
            C_occ=fr.C_occ, ncore=fr.ncore, targets=fr.T, target_kind=np.array(fr.tkind),
            target_label=np.array(["/".join(map(str, l_)) for l_ in fr.tlabel]), raw_response=fr.raw_response,
            density=fr.D, fock=fr.F, K=fr.K, AmB=fr.AmB, G=fr.G, Pi=fr.Pi, Bm=fr.Bm, Bz=fr.Bz,
            mode_label=np.array(["/".join(map(str, l_)) for l_ in fr.mode_labels]), alpha=fr.alpha,
            ecp=cfg["method"]["ecp"], n_valence=fr.nval, Pi_inv=fr.Pi_inv,
            energy_vv10=fr.e_nlc, K_vv10=fr.K_nlc, Pi_inv_vv10=fr.Pi_inv_nlc, alpha_novv10=fr.alpha_novv10,
            alpha_iw_grid=fr.alpha_iw[0], alpha_iw=fr.alpha_iw[1], spectrum_w2=fr.w2, C6=fr.C6,
            mode_density=np.array([2 * (fr.T @ fr.Bm[:, m_].reshape(fr.nt, fr.nval) @ fr.C_val.T) for m_ in range(fr.nmode)]))
    row["seconds"] = time.time() - t0
    log(f"{sym:2s} {charge:+d}  alpha: all {row['alpha_all']:8.3f}  valence {row['alpha_valence']:8.3f}  "
        + "  ".join(f"{n} {v['alpha']:8.3f} ({v['alpha_retained']:.3f})" for n, v in row["sets"].items())
        + f"   C6 valence {row['C6_valence']:8.2f}  " + "  ".join(f"{n} {v['C6_retained']:.2f}" for n, v in row["sets"].items())
        + f"   [{row['seconds']:.0f} s]")
    return row


def c6_pairs(rows, out, setname):
    """Casimir-Polder C6 for every pair from the stored spectra of one site set."""
    data = {r["symbol"]: np.load(f"{out}/{setname}/{r['symbol']}.npz") for r in rows}
    x, wt = np.polynomial.legendre.leggauss(120)
    jac = wt / (1 - x) ** 2
    syms = list(data)
    return {a: {b: float(3 / np.pi * np.sum(jac * data[a]["alpha_iw"] * data[b]["alpha_iw"])) for b in syms} for a in syms}


def markdown(rows, sets, cfg):
    L = [f"# Species response spaces: {cfg['method']['xc']} / {cfg['method']['basis']} (kernel {cfg['levels']['kernel']})", "",
         "Polarizabilities in bohr^3, C6 in a.u., frequencies in Eh. `all`: all electrons, full virtual space (the method's "
         "coupled value). `valence`: outer s,p shell, full virtual space. Site sets: " +
         "; ".join(f"`{n}` = {json.dumps(o)}" for n, o in sets.items()) + ".", ""]
    names = list(sets)
    L.append("| species | alpha all | valence | " + " | ".join(f"{n} (retained)" for n in names)
             + " | alpha2 valence | " + " | ".join(f"alpha2 {n}" for n in names) + " | C6 valence | "
             + " | ".join(f"C6 {n}" for n in names) + " | one-pole C6 " + names[0] + " | w dip / w London | lowest exc. |")
    L.append("|" + "---|" * (8 + 3 * len(names)))
    for r in rows:
        s0 = r["sets"][names[0]]
        L.append(f"| {r['symbol']}{'+' if r['charge'] > 0 else '-' if r['charge'] < 0 else ''} | {r['alpha_all']:.3f} | "
                 f"{r['alpha_valence']:.3f} | "
                 + " | ".join(f"{r['sets'][n]['alpha']:.3f} ({r['sets'][n]['alpha_retained']:.3f})" for n in names)
                 + f" | {r['valence_full'].get('quadrupole', float('nan')):.2f} | "
                 + " | ".join(f"{r['sets'][n]['moments'].get('quadrupole', float('nan')):.2f}" for n in names)
                 + f" | {r['C6_valence']:.2f} | " + " | ".join(f"{r['sets'][n]['C6']:.2f}" for n in names)
                 + f" | {s0['C6_one_pole']:.2f} | {s0['w_dipole_mode']:.3f} / {s0['w_london']:.3f} | {r['lowest_excitation']:.3f} |")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("--only", nargs="*", default=None)
    a = ap.parse_args()
    with open(a.config, "rb") as fh:
        user = tomllib.load(fh)
    cfg = hy.deep_update(hy.DEFAULTS, {k: v for k, v in user.items() if k not in ("species", "sets", "out", "mode_sets")})
    species = user.get("species", DEFAULT_SPECIES)
    sets = user["sets"]
    out = user.get("out", "species")
    os.makedirs(out, exist_ok=True)
    logf = open(f"{out}/species.log", "a")

    def log(msg):
        print(msg, flush=True)
        print(msg, file=logf, flush=True)
    rows = []
    prev = {}
    if os.path.exists(f"{out}/species.json"):
        prev = {r["symbol"]: r for r in json.load(open(f"{out}/species.json"))["species"]}
    for sym, ch in species.items():
        if a.only is not None and sym not in a.only:
            if sym in prev:
                rows.append(prev[sym])
            continue
        rows.append(one_species(sym, int(ch), cfg, sets, out, log, user.get("mode_sets")))
        json.dump(dict(config=cfg, sets=sets, species=rows), open(f"{out}/species.json", "w"), indent=1, default=float)
    first = next(iter(sets))
    json.dump(dict(config=cfg, sets=sets, species=rows, C6_pairs=c6_pairs(rows, out, first)),
              open(f"{out}/species.json", "w"), indent=1, default=float)
    open(f"{out}/species.md", "w").write(markdown(rows, sets, cfg))
    log(f"wrote {out}/species.json, {out}/species.md")
