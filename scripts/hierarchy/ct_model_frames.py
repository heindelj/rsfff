#!/usr/bin/env python3
"""Run the hierarchy generator on frames of the ct_model sets and compare with their ALMO-EDA labels.

    python ct_model_frames.py <set.jsonl> --pick "symbols=Na,Cl" --r 2.4 [--set mi13] [--out runs/ct]
    python ct_model_frames.py <set.jsonl> --row 17

Each atom is one fragment (alkali +1, halide -1, noble gas 0). wB97M-V/def2-TZVPD as in ct_model; VV10 is left out
of the levels and evaluated separately at the frozen and SCF densities, so that frozen + VV10 can be set against
the label's `frz` and level 0 + VV10 against `int`.
"""
import argparse
import json
import os

import numpy as np

import hierarchy as hy

CHARGE = {"Li": 1, "Na": 1, "K": 1, "Rb": 1, "Cs": 1, "F": -1, "Cl": -1, "Br": -1, "I": -1,
          "He": 0, "Ne": 0, "Ar": 0, "Kr": 0, "Xe": 0}
_INT = {"extra_probes": ["coulomb", "ifield", "igradient"], "extra_radial": {"default": {"s": 1, "p": 1}}}
_R2 = {"radial": {"default": {"s": 2, "p": 2, "d": 2}}}
SETS = {"m9": {"acceptor": "radical"}, "mi13": {"acceptor": "radical", **_INT},
        "m18r": {"acceptor": "radical", **_R2}, "m22i": {"acceptor": "radical", **_R2, **_INT}}
MODES = {"9": ["dipole", "quadrupole", "breathing"], "12": ["dipole", "quadrupole", "breathing", "r2dipole"],
         "19": ["dipole", "quadrupole", "breathing", "r2dipole", "octupole"], "4": ["dipole", "breathing"],
         "19/4": None}                               # 19 on anions and neutral atoms, 4 on cations


def config(symbols, coords, prefix, site_set="m9", modes="9", **levels):
    cfg = hy.deep_update(hy.DEFAULTS, {
        "system": {"atoms": "\n".join(f"{s} {x:.10f} {y:.10f} {z:.10f}" for s, (x, y, z) in zip(symbols, coords))},
        "method": {"xc": "wb97m-v", "basis": "def2-tzvpd", "ecp": "def2-tzvpd"},
        "site": SETS[site_set], "modes": {"probes": MODES[modes] or MODES["19"]},
        "levels": dict({"kernel": "jk", "vv10": True}, **levels),
        "output": {"prefix": prefix, "save_site_matrices": False}})
    cfg["fragment"] = [{"atoms": [i], "charge": CHARGE[s]} for i, s in enumerate(symbols)]
    if modes == "19/4":
        for fr in cfg["fragment"]:
            fr["modes"] = MODES["4" if fr["charge"] > 0 else "19"]
    return cfg


def run_frame(row, name, out, site_set="m9", modes="9", **levels):
    os.makedirs(out, exist_ok=True)
    prefix = f"{out}/{name}_{site_set}"
    with open(prefix + ".log", "w") as fh:
        res, arr, frags = hy.run(config(row["symbols"], row["coords"], prefix, site_set, modes, **levels), out=fh)
    summ = json.load(open(prefix + ".json"))
    E = summ["energies_kjmol"]
    lab = row.get("eda") or {}
    line = {"name": name, "set": site_set, "n": len(row["symbols"]), "label": lab, "energies": E,
            "ledger": summ["ledger"], "timing": summ["timing"], "rotations": summ["n_rotations"], "nao": summ["nao"],
            "seconds": summ["seconds"], "label_wall_s": row.get("wall_s")}
    return line


def compare(line):
    E, lab = line["energies"], line["label"]
    vf, v0 = E.get("vv10_frozen", 0.0), E.get("vv10_level0", 0.0)
    out = [f"{line['name']} [{line['set']}], {line['n']} fragments, {line['nao']} AOs, rotations {line['rotations']}, "
           f"{line['seconds']:.0f} s"]
    if lab:
        out.append(f"  frozen + VV10 {E['frozen'] + vf:10.2f}   label frz {lab.get('frz', float('nan')):10.2f}")
        out.append(f"  pol: level 1 {E.get('level1_pol', float('nan')):8.2f}  2 {E.get('level2_pol', float('nan')):8.2f}  "
                   f"3 {E['level3_pol']:8.2f}  4 {E['level4_pol']:8.2f}   label pol {lab.get('pol', float('nan')):8.2f}")
        if "level0_interaction" in E:
            ct0 = E["level0_interaction"] - E["frozen"] - E.get("level1_pol", float("nan"))
            out.append(f"  CT: site space, level 1 {E.get('level1_ct', float('nan')):7.2f}  level 3 "
                       f"{E['level3_all'] - E['level3_pol']:7.2f}   SCF - frozen - pol(1) {ct0:7.2f}   label ct {lab.get('ct', float('nan')):7.2f}")
            out.append(f"  interaction: level 0 + VV10 {E['level0_interaction'] + v0:10.2f}   label int {lab.get('int', float('nan')):10.2f}")
    out.append(f"  dispersion: zero-point level 3 {E.get('dispersion_zpe_level3', float('nan')):7.2f}  modes "
               f"{E.get('dispersion_zpe_level4', float('nan')):7.2f}  -C6/R^6 {E.get('dispersion_C6_only', float('nan')):7.2f}   "
               f"VV10 (frozen) {vf:7.2f}" + (f"   label disp {lab['disp']:7.2f}" if "disp" in lab else ""))
    t = line["timing"]
    out.append("  seconds (J/K or Fock builds): " + ", ".join(
        f"{k} {v['seconds']:.0f} ({v['builds']})" if v["builds"] is not None else f"{k} {v['seconds']:.0f}" for k, v in t.items()))
    return "\n".join(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file")
    ap.add_argument("--row", type=int, default=None, help="row number in the file (0 is the build record)")
    ap.add_argument("--pick", default=None, help="symbols=Na,Cl (sorted match)")
    ap.add_argument("--r", type=float, default=None, help="pair distance in Angstrom")
    ap.add_argument("--set", default="m9", choices=list(SETS))
    ap.add_argument("--modes", default="9", choices=list(MODES), help="moments per site: 9, 12 (+ r2 x), 19 (+ octupole), or 19/4 (19 on anions, 4 on cations)")
    ap.add_argument("--out", default="runs/ct_model")
    ap.add_argument("--name", default=None)
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(a.file)]
    if a.row is not None:
        row = rows[a.row]
    else:
        want = sorted(a.pick.split("=")[1].split(","))
        cand = [r for r in rows[1:] if sorted(r["symbols"]) == want and r.get("eda")]
        if a.r is not None:
            cand = [r for r in cand if len(r["symbols"]) == 2 and
                    abs(np.linalg.norm(np.subtract(*r["coords"])) - a.r) < 5e-3]
        row = cand[0]
    name = a.name or ("".join(row["symbols"]) + (f"_{a.r:.2f}" if a.r else f"_row{a.row}"))
    line = run_frame(row, name, a.out, a.set, a.modes)
    print(compare(line))
    json.dump(line, open(f"{a.out}/{name}_{a.set}.compare.json", "w"), indent=1, default=float)
