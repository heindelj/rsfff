#!/usr/bin/env python3
"""The example runs behind models_plan.md: ct_model frames and noble-gas dimers at wB97M-V/def2-TZVPD.

    python run_ct_model_examples.py <ct_sets dir> [names...]

Writes runs/ct_model/<name>_<set>.{npz,json,log,compare.json} and appends to runs/ct_model/summary.txt.
"""
import json
import sys

import numpy as np

import ct_model_frames as cf


def rows(path):
    return [json.loads(l) for l in open(path)][1:]


def pair(path, a, b, r):
    for x in rows(path):
        if sorted(x["symbols"]) == sorted([a, b]) and x.get("eda") and len(x["symbols"]) == 2 \
                and abs(np.linalg.norm(np.subtract(*x["coords"])) - r) < 5e-3:
            return x
    raise KeyError((a, b, r))


def jobs(d):
    J = {}
    J["NaCl_2.40"] = (lambda: pair(f"{d}/ct-scan.jsonl", "Na", "Cl", 2.40), ("m9", "mi13"))
    J["LiF_1.60"] = (lambda: pair(f"{d}/seed-lif-scan.jsonl", "Li", "F", 1.60), ("m9", "mi13"))
    J["KBr_2.90"] = (lambda: pair(f"{d}/seed-kbr-scan.jsonl", "K", "Br", 2.90), ("m9",))
    J["CsI_3.36"] = (lambda: pair(f"{d}/seed-csi-scan.jsonl", "Cs", "I", 3.36), ("m9",))
    J["NaCl_4.00"] = (lambda: pair(f"{d}/ct-scan.jsonl", "Na", "Cl", 4.00), ("m9",))
    J["ClCl_3.60"] = (lambda: pair(f"{d}/ct-scan.jsonl", "Cl", "Cl", 3.60), ("m9",))

    def trimer():
        for x in rows(f"{d}/ct-scan.jsonl"):
            t = x["tags"]
            if len(x["symbols"]) == 3 and t.get("scan_trimer") == "Cl-Na-Cl" and t.get("scan_r") == 2.8 and t.get("scan_angle") == 90.0:
                return x
    J["ClNaCl_2.8_90"] = (trimer, ("m9",))

    def cut4():
        rs = rows(f"{d}/seed-nacl-cuts.jsonl")
        mono = {x["symbols"][0]: x["energy"] for x in rs if len(x["symbols"]) == 1}
        x = [x for x in rs if len(x["symbols"]) == 4 and x["tags"].get("lattice") == "B1"][0]
        x = dict(x)
        x["eda"] = {"int": (x["energy"] - sum(mono[s] for s in x["symbols"])) * 2625.499639}
        return x
    J["NaCl_cut4_B1"] = (cut4, ("m9",))
    for name, sym, r in (("Ne2_3.09", "Ne", 3.09), ("Ar2_3.76", "Ar", 3.76), ("Kr2_4.01", "Kr", 4.01), ("Xe2_4.36", "Xe", 4.36)):
        J[name] = ((lambda sym=sym, r=r: {"symbols": [sym, sym], "coords": [[0, 0, 0], [0, 0, r]]}),
                   ("m9", "mi13") if sym == "Ar" else ("m9",))
    J["Ar3_3.76"] = (lambda: {"symbols": ["Ar"] * 3, "coords": [[0, 0, 0], [3.76, 0, 0], [1.88, 3.76 * np.sqrt(3) / 2, 0]]}, ("m9",))
    return J


if __name__ == "__main__":
    d = sys.argv[1]
    J = jobs(d)
    names = sys.argv[2:] or list(J)
    for name in names:
        get, sets = J[name]
        row = get()
        for s in sets:
            line = cf.run_frame(row, name, "runs/ct_model", s)
            json.dump(line, open(f"runs/ct_model/{name}_{s}.compare.json", "w"), indent=1, default=float)
            txt = cf.compare(line)
            print(txt, flush=True)
            open("runs/ct_model/summary.txt", "a").write(txt + "\n")
