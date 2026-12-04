#!/usr/bin/env python3
"""The closed-form pair drive for pairs with ECP ions, against the stored exact pair targets (runs/pairs).

    python ecp_pairs.py species_dir fits_dir runs/pairs/CsF_2.35.npz ...
"""
import json, os, re, sys, time
import numpy as np, torch
import m4f_torch as mt

P = mt.Pieces(sys.argv[1], sys.argv[2], with_G=False)
rows = []
for f in sys.argv[3:]:
    z = np.load(f, allow_pickle=True)
    name = os.path.basename(f)[:-4]
    sym = re.findall("[A-Z][a-z]?", name.split("_")[0])
    R = float(z["R"])
    t0 = time.time()
    with torch.no_grad():
        p = P(sym, mt.T([[0, 0, 0], [0, 0, R]]))
    nA = int(z["nA"])
    nm = p["nm"]
    flat = lambda v: np.concatenate([v[0, 1, :nm[0]], v[1, 0, :nm[1]]])
    des, dx = flat(p["des"].numpy()), flat(p["dxao"].numpy())
    Ki = np.linalg.inv(z["K_on"])
    m = lambda v: float(np.sqrt(v @ Ki @ v))
    e = lambda d: -0.5 * float(d @ np.linalg.solve(z["K4"], d)) * mt.KJ
    dxe = z["d"] - des
    r = dict(name=name, R=R * mt.BOHR, exact=e(z["d"]), model=e(des + dx), no_exchange=e(des), err=m(des + dx - z["d"]) / m(dxe),
             frozen=float(z["frozen"]) * mt.KJ, es=float(p["e"][0, 1]) * mt.KJ, es_exact=float(z["electrostatic"]) * mt.KJ,
             fx=float(p["efx"][0, 1]) * mt.KJ, fo=float(p["ef1"][0, 1]) * mt.KJ)
    rows.append(r)
    print(f"{name:12s} level 4 with the exact stiffness: exact {r['exact']:8.2f}   closed-form drive {r['model']:8.2f}   (classical drive only {r['no_exchange']:9.2f})   "
          f"drive error / d_x {r['err']:.3f}   frozen - es: exact {r['frozen'] - r['es_exact']:8.1f}  closed form {r['fx'] + r['fo']:8.1f}   [{time.time() - t0:.0f} s]", flush=True)
json.dump(rows, open("runs/ecp_pairs.json", "w"), indent=1)
