#!/usr/bin/env python3
"""Per-frame check of a trained stiffness network against exact stiffness.

    python g_eval.py runs/g_learn/model_env_cap1.pt runs/pieces_t/e2e5 runs/cluster_k4
"""
import sys, torch, json
import g_learn as gl
c = torch.load(sys.argv[1], weights_only=False)
m = gl.StiffnessNet(cap=c["cap"], env=c["env"]).double()
m.load_state_dict(c["state"]); m.eval()
rows = gl.evaluate(m, gl.load(sys.argv[2], sys.argv[3]))
for r in sorted(rows, key=lambda r: r["n"]):
    print(f"{r['name']:38s} {r['n']:2d} ions  exact {r['exact']:8.2f}   learned {r['learned'] - r['exact']:+6.2f}   all-order static {r['allorder'] - r['exact']:+6.2f}   "
          f"es-like {r['eslike'] - r['exact']:+6.2f}   no G {r['noG'] - r['exact']:+7.2f}   lowest eigenvalue / K_on: exact {r['low_exact']:.3f}  learned {r['low_learned']:.3f}   "
          f"matrix error / |G| {r['m_learned'] / r['m_G']:.2f}")
if len(sys.argv) > 4:
    json.dump(rows, open(sys.argv[4], "w"), indent=1)
