"""H2+: is the site-basis representation exact when the bond space is included?

One electron, so every level is linear algebra in H = T + V_A + V_B. Site functions per nucleus: the free-atom
1s (a, b: the bond space) and the natural response shells s', p', d' (X_A, X_B).
"""
import sys

import numpy as np
import scipy.linalg as sla

from hsite import ANG, dimer, h_site_functions

BASIS = "aug-cc-pv5z"
mEh = 1e3


def lowest(H, S, V):
    """Lowest eigenpair of H in the span of the columns of V."""
    w, c = sla.eigh(V.T @ H @ V, V.T @ S @ V)
    return w[0], V @ c[:, 0]


def second_order(H, S, phi, T):
    """E0 + second-order energy for rotations of the normalized orbital phi into the columns of T."""
    phi = phi / np.sqrt(phi @ S @ phi)
    E0 = phi @ H @ phi
    s = T.T @ S @ phi
    g = 2 * (T.T @ H @ phi - E0 * s)
    K = 2 * (T.T @ H @ T - E0 * T.T @ S @ T) - 2 * np.outer(s, g) - 2 * np.outer(g, s)
    w = np.linalg.eigvalsh(K)
    return E0 - 0.5 * g @ np.linalg.solve(K, g), w.min()


def polarizability(H, S, V, ops):
    w, c = sla.eigh(V.T @ H @ V, V.T @ S @ V)
    C = V @ c
    out = []
    for o in ops:
        d = C[:, 1:].T @ o @ C[:, 0]
        out.append(2 * np.sum(d ** 2 / (w[1:] - w[0])))
    return out


def run(radial, Rs, log, probes=("dipole", "quadrupole", "breathing")):
    c1s, Xr, labels, _, e1s = h_site_functions(BASIS, radial, probes)
    log(f"\nresponse shells per atom {radial}, probes {list(probes)}: {Xr.shape[1]} functions; "
        f"free-atom 1s energy {e1s:.6f}")
    log("energies relative to H(1s) + H+, mEh.  frz: frozen 1s_A; pol: + own response; bond: {a,b}; site: all site "
        "functions; exact: full basis")
    log("  R(A)    exact      frz      pol     bond     site | site-exact  2nd(atom ref, pol)  2nd(atom ref, all)"
        "  2nd(bond ref)  two-state(pol. diabats)  two-state(on-site pol. only)  fixed-E resolvent")
    rows = []
    for R in Rs:
        mol, a, b, XA, XB = dimer(R, BASIS, c1s, Xr, 1)
        S = mol.intor("int1e_ovlp")
        H = mol.intor("int1e_kin") + mol.intor("int1e_nuc")
        enn = mol.energy_nuc()
        col = lambda *vs: np.column_stack(vs)
        ref = e1s
        E_exact = sla.eigh(H, S, eigvals_only=True)[0] + enn - ref
        E_frz = a @ H @ a + enn - ref
        E_pol, _ = lowest(H, S, col(a, XA))
        E_bond, sg = lowest(H, S, col(a, b))
        Vsite = col(a, b, XA, XB)
        E_site, _ = lowest(H, S, Vsite)
        # second order from the atomic reference
        e3_pol, _ = second_order(H, S, a, XA)
        e3_all, kmin_all = second_order(H, S, a, col(b, XA, XB))
        # second order from the bond-space reference (sigma_g of the 2x2 problem), into everything else
        e3_bond, kmin_b = second_order(H, S, sg, col(a - b, XA, XB))
        # two-state form with polarized diabats: electron on A, relaxed in everything but b; and its mirror
        _, da = lowest(H, S, col(a, XA, XB))
        _, db = lowest(H, S, col(b, XA, XB))
        E_two, _ = lowest(H, S, col(da, db))
        _, da1 = lowest(H, S, col(a, XA))             # the same with on-site polarization only
        _, db1 = lowest(H, S, col(b, XB))
        E_two1, _ = lowest(H, S, col(da1, db1))
        # energy-independent dressed 2x2: response space eliminated at the bond-space energy
        P, Q = col(a, b), col(XA, XB)
        Eb = E_bond
        HPQ = P.T @ H @ Q - Eb * P.T @ S @ Q
        HQQ = Q.T @ H @ Q - Eb * Q.T @ S @ Q
        Heff = P.T @ H @ P - HPQ @ np.linalg.solve(HQQ, HPQ.T)
        E_res = sla.eigh(Heff, P.T @ S @ P, eigvals_only=True)[0]
        f = lambda e: (e + enn - ref) * mEh
        rows.append((R, E_exact * mEh, E_frz * mEh, f(E_pol), f(E_bond), f(E_site)))
        log(f"  {R:5.2f} {E_exact*mEh:8.3f} {E_frz*mEh:8.3f} {f(E_pol):8.3f} {f(E_bond):8.3f} {f(E_site):8.3f} | "
            f"{f(E_site)-E_exact*mEh:9.3f}  {f(e3_pol)-f(E_pol):+17.3f}  {f(e3_all)-f(E_site):+17.1f}"
            f"{'' if kmin_all > 0 else '*'}  {f(e3_bond)-f(E_site):+12.3f}  {f(E_two)-f(E_site):+22.3f}  {f(E_two1)-f(E_site):+26.3f}  "
            f"{f(E_res)-f(E_site):+16.3f}")
    # polarizability at R = 2 bohr
    mol, a, b, XA, XB = dimer(2.0 / ANG, BASIS, c1s, Xr, 1)
    S = mol.intor("int1e_ovlp")
    H = mol.intor("int1e_kin") + mol.intor("int1e_nuc")
    with mol.with_common_orig((0, 0, 1.0)):
        r = mol.intor("int1e_r")
    full = np.eye(mol.nao)
    al = {k: polarizability(H, S, V, [r[2], r[0]]) for k, V in
          (("exact", full), ("site", np.column_stack([a, b, XA, XB])), ("bond", np.column_stack([a, b])))}
    log("polarizability at R = 2.0 bohr (parallel, perpendicular): " +
        ";  ".join(f"{k} {v[0]:.3f}, {v[1]:.3f}" for k, v in al.items()) + "   (literature 5.078, 1.758)")
    return rows


if __name__ == "__main__":
    out = open("runs/h2plus.log", "w")

    def log(msg):
        print(msg)
        print(msg, file=out, flush=True)
    Rs = [0.6, 0.8, 1.0, 2.0 / ANG, 1.3, 1.6, 2.0, 2.5, 3.0, 4.0, 6.0]
    log(f"H2+ in {BASIS}; exact at R = 2.0 bohr is -0.602634 Eh (-102.634 mEh relative to H + H+)")
    REG = ("dipole", "quadrupole", "breathing")
    INT = REG + ("coulomb", "ifield", "igradient")
    for radial, probes in (({"s": 1, "p": 1, "d": 1}, REG), ({"s": 2, "p": 2, "d": 2}, REG),
                           ({"s": 1, "p": 1, "d": 1}, INT), ({"s": 2, "p": 2, "d": 1}, INT), ({"s": 3, "p": 3, "d": 2}, INT)):
        run(radial, Rs, log, probes)
