#!/usr/bin/env python3
"""The non-electrostatic drive d_x on the modes: what it is made of, and two closures against it.

    python exchange_terms.py species_wb97mv_tzvpd_m22i shell_fits Na-Cl:2.4,3.0 [--table ions_salts8_site.json]

The gradient of the frozen energy with respect to a rotation of valence orbital i into target t of the same ion A is
g_ti = 4 [T^T (1 - S P) F C sigma^-1]_ti. With s the overlap between the two ions' occupied orbitals it is split as

    es        <t| V_B (nuclei + frozen density) |i>                                     -> d_es
    ecp       <t| ECP operator of B |i>
    exchange  <t| -K_eff[D_B] / 2 |i>          exact exchange of the functional
    semilocal <t| v_xc[D_0] - v_xc[D_A] |i>    change of the semilocal potential on A's own functions
    deform    <t| (J - K_eff/2)[D_0 - D_A - D_B] |i>   Coulomb and exchange of the orthogonalization density
    orth1     - sum_j S_tj <j|W_A|i> - sum_j <t|W_B|j> s_ji    first order in s (j: occupied orbitals of B);
              orth1_add is its part from the additive operators (nuclei, ECP, Coulomb, exact exchange of one ion)
    orth2     the rest

where the exact identity g/4 = T^T (1 - S P) W sigma^-1, W_k = F C_k - S C_k eps_k, is used: W_k is the field of the
other ion on the orbitals of ion k, and no core eigenvalue enters.

(all contracted with the mode matrix and multiplied by 4). Two closures are evaluated for d_x = d - d_es:

    one-centre  the additive part (ECP, exact exchange, orth1_add) from one-centre matrices and the overlap and
                kinetic integrals between the two ions' functions: exchange and ECP of B through B's own basis
                (separable); <j|V_B|i> = eps_j S_ji - T_ji - <j|v_xc,B|i> (eigenfunction image); <t|V_A|j> with
                the image V_A t expanded on A (V = F - T - v_xc of the free ion). Expanding V_B j on B's basis
                instead of using the kinetic form fails (reported as "own-basis images")
    site        cmm's site potential (pauli_site of the species table, fitted to frozen Pauli energies):
                d_x[a] = <rho_a | v_B>, evaluated with the closed-form kernels and the shell-fit parents

Reported: each piece and each closure as the level-4 polarization energy it gives with the exact stiffness.
"""
import argparse
import json

import numpy as np

import hierarchy as hy
import pair_targets as pt
import slater_kernels as sk

KJ, BOHR = hy.KJ, pt.BOHR


def monomer_matrices(cfg, X):
    """One-centre matrices of a species in its own atomic basis: S, kinetic, Fock, exchange of its density, ECP."""
    if "mono" in X:
        return X["mono"]
    mol = hy.make_mol([(X["sym"], (0.0, 0.0, 0.0))], {0}, X["q"], cfg)
    eng = hy.Engine(mol, cfg)
    D = X["sp"]["density"]
    C = X["sp"]["C_occ"]
    F = X["sp"]["fock"]
    kin = mol.intor("int1e_kin")
    X["mono"] = dict(S=eng.S, kin=kin, F=F, Kx=-0.5 * eng.kx(D[None])[0], eps=np.diag(C.T @ F @ C), C=C,
                     ecp=eng.h - kin - mol.intor("int1e_nuc"), Vadd=F - kin - eng.xc_potential(D))
    return X["mono"]


def decompose(cfg, A, B, R, kernel="full"):
    t = pt.targets(cfg, A, B, R, kernel)
    fp, st = t["_frozen_pair"], t["_state"]
    eng, mol, Pm, C0, Tall = fp["eng"], fp["mol"], fp["Pm"], fp["C0"], fp["Tall"]
    S, F = eng.S, st["F"]
    sl, occ_frag, occ_val, t_frag = fp["slices"], fp["occ_frag"], fp["occ_val"], fp["t_frag"]
    mask = fp["space"].mask
    nao = mol.nao
    kin = mol.intor("int1e_kin")
    atoms = [(A["sym"], (0.0, 0.0, 0.0)), (B["sym"], (0.0, 0.0, R * BOHR))]
    sides = (A, B)
    mono = [monomer_matrices(cfg, X) for X in sides]

    def embed(M, k):
        out = np.zeros((nao, nao))
        out[sl[k, 0]:sl[k, 1], sl[k, 0]:sl[k, 1]] = M
        return out
    Dk = np.array([embed(X["sp"]["density"], k) for k, X in enumerate(sides)])
    Jk = eng.j(Dk)
    Kxk = -0.5 * eng.kx(Dk)
    vnuc, vecp = [], []
    for k, X in enumerate(sides):
        molk = hy.make_mol(atoms, {k}, X["q"], cfg)
        vn = molk.intor("int1e_nuc")
        vnuc.append(vn)
        vecp.append(hy.scf.hf.get_hcore(molk) - kin - vn)
    dD = st["D"] - Dk.sum(0)
    Vdef = (eng.j(dD[None]) - 0.5 * eng.kx(dD[None]))[0]
    Vxc0 = eng.xc_potential(st["D"])
    Vxck = [eng.xc_potential(Dk[k]) for k in range(2)]
    # operators acting between a target and a valence orbital of the same ion; the neighbour is the other one
    pieces = {k: np.zeros(mask.shape) for k in ("es", "ecp", "exchange", "semilocal", "deform", "orth1", "orth1_add",
                                                "exchange_sep", "orth1_onecentre", "orth1_kinetic", "orth1_a_exact",
                                                "orth1_a_ri", "orth1_a_kin", "orth1_b_exact", "orth1_b_ri", "exchange_sep_noecp")}
    Vadd = [vnuc[k] + vecp[k] + Jk[k] + Kxk[k] for k in range(2)]         # additive one-electron operator of each ion
    exact = Tall.T @ (F - S @ st["P"] @ F) @ st["C"] @ st["sinv"]
    for a in range(2):
        b = 1 - a
        ta, oa, ob = np.nonzero(t_frag == a)[0], np.nonzero(occ_frag == a)[0], np.nonzero(occ_frag == b)[0]
        Ta, Ca, Cb = Tall[:, ta], C0[:, oa], C0[:, ob]
        put = lambda name, M: pieces[name].__setitem__(np.ix_(ta, oa), M)
        put("es", Ta.T @ (vnuc[b] + Jk[b]) @ Ca)
        put("ecp", Ta.T @ vecp[b] @ Ca)
        put("exchange", Ta.T @ Kxk[b] @ Ca)
        put("semilocal", Ta.T @ (Vxc0 - Vxck[a]) @ Ca)
        put("deform", Ta.T @ Vdef @ Ca)
        # exact identity: g/4 = T^T (1 - S P) W sigma^-1 with W_k = F C_k - S C_k eps_k (the neighbours' field on the
        # ion's own orbitals), so no deep core eigenvalue enters. First order in the overlap s:
        Stj, Sji = Ta.T @ S @ Cb, Cb.T @ S @ Ca
        Wa = F @ Ca - S @ Ca * mono[a]["eps"][None, :]
        Wb = F @ Cb - S @ Cb * mono[b]["eps"][None, :]
        put("orth1", -Stj @ (Cb.T @ Wa) - (Ta.T @ Wb) @ Sji)
        put("orth1_add", -Stj @ (Cb.T @ Vadd[b] @ Ca) - (Ta.T @ Vadd[a] @ Cb) @ Sji)
        # one-centre forms
        ma, mb = mono[a], mono[b]
        aa, bb = slice(sl[a, 0], sl[a, 1]), slice(sl[b, 0], sl[b, 1])
        Sab = S[aa, bb]
        Tab = kin[aa, bb]
        ta_l, ca_l, cb_l = Ta[aa], Ca[aa], Cb[bb]                      # local coefficients
        # exchange and ECP operator of B through B's own basis: S_ab S_bb^-1 (K_bb + ECP_bb) S_bb^-1 S_ba
        eps_a, eps_b = ma["eps"], mb["eps"]
        proj_b = np.linalg.solve(mb["S"], Sab.T)                       # S_bb^-1 S_ba
        proj_a = np.linalg.solve(ma["S"], Sab)                         # S_aa^-1 S_ab
        put("exchange_sep", ta_l.T @ (proj_b.T @ (mb["Kx"] + mb["ecp"]) @ proj_b) @ ca_l)
        put("exchange_sep_noecp", ta_l.T @ (proj_b.T @ mb["Kx"] @ proj_b) @ ca_l)
        S_tj = ta_l.T @ Sab @ cb_l
        S_ji = cb_l.T @ Sab.T @ ca_l
        W_ji = cb_l.T @ mb["Vadd"] @ proj_b @ ca_l                     # <j| V_B |i>: image V_B j, one-centre
        W_tj = ta_l.T @ ma["Vadd"] @ proj_a @ cb_l                     # <t| V_A |j>: image V_A t, one-centre
        put("orth1_onecentre", -S_tj @ W_ji - W_tj @ S_ji)
        # the same with the kinetic form of the first image, <j| V_B |i> = eps_j S_ji - T_ji - <j| v_xc,B |i>:
        # exact two-centre overlap and kinetic integrals, the basis of B only for the semilocal correction
        vxc_b = mb["F"] - mb["kin"] - mb["Vadd"]
        W_ji_kin = eps_b[:, None] * S_ji - cb_l.T @ Tab.T @ ca_l - cb_l.T @ vxc_b @ proj_b @ ca_l
        put("orth1_kinetic", -S_tj @ W_ji_kin - W_tj @ S_ji)
        put("orth1_a_exact", -Stj @ (Cb.T @ Vadd[b] @ Ca))
        put("orth1_a_ri", -S_tj @ W_ji)
        put("orth1_a_kin", -S_tj @ W_ji_kin)
        put("orth1_b_exact", -(Ta.T @ Vadd[a] @ Cb) @ Sji)
        put("orth1_b_ri", -W_tj @ S_ji)
    vec = lambda M: Pm.T @ (4.0 * M[mask])
    d = {k: vec(v) for k, v in pieces.items()}
    d["exact"] = vec(exact)
    d["orth1_rest"] = d["orth1"] - d["orth1_add"]
    d["orth2"] = d["exact"] - sum(d[k] for k in ("es", "ecp", "exchange", "semilocal", "deform", "orth1"))
    t["pieces"] = d
    return t


_PAIRS = {}


def site_drive(table, species, a, b, Rvec):
    """cmm site potential of b acting on the modes of a: d[a_mode] = P(grad) sum_t amp_t <g | e^(-beta r)(1/r + beta/2)>."""
    ps = table[b].get("pauli_site")
    if ps is None:
        return None
    sh = [(amp, 0, ps["s"] * s["b"]) for amp, s in zip(ps["a"], table[b]["shells"])]
    source = [(sum(x[0] for x in sh), None, None)] + [(-w, k, e) for w, k, e in sh]     # point - shell = short-ranged
    Rvec = np.asarray(Rvec, float).reshape(1, 3)
    R = np.linalg.norm(Rvec, axis=1)
    out = []
    for lab in species[a].labels:
        kind = lab.split("/")[0]
        rad = sk.radial_pair(species[a].kind_parent[kind], source)
        out.append(sk.apply(sk.operator(lab, 1), rad.F(R), Rvec)[0])
    return np.array(out)


def analyse(cfg, A, B, R_ang, table=None, species=None):
    t = decompose(cfg, A, B, R_ang / BOHR)
    d, K4, nA = t["pieces"], t["K4"], t["nA"]
    e = lambda v: pt.solve(K4, v) * KJ
    x = d["es"]
    row = {"pair": f"{A['sym']}-{B['sym']}", "R": R_ang, "level4": e(d["exact"]), "ladder": {}, "closures": {}}
    order = ("es", "ecp", "exchange", "orth1_add", "semilocal", "deform", "orth1_rest", "orth2")
    for k in order:
        if k != "es":
            x = x + d[k]
        row["ladder"][k] = e(x)
    dx = d["exact"] - d["es"]
    row["norm_dx"] = float(np.linalg.norm(dx))
    row["pieces_over_dx"] = {k: float(np.linalg.norm(d[k]) / np.linalg.norm(dx)) for k in order[1:]}
    add_exact = d["ecp"] + d["exchange"] + d["orth1_add"]
    add_one = d["exchange_sep"] + d["orth1_onecentre"]
    rest = dx - add_exact
    row["closures"]["additive part exact"] = e(d["es"] + add_exact)
    row["closures"]["additive, own-basis images"] = e(d["es"] + add_one)
    row["rel_error"] = {"exchange + ECP separable": float(np.linalg.norm(d["exchange_sep"] - d["exchange"] - d["ecp"]) / np.linalg.norm(d["exchange"] + d["ecp"])),
                        "orth1 one-centre": float(np.linalg.norm(d["orth1_onecentre"] - d["orth1_add"]) / np.linalg.norm(d["orth1_add"])),
                        "additive one-centre": float(np.linalg.norm(add_one - add_exact) / np.linalg.norm(add_exact)),
                        "remainder / d_x": float(np.linalg.norm(rest) / np.linalg.norm(dx))}
    nrm = lambda x, y: float(np.linalg.norm(d[x] - d[y]) / np.linalg.norm(d[y]))
    row["rel_error"].update({"orth1 first term, own basis": nrm("orth1_a_ri", "orth1_a_exact"),
                             "orth1 first term, kinetic form": nrm("orth1_a_kin", "orth1_a_exact"),
                             "orth1 second term, own basis": nrm("orth1_b_ri", "orth1_b_exact"),
                             "first / second term size": float(np.linalg.norm(d["orth1_a_exact"]) / np.linalg.norm(d["orth1_b_exact"]))})
    add_kin = d["exchange_sep"] + d["orth1_kinetic"]
    row["closures"]["additive, one-centre (kinetic form)"] = e(d["es"] + add_kin)
    row["rel_error"]["additive one-centre (kinetic form)"] = float(np.linalg.norm(add_kin - add_exact) / np.linalg.norm(add_exact))
    row["rel_error"]["one-centre (kinetic form) vs d_x"] = float(np.linalg.norm(add_kin - dx) / np.linalg.norm(dx))
    row["without_dx"] = e(d["es"])
    # the ECP operator as a true two-centre one-electron integral instead of through the ion's own basis
    add_kin_ecp = d["exchange_sep_noecp"] + d["ecp"] + d["orth1_kinetic"]
    row["closures"]["additive, one-centre, ECP integrals exact"] = e(d["es"] + add_kin_ecp)
    row["rel_error"]["exchange separable (no ECP)"] = float(np.linalg.norm(d["exchange_sep_noecp"] - d["exchange"]) / np.linalg.norm(d["exchange"]))
    row["vectors"] = {"d_x": dx.tolist(), "additive_exact": add_exact.tolist(), "additive_onecentre": add_one.tolist(),
                      "es": d["es"].tolist(), "semilocal": d["semilocal"].tolist()}
    # a first parameter-free level-4 model: closed-form Coulomb terms, one-centre additive exchange drive
    if species is not None:
        key = (A["sym"], B["sym"])
        if key not in _PAIRS:
            _PAIRS[key] = sk.Pair(species[A["sym"]], species[B["sym"]])
        e_cf, dAc, dBc, Tc = _PAIRS[key].evaluate([0, 0, R_ang / BOHR])
        ia, ib = np.array(species[A["sym"]].index), nA + np.array(species[B["sym"]].index)
        des_cf, T_cf = np.zeros_like(dx), np.zeros_like(K4)
        des_cf[ia], des_cf[ib] = dAc, dBc
        T_cf[np.ix_(ia, ib)] = Tc
        T_cf[np.ix_(ib, ia)] = Tc.T
        dm = des_cf + add_kin
        G = t["G"]
        Gon = np.zeros_like(G)
        Gon[:nA, :nA], Gon[nA:, nA:] = G[:nA, :nA], G[nA:, nA:]
        row["m4f"] = {"G = 0": pt.solve(t["K_on"] + T_cf, dm) * KJ, "exact on-site G": pt.solve(t["K_on"] + T_cf + Gon, dm) * KJ,
                      "exact G": pt.solve(t["K_on"] + T_cf + G, dm) * KJ,
                      "exact d, G = 0": pt.solve(t["K_on"] + t["T"], d["exact"]) * KJ,
                      "elst closed form - exact": (e_cf - t["electrostatic"]) * KJ}
    row["frozen"], row["electrostatic"] = t["frozen"] * KJ, t["electrostatic"] * KJ
    if table is not None and A["sym"] in table and B["sym"] in table:
        # cmm's site-potential Pauli energy with the same kernels: <n_A | v_B> + <n_B | v_A>
        ep = 0.0
        for X_, Y_ in ((A["sym"], B["sym"]), (B["sym"], A["sym"])):
            ps = table[Y_].get("pauli_site")
            if ps is None:
                ep = None
                break
            sh = [(amp, 0, ps["s"] * s_["b"]) for amp, s_ in zip(ps["a"], table[Y_]["shells"])]
            source = [(sum(x_[0] for x_ in sh), None, None)] + [(-w_, k_, e_) for w_, k_, e_ in sh]
            dens = [(s_["n"], 0, s_["b"]) for s_ in table[X_]["shells"]]
            ep += float(sk.radial_pair(dens, source).F([R_ang / BOHR])[0, 0])
        if ep is not None:
            row["pauli_site_potential"] = ep * KJ
            row["pauli_exact"] = (t["frozen"] - t["electrostatic"]) * KJ
    if table is not None and A["sym"] in table and B["sym"] in table:
        sa = site_drive(table, species, A["sym"], B["sym"], [0, 0, R_ang / BOHR])
        sb = site_drive(table, species, B["sym"], A["sym"], [0, 0, -R_ang / BOHR])
        if sa is not None and sb is not None:
            full = np.zeros_like(dx)
            full[np.array(species[A["sym"]].index)] = sa
            full[nA + np.array(species[B["sym"]].index)] = sb
            row["closures"]["site potential (cmm table)"] = e(d["es"] + full)
            row["rel_error"]["site potential"] = float(np.linalg.norm(full - dx) / np.linalg.norm(dx))
            # best single scale of the site drive
            lam = float(full @ dx / (full @ full))
            row["closures"]["site potential, scaled"] = e(d["es"] + lam * full)
            row["site_scale"] = lam
    return row


def show(row):
    print(f"{row['pair']} {row['R']:.2f} A: level 4 {row['level4']:.2f}")
    print("   adding pieces of the drive:  " + "  ".join(f"{k} {v:.2f}" for k, v in row["ladder"].items()))
    print("   size relative to d_x:        " + "  ".join(f"{k} {v:.2f}" for k, v in row["pieces_over_dx"].items()))
    print("   closures (level-4 energy):   " + "  ".join(f"[{k}] {v:.2f}" for k, v in row["closures"].items()))
    if "m4f" in row:
        print("   parameter-free level 4 (closed-form Coulomb, one-centre exchange drive): " + "  ".join(f"[{k}] {v:.2f}" for k, v in row["m4f"].items()))
    if "pauli_exact" in row:
        print(f"   frozen Pauli energy: exact {row['pauli_exact']:.2f}  cmm site potential {row['pauli_site_potential']:.2f}")
    print("   relative error of the vector: " + "  ".join(f"{k} {v:.3f}" for k, v in row["rel_error"].items())
          + (f"  site scale {row['site_scale']:.2f}" if "site_scale" in row else ""), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("species_dir")
    ap.add_argument("fits_dir")
    ap.add_argument("pairs", nargs="+")
    ap.add_argument("--table", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    cfg = json.load(open(f"{a.species_dir}/species.json"))["config"]
    fits = json.load(open(f"{a.fits_dir}/shells.json"))["species"]
    table = json.load(open(a.table))["ions"] if a.table else None
    species = sk.load(f"{a.fits_dir}/shells.json")
    rows = []
    sides = {}
    for spec in a.pairs:
        pr, rs = spec.split(":")
        x, y = pr.split("-")
        for s_ in (x, y):
            sides.setdefault(s_, pt.load_side(a.species_dir, a.fits_dir, fits, s_))
        for R in map(float, rs.split(",")):
            A, B = sides[x], dict(sides[y]) if x == y else sides[y]
            rows.append(analyse(cfg, A, B, R, table, species))
            show(rows[-1])
    if a.out:
        json.dump(rows, open(a.out, "w"), indent=1)
