#!/usr/bin/env python3
"""The closed-form pair pieces of level 4 in torch: batched over geometries, differentiable in the positions.

    python m4f_torch.py species_wb97mv_tzvpd_m22i shell_fits --check runs/cluster_pieces/NAME.npz ...   # against the numpy pieces
    python m4f_torch.py species_wb97mv_tzvpd_m22i shell_fits --forces runs/cluster_pieces/NAME.npz      # autograd against finite differences

Every piece of the pair model is  sum_n F_n(R) h_n(R vector)  contracted with constants of the two species:
F_n = (1/R d/dR)^n of a radial function (slater_kernels.Radial: c0 / R + sum e^(-eR) sum c R^j, coefficients from the
sqlite cache) and h_n fixed polynomials in the components of R. Here

    RadialStack     F_n(R) of a list of radial functions at a batch of distances
    Poly            h_n of a list of gradient polynomials at a batch of vectors
    PairT           one ordered species pair: classical drive and T (slater_kernels.Pair), overlap / kinetic / image
                    integrals of the site functions (slater_orbitals.pair_integrals), the occupied block
                    (occupied_density.block), the all-order pair drive (m4f_allorder on a pair), the overlap factor o2,
                    the first-order on-site G (g_first_order.g_block + second_order_density.g_electrostatic), the frozen
                    electrostatic energy and the density overlap

The numpy modules stay the reference; --check compares every piece (ions without an ECP). The ECP of Rb, Cs, I
between a neighbour's functions is the separable form of ecp_block.py.
"""
import argparse
import itertools
import json
import os
import time

import numpy as np
import torch

import ecp_block
import exchange_terms as et
import g_first_order as gf
import m4f
import occupied_density as od
import pair_targets as pt
import second_order_density as so2
import site_drive as sd
import slater_kernels as sk
import slater_orbitals as so

NP1 = sk.NMAX + 1
BOHR, KJ, NSL = pt.BOHR, 2625.4996, m4f.NSL
T = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float64)


class RadialStack:
    """F[b, r, n] = (1/R d/dR)^n f_r at the distances R[b]."""

    def __init__(self, radials):
        self.nr = len(radials)
        c0 = np.zeros((self.nr, NP1))
        idx, ex, pw, cf = [], [], [], []
        for r, rad in enumerate(radials):
            if rad._num is None:
                rad._compile()
            for n, (c, p, terms) in enumerate(rad._num):
                assert p == -(2 * n + 1)
                c0[r, n] = c
                for e, js, cs in terms:
                    idx += [r * NP1 + n] * len(js)
                    ex += [e] * len(js)
                    pw += [int(j) for j in js]
                    cf += [float(c_) for c_ in cs]
        self.c0 = T(c0)
        self.pw0 = T([-(2 * n + 1) for n in range(NP1)])
        self.idx = torch.as_tensor(idx, dtype=torch.long)
        self.ex, self.pw, self.cf = T(ex), T(pw), T(cf)

    def __call__(self, R):
        B = R.shape[0]
        out = (self.c0[None] * R[:, None, None] ** self.pw0).reshape(B, -1)
        if len(self.idx):
            lr = torch.log(R)[:, None]
            out = out.index_add(1, self.idx, self.cf * torch.exp(-R[:, None] * self.ex + lr * self.pw))
        return out.reshape(B, self.nr, NP1)


class Poly:
    """A[b, op, n]: the polynomial h_n of each gradient polynomial op (dict multi-index -> coefficient) at Rvec[b]."""

    def __init__(self, ops):
        self.nops = len(ops)
        monos, idx, mi, cf = {}, [], [], []
        for o, op in enumerate(ops):
            for n, poly in sk._op_table(tuple(sorted(op.items()))).items():
                for mono, c in poly:
                    idx.append(o * NP1 + n)
                    mi.append(monos.setdefault(mono, len(monos)))
                    cf.append(c)
        ex = np.array(list(monos) or [(0, 0, 0)])
        self.deg = int(ex.max())
        self.ex = torch.as_tensor(ex, dtype=torch.long)
        self.idx, self.mi, self.cf = torch.as_tensor(idx, dtype=torch.long), torch.as_tensor(mi, dtype=torch.long), T(cf)

    def __call__(self, Rvec):
        B = Rvec.shape[0]
        pw = [torch.ones_like(Rvec)]                         # integer powers by products (no 0^0 in the gradient)
        for _ in range(self.deg):
            pw.append(pw[-1] * Rvec)
        pw = torch.stack(pw, -1)                             # (B, 3, deg + 1)
        M = pw[:, 0, self.ex[:, 0]] * pw[:, 1, self.ex[:, 1]] * pw[:, 2, self.ex[:, 2]]
        out = torch.zeros(B, self.nops * NP1, dtype=Rvec.dtype)
        if len(self.idx):
            out = out.index_add(1, self.idx, self.cf * M[:, self.mi])
        return out.reshape(B, self.nops, NP1)


class Field:
    """out[b, op] = sum_n h_n[op](Rvec) F_n[radial of op](R)."""

    def __init__(self, radials, ops, rad_index):
        self.rad, self.poly = RadialStack(radials), Poly(ops)
        self.ri = torch.as_tensor(rad_index, dtype=torch.long)

    def __call__(self, R, Rvec):
        return (self.poly(Rvec) * self.rad(R)[:, self.ri]).sum(-1)


def _const_op():
    return {(0, 0, 0): 1.0}


class Integrals:
    """slater_orbitals.pair_integrals for one direction: S, T (site functions of a x site functions of b) and the
    overlaps of a's target images with b's site functions, at Rvec = R_b - R_a."""

    def __init__(self, fa, fb):
        self.ns, self.nb = fa["nsite"], fb["nsite"]
        keys, self.blocks, ops = {}, [], []
        rid = lambda p, q: keys.setdefault((p, q) if p <= q else (q, p), len(keys))
        for la in range(so.LMAX + 1):
            for lb in range(so.LMAX + 1):
                pa, pb = fa["prims"][la], fb["prims"][lb]
                if not pb:
                    continue
                o0 = len(ops)
                for ha in sk.HARMONICS[la]:
                    for hb in sk.HARMONICS[lb]:
                        op = sk._pmulp(sk.SOLID[ha], {k: v * (-1) ** lb for k, v in sk.SOLID[hb].items()})
                        ops.append(op)
                        ops.append(sk._pmulp(op, {k: -0.5 * v for k, v in sk.LAPLACIAN.items()}))
                blk = dict(la=la, lb=lb, o0=o0, cb=T(fb["coef"][lb][:self.nb]))
                if pa:
                    blk["site"] = (torch.as_tensor([[rid(p, q) for q in pb] for p in pa]), T(fa["coef"][la]))
                if "img_prims" in fa and fa["img_prims"][la]:
                    blk["img"] = (torch.as_tensor([[rid(p, q) for q in pb] for p in fa["img_prims"][la]]), T(fa["img_coef"][la]))
                self.blocks.append(blk)
        self.rad = RadialStack([sk.radial_pair(so.primitive_parent(*p), so.primitive_parent(*q), coulomb=False) for p, q in keys])
        self.poly = Poly(ops)
        self.nimg = fa["nfun"] - fa["nsite"]

    def __call__(self, R, Rvec):
        B = R.shape[0]
        F, A = self.rad(R), self.poly(Rvec)
        S = torch.zeros(B, self.ns, self.nb, dtype=R.dtype)
        Tk, Simg = torch.zeros_like(S), torch.zeros(B, self.nimg, self.nb, dtype=R.dtype)
        for blk in self.blocks:
            ma, mb = 2 * blk["la"] + 1, 2 * blk["lb"] + 1
            H = A[:, blk["o0"]:blk["o0"] + 2 * ma * mb].reshape(B, ma, mb, 2, NP1)
            if "site" in blk:
                ri, ca = blk["site"]
                X = torch.einsum("bpqn,bmkun->bpqmku", F[:, ri], H)
                Y = torch.einsum("fmp,bpqmku,gkq->bfgu", ca, X, blk["cb"])
                S = S + Y[:, :self.ns, :, 0]
                Tk = Tk + Y[:, :self.ns, :, 1]
            if "img" in blk:
                ri, ca = blk["img"]
                X = torch.einsum("bpqn,bmkn->bpqmk", F[:, ri], H[:, :, :, 0])
                Simg = Simg + torch.einsum("fmp,bpqmk,gkq->bfg", ca, X, blk["cb"])
        return S, Tk, Simg


class FittedPotential:
    """sum over fitted one-centre products (pairs a <= b, coef[L] (npair, 2L+1, nprim)) of their Coulomb interaction
    with the frozen charge of a neighbour: occupied_density.block and second_order_density.g_electrostatic."""

    def __init__(self, fit, n, frozen, lmax, comps):
        rads, ops, ri, self.coef, self.shape = [], [], [], [], []
        for L in range(lmax + 1):
            prims = fit["prims"][L]
            if not len(prims):
                continue
            r0 = len(rads)
            rads += [sk.radial_pair(so.primitive_parent(*p), frozen) for p in prims]
            for c in comps[L]:
                op = sk.SOLID[c] if L else _const_op()
                for q in range(len(prims)):
                    ops.append(op)
                    ri.append(r0 + q)
            self.coef.append(T(fit["coef"][L]))
            self.shape.append((2 * L + 1, len(prims)))
        self.field = Field(rads, ops, ri)
        E = np.zeros((len(fit["pairs"]), n, n))
        for p, (a, b) in enumerate(fit["pairs"]):
            E[p, a, b] = E[p, b, a] = 1.0
        self.E = T(E)

    def __call__(self, R, Rvec):
        v = self.field(R, Rvec)
        out, o = 0.0, 0
        for c, (m, q) in zip(self.coef, self.shape):
            out = out - torch.einsum("pmq,bmq->bp", c, v[:, o:o + m * q].reshape(-1, m, q))
            o += m * q
        return torch.einsum("bp,pxy->bxy", out, self.E)


class SpeciesT:
    """Constants of one species (from the numpy set-up of the closed-form model)."""

    def __init__(self, cfg, X, sp):
        self.X, self.sp, self.sym, self.q = X, sp, X["sym"], X["q"]
        st = sd.site_matrices(cfg, X)
        self.fit = so.fit_species(cfg, X, NSL)
        self.occ = od.fit_species(cfg, X)
        self.rho2 = so2.fit_species(cfg, X, NSL)
        self.nocc, self.ncore, self.ns = st["nocc"], st["ncore"], st["Phi"].shape[1]
        self.nt, self.nv = self.ns - self.nocc, self.nocc - self.ncore
        Bm = X["sp"]["Bm"]
        self.nm = Bm.shape[1]
        self.index = torch.as_tensor(sp.index, dtype=torch.long)
        self.labels = [str(l) for l in X["sp"]["mode_label"]]
        self.eps, self.Kx, self.vxc = T(st["eps"]), T(st["Kx"]), T(st["vxc"])
        self.Bm, self.lift = T(Bm), T(m4f.lift(X))
        self.K_on = T(X["sp"]["Pi_inv"])
        self.frozen = [(sp.Z, None, None)] + [(-n, k, b) for n, k, b in sp.shells]
        # on-site G: constants of g_block. G_ab = 2 <pp_ab, VB> - 2 <pp_ab, (s UY)^T> - 2 <C_ab, s s^T>
        p1, p2 = gf.mode_density_matrices(st, Bm)
        n, no = self.ns, self.nocc
        p = np.zeros((n, n))
        p[:no, :no] = np.eye(no)
        qm = np.eye(n) - p
        fA = st["Phi"].T @ X["sp"]["fock"] @ st["Phi"]
        PP, C = np.zeros((self.nm, self.nm, n, n)), np.zeros((self.nm, self.nm, n, n))
        for a in range(self.nm):
            for b in range(a, self.nm):
                pp = p2(a, b)
                PP[a, b] = PP[b, a] = pp
                # tr[(pp ss q - p1a ss p1b - p1b ss p1a - p ss pp) fA] = sum_xy ss[x, y] C[x, y]
                C[a, b] = C[b, a] = (qm @ fA @ pp - p1[b] @ fA @ p1[a] - p1[a] @ fA @ p1[b] - pp @ fA @ p).T
        self.PP, self.C = T(PP), T(C)
        self.fsite = T(fA)
        self.ecp = ecp_block.fit(self.sym) if ecp_block.has_ecp(self.sym) else None       # projector functions of the ECP


class PairT:
    """All closed-form pieces of the ordered species pair (A, B) at Rv[b] = R_B - R_A (bohr)."""

    def __init__(self, A, B, with_G=True):
        self.A, self.B, self.with_G = A, B, with_G
        a, b = A.sp, B.sp
        kinds_a, kinds_b = list(a.kind_parent), list(b.kind_parent)
        rads = [sk.radial_pair(A.frozen, B.frozen)]
        rads.append(sk.radial_pair(a.shells, b.shells, coulomb=False) if A.sym <= B.sym else sk.radial_pair(b.shells, a.shells, coulomb=False))
        # centroid and width of the density overlap (m4f_cluster.overlap_centroid): three overlap integrals
        dip = [(n * b_ ** 3 / (8 * np.pi) * wt, k, zeta) for n, _, b_ in a.shells for wt, k, zeta in so.primitive_parent(1, 0, b_)]
        r2 = [(12.0 * n / b_ ** 2, 2, b_) for n, _, b_ in a.shells]
        self.cen = RadialStack([sk.radial_pair(t, b.shells, coulomb=False) for t in (a.shells, dip, r2)])
        ia = {k: len(rads) + i for i, k in enumerate(kinds_a)}
        rads += [sk.radial_pair(a.kind_parent[k], B.frozen) for k in kinds_a]
        ib = {k: len(rads) + i for i, k in enumerate(kinds_b)}
        rads += [sk.radial_pair(A.frozen, b.kind_parent[k]) for k in kinds_b]
        it = {(ka, kb): len(rads) + i for i, (ka, kb) in enumerate(itertools.product(kinds_a, kinds_b))}
        rads += [sk.radial_pair(a.kind_parent[ka], b.kind_parent[kb]) for ka, kb in itertools.product(kinds_a, kinds_b)]
        ops, ri = [_const_op(), _const_op()], [0, 1]
        for l in a.labels:
            ops.append(sk.operator(l, +1)), ri.append(ia[l.split("/")[0]])
        for l in b.labels:
            ops.append(sk.operator(l, -1)), ri.append(ib[l.split("/")[0]])
        for la in a.labels:
            for lb in b.labels:
                ops.append(sk._pmulp(sk.operator(la, +1), sk.operator(lb, -1)))
                ri.append(it[la.split("/")[0], lb.split("/")[0]])
        self.classical = Field(rads, ops, ri)
        self.na_, self.nb_ = len(a.labels), len(b.labels)
        self.integrals = (Integrals(A.fit, B.fit), Integrals(B.fit, A.fit))
        # ECP of the partner between a side's own functions: overlaps with the partner's ECP projector functions
        plain = lambda f: {k: v for k, v in f.items() if k not in ("img_prims", "img_coef")}
        self.ecp_int = [Integrals(plain(X.fit), Y.ecp) if Y.ecp is not None else None for X, Y in ((A, B), (B, A))]
        self.ecp_Minv = [T(Y.ecp["Minv"]) if Y.ecp is not None else None for Y in (B, A)]
        self.occ = (FittedPotential(A.occ, A.nocc, B.frozen, od.LTOP, so2.COMPS), FittedPotential(B.occ, B.nocc, A.frozen, od.LTOP, so2.COMPS))
        if with_G:
            self.gel = (FittedPotential(A.rho2, A.nm, B.frozen, so2.LTOP, so2.COMPS), FittedPotential(B.rho2, B.nm, A.frozen, so2.LTOP, so2.COMPS))

    def __call__(self, Rv):
        A, B = self.A, self.B
        nB = Rv.shape[0]
        R = torch.sqrt((Rv * Rv).sum(-1))
        c = self.classical(R, Rv)
        e, w = c[:, 0], c[:, 1]
        dA, dB = -c[:, 2:2 + self.na_], -c[:, 2 + self.na_:2 + self.na_ + self.nb_]
        Tc = c[:, 2 + self.na_ + self.nb_:].reshape(nB, self.na_, self.nb_)
        des = [torch.zeros(nB, A.nm, dtype=Rv.dtype).index_copy(1, A.index, dA),
               torch.zeros(nB, B.nm, dtype=Rv.dtype).index_copy(1, B.index, dB)]
        Tf = torch.zeros(nB, A.nm, B.nm, dtype=Rv.dtype)
        Tf[:, A.index[:, None], B.index[None, :]] = Tc
        PI = (self.integrals[0](R, Rv), self.integrals[1](R, -Rv))
        sides = (A, B)
        no = (A.nocc, B.nocc)
        ntot = no[0] + no[1]
        sigma = torch.eye(ntot, dtype=Rv.dtype).repeat(nB, 1, 1)
        tau = torch.zeros(nB, A.nt + B.nt, ntot, dtype=Rv.dtype)
        W_O, W_T = torch.zeros_like(sigma), torch.zeros_like(tau)
        oo, to = (0, no[0], ntot), (0, A.nt, A.nt + B.nt)
        o2, G, Ges, keep = [], [], [], []
        Vec = []
        for x in range(2):                         # ECP of the partner in the site basis of x (None without an ECP)
            if self.ecp_int[x] is None:
                Vec.append(None)
            else:
                Q = self.ecp_int[x](R, Rv if x == 0 else -Rv)[0]
                Vec.append(Q @ self.ecp_Minv[x] @ Q.transpose(1, 2))
        for x in range(2):
            y = 1 - x
            Sx, Sy = sides[x], sides[y]
            na, nb = no[x], no[y]
            Sab, Tab, Simg = PI[x]
            Sba, Tba, Simg_b = PI[y]
            sigma[:, oo[x]:oo[x + 1], oo[y]:oo[y + 1]] = Sab[:, :na, :nb]
            tau[:, to[x]:to[x + 1], oo[y]:oo[y + 1]] = Sab[:, na:, :nb]
            # one-centre rows: classical drive lifted to rotations, occupied block, separable exchange
            tv = (des[x] @ Sx.lift.T).reshape(nB, Sx.nt, Sx.nv) / 4.0
            occ = self.occ[x](R, Rv if x == 0 else -Rv)
            keep.append((tv, occ))
            ex = Sab @ Sy.Kx @ Sab[:, :na].transpose(1, 2)
            if Vec[x] is not None:
                ex = ex + Vec[x][:, :, :na]
            W_O[:, oo[x]:oo[x + 1], oo[x]:oo[x + 1]] = occ + ex[:, :na]
            W_T[:, to[x]:to[x + 1], oo[x]:oo[x + 1]] = ex[:, na:]
            W_T[:, to[x]:to[x + 1], oo[x] + Sx.ncore:oo[x + 1]] += tv
            # two-centre rows on the neighbour: kinetic form (occupied), image form (targets)
            W_O[:, oo[y]:oo[y + 1], oo[x]:oo[x + 1]] = (Sy.eps[None, :, None] * Sba[:, :nb, :na] - Tba[:, :nb, :na]
                                                        - Sy.vxc[:nb, :] @ Sba[:, :, :na])
            W_T[:, to[y]:to[y + 1], oo[x]:oo[x + 1]] = Simg_b[:, :, :na]
            o2.append((4.0 * Sab[:, na:, :nb] @ Sab[:, Sx.ncore:na, :nb].transpose(1, 2)).reshape(nB, -1) @ Sx.Bm)
            if self.with_G:
                VB = Sab @ Sy.Kx @ Sab.transpose(1, 2)
                if Vec[x] is not None:
                    VB = VB + Vec[x]
                s_ = Sab[:, :, :nb]
                U = torch.cat([(Sx.eps[None, :, None] * s_[:, :na] - Tab[:, :na, :nb] - Sx.vxc[:na, :] @ s_).transpose(1, 2),
                               Simg[:, :, :nb].transpose(1, 2)], dim=2)
                Y = (Sy.eps[None, None, :] * s_ - Tab[:, :, :nb] - Sab @ Sy.vxc[:, :nb]).transpose(1, 2)
                sUY = s_ @ (U + Y)
                ss = s_ @ s_.transpose(1, 2)
                g = (2 * torch.einsum("abxy,nxy->nab", Sx.PP, VB) - 2 * torch.einsum("abxy,nyx->nab", Sx.PP, sUY)
                     - 2 * torch.einsum("abxy,nxy->nab", Sx.C, ss))
                Ges.append(self.gel[x](R, Rv if x == 0 else -Rv))
                G.append(g + Ges[-1])
        si = torch.linalg.inv(sigma)
        g = (W_T - tau @ si @ W_O) @ si
        # frozen energy beyond electrostatics (frozen_energy.py): exchange of the two frozen densities + the first-order
        # energy of the orthogonalization density, 2 tr[(sigma^-1 - 1) W_O]
        ef1 = 2.0 * torch.einsum("bij,bji->b", si - torch.eye(ntot, dtype=Rv.dtype), W_O)
        Sab0 = PI[0][0]
        efx = 2.0 * torch.einsum("bii->b", (Sab0 @ B.Kx @ Sab0.transpose(1, 2))[:, :A.nocc, :A.nocc])
        efecp = torch.zeros_like(efx)              # the ECP part of efx alone (frozen_terms.py scales only the exchange)
        for x, Sx in enumerate((A, B)):            # the partner's ECP on the frozen density
            if Vec[x] is not None:
                efecp = efecp + 2.0 * torch.einsum("bii->b", Vec[x][:, :Sx.nocc, :Sx.nocc])
        efx = efx + efecp
        dxao = []
        for x, Sx in enumerate(sides):
            M = g[:, to[x]:to[x + 1], oo[x] + Sx.ncore:oo[x + 1]]
            dxao.append((4.0 * M).reshape(nB, -1) @ Sx.Bm - des[x])
        Vcl = [self.one_centre(x, R, *keep[x]) for x in range(2)] if self.with_G else None
        Fc = self.cen(R)
        lam = Fc[:, 1, 1] / Fc[:, 0, 0]
        width = torch.sqrt(((Fc[:, 2, 0] / Fc[:, 0, 0] - (lam * R) ** 2) / 3.0).clamp(min=1e-30))
        return dict(e=e, w=w, des=des, T=Tf, dxao=dxao, o2=o2, G=G if self.with_G else None, Ges=Ges if self.with_G else None,
                    lam=lam, width=width, _R=R, _PI=PI, _Vcl=Vcl, ef1=ef1, efx=efx, efecp=efecp, _WO=W_O, _sigma=sigma, _Vec=Vec)

    def one_centre(self, x, R, tv, occ):
        """Classical potential of the other ion between all site functions of ion x: occupied-occupied from the fitted
        products, target-valence from the lifted classical drive, target-target the site potential (monopole)."""
        Sx, Sy = (self.A, self.B)[x], (self.A, self.B)[1 - x]
        no, nc = Sx.nocc, Sx.ncore
        V = torch.zeros(R.shape[0], Sx.ns, Sx.ns, dtype=R.dtype)
        V[:, :no, :no] = occ
        V[:, no:, nc:no] = tv
        V[:, nc:no, no:] = tv.transpose(1, 2)
        V[:, no:, no:] = (-Sy.q / R)[:, None, None] * torch.eye(Sx.nt, dtype=R.dtype)
        return V

    def static_g(self, R, PI, Vcl, env=None, Vec=(None, None)):
        """Static part of G to all orders in the pair overlap (g_allorder.py): on-site blocks without the first-order
        field term (that is Ges), and the block between the two sites (nm_A, nm_B). env: for each of the two ions, the
        classical one-centre potential of all third sites (ns, ns); it enters the one-centre block, and the
        two-centre block through its expansion on the ket's own site functions (so that a constant shift cancels)."""
        sides = (self.A, self.B)
        nB = R.shape[0]
        ns = [s.ns for s in sides]
        N = ns[0] + ns[1]
        off = (0, ns[0], N)
        S = torch.eye(N, dtype=R.dtype).repeat(nB, 1, 1)
        F = torch.zeros(nB, N, N, dtype=R.dtype)
        F0 = []
        for x in range(2):
            y = 1 - x
            Sx, Sy = sides[x], sides[y]
            a, b = slice(off[x], off[x + 1]), slice(off[y], off[y + 1])
            Sxy, _, Simg_x = PI[x]
            Syx, Tyx, Simg_y = PI[y]
            no, nc, noy = Sx.nocc, Sx.ncore, Sy.nocc
            S[:, a, b] = Sxy
            Vx = Vcl[x] if env is None else Vcl[x] + env[x]
            F0.append(Sx.fsite + Vx)
            F[:, a, a] = F0[-1] + Sxy @ Sy.Kx @ Sxy.transpose(1, 2)
            if Vec[x] is not None:
                F[:, a, a] = F[:, a, a] + Vec[x]
            Fx = torch.cat([Syx[:, :, :no] * Sx.eps[None, None, :],
                            Tyx[:, :, no:] + Simg_x.transpose(1, 2) + (Syx @ Sx.vxc)[:, :, no:]], dim=2)
            Vy = torch.cat([Sy.eps[None, :, None] * Syx[:, :noy] - Tyx[:, :noy] - Sy.vxc[:noy, :] @ Syx, Simg_y], dim=1)
            F[:, b, a] = Fx + Vy if env is None else Fx + Vy + Syx @ env[x]
        occ_i = torch.cat([torch.arange(off[x], off[x] + sides[x].nocc) for x in range(2)])
        tar_i = torch.cat([torch.arange(off[x] + sides[x].nocc, off[x + 1]) for x in range(2)])
        SC, ST = S[:, :, occ_i], S[:, :, tar_i]
        sinv = torch.linalg.inv(SC[:, occ_i])
        Th = ST[:, occ_i].transpose(1, 2) @ sinv                         # T^T S C sinv
        FC, FT = F[:, :, occ_i], F[:, :, tar_i]
        # T^T (1 - S P) X = X[tar] - Th X[occ];   (1 - P S) T = T - C Th^T
        left = lambda X: X[:, tar_i] - Th @ X[:, occ_i]
        FQT = FT - FC @ Th.transpose(1, 2)
        A = left(FQT)
        M = ST[:, tar_i] - Th @ ST[:, occ_i]
        L = sinv @ FC[:, occ_i] @ sinv
        Gam = left(FC) @ sinv
        to, oo = (0, self.A.nt, self.A.nt + self.B.nt), (0, self.A.nocc, self.A.nocc + self.B.nocc)
        on, blocks = [], {}
        for x in range(2):
            Sx = sides[x]
            tx, vx = slice(to[x], to[x + 1]), slice(oo[x] + Sx.ncore, oo[x + 1])
            for y in range(2):
                Sy = sides[y]
                ty, vy = slice(to[y], to[y + 1]), slice(oo[y] + Sy.ncore, oo[y + 1])
                H = (torch.einsum("btu,bij->btiuj", A[:, tx, ty], sinv[:, vx, vy]) - torch.einsum("btu,bij->btiuj", M[:, tx, ty], L[:, vx, vy])
                     - torch.einsum("btj,bui->btiuj", Gam[:, tx, vy], Th[:, ty, vx]) - torch.einsum("btj,bui->btiuj", Th[:, tx, vy], Gam[:, ty, vx]))
                if x == y:                                               # without overlap: free ion + first-order field term
                    f0 = F0[x]
                    no, nc = Sx.nocc, Sx.ncore
                    eye_v, eye_t = torch.eye(Sx.nv, dtype=R.dtype), torch.eye(Sx.nt, dtype=R.dtype)
                    H = H - (torch.einsum("btu,ij->btiuj", f0[:, no:, no:], eye_v) - torch.einsum("tu,bij->btiuj", eye_t, f0[:, nc:no, nc:no]))
                H = 4.0 * H.reshape(nB, Sx.nt * Sx.nv, Sy.nt * Sy.nv)
                blocks[x, y] = Sx.Bm.T @ H @ Sy.Bm
        sym = lambda g: 0.5 * (g + g.transpose(1, 2))
        return [sym(blocks[0, 0]), sym(blocks[1, 1])], 0.5 * (blocks[0, 1] + blocks[1, 0].transpose(1, 2))


class Pieces:
    """The pieces of every pair of a cluster, as tensors of the positions: des, dxao, o2 (n, n, nmax) for the ordered
    pairs (i <- j); G (n, n, nmax, nmax): first-order on-site stiffness of i from j, Ges: its electrostatic part alone, Gao: the
    static on-site G to all orders in the pair overlap (to be added to Ges), Goff (N, N): the same between sites;
    T (N, N); e, w (n, n)."""

    def __init__(self, species_dir, fits_dir, with_G=True, embed=True):
        self.embed = embed       # static G of each pair in the classical field of the other sites
        self.cfg = json.load(open(f"{species_dir}/species.json"))["config"]
        self.fits = json.load(open(f"{fits_dir}/shells.json"))["species"]
        self.species = sk.load(f"{fits_dir}/shells.json")
        self.dirs, self.with_G = (species_dir, fits_dir), with_G
        self.sp, self.pairs = {}, {}

    cluster_g = True

    def static_g_cluster(self, S, held, Venv, off):
        """(N, N) static G with the Hessian formula on the whole cluster (cluster-wide sigma^-1): on-site blocks
        without the first-order field term, and all blocks between sites. S and F of the cluster are assembled from
        the pair integrals; the classical potential of a third site c on a ket of a enters the block between a and b
        through its expansion on a's site functions."""
        n = len(S)
        ns = [s.ns for s in S]
        so_ = np.concatenate([[0], np.cumsum(ns)])
        Ntot = int(so_[-1])
        dt = Venv[0].dtype
        Sm, F = torch.eye(Ntot, dtype=dt), torch.zeros(Ntot, Ntot, dtype=dt)
        sl = [slice(int(so_[i]), int(so_[i + 1])) for i in range(n)]
        F0 = [S[i].fsite + Venv[i] for i in range(n)]
        for i in range(n):
            F[sl[i], sl[i]] = F0[i]
        for (sa, sb), lst, out in held:
            sides = (self.sp[sa], self.sp[sb])
            for k, pr in enumerate(lst):
                for x in range(2):
                    y = 1 - x
                    ix, iy = pr[x], pr[y]
                    Sx, Sy = sides[x], sides[y]
                    Sxy, _, Simg_x = (t[k] for t in out["_PI"][x])
                    Syx, Tyx, Simg_y = (t[k] for t in out["_PI"][y])
                    no, noy = Sx.nocc, Sy.nocc
                    Sm[sl[ix], sl[iy]] = Sxy
                    F[sl[ix], sl[ix]] = F[sl[ix], sl[ix]] + Sxy @ Sy.Kx @ Sxy.T
                    if out["_Vec"][x] is not None:
                        F[sl[ix], sl[ix]] = F[sl[ix], sl[ix]] + out["_Vec"][x][k]
                    Fx = torch.cat([Syx[:, :no] * Sx.eps[None, :], Tyx[:, no:] + Simg_x.T + (Syx @ Sx.vxc)[:, no:]], dim=1)
                    Vy = torch.cat([Sy.eps[:, None] * Syx[:noy] - Tyx[:noy] - Sy.vxc[:noy, :] @ Syx, Simg_y], dim=0)
                    third = Venv[ix] - out["_Vcl"][x][k]
                    F[sl[iy], sl[ix]] = Fx + Vy + Syx @ third
        occ_i = torch.cat([torch.arange(int(so_[i]), int(so_[i]) + S[i].nocc) for i in range(n)])
        tar_i = torch.cat([torch.arange(int(so_[i]) + S[i].nocc, int(so_[i + 1])) for i in range(n)])
        SC, ST = Sm[:, occ_i], Sm[:, tar_i]
        sinv = torch.linalg.inv(SC[occ_i])
        Th = ST[occ_i].T @ sinv
        FC, FT = F[:, occ_i], F[:, tar_i]
        left = lambda X_: X_[tar_i] - Th @ X_[occ_i]
        A = left(FT - FC @ Th.T)
        M = ST[tar_i] - Th @ ST[occ_i]
        L = sinv @ FC[occ_i] @ sinv
        Gam = left(FC) @ sinv
        # first-order energy of the orthogonalization density with the cluster-wide overlap inverse:
        # 2 tr[(sigma^-1 - 1) W_O], W_O = C^T F C - sigma eps
        eps_all = torch.cat([s.eps for s in S])
        W_O = FC[occ_i] - SC[occ_i] * eps_all[None, :]
        self._ef_cluster = 2.0 * ((sinv - torch.eye(len(occ_i), dtype=dt)) * W_O.T).sum()
        to = np.concatenate([[0], np.cumsum([s.nt for s in S])])
        oo = np.concatenate([[0], np.cumsum([s.nocc for s in S])])
        G = torch.zeros(int(off[-1]), int(off[-1]), dtype=dt)
        tsl = [slice(int(to[i]), int(to[i + 1])) for i in range(n)]
        vsl = [slice(int(oo[i]) + S[i].ncore, int(oo[i + 1])) for i in range(n)]
        for x in range(n):
            Sx = S[x]
            for y in range(n):
                Sy = S[y]
                H = (torch.einsum("tu,ij->tiuj", A[tsl[x], tsl[y]], sinv[vsl[x], vsl[y]]) - torch.einsum("tu,ij->tiuj", M[tsl[x], tsl[y]], L[vsl[x], vsl[y]])
                     - torch.einsum("tj,ui->tiuj", Gam[tsl[x], vsl[y]], Th[tsl[y], vsl[x]]) - torch.einsum("tj,ui->tiuj", Th[tsl[x], vsl[y]], Gam[tsl[y], vsl[x]]))
                if x == y:
                    no, nc = Sx.nocc, Sx.ncore
                    H = H - (torch.einsum("tu,ij->tiuj", F0[x][no:, no:], torch.eye(Sx.nv, dtype=dt))
                             - torch.einsum("tu,ij->tiuj", torch.eye(Sx.nt, dtype=dt), F0[x][nc:no, nc:no]))
                G[off[x]:off[x + 1], off[y]:off[y + 1]] = Sx.Bm.T @ (4.0 * H.reshape(Sx.nt * Sx.nv, Sy.nt * Sy.nv)) @ Sy.Bm
        return 0.5 * (G + G.T)

    def side(self, s):
        if s not in self.sp:
            X = pt.load_side(*self.dirs, self.fits, s)
            et.monomer_matrices(self.cfg, X)
            self.sp[s] = SpeciesT(self.cfg, X, self.species[s])
        return self.sp[s]

    def pair(self, a, b):
        if (a, b) not in self.pairs:
            self.pairs[a, b] = PairT(self.side(a), self.side(b), self.with_G)
        return self.pairs[a, b]

    def __call__(self, symbols, X):
        """X (n, 3) in bohr."""
        n = len(symbols)
        S = [self.side(s) for s in symbols]
        nm = [s.nm for s in S]
        off = np.concatenate([[0], np.cumsum(nm)])
        nmax, N = max(nm), int(off[-1])
        z = lambda *shape: torch.zeros(*shape, dtype=X.dtype)
        des, dxao, o2, G, Ges = z(n, n, nmax), z(n, n, nmax), z(n, n, nmax), z(n, n, nmax, nmax), z(n, n, nmax, nmax)
        Tm, e, w, lam, width = z(N, N), z(n, n), z(n, n), z(n, n), z(n, n)
        Gao, Goff = z(n, n, nmax, nmax), z(N, N)
        ef1, efx, efecp = z(n, n), z(n, n), z(n, n)
        groups = {}
        for i, j in itertools.combinations(range(n), 2):
            a, b = (i, j) if (-S[i].q, symbols[i]) <= (-S[j].q, symbols[j]) else (j, i)
            groups.setdefault((symbols[a], symbols[b]), []).append((a, b))
        Venv = [z(s.ns, s.ns) for s in S]
        held = []
        for (sa, sb), lst in groups.items():
            ia, ib = torch.as_tensor([p[0] for p in lst]), torch.as_tensor([p[1] for p in lst])
            out = self.pair(sa, sb)(X[ib] - X[ia])
            if self.with_G:
                held.append(((sa, sb), lst, out))
                for k, (a, b) in enumerate(lst):
                    Venv[a] = Venv[a] + out["_Vcl"][0][k]
                    Venv[b] = Venv[b] + out["_Vcl"][1][k]
            na, nb = self.sp[sa].nm, self.sp[sb].nm
            for k, (a, b) in enumerate(lst):
                des[a, b, :na], des[b, a, :nb] = out["des"][0][k], out["des"][1][k]
                dxao[a, b, :na], dxao[b, a, :nb] = out["dxao"][0][k], out["dxao"][1][k]
                o2[a, b, :na], o2[b, a, :nb] = out["o2"][0][k], out["o2"][1][k]
                if self.with_G:
                    G[a, b, :na, :na], G[b, a, :nb, :nb] = out["G"][0][k], out["G"][1][k]
                    Ges[a, b, :na, :na], Ges[b, a, :nb, :nb] = out["Ges"][0][k], out["Ges"][1][k]
                Tm[off[a]:off[a + 1], off[b]:off[b + 1]] = out["T"][k]
                Tm[off[b]:off[b + 1], off[a]:off[a + 1]] = out["T"][k].T
                e[a, b] = e[b, a] = out["e"][k]
                w[a, b] = w[b, a] = out["w"][k]
                ef1[a, b] = ef1[b, a] = out["ef1"][k]
                efx[a, b] = efx[b, a] = out["efx"][k]
                efecp[a, b] = efecp[b, a] = out["efecp"][k]
                lam[a, b], lam[b, a] = out["lam"][k], 1.0 - out["lam"][k]
                width[a, b] = width[b, a] = out["width"][k]
        for (sa, sb), lst, out in held:
            env = None
            if self.embed and n > 2:
                env = [torch.stack([Venv[a] for a, _ in lst]) - out["_Vcl"][0], torch.stack([Venv[b] for _, b in lst]) - out["_Vcl"][1]]
            g_on, g_ab = self.pairs[sa, sb].static_g(out["_R"], out["_PI"], out["_Vcl"], env, out["_Vec"])
            na, nb = self.sp[sa].nm, self.sp[sb].nm
            for k, (a, b) in enumerate(lst):
                Gao[a, b, :na, :na], Gao[b, a, :nb, :nb] = g_on[0][k], g_on[1][k]
                Goff[off[a]:off[a + 1], off[b]:off[b + 1]] = g_ab[k]
                Goff[off[b]:off[b + 1], off[a]:off[a + 1]] = g_ab[k].T
        self._ef_cluster = None
        Gcl = self.static_g_cluster(S, held, Venv, off) if (self.with_G and self.cluster_g and n > 2) else None
        K_on = torch.block_diag(*[s.K_on for s in S])
        return dict(ef1=ef1, efx=efx, efecp=efecp, ef_cluster=self._ef_cluster, Gcl=Gcl, des=des, dxao=dxao, o2=o2, G=G, Ges=Ges, Gao=Gao, Goff=Goff, T=Tm, e=e, w=w, lam=lam, width=width, off=off, K_on=K_on, nm=nm)

    # ---- environment features (m4f_cluster.channels, centroid_features) ----
    def frozen_potential(self, s, r):
        sp = self.species[s]
        q_in = sp.Z - sum(nn * (1.0 - torch.exp(-b_ * r) * (1.0 + 0.5 * b_ * r)) for nn, _, b_ in sp.shells)
        return -q_in / r

    def centroid_features(self, symbols, X, p):
        """(n, n, 2): Delta_a, Delta_b of the ordered pairs (i <- j)."""
        n = len(symbols)
        eye = torch.eye(n, dtype=torch.bool)
        rc = X[:, None, :] + p["lam"][:, :, None] * (X[None, :, :] - X[:, None, :])            # (i, j, 3)
        d2 = ((rc[:, :, None, :] - X[None, None, :, :]) ** 2).sum(-1)                          # (i, j, c)
        soft = torch.sqrt(d2 + (p["width"] ** 2)[:, :, None] + 1e-30)
        Rij = torch.sqrt(((X[:, None, :] - X[None, :, :]) ** 2).sum(-1) + eye.to(X.dtype))       # 1 on the diagonal (masked)
        Da, Db = torch.zeros(n, n, dtype=X.dtype), torch.zeros(n, n, dtype=X.dtype)
        for c in range(n):
            mask = ~(eye | (torch.arange(n) == c)[:, None] | (torch.arange(n) == c)[None, :])
            vc = self.frozen_potential(symbols[c], soft[:, :, c])
            vs = self.frozen_potential(symbols[c], Rij[:, c])                                   # potential of c at each site
            Da = Da + torch.where(mask, vc - vs[:, None], torch.zeros_like(vc))
            Db = Db + torch.where(mask, vc - vs[None, :], torch.zeros_like(vc))
        return torch.stack([Da, Db], -1)

    def channels(self, X, p):
        from rsfff.ff.cmm import channels as ch
        n = X.shape[0]
        ii, jj = torch.nonzero(~torch.eye(n, dtype=torch.bool), as_tuple=True)
        O = p["w"][ii, jj]
        wt = ch.overlap_switch(O) * O.clamp(min=0.0)
        return ch.channels_from_pairs(n, ii, X[jj] - X[ii], wt, p["e"][ii, jj] * wt)


def energy(p, d_extra=None, with_G=True):
    """Level-4 energy (Hartree) from the pieces: -1/2 d^T (K_on + T + G)^-1 d with d the sum of the pair drives
    (+ d_extra (n, nmax): what the networks add)."""
    n, off = len(p["nm"]), p["off"]
    d = (p["des"] + p["dxao"]).sum(1)
    if d_extra is not None:
        d = d + d_extra
    dv = torch.cat([d[i, :p["nm"][i]] for i in range(n)])
    K = p["K_on"] + p["T"]
    if with_G:
        K = K + torch.block_diag(*[p["G"][i].sum(0)[:p["nm"][i], :p["nm"][i]] for i in range(n)])
    return -0.5 * dv @ torch.linalg.solve(K, dv)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("species_dir")
    ap.add_argument("fits_dir")
    ap.add_argument("--check", nargs="+", help="pieces files: every piece against the numpy code")
    ap.add_argument("--forces", nargs="+", help="pieces files: autograd forces of the level-4 energy against finite differences")
    ap.add_argument("--pieces", nargs="+", help="target files (cluster_targets.py): write pieces files for the networks to --out")
    ap.add_argument("--out", default="runs/pieces_t")
    ap.add_argument("--no-g", action="store_true", help="skip the on-site G (its radial functions are not needed for the drive)")
    ap.add_argument("--no-cluster-g", action="store_true", help="skip the static G of the whole cluster (Gcl)")
    ap.add_argument("--no-embed", action="store_true", help="static G of each pair alone, without the field of the other sites")
    a = ap.parse_args()
    P = Pieces(a.species_dir, a.fits_dir, with_G=not a.no_g, embed=not a.no_embed)
    P.cluster_g = not a.no_cluster_g
    if a.pieces:
        os.makedirs(a.out, exist_ok=True)
        for path in a.pieces:
            name = os.path.basename(path)[:-4]
            if os.path.exists(f"{a.out}/{name}.npz"):
                continue
            z = dict(np.load(path, allow_pickle=True))
            sym = [str(s) for s in z["symbols"]]
            t0 = time.time()
            with torch.no_grad():
                X = T(z["coords"] / BOHR)
                p = P(sym, X)
                cen = P.centroid_features(sym, X, p).numpy()
                C = P.channels(X, p).numpy()
            gk = {} if a.no_g else dict(G_pair=p["G"].numpy(), Ges_pair=p["Ges"].numpy(), Gao_pair=p["Gao"].numpy(), Goff=p["Goff"].numpy())
            if p.get("Gcl") is not None:
                gk["Gcl"] = p["Gcl"].numpy()
                gk["ef_cluster"] = float(p["ef_cluster"])
            gk["ef1_pair"], gk["efx_pair"], gk["efecp_pair"] = p["ef1"].numpy(), p["efx"].numpy(), p["efecp"].numpy()
            np.savez_compressed(f"{a.out}/{name}.npz", **z, des_pair=p["des"].numpy(), T=p["T"].numpy(), dxao_pair=p["dxao"].numpy(),
                                o2_pair=p["o2"].numpy(), **gk, channels=C, w=p["w"].numpy(), e_elst=p["e"].numpy(),
                                cen_a=cen[..., 0], cen_b=cen[..., 1], cen_lambda=p["lam"].numpy(), cen_width=p["width"].numpy())
            n, off = len(sym), z["off"]
            dm = np.concatenate([(p["des"] + p["dxao"]).numpy()[i, :, :off[i + 1] - off[i]].sum(0) for i in range(n)])
            Ki = np.linalg.inv(z["K_on"])
            m = lambda v: float(v @ Ki @ v)
            dx = z["d_pairsum"] - np.concatenate([p["des"].numpy()[i, :, :off[i + 1] - off[i]].sum(0) for i in range(n)])
            print(f"{name:34s} pair-drive error / exchange drive (free-ion metric) {np.sqrt(m(dm - z['d_pairsum']) / max(m(dx), 1e-300)):.3f}  [{time.time() - t0:.1f} s]", flush=True)
        raise SystemExit
    for path in a.check or []:
        import m4f_allorder as ao
        import m4f_cluster as mc
        ao.OCC_BLOCK = "fit"
        z = np.load(path, allow_pickle=True)
        sym = [str(s) for s in z["symbols"]]
        t0 = time.time()
        with torch.no_grad():
            p = P(sym, T(z["coords"] / BOHR))
        t1 = time.time()
        with torch.no_grad():
            p = P(sym, T(z["coords"] / BOHR))
        t2 = time.time()
        sides = {s: P.sp[s].X for s in set(sym)}
        des, Tn, dx, G, o2, dxao = mc.pieces(P.cfg, sides, P.species, sym, z["coords"], z["off"], with_G=True)
        err = lambda x, y: float(np.abs(x.numpy() - y).max())
        print(f"{os.path.basename(path)[:-4]:34s} max abs difference torch - numpy: des {err(p['des'], des):.1e}  T {err(p['T'], Tn):.1e}  "
              f"dxao {err(p['dxao'], dxao):.1e}  o2 {err(p['o2'], o2):.1e}  G {err(p['G'], G):.1e}  e {err(p['e'], z['e_elst']):.1e}  "
              f"w {err(p['w'], z['w']):.1e}   stored dxao {err(p['dxao'], z['dxao_pair']):.1e}   [{t1 - t0:.1f} s first, {t2 - t1:.2f} s again]", flush=True)
    for path in a.forces or []:
        z = np.load(path, allow_pickle=True)
        sym = [str(s) for s in z["symbols"]]
        X = T(z["coords"] / BOHR).requires_grad_(True)
        t0 = time.time()
        E = energy(P(sym, X))
        g, = torch.autograd.grad(E, X)
        t1 = time.time()
        h, num = 1e-4, np.zeros((len(sym), 3))
        with torch.no_grad():
            for i in range(len(sym)):
                for k in range(3):
                    Xp, Xm = X.detach().clone(), X.detach().clone()
                    Xp[i, k] += h
                    Xm[i, k] -= h
                    num[i, k] = float(energy(P(sym, Xp)) - energy(P(sym, Xm))) / (2 * h)
        print(f"{os.path.basename(path)[:-4]:34s} E4 {float(E) * KJ:9.3f} kJ/mol   max |gradient| {np.abs(num).max():.2e}   "
              f"max |autograd - finite difference| {np.abs(g.numpy() - num).max():.1e} Hartree/bohr   net force {np.abs(g.numpy().sum(0)).max():.1e}   "
              f"[{t1 - t0:.2f} s energy + forces]", flush=True)
