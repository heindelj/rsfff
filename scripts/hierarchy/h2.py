"""H2: singlet and triplet from two radical sites.

Two singly occupied orbitals phi_A = a + rotations, phi_B = b + rotations (a, b the free-atom 1s), coupled to a
singlet (+) or a triplet (-):

    E(+/-) = [h_AA s_BB + h_BB s_AA +/- 2 s_AB h_AB + (AA|BB) +/- (AB|AB)] / (s_AA s_BB +/- s_AB^2)

Frozen = Heitler-London. Rotations: own response functions (pol), the partner's 1s (bond space), the partner's
response functions. Compared with full CI in the site space and in the full basis, and with the single-determinant
levels (RHF, broken symmetry, spin projection).
"""
import numpy as np
from pyscf import ao2mo, lib, scf
from scipy.optimize import minimize

from hsite import dimer, h_site_functions

BASIS = "aug-cc-pvqz"
mEh = 1e3


class Pair:
    def __init__(self, h, S, eri, enn):
        self.h, self.S, self.eri, self.enn = h, S, eri, enn

    def parts(self, cA, cB):
        h, S, eri = self.h, self.S, self.eri
        JB = np.einsum("pqrs,r,s->pq", eri, cB, cB)
        KB = np.einsum("pqrs,q,s->pr", eri, cB, cB)
        JA = np.einsum("pqrs,r,s->pq", eri, cA, cA)
        KA = np.einsum("pqrs,q,s->pr", eri, cA, cA)
        return dict(hAA=cA @ h @ cA, hBB=cB @ h @ cB, hAB=cA @ h @ cB, sAA=cA @ S @ cA, sBB=cB @ S @ cB,
                    sAB=cA @ S @ cB, J=cA @ JB @ cA, K=cA @ KB @ cA, JA=JA, JB=JB, KA=KA, KB=KB)

    def coupled(self, cA, cB, sig):
        """sig = +1 singlet, -1 triplet, 0 broken-symmetry determinant. Returns E, dE/dcA, dE/dcB."""
        p = self.parts(cA, cB)
        h, S = self.h, self.S
        N = p["hAA"] * p["sBB"] + p["hBB"] * p["sAA"] + 2 * sig * p["sAB"] * p["hAB"] + p["J"] + sig * p["K"]
        D = p["sAA"] * p["sBB"] + sig * p["sAB"] ** 2
        E = N / D

        def grad(c, o, hoo, soo, Jo, Ko):
            dN = (2 * soo * (h @ c) + 2 * hoo * (S @ c) + 2 * sig * (p["hAB"] * (S @ o) + p["sAB"] * (h @ o))
                  + 2 * Jo @ c + 2 * sig * Ko @ c)
            dD = 2 * soo * (S @ c) + 2 * sig * p["sAB"] * (S @ o)
            return (dN - E * dD) / D
        return E + self.enn, grad(cA, cB, p["hBB"], p["sBB"], p["JB"], p["KB"]), \
            grad(cB, cA, p["hAA"], p["sAA"], p["JA"], p["KA"])

    def rhf(self, c):
        Jc = np.einsum("pqrs,r,s->pq", self.eri, c, c)
        s, hc, j = c @ self.S @ c, c @ self.h @ c, c @ Jc @ c
        E = 2 * hc / s + j / s ** 2
        g = 4 * (self.h @ c) / s - 4 * hc * (self.S @ c) / s ** 2 + 4 * (Jc @ c) / s ** 2 - 4 * j * (self.S @ c) / s ** 3
        return E + self.enn, g

    def optimize(self, sig, TA, TB, x0=None):
        n = len(self.h)
        ea, eb = np.eye(n)[0], np.eye(n)[1]

        def unpack(x):
            cA, cB = ea.copy(), eb.copy()
            cA[TA] += x[:len(TA)]
            cB[TB] += x[len(TA):]
            return cA, cB

        def f(x):
            E, gA, gB = self.coupled(*unpack(x), sig)
            return E, np.concatenate([gA[TA], gB[TB]])
        x0 = np.zeros(len(TA) + len(TB)) if x0 is None else x0
        if len(x0) == 0:
            return f(x0)[0], unpack(x0), f(x0)[0], 1.0
        r = minimize(f, x0, jac=True, method="BFGS", options=dict(gtol=1e-8, maxiter=2000))
        # second order from the frozen state (numerical Hessian of the analytic gradient)
        m = len(x0)
        K = np.zeros((m, m))
        d = 1e-4
        for i in range(m):
            e = np.zeros(m)
            e[i] = d
            K[:, i] = (f(e)[1] - f(-e)[1]) / (2 * d)
        K = 0.5 * (K + K.T)
        Ez, gz = f(np.zeros(m))
        kmin = np.linalg.eigvalsh(K).min() if m else 1.0
        E3 = Ez - 0.5 * gz @ np.linalg.solve(K, gz) if m else Ez
        return r.fun, unpack(r.x), E3, kmin


def fci2(h1, kfun, sign, c0):
    """Lowest two-electron state with spatial symmetry sign (+1 singlet, -1 triplet) in an orthonormal basis.
    (H C)_pq = (h C + C h)_pq + sum_rs (pr|qs) C_rs; kfun(C) returns the last term."""
    n = h1.shape[0]
    hd = np.diag(h1)

    def aop(x):
        C = x.reshape(n, n)
        C = 0.5 * (C + sign * C.T)
        y = h1 @ C + C @ h1 + kfun(C)
        return (0.5 * (y + sign * y.T)).ravel()
    diag = (hd[:, None] + hd[None, :]).ravel()
    precond = lambda dx, e, x0: dx / np.where(np.abs(diag - e) < 0.1, 0.1, diag - e)
    c0 = 0.5 * (c0 + sign * c0.T)
    e, _ = lib.davidson(aop, c0.ravel() / np.linalg.norm(c0), precond, tol=1e-11, max_cycle=200, max_space=40, verbose=0)
    return e


def fci_pair(h, S, eri, enn, idx):
    """Singlet and triplet full CI for two electrons in the span of the site functions idx."""
    w, v = np.linalg.eigh(S[np.ix_(idx, idx)])
    keep = w > 1e-8
    X = np.zeros((len(S), keep.sum()))
    X[idx] = v[:, keep] / np.sqrt(w[keep])
    h1 = X.T @ h @ X
    e2 = np.einsum("pqrs,pi,qj,rk,sl->ijkl", eri, X, X, X, X, optimize=True)
    e, c = np.linalg.eigh(h1)
    h1, e2 = c.T @ h1 @ c, np.einsum("pqrs,pi,qj,rk,sl->ijkl", e2, c, c, c, c, optimize=True)
    n = len(e)
    kfun = lambda C: np.einsum("ijkl,jl->ik", e2, C)
    va, vb = c.T @ X.T @ S[:, 0], c.T @ X.T @ S[:, 1]         # a and b in the orthonormal basis
    es = fci2(h1, kfun, 1, np.outer(va, vb))
    return es + enn, fci2(h1, kfun, -1, np.outer(va, vb)) + enn


def run(radial, probes, Rs, log):
    c1s, Xr, labels, _, e1s = h_site_functions(BASIS, radial, probes)
    nx = Xr.shape[1]
    log(f"\nresponse shells per atom {radial}, probes {list(probes)}: {nx} functions per atom")
    log("energies in mEh relative to two H atoms.  S = singlet, T = triplet")
    hdr = ("  R(A) | exact S     T | site-FCI S     T | frz S      T | pol S      T | bond S | pol+bond S | all S      T |"
           " RHF     BS   BS-proj | 2nd order: pol S  all S  all T | lambda")
    log(hdr)
    table = []
    for R in Rs:
        mol, a, b, XA, XB = dimer(R, BASIS, c1s, Xr, 2)
        Phi = np.column_stack([a, b, XA, XB])
        n = Phi.shape[1]
        S = Phi.T @ mol.intor("int1e_ovlp") @ Phi
        h = Phi.T @ (mol.intor("int1e_kin") + mol.intor("int1e_nuc")) @ Phi
        eri = ao2mo.restore(1, ao2mo.kernel(mol, Phi), n)
        enn = mol.energy_nuc()
        ref = 2 * e1s
        P = Pair(h, S, eri, enn)
        iA, iB = list(range(2, 2 + nx)), list(range(2 + nx, 2 + 2 * nx))
        # exact: full CI in the full basis
        mf = scf.RHF(mol).run(conv_tol=1e-11)
        Cmo = mf.mo_coeff
        norb = Cmo.shape[1]
        h1 = Cmo.T @ mf.get_hcore() @ Cmo
        kfun = lambda C: Cmo.T @ mf.get_k(mol, Cmo @ C @ Cmo.T, hermi=0) @ Cmo
        Sao = mf.get_ovlp()
        va, vb = Cmo.T @ Sao @ a, Cmo.T @ Sao @ b            # Heitler-London guess: lowest state of each spin
        ES = fci2(h1, kfun, 1, np.outer(va, vb)) + enn
        ET = fci2(h1, kfun, -1, np.outer(va, vb)) + enn
        Ehf = mf.e_tot
        fS, fT = fci_pair(h, S, eri, enn, list(range(n)))
        mS, mT = fci_pair(h, S, eri, enn, [0, 1])
        out = {}
        for name, TA, TB in (("frz", [], []), ("pol", iA, iB), ("bond", [1], [0]), ("pol+bond", [1] + iA, [0] + iB),
                             ("all", [1] + iA + iB, [0] + iB + iA)):
            for sig, tag in ((1, "S"), (-1, "T")):
                if sig == -1 and name in ("bond", "pol+bond"):
                    continue                                  # the triplet is invariant to a <-> b mixing
                TA_, TB_ = (TA, TB) if sig == 1 else ([t for t in TA if t != 1], [t for t in TB if t != 0])
                E, (cA, cB), E3, kmin = P.optimize(sig, TA_, TB_)
                out[name + tag] = (E, E3, kmin, cA, cB)
        lam = out["bondS"][3][1]
        # determinant levels in the site space
        nall = list(range(n))
        TA, TB = [1] + iA + iB, [0] + iB + iA
        x0 = np.zeros(2 * len(TA))
        Ebs, (cA, cB), _, _ = P.optimize(0, TA, TB, x0)
        r = minimize(lambda c: P.rhf(c), (np.eye(n)[0] + np.eye(n)[1]), jac=True, method="BFGS", options=dict(gtol=1e-8))
        Erhf = r.fun
        Ebs = min(Ebs, Erhf)
        # exact projection of the broken-symmetry orbitals (projection after variation)
        Eproj = P.coupled(cA, cB, 1)[0] if Ebs < Erhf - 1e-9 else Erhf
        f = lambda e: (e - ref) * mEh
        if abs(R - 0.7414) < 1e-6:
            log(f"       full-basis RHF at this R: {f(Ehf):.2f}")
        table.append((R, f(ES), f(ET), f(fS), f(fT), f(mS), f(mT), {k: f(v[0]) for k, v in out.items()}, f(Erhf), f(Ebs)))
        log(f"  {R:4.2f} | {f(ES):8.2f} {f(ET):7.2f} | {f(fS):8.2f} {f(fT):7.2f} | {f(out['frzS'][0]):7.2f} {f(out['frzT'][0]):7.2f} |"
            f" {f(out['polS'][0]):7.2f} {f(out['polT'][0]):7.2f} | {f(out['bondS'][0]):7.2f} | {f(out['pol+bondS'][0]):8.2f}   |"
            f" {f(out['allS'][0]):7.2f} {f(out['allT'][0]):7.2f} | {f(Erhf):7.2f} {f(Ebs):7.2f} {f(Eproj):7.2f} |"
            f" {f(out['polS'][1]):8.2f} {f(out['allS'][1]):8.2f}{'' if out['allS'][2] > 0 else '*'} {f(out['allT'][1]):8.2f} | {lam:.3f}")
        if abs(f(out["bondS"][0]) - f(mS)) > 1e-3 or abs(f(out["frzT"][0]) - f(mT)) > 1e-3:
            log(f"       note: bond-space S {f(out['bondS'][0]):.3f} vs minimal FCI {f(mS):.3f}; frz T {f(out['frzT'][0]):.3f} vs {f(mT):.3f}")
    return table


if __name__ == "__main__":
    out = open("runs/h2.log", "w")

    def log(msg):
        print(msg)
        print(msg, file=out, flush=True)
    Rs = [0.5, 0.6, 0.7414, 0.9, 1.1, 1.4, 1.8, 2.2, 3.0, 4.0]
    REG = ("dipole", "quadrupole", "breathing")
    INT = REG + ("coulomb", "ifield", "igradient")
    log(f"H2 in {BASIS}")
    run({"s": 1, "p": 1, "d": 1}, REG, Rs, log)
    run({"s": 2, "p": 2, "d": 1}, INT, Rs, log)
