"""Open-shell core for the hierarchy: unrestricted rotation space and non-orthogonal CI (Hartree-Fock).

A state is a determinant of non-orthogonal site orbitals, alpha and beta separately:
    D_s = C_s (C_s^T S C_s)^-1 C_s^T,   C_s(theta) = C0_s + T_s theta_s
USpace gives its energy and gradient in the rotations and minimizes (level F at theta = 0, level 1 at the
minimum). noci() gives Hamiltonian and overlap between any two such determinants (Lowdin pairing), from which
spin-coupled states (open-shell singlet, triplet) and the mixing of diabats follow.
"""
import numpy as np
import scipy.linalg as sla
from pyscf import scf
from scipy.optimize import minimize


class UEngine:
    def __init__(self, mol):
        self.mol = mol
        self.mf = scf.UHF(mol)
        self.S = self.mf.get_ovlp()
        self.h = self.mf.get_hcore()
        self.enn = mol.energy_nuc()
        self.nbuild = 0

    def fock(self, Da, Db):
        vj, vk = self.mf.get_jk(self.mol, np.array([Da, Db]), hermi=1)
        self.nbuild += 1
        J = vj[0] + vj[1]
        Fa, Fb = self.h + J - vk[0], self.h + J - vk[1]
        E = 0.5 * (np.einsum("ij,ji", Da, self.h + Fa) + np.einsum("ij,ji", Db, self.h + Fb)) + self.enn
        return (Fa, Fb), float(E)


class USpace:
    """C0 = (C0a, C0b) occupied orbitals, T = (Ta, Tb) targets, mask = (ma, mb) allowed rotations (nt, nocc)."""

    def __init__(self, eng, C0, T, mask):
        self.eng, self.C0, self.T, self.mask = eng, C0, T, mask
        self.n = [int(m.sum()) for m in mask]

    def orbitals(self, theta=None):
        out = []
        for s in range(2):
            C = self.C0[s]
            if theta is not None and self.n[s]:
                M = np.zeros(self.mask[s].shape)
                M[self.mask[s]] = theta[:self.n[0]] if s == 0 else theta[self.n[0]:]
                C = C + self.T[s] @ M
            out.append(C)
        return out

    def energy_gradient(self, theta=None):
        S = self.eng.S
        Cs = self.orbitals(theta)
        st = []
        for C in Cs:
            sinv = np.linalg.inv(C.T @ S @ C) if C.shape[1] else np.zeros((0, 0))
            st.append((C, sinv, C @ sinv @ C.T))
        F, E = self.eng.fock(st[0][2], st[1][2])
        g = []
        for s in range(2):
            C, sinv, P = st[s]
            FCs = F[s] @ C @ sinv
            g.append((self.T[s].T @ (2.0 * (FCs - S @ P @ FCs)))[self.mask[s]])
        return E, np.concatenate(g), F

    def preconditioner(self):
        """Diagonal estimate 2 (e_t - e_i) of the Hessian from the Fock matrices at theta = 0."""
        _, _, F = self.energy_gradient()
        S = self.eng.S
        d = []
        for s in range(2):
            C, T = self.C0[s], self.T[s]
            ei = np.einsum("mi,mn,ni->i", C, F[s], C) / np.einsum("mi,mn,ni->i", C, S, C) if C.shape[1] else np.zeros(0)
            et = np.einsum("mt,mn,nt->t", T, F[s], T) / np.einsum("mt,mn,nt->t", T, S, T) if T.shape[1] else np.zeros(0)
            d.append(np.clip(2.0 * (et[:, None] - ei[None, :]), 0.3, None)[self.mask[s]])
        return np.concatenate(d)

    def minimize(self, theta0=None, gtol=2e-6, maxiter=600):
        d = np.sqrt(self.preconditioner())
        x0 = np.zeros(sum(self.n)) if theta0 is None else theta0 * d

        def f(y):
            E, g, _ = self.energy_gradient(y / d)
            return E, g / d
        r = minimize(f, x0, jac=True, method="L-BFGS-B", options=dict(gtol=gtol, ftol=1e-15, maxiter=maxiter, maxcor=40))
        return float(r.fun), r.x / d, self.orbitals(r.x / d), float(np.abs(r.jac).max())


def noci(eng, bra, ket, tol=1e-10):
    """<bra|H|ket> and <bra|ket> for determinants given as (C_alpha, C_beta) of non-orthogonal orbitals."""
    S, h, mol = eng.S, eng.h, eng.mol
    cb, ck, sig, spin = [], [], [], []
    phase = 1.0
    for s in range(2):
        B, K = bra[s], ket[s]
        if B.shape[1] == 0:
            continue
        # orthonormalize each set first (does not change the determinants up to their norms, which we divide out)
        B = B @ sla.inv(sla.sqrtm(B.T @ S @ B).real)
        K = K @ sla.inv(sla.sqrtm(K.T @ S @ K).real)
        u, sv, vt = np.linalg.svd(B.T @ S @ K)
        phase *= np.linalg.det(u) * np.linalg.det(vt)
        cb.append(B @ u)
        ck.append(K @ vt.T)
        sig.append(sv)
        spin += [s] * len(sv)
    cb, ck, sig, spin = np.concatenate(cb, axis=1), np.concatenate(ck, axis=1), np.concatenate(sig), np.array(spin)
    n = len(sig)
    ovlp = phase * np.prod(sig)
    zeros = np.nonzero(sig < tol)[0]
    if len(zeros) > 2:
        return 0.0, 0.0
    # reduced overlaps: product of the singular values with one or two left out
    def red(skip):
        return np.prod(np.delete(sig, skip))
    w1 = np.array([red([i]) for i in range(n)]) if len(zeros) <= 1 else np.zeros(n)
    P = np.einsum("mi,ni->imn", ck, cb)                       # P_i = |ket_i><bra_i|
    h1 = np.einsum("i,imn,nm->", w1, P, h)
    vj, vk = eng.mf.get_jk(mol, P, hermi=0)
    eng.nbuild += 1
    Jij = np.einsum("mi,jmn,ni->ij", cb, vj, ck)             # (b_i k_i | b_j k_j)
    Kij = np.einsum("mi,jmn,ni->ij", cb, vk, ck)             # (b_i k_j | b_j k_i)
    same = spin[:, None] == spin[None, :]
    h2 = 0.0
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if len(zeros) and not set(zeros) <= {i, j}:
                continue
            w = red([i, j])
            h2 += 0.5 * w * (Jij[i, j] - (Kij[i, j] if same[i, j] else 0.0))
    return float(phase * (h1 + h2) + eng.enn * ovlp), float(ovlp)


def noci_matrices(eng, dets):
    n = len(dets)
    H, O = np.zeros((n, n)), np.zeros((n, n))
    for i in range(n):
        for j in range(i, n):
            H[i, j], O[i, j] = noci(eng, dets[i], dets[j])
            H[j, i], O[j, i] = H[i, j], O[i, j]
    return H, O
