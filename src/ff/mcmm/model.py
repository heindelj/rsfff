r"""The molecular cmm cluster model.

    E = sum_f E_frag(R_f) + E_elst + E_Pauli + E_disp + E_pol + E_CT                  (Hartree)

=========  ==========================================================================================================
term       form
=========  ==========================================================================================================
E_frag     the stage-1 bonded model (:class:`rsfff.ff.bonded.BondedModel`): bonded terms + atomic references
E_elst     the permanent q, mu, Theta of the bonded model's response sector (charges: its zero-field solve), with
           Slater penetration (site core charge Z and exponent b; learned per type as log-factors on the shell
           population Z - q and on b), every intermolecular pair, no cutoff
E_Pauli    film's multipolar Slater Pauli kernel: per atom q_P, mu_P, Theta_P and exponent b_P. q_P and b_P are the
           element priors times the fragment head's bounded factor; mu_P and Theta_P come from the fragment latent
           (zero at start); the environment scales atom i's Pauli multipoles by e^{cap(u_i)}
E_disp     Tang-Toennies C6, C6_i = site C6 e^{cap(u_frag) + cap(u_env)}, geometric combination
E_pol      min over the induced moments x of [classical functional + Pauli energy of the polarized density], minus
           the same at x = 0. Classical: the coupled solve (flows on the bonds, atomic dipoles and quadrupoles; each
           molecule's own response block from the bonded model, :mod:`rsfff.ff.mcmm.bridge`), with the response
           confined: alpha c, C c^(5/3), bond compliances sqrt(c_a c_b), log c <= 0 gated by the atom's overlap.
           Pauli of the polarized density: the Pauli multipoles follow the induced electron density,
           P_i(x) = P0_i - kappa_i (q_P,i / n_i) g_i m_ind,i, kappa per type and rank times a bounded environment
           factor; to first order this is a drive on the induced moments (the solve's ``ext_m``).
           No charge moves between molecules, so this is polarization only (ALMO's CT-free POL)
E_CT       the bonded energy at environment-shifted latents minus at the isolated ones: E_bond(z + dz) - E_bond(z),
           dz of edge i->j = A h_i + B h_j (h the environment latents; A, B bias-free, zero at start)
=========  ==========================================================================================================

Every intermolecular term vanishes for a lone molecule, and so does every environment latent (their inputs are
intermolecular overlaps only), so E = E_frag exactly. Intramolecular pairs carry nothing but the bonded terms: in
these three species every intramolecular pair is 1-2 or 1-3.

**Environment latent.** cmm's channels (:func:`rsfff.ff.cmm.channels.channels_from_pairs`) on the overlaps of the
sites' frozen shells, w_ij = O_ij (switched on above 1e-7), signed s_ij = sign(q_i q_j) w_ij with the site charges
at the monomer minima; cmm's FiLM encoder, conditioned on the atom type and the atom's pooled fragment latent.

Units: positions in Angstrom; everything else atomic units.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
from torch import nn

from bb.heads import EdgeGateReadout, LinearDecoder
from bb.o3.cartesian import irrep1_to_vector, irrep2_to_traceless_matrix

from .. import backend as ff_backend
from ..bonded import BondedConfig, BondedModel
from ..bonded.response import response
from ..cmm.channels import CHANNEL_NAMES, channels_from_pairs, overlap_switch
from ..cmm.encoder import Encoder
from ..cmm.kernels import shaped_overlap
from ..multipole import build_polytensor, spherical_to_cartesian_quadrupole
from ..polarization import coupled_response
from ..units import BOHR_ANG
from .bridge import coupled_inputs
from .data import ClusterBatch
from .sites import SiteTable

__all__ = ["ENV_ROWS", "McmmConfig", "McmmModel", "inter_pairs", "load_fragment_model"]

#: the environment readout rows (bounded log-factors, except the confinement rows: see :meth:`McmmModel.confinement`)
ENV_ROWS = ("pauli", "disp", "kappa_q", "kappa_mu", "kappa_theta", "confine_pol", "confine_flow")
_ROW = {n: k for k, n in enumerate(ENV_ROWS)}


@dataclass
class McmmConfig:
    latent: int = 6               # environment latent per atom
    hidden: int = 32
    depth: int = 2
    cap: float = 1.0              # every environment / fragment factor stays inside e^(+-cap)
    env_cutoff: float = 6.0       # Angstrom: the overlap channels' pair list
    freeze_fragment: bool = True  # the stage-1 bonded model's own parameters
    pauli_multipoles: bool = True
    ct: bool = True
    pauli_drive: bool = True      # the Pauli energy of the polarized density, first order: a drive in the solve
    confine: bool = True          # stiffening-only scale of each atom's response (alpha, C, bond compliances)
    confine_start: float = -3.0   # softplus argument at start: log c ~ -0.05 S^w at the start
    kappa_start: float = 0.1      # the Pauli drive's sensitivity per type and rank at start (1 = the exclusion density
                                  # a scaled copy of the electron density: about ten times too strong untrained)
    max_rank: int = 2
    cg_rtol: float = 1e-10
    cg_atol: float = 1e-12
    cg_maxiter: int = 200


def load_fragment_model(path) -> BondedModel:
    """A trained bonded model from its ``model.pt`` (``rsfff.train.bonded``)."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = BondedConfig.from_dict(ck["config"])
    cfg.table_init = ""                          # the state carries the tables
    m = BondedModel(cfg, ck["atom_types"])
    m.load_state_dict(ck["state"])
    return m


def inter_pairs(batch_idx: torch.Tensor, mol_idx: torch.Tensor) -> torch.Tensor:
    """(2, P) every pair i < j of the same frame and different molecules."""
    same = batch_idx[:, None] == batch_idx[None, :]
    other = mol_idx[:, None] != mol_idx[None, :]
    i, j = torch.nonzero(torch.triu(same & other, diagonal=1), as_tuple=True)
    return torch.stack((i, j))


class McmmModel(nn.Module):
    def __init__(self, fragment: BondedModel, sites: SiteTable, config: McmmConfig | None = None):
        super().__init__()
        self.config = cfg = config or McmmConfig()
        self.fragment = fragment
        self.sites = sites
        if cfg.freeze_fragment:
            for p in self.fragment.parameters():
                p.requires_grad_(False)
        L = fragment.config.latent
        T = len(sites.types)
        # fragment heads for the new parameter families (zero rows: the priors at start)
        self.frag_atom = LinearDecoder(L, 3)                      # ln q_P, ln b_P, ln C6
        self.pauli_readout = None
        if cfg.pauli_multipoles:
            self.pauli_readout = EdgeGateReadout(fragment.ece, "1x1o + 1x2e")
            self.pauli_gates = LinearDecoder(L, self.pauli_readout.n_gates)
        # environment
        self.n_ch = len(CHANNEL_NAMES)
        self.register_buffer("chan_scale", torch.ones(self.n_ch, dtype=torch.float64))
        self.encoder = Encoder(self.n_ch, latent=cfg.latent, hidden=cfg.hidden, depth=cfg.depth, cond_dim=T + L)
        self.env_readout = nn.Linear(cfg.latent, len(ENV_ROWS), bias=False)
        nn.init.zeros_(self.env_readout.weight)
        self.confine_bias = nn.Parameter(torch.full((2,), float(cfg.confine_start), dtype=torch.float64))
        self.ln_kappa = nn.Parameter(torch.full((T, 3), math.log(cfg.kappa_start), dtype=torch.float64))
        if cfg.ct:
            self.ct_src = nn.Linear(cfg.latent, L, bias=False)
            self.ct_dst = nn.Linear(cfg.latent, L, bias=False)
            nn.init.zeros_(self.ct_src.weight)
            nn.init.zeros_(self.ct_dst.weight)
        self.double()

    # ---- pieces -------------------------------------------------------------------------------------------------
    def _cap(self, u):
        c = self.config.cap
        return c * torch.tanh(u / c)

    def types(self, cb: ClusterBatch) -> torch.Tensor:
        mb = cb.mol
        return self.sites.type_index(mb.z, mb.charge[mb.mol_idx])

    def raw_channels(self, cb: ClusterBatch, pos: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """(N, 17) cmm channels of the intermolecular shell overlaps."""
        mb, st = cb.mol, self.sites
        pairs = inter_pairs(cb.batch_idx, mb.mol_idx)
        i, j = pairs
        dr = pos[j] - pos[i]
        r = dr.norm(dim=-1)
        keep = r < self.config.env_cutoff
        i, j, dr, r = i[keep], j[keep], dr[keep], r[keep]
        n_el = st.populations()
        S = st.shell_b.shape[1]
        shape = lambda tt: (st.shell_b[tt], torch.nn.functional.pad(st.shell_w[tt][..., None], (0, 3)))
        bi, wi = shape(t[i])
        bj, wj = shape(t[j])
        O = n_el[t[i]] * n_el[t[j]] * shaped_overlap(bi, wi, bj, wj, r / BOHR_ANG) if S else r * 0
        w = overlap_switch(O) * O.clamp(min=0.0)
        s = torch.sign(st.q_site[t[i]] * st.q_site[t[j]]) * w
        a, b = torch.cat([i, j]), torch.cat([j, i])
        return channels_from_pairs(pos.shape[0], a, torch.cat([dr, -dr]), torch.cat([w, w]), torch.cat([s, s]))

    @torch.no_grad()
    def set_statistics(self, cb: ClusterBatch) -> None:
        """Channel scales: the rms of each channel over the atoms that have any environment."""
        X = self.raw_channels(cb, cb.positions, self.types(cb))
        live = (X != 0).any(1)
        if bool(live.any()):
            rms = X[live].pow(2).mean(0).sqrt()
            self.chan_scale.copy_(torch.where(rms > 0, rms, torch.ones_like(rms)))

    def environment(self, cb, pos, t, z_frag):
        """((N, latent) environment latents h, (N, 17) scaled channels X); both exactly zero for an atom with no
        intermolecular overlap."""
        mb = cb.mol
        src = mb.graph.edge_index[0]
        pooled = z_frag.new_zeros(pos.shape[0], z_frag.shape[1]).index_add(0, src, z_frag)
        c = torch.cat([torch.nn.functional.one_hot(t, len(self.sites.types)).to(pos.dtype), pooled], 1)
        X = self.raw_channels(cb, pos, t) / self.chan_scale
        return self.encoder.latents(X, c), X

    def confinement(self, u, X):
        """(N, 2) log c <= 0 for the atomic response (alpha; C takes c^(5/3)) and for the bond flows:
        log c = -cap tanh(softplus(a + u) S^w / cap), S^w the scaled two-body overlap channel, so c = 1 exactly
        without overlap, c only stiffens, and c >= e^-cap."""
        cap = self.config.cap
        a = self.confine_bias + u[:, [_ROW["confine_pol"], _ROW["confine_flow"]]]
        return -cap * torch.tanh(torch.nn.functional.softplus(a) * X[:, :1] / cap)

    # ---- forward ------------------------------------------------------------------------------------------------
    def forward(self, cb: ClusterBatch, positions: torch.Tensor | None = None) -> dict:
        cfg, st, frag = self.config, self.sites, self.fragment
        mb = cb.mol
        pos = mb.positions if positions is None else positions
        N, M, B = pos.shape[0], mb.n_mol, cb.n_frames
        batch_idx = cb.batch_idx
        f2b = cb.frame_of_mol
        t = self.types(cb)
        pool = lambda x, idx: x.new_zeros(B).index_add(0, idx, x)

        # fragments: energy, response parameters, permanent moments (isolated latents)
        ef, z = frag._encode(mb, pos, False)
        e_bond, _ = frag.bonded_energy(mb, pos, z=z)
        e_frag = e_bond + frag.reference_energy(mb)
        rp_b = frag.response_parameters(mb, ef, z)
        sol = response(rp_b, pos / BOHR_ANG, mb.topo.bond_index.t(), mb.mol_idx, mb.topo.bond_frag, M)
        z_core, b_pen = st.penetration(t)
        ci = coupled_inputs(rp_b, sol, mb.topo.bond_index, mb.topo.bond_frag, f2b, z_core, b_pen)
        rp = ci.params

        pairs = inter_pairs(batch_idx, mb.mol_idx)
        i, j = pairs
        dr_au = (pos[j] - pos[i]) / BOHR_ANG
        r_au = dr_au.norm(dim=-1)
        pair_batch = batch_idx[i]
        terms = {}

        # electrostatics at the permanent multipoles
        quad_c = None if rp.quad0 is None else spherical_to_cartesian_quadrupole(rp.quad0)
        m_perm = build_polytensor(ci.q_perm, rp.mu0, quad_c, max_rank=cfg.max_rank)
        m_nuc = build_polytensor(z_core, None, None, max_rank=cfg.max_rank)
        e_elst = ff_backend.slater_elec_pair_energy(pos, pairs, b_pen, None, m_perm, m_nuc, dr_au=dr_au, r_au=r_au)
        terms["elst"] = pool(e_elst, pair_batch)

        # environment latents
        h, X = self.environment(cb, pos, t, z)
        u_raw = self.env_readout(h)
        u_env = self._cap(u_raw)                                                 # (N, len(ENV_ROWS))
        src = mb.graph.edge_index[0]
        z_atom = z.new_zeros(N, z.shape[1]).index_add(0, src, z)
        u_frag = self._cap(self.frag_atom(z_atom))                               # (N, 3): ln q_P, ln b_P, ln C6

        # Pauli
        q_p = st.value("pauli_q", t) * torch.exp(u_frag[:, 0])
        b_p = st.value("pauli_b", t) * torch.exp(u_frag[:, 1])
        mu_p = th_p = None
        if self.pauli_readout is not None:
            y = self.pauli_readout.edge_values(ef, self.pauli_gates(z) / self.pauli_readout.n_cov)
            atom_sum = lambda v: v.new_zeros((N,) + v.shape[1:]).index_add(0, src, v)
            mu_p = st.pauli_dip_scale[t, None] * irrep1_to_vector(atom_sum(y["1o"][:, :, 0]), frag.ece.backend)
            th_p = st.pauli_quad_scale[t, None, None] * irrep2_to_traceless_matrix(atom_sum(y["2e"][:, :, 0]), frag.ece.backend)
        g = torch.exp(u_env[:, _ROW["pauli"]])
        poly_p = g[:, None] * build_polytensor(q_p, mu_p, th_p, max_rank=cfg.max_rank)
        b_pij = (b_p[i] * b_p[j]).sqrt()
        pauli_of = lambda P: ff_backend.slater_pauli_pair_energy(pos, pairs, P[i], P[j], b_pij, dr_au=dr_au, r_au=r_au)
        if cfg.pauli_drive:
            e_pauli, v_pauli = _with_potential(pauli_of, poly_p)                 # v = dE_P / dP_i, (N, K)
        else:
            e_pauli, v_pauli = pauli_of(poly_p), None
        terms["pauli"] = pool(e_pauli, pair_batch)

        # dispersion
        c6 = st.value("c6", t) * torch.exp(u_frag[:, 2] + u_env[:, 1])
        bd = st.value("b_disp", t)
        r_ang = r_au * BOHR_ANG
        e_disp = ff_backend.tt_dispersion(pos, pairs, (c6[i] * c6[j]).sqrt(), (bd[i] * bd[j]).sqrt(), r_ang=r_ang)
        terms["disp"] = pool(e_disp, pair_batch)

        # polarization: min over the induced moments of [classical functional + Pauli energy of the polarized
        # density], minus the same at zero response. The Pauli multipoles follow the induced electron density,
        #   P_i(x) = P0_i - kappa_i (q_P,i / n_i) g_i m_ind,i     (per rank: charge, dipole, quadrupole; kappa per type
        #                                                          and rank times a bounded environment factor),
        # whose first-order Pauli energy is a constant drive ext_m on the induced moments.
        log_c = None
        if cfg.confine:
            log_c = self.confinement(u_raw, X)
            rp = _confined(rp, log_c, ci.bond_index)
        ext_m = None
        if v_pauli is not None:
            kappa = torch.exp(self.ln_kappa[t] + u_env[:, [_ROW["kappa_q"], _ROW["kappa_mu"], _ROW["kappa_theta"]]])
            per_slot = torch.cat([kappa[:, :1], kappa[:, 1:2].expand(-1, 3), kappa[:, 2:].expand(-1, 6)], 1)
            scale = (g * q_p / st.populations()[t])[:, None]
            ext_m = -scale * per_slot[:, : v_pauli.shape[1]] * v_pauli
        gate = pos.new_ones(pairs.shape[1])
        lvl = coupled_response(rp, positions=pos, batch_idx=batch_idx, n_systems=B, bond_index=ci.bond_index,
                               bond_batch=ci.bond_batch, pair_index=pairs, gate=gate, max_rank=cfg.max_rank,
                               rtol=cfg.cg_rtol, atol=cfg.cg_atol, maxiter=cfg.cg_maxiter, ext_m=ext_m,
                               stationary=getattr(self, "_stationary_energy", True))
        e_zero = pool(-0.5 * rp.eta * ci.q_perm * ci.q_perm, batch_idx) + terms["elst"]
        if ext_m is not None:
            e_zero = e_zero + pool((ext_m * m_perm).sum(-1), batch_idx)      # the drive is on the induced part only
        terms["pol"] = lvl.energy - e_zero

        # charge transfer: the bonded energy at environment-shifted latents
        if cfg.ct:
            s_, d_ = mb.graph.edge_index
            dz = self.ct_src(h)[s_] + self.ct_dst(h)[d_]
            e_bond_env, _ = frag.bonded_energy(mb, pos, z=z + dz)
            terms["ct"] = pool(e_bond_env - e_bond, f2b)
        else:
            terms["ct"] = pos.new_zeros(B)

        energy = pool(e_frag, f2b) + sum(terms.values())

        # cluster moments about the coordinate origin, at the converged multipoles
        r = pos / BOHR_ANG
        q, mu = lvl.charges, (lvl.mu if lvl.mu is not None else pos.new_zeros(N, 3))
        dip = pool_v(q[:, None] * r + mu, batch_idx, B)
        m2 = q[:, None, None] * r[:, :, None] * r[:, None, :] + mu[:, :, None] * r[:, None, :] + r[:, :, None] * mu[:, None, :]
        if rp_b.m2 is not None:
            m2 = m2 + rp_b.m2
        if lvl.quad_s is not None and rp.quad0 is not None:
            m2 = m2 + (2.0 / 3.0) * spherical_to_cartesian_quadrupole(lvl.quad_s - rp.quad0)
        sec = pool_v(m2, batch_idx, B)

        return dict(energy=energy, terms=terms, fragment_energy=e_frag, interaction=energy - pool(e_frag, f2b),
                    dipole=dip, second_moment=sec, charges=q, level=lvl, env_latent=h, solution=sol,
                    pauli_drive=ext_m, log_confinement=log_c, solver=(lvl.n_iter, lvl.converged, lvl.pd_fail))

    def energy_forces(self, cb: ClusterBatch, create_graph: bool = False):
        """(energy (B,), forces (N, 3) Hartree / bohr, output)."""
        pos = cb.positions.detach().requires_grad_(True)
        out = self.forward(cb, pos)
        (g,) = torch.autograd.grad(out["energy"].sum(), pos, create_graph=create_graph)
        return out["energy"], -g * BOHR_ANG, out

    def config_dict(self) -> dict:
        return asdict(self.config)


def pool_v(x: torch.Tensor, idx: torch.Tensor, n: int) -> torch.Tensor:
    return x.new_zeros((n,) + x.shape[1:]).index_add(0, idx, x)


def _with_potential(energy_of, P: torch.Tensor):
    """(pair energies, dE/dP (N, K)) of a pair energy that is a function of the per-atom polytensor P; the gradient
    keeps its graph whenever P has one (forces and parameter gradients go through the drive)."""
    with torch.enable_grad():
        live = P.requires_grad
        P_ = P if live else P.detach().requires_grad_(True)
        e = energy_of(P_)
        (v,) = torch.autograd.grad(e.sum(), P_, create_graph=live)
    return (e if live else e.detach()), (v if live else v.detach())


def _confined(rp, log_c, bond_index):
    """The coupled solve's response parameters with the confinement: alpha c_pol, C c_pol^(5/3), the compliance of
    bond (a, b) sqrt(c_flow,a c_flow,b). The permanent multipoles and the zero-response charges are untouched."""
    from dataclasses import replace
    c_pol, ln_flow = torch.exp(log_c[:, 0]), log_c[:, 1]
    kw = {}
    if rp.alpha is not None:
        kw["alpha"] = c_pol[:, None, None] * rp.alpha
    if rp.cquad is not None:
        f = c_pol ** (5.0 / 3.0)
        kw["cquad"] = f * rp.cquad if rp.cquad.dim() == 1 else f[:, None, None] * rp.cquad
    if rp.compliance is not None and rp.compliance.numel():
        kw["compliance"] = rp.compliance * torch.exp(0.5 * (ln_flow[bond_index[0]] + ln_flow[bond_index[1]]))
    return replace(rp, **kw)
