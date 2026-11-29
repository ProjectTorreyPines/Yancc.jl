"""Generate reference data for Yancc.jl from the Python/JAX yancc.

Run with an environment where the original yancc (https://github.com/f0uriest/yancc)
is importable, on CPU:

    JAX_PLATFORMS=cpu python generate.py [YANCC_REPO] [NAME ...]

YANCC_REPO (default: the directory containing the imported yancc package) is only
needed for the DSHAPE VMEC and SFINCS files in its tests/data. NAME selects the files
to write (default: all). Writes .npz files next to this script. All state vectors use the Python layout: C order over
(species, speed, pitch, theta, zeta).
"""

import os
import sys

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax
import jax.numpy as jnp
import numpy as np

import yancc
from yancc import Field, LocalMaxwellian, MaxwellSpeedGrid, UniformPitchAngleGrid
from yancc._collisions import (
    EnergyScattering,
    FieldParticleScattering,
    FokkerPlanckLandau,
    PitchAngleScattering,
    RosenbluthPotentials,
)
from yancc._finite_diff import fd2, fdbwd, fdfwd
from yancc._misc import DKEConstraint, DKESources, dke_rhs
from yancc._trajectories import DKE, DKEPitch, DKESpeed, DKETheta, DKEZeta
from yancc.solve import _make_dke_solution
from yancc.species import (
    Deuterium,
    Electron,
    GlobalMaxwellian,
    Hydrogen,
    Species,
    _coulomb_logarithm,
    _gamma_ab,
    _nuD_ab,
    _nupar_ab,
)

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = (
    sys.argv[1]
    if len(sys.argv) > 1 and os.path.isdir(sys.argv[1])
    else os.path.dirname(os.path.dirname(os.path.abspath(yancc.__file__)))
)
ONLY = [a for a in sys.argv[1:] if not os.path.isdir(a)]
Carbon = Species(12, 6)
Helium = Species(4, 2)
A = lambda x: np.asarray(x, dtype=np.float64)


def save(name, data):
    path = os.path.join(HERE, name + ".npz")
    # zero-length arrays (e.g. no background species) are left out
    data = {k: np.asarray(v) for k, v in data.items() if np.asarray(v).size > 0}
    np.savez_compressed(path, **data)
    print(f"{name}.npz: {len(data)} arrays, {os.path.getsize(path) / 1e3:.0f} kB")


def test_vector(n):
    """Deterministic state vector, a closed form of the flat (Python) index."""
    i = np.arange(n, dtype=np.float64)
    return np.sin(0.37 * i + 0.2) * (1 + 0.3 * np.cos(0.0171 * i))


def species_data(species, prefix=""):
    return {
        prefix + "mass": A([s.species.mass for s in species]),
        prefix + "charge": A([s.species.charge for s in species]),
        prefix + "temperature": A([s.temperature for s in species]),
        prefix + "density": A([s.density for s in species]),
        prefix + "dTdrho": A([s.dTdrho for s in species]),
        prefix + "dndrho": A([s.dndrho for s in species]),
    }


def field_data(field):
    keys = [
        "rho", "B_sup_t", "B_sup_z", "B_sub_t", "B_sub_z", "Bmag", "sqrtg", "dBdt",
        "dBdz", "bdotgradB", "BxgradrhodotgradB", "Bmag_fsa", "B2mag_fsa", "Psi",
        "iota", "R_major", "a_minor", "B0", "I", "G", "psi_rho", "psi_r",
    ]
    out = {"field_" + k: A(getattr(field, k)) for k in keys}
    out["field_NFP"] = np.asarray(int(field.NFP))
    return out


# ---------------------------------------------------------------------------- grids
def grids():
    d = {}
    for nx in (3, 5, 6, 8):
        g = MaxwellSpeedGrid(nx)
        for k in ("x", "wx", "xvander", "Dx_pseudospectral", "D2x_pseudospectral"):
            d[f"speed{nx}_{k}"] = A(getattr(g, k))
        d[f"speed{nx}_gauge_idx"] = np.asarray(g.gauge_idx)
    for na in (9, 15, 16):
        g = UniformPitchAngleGrid(na)
        for k in ("alpha", "xi", "wxi"):
            d[f"pitch{na}_{k}"] = A(getattr(g, k))
    h = 0.3
    for n in (5, 7, 9, 16):
        f1 = jnp.ones(n)
        for bc in ("periodic", "symmetric"):
            for p in ("4d", "2d", "4z", "2z"):
                d[f"fdfwd_{p}_{bc}_{n}"] = A(jax.jacfwd(fdfwd)(f1, p, h=h, bc=bc))
                d[f"fdbwd_{p}_{bc}_{n}"] = A(jax.jacfwd(fdbwd)(f1, p, h=h, bc=bc))
            for p in (2, 4):
                d[f"fd2_{p}_{bc}_{n}"] = A(jax.jacfwd(fd2)(f1, p, h=h, bc=bc))
    d["fd_h"] = np.asarray(h)
    save("grids", d)


# -------------------------------------------------------------------------- species
def species_golden():
    sp = [
        LocalMaxwellian(Electron, 2.0e3, 5e19, -3.1e3, -4e19),
        LocalMaxwellian(Deuterium, 1.5e3, 4.4e19, -2.2e3, -3.5e19),
        LocalMaxwellian(Carbon, 1.4e3, 1e18, -2.0e3, -0.8e18),
    ]
    x = MaxwellSpeedGrid(5).x
    n = len(sp)
    d = species_data(sp)
    d["x"] = A(x)
    d["v_thermal"] = A([s.v_thermal for s in sp])
    d["F"] = A([s(x * s.v_thermal) for s in sp])
    d["lnlambda"] = A([[_coulomb_logarithm(a, b) for b in sp] for a in sp])
    for tag, ll in (("", None), ("_ll17", 17.0)):
        d["gamma" + tag] = A([[_gamma_ab(a, b, ll) for b in sp] for a in sp])
        d["nuD" + tag] = A(
            [[_nuD_ab(a, b, x * a.v_thermal, ll) for b in sp] for a in sp]
        )
        d["nupar" + tag] = A(
            [[_nupar_ab(a, b, x * a.v_thermal, ll) for b in sp] for a in sp]
        )
    assert d["nuD"].shape == (n, n, 5)
    save("species", d)


# ----------------------------------------------------------------------- collisions
def dummy_field():
    one = np.ones((1, 1))
    return Field(0.5, one, one, one, one, one, one, 1.0, 1.0, 10.0, 1.0)


def collisions():
    field = dummy_field()
    d = {}
    cases = {
        # tag: (species, background, nx, na, nL, coulomb_log)
        "a": (
            [
                LocalMaxwellian(Hydrogen, 4.95e4, 4.7e19, -6.6e4, -2.5e19),
                LocalMaxwellian(Electron, 1.5e4, 4.7e19, -2.0e4, -2.5e19),
            ],
            [LocalMaxwellian(Carbon, 3.0e4, 5e17, 0.0, 0.0)],
            3, 9, 8, None,
        ),
        "b": (
            [
                LocalMaxwellian(Deuterium, 2.0e3, 4.0e19, -1e3, -1e19),
                LocalMaxwellian(Carbon, 1.8e3, 1.0e18, -1e3, -1e18),
                LocalMaxwellian(Electron, 2.5e3, 4.6e19, -1e3, -1e19),
            ],
            [],
            6, 11, 8, 17.0,
        ),
        # more Legendre modes than pitch nodes: minimum norm pitch projection
        "c": (
            [LocalMaxwellian(Deuterium, 2.0e3, 4.0e19, -1e3, -1e19)],
            [],
            3, 7, 8, 17.0,
        ),
    }
    for tag, (sp, bg, nx, na, nL, ll) in cases.items():
        sg, pg = MaxwellSpeedGrid(nx), UniformPitchAngleGrid(na)
        pot = RosenbluthPotentials(sg, sp, nL=nL)
        CL = PitchAngleScattering(field, pg, sg, sp, bg, 4, False, coulomb_log=ll)
        CE = EnergyScattering(field, pg, sg, sp, bg, False, coulomb_log=ll)
        CF = FieldParticleScattering(field, pg, sg, sp, pot, False, coulomb_log=ll)
        C = FokkerPlanckLandau(field, pg, sg, sp, bg, pot, 4, False, coulomb_log=ll)
        p = f"{tag}_"
        d.update(species_data(sp, p))
        d.update(species_data(bg, p + "bg_"))
        d[p + "params"] = A([nx, na, nL, -1.0 if ll is None else ll])
        d[p + "ddGxlk"], d[p + "dHxlk"], d[p + "Hxlk"] = (
            A(pot.ddGxlk), A(pot.dHxlk), A(pot.Hxlk),
        )
        d[p + "Txi"], d[p + "Txi_inv"] = A(CF.Txi), A(CF.Txi_inv)
        d[p + "CL_D"], d[p + "CL_nus"] = A(CL._D), A(CL.nus)
        d[p + "CE_M"] = A(CE._M)
        d[p + "CF_C"], d[p + "CF_GHhat"] = A(CF.C), A(CF._GHhat)
        d[p + "exchange"] = A(C._exchange)
        if tag != "b":
            d[p + "block"] = A(C._velocity_block()[0])
    save("collisions", d)


# ------------------------------------------------------------------ full DKE cases
def dense_solve(Aop, B, C, rhs):
    n = rhs.size
    Amat = np.asarray(jax.jacfwd(Aop.mv)(jnp.zeros(n)))
    m = B.shape[1]
    K = np.block([[Amat, B], [C, np.zeros((m, m))]])
    y = np.linalg.solve(K, np.concatenate([rhs, np.zeros(m)]))
    res = np.linalg.norm(K @ y - np.concatenate([rhs, np.zeros(m)]))
    print(f"   dense solve N={n}: cond={np.linalg.cond(K):.2e} residual={res:.2e}")
    return y


OUTPUTS = [
    "<particle_flux>", "<heat_flux>", "<momentum_flux>", "<V||B>", "<J||B>", "J_rho",
    "particle_source", "heat_source",
]
KEY = {
    "<particle_flux>": "particle_flux", "<heat_flux>": "heat_flux",
    "<momentum_flux>": "momentum_flux", "<V||B>": "VparB", "<J||B>": "JparB",
    "J_rho": "J_rho", "particle_source": "particle_source",
    "heat_source": "heat_source",
}


def dke_case(field, sp, bg, nx, na, nL, ll, Erho, EparB, full=True, p1="4d"):
    sg, pg = MaxwellSpeedGrid(nx), UniformPitchAngleGrid(na)
    pot = RosenbluthPotentials(sg, sp, nL=nL)
    shape = (len(sp), nx, na, field.ntheta, field.nzeta)
    n = int(np.prod(shape))
    v = jnp.asarray(test_vector(n))
    args = (field, pg, sg, sp, Erho)
    ops = {
        "opx": DKESpeed(*args, False),
        "opa": DKEPitch(*args, p1, 4, False),
        "opt": DKETheta(*args, p1, 4, False),
        "opz": DKEZeta(*args, p1, 4, False),
        "dke": DKE(*args, bg, pot, p1, 4, False, None, ll),
    }
    d = {"params": A([nx, na, nL, -1.0 if ll is None else ll, Erho, EparB])}
    d.update(species_data(sp))
    d.update(species_data(bg, "bg_"))
    d.update(field_data(field))
    for k, op in ops.items():
        d["mv_" + k] = A(op.mv(v))
    Cop = ops["dke"]._C
    d["mv_CL"], d["mv_CE"], d["mv_CF"] = A(Cop.CL.mv(v)), A(Cop.CE.mv(v)), A(Cop.CF.mv(v))
    d["mv_C"] = A(Cop.mv(v))
    B = np.asarray(DKESources(field, pg, sg, sp).matrix)
    C = np.asarray(DKEConstraint(field, pg, sg, sp, True).matrix)
    rhs = np.asarray(dke_rhs(field, pg, sg, sp, Erho, EparB))
    if full:
        d["B"], d["C"] = B, C
    d["rhs"] = rhs
    y = dense_solve(ops["dke"], B, C, rhs)
    sol = _make_dke_solution(
        jnp.asarray(y), jnp.asarray(rhs), field, pg, sg, sp,
        jnp.asarray(Erho), jnp.asarray(EparB), bg,
    )
    if full:
        d["f1"] = y[:n]
    for q in OUTPUTS:
        d[KEY[q]] = A(sol.get(q))
    return d


def stellarator_field(nt=5, nz=5, NFP=5):
    theta = np.linspace(0, 2 * np.pi, nt, endpoint=False)[:, None]
    zeta = np.linspace(0, 2 * np.pi / NFP, nz, endpoint=False)[None, :]
    Bmag = (
        2.50302 + 0.25660 * np.cos(NFP * zeta)
        - 0.11118 * np.cos(theta - NFP * zeta) - 0.05205 * np.cos(theta)
    )
    return Field.from_boozer(
        rho=0.5, Bmag=Bmag, I=0.0, G=14.4, iota=-0.88356, Psi=-2.0004,
        R_major=5.4832, a_minor=0.5211, NFP=NFP,
    )


def circular_tokamak_field(nt, eps, R0=1.7, q=2.0, B0=2.0, rho=0.5):
    a = eps * R0 / rho
    theta = np.linspace(0, 2 * np.pi, nt, endpoint=False)
    Bmag = (B0 / (1 + eps * np.cos(theta)))[:, None]
    return Field.from_boozer(
        rho=rho, Bmag=Bmag, I=0.0, G=B0 * R0, iota=1 / q,
        Psi=np.pi * a**2 * B0, R_major=R0, a_minor=a, NFP=1,
    )


def dke3d():
    field = stellarator_field()
    mk = lambda s, T0: GlobalMaxwellian(
        s, lambda x: T0 * (1 - x**2), lambda x: 5e19 * (1 - x**4)
    ).localize(0.5)
    sp = [mk(Hydrogen, 6.60e4), mk(Electron, 2.00e4)]
    print("dke3d Erho=0")
    save("dke3d", dke_case(field, sp, [], 3, 9, 8, None, 0.0, 0.0))
    print("dke3d Erho=2000")
    save("dke3d_er", dke_case(field, sp, [], 3, 9, 8, None, 2.0e3, 0.0, full=False))


def tokamak():
    field = circular_tokamak_field(9, 0.3)
    mk = lambda s, T, n: LocalMaxwellian.from_scale_lengths(s, T, n, 3.0, 1.0)
    sp = [mk(Deuterium, 2.0e3, 3.6e19), mk(Carbon, 1.9e3, 1.5e18), mk(Electron, 2.2e3, 4.7e19)]
    bg = [mk(Helium, 2.0e3, 1.0e18)]
    print("tokamak")
    save("tokamak", dke_case(field, sp, bg, 4, 11, 8, 17.0, 0.0, 0.0))
    print("tokamak Erho, EparB")
    save("tokamak_er", dke_case(field, sp, bg, 4, 11, 8, 17.0, 300.0, 0.05, full=False))
    print("tokamak, centred stencil")
    save("tokamak_4z", dke_case(field, sp, bg, 4, 11, 8, 17.0, 300.0, 0.05, full=False, p1="4z"))


def dshape():
    wout = os.path.join(REPO, "tests", "data", "wout_DSHAPE.nc")
    d = {}
    for rho in (0.5, 0.8):
        f = Field.from_vmec(wout, rho, 15, 1)
        for k, v in field_data(f).items():
            d[f"rho{rho}_{k}"] = v
    # configuration of yancc's test_solve_dke_tokamak_axisymmetric, solved densely
    field = Field.from_vmec(wout, 0.5, 15, 1)
    sp = [
        LocalMaxwellian(
            Hydrogen, 0.8e3, 1.5e20, -2e3 * field.a_minor, -0.4e20 * field.a_minor
        )
    ]
    print("dshape")
    c = dke_case(field, sp, [], 5, 31, 8, 17.0, 0.0, 0.0, full=False)
    for k in ("params", "mass", "charge", "temperature", "density", "dTdrho", "dndrho"):
        d["axi_" + k] = c[k]
    for q in OUTPUTS:
        d["axi_" + KEY[q]] = c[KEY[q]]
    save("dshape", d)


# ------------------------------------------------- iterative solves at working size
def solve_case(field, sp, nx, na, Erho, ll, p1, rtol=1e-10, **kw):
    sol, info = yancc.solve_dke(
        field, UniformPitchAngleGrid(na), MaxwellSpeedGrid(nx), sp, Erho,
        coulomb_log=ll, rtol=rtol, p1=p1, **kw,
    )
    print(f"   N={len(sp) * nx * na * field.ntheta}: nmv={int(info['nmv'])} "
          f"res={float(info['res']):.1e} ok={bool(info['success'])}")
    assert bool(info["success"])
    d = {"params": A([nx, na, 8, ll, Erho, 0.0])}
    d.update(species_data(sp))
    d.update(field_data(field))
    for q in OUTPUTS:
        d[KEY[q]] = A(sol.get(q))
    return d


def production():
    """Circular tokamak, D + C + e, at a resolution used in practice."""
    eps, nustar, T, ll, zeff = 0.3, 1e-2, 2.0e3, 17.0, 2.0
    field = circular_tokamak_field(41, eps)
    # Sauter nu*_e = 6.921e-18 q R ne Zeff lnL / (Te^2 eps^1.5)
    ne = nustar * T**2 * eps**1.5 / (6.921e-18 * 2.0 * 1.7 * zeff * ll)
    nC = ne * (zeff - 1) / 30.0
    mk = lambda s, n: LocalMaxwellian.from_scale_lengths(s, T, n, 3.0, 1.0)
    sp = [mk(Deuterium, ne - 6 * nC), mk(Carbon, nC), mk(Electron, ne)]
    print("production")
    save("production", solve_case(field, sp, 6, 65, 0.0, ll, "4d"))


def sfincs_dshape():
    """DSHAPE tokamak radial scan of yancc's test_solve_dke_dshape_2species.

    SFINCS results (ntheta=71, nxi=160, nx=24) from the yancc repository, converted
    to the SI outputs of yancc; yancc solutions at two radii.
    """
    import interpax

    path = os.path.join(
        REPO, "tests", "data",
        "20260528-01-013_tokamak_radialScan_ntheta71_nxi160_nx24_tol1e-6_results.txt",
    )
    raw = np.loadtxt(path, delimiter="\t", skiprows=1)
    with open(path) as fh:
        head = [h.strip() for h in fh.readline().split("\t")]
    sf = {h: c for h, c in zip(head, raw.T)}
    rho, idx = np.unique(sf["rN"], return_index=True)
    spline = lambda k, scale: interpax.CubicSpline(sf["rN"][idx], scale * sf[k][idx])
    electrons = GlobalMaxwellian(Electron, spline("THats_electron", 1e3), spline("nHats_electron", 1e20))
    ions = GlobalMaxwellian(Hydrogen, spline("THats_ion", 1e3), spline("nHats_ion", 1e20))
    wout = os.path.join(REPO, "tests", "data", "wout_DSHAPE.nc")

    # SFINCS normalization: Rbar = 1 m, Bbar = 1 T, nbar = 1e20 m^-3, Tbar = 1 keV, mbar = m_p
    nbar, mbar = 1e20, 1.67262192595e-27
    vbar = np.sqrt(2 * 1e3 * 1.602176634e-19 / mbar)
    d = {"rho": A(rho)}
    print("sfincs_dshape")
    for ir, r in enumerate(rho):
        field = Field.from_vmec(wout, r, 71, 1)
        sp = [electrons.localize(r), ions.localize(r)]
        Erho = float(sf["Er"][ir] * 1000 * field.a_minor)
        c = {"Erho": A(Erho)}
        c.update(species_data(sp))
        c.update(field_data(field))
        # fluxes of rho = r/a from the fluxes of rHat [m]
        both = lambda k: np.array([sf[k + "_electron"][ir], sf[k + "_ion"][ir]])
        c["sfincs_particle_flux"] = both("particleFlux_vm_rHat") * nbar * vbar / field.a_minor
        c["sfincs_heat_flux"] = both("heatFlux_vm_rHat") * nbar * vbar**3 * mbar / field.a_minor
        c["sfincs_VparB"] = both("FSABFlow") * vbar * nbar / A([s.density for s in sp])
        c["sfincs_JparB"] = A(sf["FSABjHat"][ir] * 1.602176634e-19 * nbar * vbar)
        if ir in (15, 17):
            y = solve_case(field, sp, 12, 81, Erho, 17.0, "4d", rtol=1e-9)
            for q in OUTPUTS:
                c["yancc_" + KEY[q]] = y[KEY[q]]
        for k, v in c.items():
            d[f"ir{ir}_{k}"] = v
    save("sfincs_dshape", d)

# ------------------------------------------------------------- monoenergetic (MDKE)
def mdke_case(field, na, erhohat, nuhat, p1="4d", p2=4):
    from yancc._collisions import MDKEPitchAngleScattering
    from yancc._misc import mdke_rhs
    from yancc._trajectories import MDKE, MDKEPitch, MDKETheta, MDKEZeta
    from yancc.solution import MDKESolution

    pg = UniformPitchAngleGrid(na)
    n = na * field.ntheta * field.nzeta
    x = jnp.asarray(test_vector(n))
    d = field_data(field)
    d["params"] = A([na, erhohat, nuhat, p2])
    for name, cls in (("opa", MDKEPitch), ("opt", MDKETheta), ("opz", MDKEZeta)):
        d[name + "_x"] = A(cls(field, pg, erhohat, p1, p2).mv(x))
    d["opp_x"] = A(MDKEPitchAngleScattering(field, pg, nuhat, p1, p2).mv(x))
    d["A0_x"] = A(MDKE(field, pg, erhohat, nuhat, p1, p2, gauge=False).mv(x))
    Aop = MDKE(field, pg, erhohat, nuhat, p1, p2, gauge=True)
    d["A_x"] = A(Aop.mv(x))
    d["diagonal"] = A(Aop.diagonal())
    d["abs_row_sum"] = A(Aop.abs_row_sum())
    # line blocks, lines ordered with the first remaining Julia axis fastest
    for axis, axorder in (("a", "zta"), ("t", "zat"), ("z", "taz")):
        d["blocks_" + axis] = A(Aop.block_diagonal("dense", None, axorder))
    rhs = mdke_rhs(field, pg)
    d["rhs"] = A(rhs)
    Amat = np.asarray(jax.jacfwd(Aop.mv)(jnp.zeros(n)))
    f1 = np.linalg.solve(Amat, np.asarray(rhs[:, 0]))
    f2 = np.linalg.solve(Amat, np.asarray(rhs[:, 2]))
    print(f"   mdke dense solve N={n}: cond={np.linalg.cond(Amat):.2e}")
    sol = MDKESolution(jnp.array([f1, f1, f2]), rhs.T, field, pg, nuhat, erhohat)
    d["f1"], d["f2"] = A(f1), A(f2)
    d["Dij"] = A(sol.get("Dij"))
    d["Dij_DKES"] = A(sol.get("Dij_DKES"))
    return d


def mdke():
    field = stellarator_field(nt=5, nz=7)
    # E x B speed about a third of the streaming speed
    erhohat = 0.3 * float(
        np.max(np.abs(field.B_sup_t / field.Bmag))
        / np.max(np.abs(field.B_sub_z / field.B2mag_fsa / field.sqrtg))
    )
    print("mdke")
    save("mdke", mdke_case(field, 9, 0.0, 1e-2))
    save("mdke_er", mdke_case(field, 9, erhohat, 1e-3))
    save("mdke_2d", mdke_case(field, 9, erhohat, 1e-1, p1="2d", p2=2))
    save("mdke_tok", mdke_case(circular_tokamak_field(9, 0.2), 11, 0.0, 1e-2))


def resample():
    keys = ["B_sup_t", "B_sup_z", "B_sub_t", "B_sub_z", "sqrtg", "Bmag", "dBdt", "dBdz"]
    f0 = stellarator_field(nt=5, nz=7)
    d = field_data(f0)
    for nt, nz in ((6, 8), (9, 13), (5, 5), (4, 6), (5, 7)):
        f1 = f0.resample(nt, nz)
        for k in keys + ["bdotgradB", "BxgradrhodotgradB", "Bmag_fsa", "B2mag_fsa"]:
            d[f"r{nt}x{nz}_{k}"] = A(getattr(f1, k))
    # from an even grid
    fe = f0.resample(6, 8)
    for nt, nz in ((5, 7), (4, 4), (9, 12), (3, 5)):
        f1 = fe.resample(nt, nz)
        for k in keys:
            d[f"e{nt}x{nz}_{k}"] = A(getattr(f1, k))
    save("resample", d)

# ------------------------------------------------------------------------- Krylov
def krylov():
    import lineax as lx
    from yancc._krylov import gcrotmk

    n = 80
    i = np.arange(n * n, dtype=np.float64)
    Bm = (np.sin(0.61 * i + 0.3) * np.cos(0.0123 * i)).reshape(n, n)
    Amat = 2 * np.eye(n) + 2.5 * Bm / np.sqrt(n) + np.diag(np.linspace(0, 6, n))
    b = test_vector(n)
    Mmat = np.diag(1 / np.diag(Amat))
    w = 1 + 0.9 * np.sin(0.4 * np.arange(n)) ** 2
    floor = 1e-6 * (1 + np.cos(0.3 * np.arange(n)) ** 2)
    d = {"A": Amat, "b": b, "M": Mmat, "w": w, "floor": floor}
    Aop = lx.MatrixLinearOperator(jnp.asarray(Amat))
    Mop = lx.MatrixLinearOperator(jnp.asarray(Mmat))
    cases = {
        "plain": dict(m=6, k=3, rtol=1e-10, maxiter=60),
        "nostab": dict(m=6, k=3, rtol=1e-10, maxiter=60, stabilize_every=0),
        "prec": dict(m=5, k=2, rtol=1e-11, maxiter=60, MR=Mop),
        "linear": dict(m=5, k=2, rtol=1e-11, maxiter=60, MR=Mop, flexible=False),
        "weights": dict(m=6, k=3, rtol=1e-9, maxiter=60, MR=Mop, weights=jnp.asarray(w)),
        "floor": dict(m=6, k=3, rtol=1e-9, maxiter=60, residual_floor=jnp.asarray(floor)),
        "long": dict(m=40, k=4, rtol=1e-12, maxiter=5),
    }
    out = {}
    for name, kw in cases.items():
        x, j, nmv, res, ok, C, U = gcrotmk(Aop, jnp.asarray(b), **kw)
        out[name] = (x, C, U)
        true = np.linalg.norm(Amat @ np.asarray(x) - b) / np.linalg.norm(b)
        print(f"   gcrot {name}: outer={int(j)} nmv={int(nmv)} res={float(res):.2e} true={true:.2e} ok={bool(ok)}")
        d[name + "_x"], d[name + "_info"] = A(x), A([j, nmv, res, ok])
        d[name + "_U"], d[name + "_C"] = A(U), A(C)
    # warm start on a nearby right hand side with the recycled directions
    b2 = b + 0.05 * np.cos(0.2 * np.arange(n))
    for name, kw in (("warm", {}), ("warm_w", dict(weights=jnp.asarray(w)))):
        src = "plain" if name == "warm" else "weights"
        x0, C0, U0 = out[src]
        kws = dict(cases[src]); kws.update(kw)
        x, j, nmv, res, ok, C, U = gcrotmk(Aop, jnp.asarray(b2), x0=x0, U=U0, C=C0, **kws)
        print(f"   gcrot {name}: outer={int(j)} nmv={int(nmv)} res={float(res):.2e}")
        d[name + "_x"], d[name + "_info"] = A(x), A([j, nmv, res, ok])
    d["b2"] = b2
    save("krylov", d)

# ---------------------------------------------------------------------- multigrid
def multigrid_mdke():
    from yancc._multigrid import get_grid_resolutions
    from yancc._preconditioner import MDKEPreconditioner
    from yancc._smoothers import optimal_smoothing_parameter_3d
    from yancc.solve import solve_mdke

    d = {}
    # level resolutions: rows of (ns, nx, na, nt, nz, coarse_N, max_grids, factor)
    cases = [
        (1, 1, 65, 17, 33, 1000, 0, 0), (1, 1, 73, 17, 37, 8000, 0, 0),
        (1, 1, 101, 17, 33, 8000, 0, 0), (1, 1, 25, 11, 13, 125, 0, 0),
        (2, 6, 62, 16, 30, 2000, 3, 0), (1, 6, 61, 15, 31, 2000, 3, 0),
        (2, 6, 61, 25, 49, 8000, 0, 0), (3, 6, 65, 41, 1, 8000, 0, 0),
        (1, 1, 65, 41, 1, 300, 0, 0), (1, 1, 129, 33, 65, 8000, 0, 2.5),
        (1, 1, 129, 33, 65, 8000, 2, 0), (1, 1, 9, 5, 7, 8000, 0, 0),
        (2, 12, 61, 15, 31, 8000, 0, 3.0), (1, 1, 201, 9, 9, 500, 0, 0),
    ]
    d["res_cases"] = A(cases)
    for i, (ns, nx, na, nt, nz, cN, mg, cf) in enumerate(cases):
        mins = (5, 5, 1 if nz == 1 else 5)
        r = get_grid_resolutions(
            ns, nx, na, nt, nz, coarse_N=cN, min_na=mins[0], min_nt=mins[1],
            min_nz=mins[2], max_grids=mg or None, coarsening_factor=cf or None,
        )
        d[f"res_{i}"] = A(r)
    nus = [1e-7, 1e-5, 3e-4, 1e-2, 0.5, 30.0, 1e3]
    d["weight_nu"] = A(nus)
    for p1 in ("2d", "4d"):
        for ax in "atz":
            d[f"weight_{p1}_{ax}"] = A(
                [optimal_smoothing_parameter_3d(p1, 2, nu, ax) for nu in nus]
            )

    field = stellarator_field(nt=11, nz=13)
    na = 25
    pg = UniformPitchAngleGrid(na)
    erhohat = 0.3 * float(
        np.max(np.abs(field.B_sup_t / field.Bmag))
        / np.max(np.abs(field.B_sub_z / field.B2mag_fsa / field.sqrtg))
    )
    d.update(field_data(field))
    for tag, er, nu in (("a", 0.0, 1e-2), ("b", erhohat, 1e-4)):
        M = MDKEPreconditioner(field, pg, er, nu, coarse_N=125)
        res = [
            (o.pitchgrid.nalpha, o.field.ntheta, o.field.nzeta) for o in M.operators
        ]
        print("   mdke multigrid levels", res)
        d[tag + "_params"] = A([na, er, nu])
        d[tag + "_levels"] = A(res)
        for k, P in enumerate(M.prolongations):
            d[f"{tag}_Pa_{k}"], d[f"{tag}_Pt_{k}"] = A(P.P_xi), A(P.P_theta)
            d[f"{tag}_Pz_{k}"] = A(P.P_zeta)
            nc, nf = P.in_size(), P.out_size()
            d[f"{tag}_prolong_{k}"] = A(P.mv(jnp.asarray(test_vector(nc))))
            d[f"{tag}_restrict_{k}"] = A(
                M.restrictions[k].mv(jnp.asarray(test_vector(nf)))
            )
        for k, group in enumerate(M.smoothers):
            n = M.operators[k].in_size()
            x = jnp.asarray(test_vector(n))
            for S in group:
                d[f"{tag}_smooth_{k}_{S.axorder[-1] if S.axorder != 'plane' else 'plane'}"] = A(S.mv(x))
                d[f"{tag}_weight_{k}_{S.axorder[-1] if S.axorder != 'plane' else 'plane'}"] = A(S.weight)
        n0 = M.operators[0].in_size()
        d[tag + "_coarse"] = A(M.coarse_opinv.mv(jnp.asarray(test_vector(n0))))
        nf = M.operators[-1].in_size()
        d[tag + "_cycle"] = A(M.mv(jnp.asarray(test_vector(nf))))
        Mv = MDKEPreconditioner(field, pg, er, nu, coarse_N=125, cycle_index=1, v1=1, v2=2)
        d[tag + "_vcycle"] = A(Mv.mv(jnp.asarray(test_vector(nf))))
        sol, info = solve_mdke(
            field, pg, er, nu, multigrid_options=dict(coarse_N=125), rtol=1e-9
        )
        print(f"   solve_mdke {tag}: nmv={int(info['nmv1'])},{int(info['nmv2'])} "
              f"res={float(info['res1']):.1e},{float(info['res2']):.1e}")
        d[tag + "_info"] = A([info["nmv1"], info["nmv2"], info["res1"], info["res2"]])
        d[tag + "_Dij"] = A(sol.get("Dij"))
    save("multigrid_mdke", d)

def monkes_w7x():
    """W7-X EIM at s = 0.2: field arrays, MONKES coefficients and the Python solves."""
    from yancc.solve import solve_mdke

    dat = np.loadtxt(
        os.path.join(REPO, "tests/data/monkes_Monoenergetic_Database_w7x_eim.dat"),
        skiprows=1,
    )
    idx = [15, 20, 25, 51, 56, 61]
    field = Field.from_booz_xform(
        os.path.join(REPO, "tests/data/boozmn_wout_w7x_eim.nc"), np.sqrt(0.2), 17, 33,
        cutoff=1e-5,
    )
    pg = UniformPitchAngleGrid(65)
    d = field_data(field)
    # columns: nuhat, erhat, D11, D31, D13, D33
    d["monkes"] = A(dat[idx][:, [0, 1, 5, 6, 7, 8]])
    sign = float(jnp.sign(field.G + field.iota * field.I))
    d["sign"] = np.asarray(sign)
    out = []
    for i in idx:
        nuhat, erhat = dat[i, 0], dat[i, 1]
        sol, info = solve_mdke(
            field, pg, sign * erhat * field.a_minor, nuhat,
            multigrid_options={"coarse_N": 1000},
        )
        D = np.asarray(sol.get("Dij_DKES"))
        print(f"   w7x idx={i} nu={nuhat:.2e} er={erhat:.2e} nmv={int(info['nmv1'])},"
              f"{int(info['nmv2'])} D11={D[0, 0]:.4e} (monkes {dat[i, 5]:.4e})")
        out.append([info["nmv1"], info["nmv2"], *D.flatten()])
    d["python"] = A(out)
    save("monkes_w7x", d)

def multigrid_dke():
    """Pieces of the DKE preconditioner and the iterative solve. Vectors are stored at
    every 7th entry of the Python layout to keep the file small."""
    from yancc._linalg import InverseBorderedOperator
    from yancc._preconditioner import DKEPreconditioner
    from yancc.solve import _dke_entropy_weights, solve_dke

    sub = lambda v: A(v)[::7]
    mk = lambda s, T0: GlobalMaxwellian(
        s, lambda x: T0 * (1 - x**2), lambda x: 5e19 * (1 - x**4)
    ).localize(0.5)
    cases = {
        "a": (stellarator_field(nt=5, nz=7), [mk(Hydrogen, 6.60e4), mk(Electron, 2.00e4)], 3, 27, 2.0e3, 750),
        "c": (circular_tokamak_field(9, 0.2), [mk(Deuterium, 3.0e3), mk(Electron, 2.5e3)], 3, 27, 300.0, 150),
    }
    d = {}
    for tag, (field, sp, nx, na, Erho, cN) in cases.items():
        sg, pg = MaxwellSpeedGrid(nx), UniformPitchAngleGrid(na)
        pot = RosenbluthPotentials(sg, sp, nL=8)
        d.update({tag + "_" + k: v for k, v in field_data(field).items()})
        d.update(species_data(sp, tag + "_"))
        d[tag + "_params"] = A([nx, na, Erho, cN])
        M = DKEPreconditioner(field, pg, sg, sp, Erho, None, pot, coarse_N=cN)
        res = [(o.pitchgrid.nalpha, o.field.ntheta, o.field.nzeta) for o in M.operators]
        print(f"   dke multigrid {tag} levels", res)
        d[tag + "_levels"] = A(res)
        fine = M.operators[-1]
        n = fine.in_size()
        x = jnp.asarray(test_vector(n))
        d[tag + "_diagonal"] = sub(fine.diagonal())
        d[tag + "_level_mv"] = sub(fine.mv(x))
        d[tag + "_floor"] = sub(fine._rounding_scale())
        for S in M.smoothers[-1]:
            name = S.axorder if S.axorder in ("plane", "l01t", "l01z") else S.axorder[-1]
            d[f"{tag}_smooth_{name}"] = sub(S.mv(x))
        n0 = M.operators[0].in_size()
        d[tag + "_coarse"] = sub(M.coarse_opinv.mv(jnp.asarray(test_vector(n0))))
        d[tag + "_coarse_refine"] = np.asarray(bool(M.coarse_opinv._needs_refine))
        d[tag + "_cycle"] = sub(M.mv(x))
        B = DKESources(field, pg, sg, sp)
        C = DKEConstraint(field, pg, sg, sp, True)
        Mb = InverseBorderedOperator(M, B, C)
        x2 = jnp.asarray(test_vector(2 * len(sp))) * 1e-3
        y1, y2 = Mb.mv((x, x2))
        d[tag + "_bordered_f"], d[tag + "_bordered_s"] = sub(y1), A(y2)
        w1, w2 = _dke_entropy_weights(sp, sg, pg, field)
        d[tag + "_weights"] = A(w2)
        for fc in (False, True):
            sol, info = solve_dke(
                field, pg, sg, sp, Erho, 0.05, multigrid_options=dict(coarse_N=cN),
                rtol=1e-8, fluid_correction=fc,
            )
            key = tag + ("_fluid" if fc else "_solve")
            print(f"   solve_dke {key}: nmv={int(info['nmv'])} res={float(info['res']):.1e}")
            d[key + "_info"] = A([info["nmv"], info["res"]])
            for o in OUTPUTS:
                d[key + "_" + KEY[o]] = A(sol.get(o))
    save("multigrid_dke", d)


if __name__ == "__main__":
    print("yancc", yancc.__version__, "jax", jax.__version__)
    for case in (grids, species_golden, collisions, dke3d, tokamak, dshape, production, sfincs_dshape,
                 mdke, resample, krylov, multigrid_mdke, monkes_w7x, multigrid_dke):
        if not ONLY or case.__name__ in ONLY:
            case()
