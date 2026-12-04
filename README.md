[![CI](https://github.com/ProjectTorreyPines/Yancc.jl/actions/workflows/runtests.yml/badge.svg?branch=master)](https://github.com/ProjectTorreyPines/Yancc.jl/actions/workflows/runtests.yml)
[![codecov](https://codecov.io/github/ProjectTorreyPines/Yancc.jl/graph/badge.svg)](https://codecov.io/github/ProjectTorreyPines/Yancc.jl)

# Yancc.jl

Yancc.jl is a Julia port of [**yancc**](https://github.com/f0uriest/yancc) ("Yet Another
NeoClassical Code") by **Rory Conlin**: a radially local drift kinetic solver for
neoclassical flows and transport fluxes in tokamaks and stellarators, with the full
linearized Fokker-Planck collision operator between any number of species.

The physics model, the discretization and the verification cases are the work of Rory
Conlin and Matt Landreman. This package reimplements them in Julia, checks the result
against the original term by term, and adds a solver specialized to axisymmetric fields
so that the model can be used inside the transport loop of
[FUSE](https://github.com/ProjectTorreyPines/FUSE.jl). The original code
([repository](https://github.com/f0uriest/yancc),
[documentation](https://yancc.readthedocs.io/)) remains the reference implementation:
it is the one to use for reverse mode differentiation, for DESC and GVEC equilibria, and
for anything not listed as ported below.

If you use Yancc.jl, please cite their paper, see [Citation](#citation).

## What is ported

| Part of yancc | Yancc.jl |
|---|---|
| Speed grid (Maxwell polynomials), pitch angle grid, finite difference stencils | yes |
| Species, Maxwellians, collision frequencies, Coulomb logarithms | yes |
| Field on a flux surface from arrays or Boozer spectra | yes |
| Field loaders | VMEC `wout`, BOOZ_XFORM (both with NCDatasets loaded) and IPP `.bc` files; not DESC or GVEC (pass the arrays) |
| Drift kinetic operator: streaming, mirror force, E×B and speed terms | yes, 2-D and 3-D |
| Fokker-Planck operator: pitch angle and energy scattering, field particle part with Rosenbluth potentials, background species | yes |
| Sources, constraints, drive, fluxes, flows and bootstrap current | yes |
| Dense reference solver | yes (`solve_dke_reference`), for small problems in 2-D and 3-D |
| Solver for axisymmetric fields | yes (`solve_dke_tokamak`), specific to Yancc.jl, see below |
| GCROT Krylov solver with geometric multigrid, for stellarators | yes (`solve_dke`), see [Stellarators](#stellarators) |
| Monoenergetic equation and transport coefficients | yes (`solve_mdke`, `monoenergetic_coefficients`) |
| Automatic differentiation | forward mode with ForwardDiff, with respect to the plasma profiles, see below |
| GPU | batches of tokamak solves (`solve_dke_tokamak_batch`), specific to Yancc.jl, see below |
| Ambipolar electric field | yes (`solve_dke_ambipolar`) |

## Example

One flux surface of a large aspect ratio tokamak with deuterium, carbon and electrons:

```julia
using Yancc

R0, a, B0, q, rho = 1.7, 1.0, 2.0, 2.0, 0.5
ntheta = 41
theta = range(0, 2π; length=ntheta + 1)[1:ntheta]
Bmag = reshape(B0 ./ (1 .+ rho * a / R0 .* cos.(theta)), ntheta, 1)
field = field_from_boozer(rho, Bmag, 0.0, B0 * R0, 1 / q, π * a^2 * B0; R_major=R0, a_minor=a)

# temperature [eV], density [m⁻³], -dln(T)/dρ, -dln(n)/dρ
Carbon = Species(12, 6)
species = [
    from_scale_lengths(Deuterium, 2e3, 4.0e19, 3.0, 1.0),
    from_scale_lengths(Carbon, 2e3, 0.17e19, 3.0, 1.0),
    from_scale_lengths(Electron, 2e3, 5.0e19, 3.0, 1.0)
]

op = DKEOperator(field, UniformPitchAngleGrid(65), MaxwellSpeedGrid(6), species; p1="4z")
sol = solve_dke_tokamak(op)

sol.particle_flux   # ⟨Γ·∇ρ⟩ of each species [m⁻³ s⁻¹]
sol.heat_flux       # energy flux ⟨Q·∇ρ⟩ [W m⁻³]
sol.JparB           # bootstrap current ⟨J∥B⟩ [A T m⁻²]
```

All fluxes are per unit of the radial label `ρ` of the field, and the profile gradients
are derivatives in the same `ρ`; multiply by `dV/dρ` for the flow through the surface.
`heat_flux` is the total energy flux, `conductive_heat_flux(op, sol)` subtracts the
convective part.

## Stellarators

`solve_dke` solves on any field with the method of the Python code: GCROT(m,k)
preconditioned by geometric multigrid in pitch angle and the two angles on the surface,
with line, plane and Legendre subspace smoothers, a dense solve on the coarsest grid,
and an exact solve for the fluid moments of collisional species. It follows the
original closely enough to need the same number of operator applications case by case.

```julia
using Yancc, NCDatasets   # NCDatasets only for the VMEC and BOOZ_XFORM files

field = field_from_vmec("wout_NCSX.nc", 0.5, 15, 31)    # rho, ntheta, nzeta
# temperature [eV], density [m⁻³], dT/dρ, dn/dρ
species = [LocalMaxwellian(Electron, 0.8e3, 1.5e20, -2e3 * field.a_minor, -0.4e20 * field.a_minor),
           LocalMaxwellian(Hydrogen, 0.8e3, 1.5e20, -2e3 * field.a_minor, -0.4e20 * field.a_minor)]
pitch, speed = UniformPitchAngleGrid(61), MaxwellSpeedGrid(6)

Erho = -2e3                                              # -∂Φ/∂ρ [V]
sol = solve_dke(DKEOperator(field, pitch, speed, species, Erho))
sol.particle_flux, sol.heat_flux, sol.JparB

# the radial electric fields at which the radial current vanishes
Erhos, sols, info = solve_dke_ambipolar(field, pitch, speed, species, 3)

# monoenergetic transport coefficients for E_ρ/v [V s/m] and ν/v [1/m]
mono = solve_mdke(field, pitch, 0.0, 1e-2)
D = monoenergetic_coefficients(mono; dkes=true)          # D[1,1], D[1,3], D[3,1], D[3,3]
```

Fields come from `field_from_vmec`, `field_from_booz_xform`, `field_from_bc`,
`field_from_boozer` (from `|B|` on Boozer angles) or the `Field` constructor (from the
components of `B` on any angles). The angles of every field are right handed with ζ
increasing counter-clockwise seen from above; the loaders reverse the poloidal angle
of the file where needed (`θ = -θ_VMEC` for the usual VMEC equilibrium).

The options of the multigrid preconditioner are those of the Python code
(`multigrid=(; coarse_N, max_grids, smooth_type, v1, v2, cycle_index, ...)`), see
`dke_preconditioner` and `mdke_preconditioner`. `solve_dke` also runs axisymmetric
fields (`nzeta = 1`), where `solve_dke_tokamak` is the faster choice.

Checked against the Python code and its references (`test/test_multigrid*.jl`,
`test/test_ambipolar.jl`, `test/test_loaders.jl`):

| Case | Agreement |
|---|---|
| Level grids, interpolation, every smoother, coarse solve, one multigrid cycle, fluid correction | 10⁻⁸ or better with the Python code |
| W7-X (EIM, s = 0.2), monoenergetic coefficients at 65 × 17 × 33, six (ν̂, Ê) | 10⁻¹³ with the Python code, same operator applications; 5 % with MONKES, as in yancc's tests |
| NCSX at ρ = 0.5, one and two species, three electric fields, 61 × 15 × 31 × 6 | fluxes and flows 10⁻⁸ with the Python code, same operator applications (20 to 24); 5 % of the scan's mean with SFINCS, as in yancc's tests |
| Ambipolar electric field of two small cases | roots within 0.2 % of the Python code |
| VMEC, BOOZ_XFORM and `.bc` loaders | 10⁻¹⁰ with the Python loaders |

**On a GPU.** With CUDA.jl loaded, `solve_dke(op; device=:cuda)` and
`solve_mdke(...; device=:cuda)` run the Krylov iteration, the operator, the grid
transfers and every smoother on the device; the preconditioner is set up on the host,
where the dense solve on the coarsest grid and the fluid solve also stay. The result
and the number of operator applications are those of the CPU solve.

Times of one solve to `rtol = 1e-5`, on 32 threads of a 64 core node and with one A100
added (`benchmark/stellarator.jl`):

| Case | Grid (α × θ × ζ × x × species) | Applications | Setup | Solve, CPU | Solve, A100 |
|---|---|---|---|---|---|
| W7-X monoenergetic, two right-hand sides | 65 × 17 × 33 | 14 + 9 | 0.2 s | 4.7 s | 3.2 s |
| | 129 × 33 × 65 | 20 + 10 | 1.0 s | 47 s | 14 s |
| NCSX, one species | 61 × 15 × 31 × 6 × 1 | 21 | 4.7 s | 9.5 s | 1.9 s |
| | 101 × 25 × 49 × 6 × 1 | 35 | 28 s | 58 s | 3.3 s |
| NCSX, two species | 62 × 16 × 30 × 6 × 2 | 24 | 8.7 s | 21 s | 2.0 s |
| | 101 × 25 × 49 × 6 × 2 | 40 | 56 s | 134 s | 5.0 s |

The setup (line and plane factorisations, coarse matrix) runs on the host in both
columns and dominates the GPU runs. `solve_dke_ambipolar` runs on the CPU.

**Scans on a GPU.** `solve_dke_batch(ops; device=:cuda)` solves cases that differ in
the radial electric field or the gradients (same surface, grids, densities and
temperatures) together: they share one preconditioner, built for the middle of the
range of `Erho`, and take the steps of a flexible GMRES at once, so the device works on
the states of all of them in every operation. One solve leaves an A100 mostly idle and
spends more on setting up its preconditioner than on iterating; a batch removes both
costs.

```julia
ops = [DKEOperator(field, pitch, speed, species, E) for E in range(-2.5e3, 2.5e3; length=37)]
sols = solve_dke_batch(ops; device=:cuda)        # groups=2: two preconditioners
```

A scan of `Erho` from -2.6 to 2.6 kV on NCSX, on one A100 (`benchmark/stellarator_batch.jl`;
"one at a time" is `solve_dke(op; device=:cuda)` with a preconditioner for every case):

| Case | Points | One at a time | Batch, one preconditioner | Batch, two |
|---|---|---|---|---|
| one species, 61 × 15 × 31 × 6 | 16 | 106 s | 14 s (18 to 43 iterations) | 16 s (17 to 24) |
| | 37 | 244 s | 22 s (17 to 41) | 22 s (17 to 25) |
| two species, 62 × 16 × 30 × 6 | 16 | 176 s | 30 s (20 to 48) | 29 s (20 to 25) |
| | 37 | 407 s | 48 s (19 to 45) | 41 s (20 to 25) |

The fluxes agree with the single solves to the tolerance of the iteration (10⁻⁵). The
cases furthest from the one the preconditioner was built for take about twice the
iterations; `groups` trades that against more setups. Cases of different density or
temperature need a preconditioner each and are not batched.

**Ambipolar electric field by batches.** `solve_dke_ambipolar(...; scan=8, device=:cuda)`
replaces the Newton type search by batches: the radial current is evaluated at eight
fields across the bounds at once, and every interval where it changes sign is narrowed
by further batches (the secant estimate of the root and points spread over the
interval) until the current is below `ftol`. NCSX at ρ = 0.5, bounds of ±2.6 kV,
`ftol = 1e-4` (`benchmark/stellarator_ambipolar.jl`):

| Case | Newton search, 32 threads | Batches of 8, A100 | Batches of 16 | Root |
|---|---|---|---|---|
| one species, 61 × 15 × 31 × 6 | 354 s (230 s with `reuse_preconditioner`) | 25 s | 30 s | -1012.7 V in both |
| two species, 62 × 16 × 30 × 6 | 649 s | 44 s | 58 s | -967.0 V in both |

The roots of the two searches agree to 0.1 V. The batched search finds the roots that
its first scan separates: two roots between neighbouring points of the scan are missed,
which a larger `scan` guards against at little cost.

**Centred differences in the angles (optional).** The centred stencil `"4z"` is more
accurate than the upwind `"4d"` on the same grid, and the gain comes from the two angles
on the surface, not from the pitch angle. The multigrid solver does not converge with
it: it relies on the damping of grid scale oscillations that upwinding provides. A
centred stencil with a fraction of the upwind one blended in, `"4z+0.25d"` (a quarter)
or `"4z+0.1d"`, keeps enough of that damping for the preconditioner of the upwind
operator and part of the accuracy, at the price of more iterations:

```julia
op = DKEOperator(field, pitch, speed, species, Erho; p1_theta="4z+0.1d", p1_zeta="4z+0.1d")
sol = solve_dke(op)
```

NCSX at ρ = 0.5 and ν* ≈ 0.05, `rtol = 1e-7`: ion particle flux in 10¹⁹ m⁻³ s⁻¹ and
operator applications (in brackets):

| Grid (α × θ × ζ) | `"4d"` | `"4z+0.25d"` | `"4z+0.1d"` |
|---|---|---|---|
| one species, 61 × 15 × 31 | 1.821 (30) | 1.575 (39) | 1.503 (69) |
| 81 × 19 × 39 | 1.496 (37) | 1.411 (50) | 1.383 (74) |
| 101 × 25 × 49 | 1.382 (50) | 1.353 (73) | 1.344 (99) |
| 141 × 35 × 69 | 1.342 (92) | | |
| two species, 61 × 15 × 31 | 4.345 (35) | 4.122 (41) | 4.060 (74) |
| 81 × 19 × 39 | 4.029 (42) | 3.965 (53) | 3.944 (79) |
| 101 × 25 × 49 | 3.929 (58) | 3.913 (80) | 3.907 (110) |

On one grid the blend is closer to the converged flux than the upwind stencil, by about
what one refinement of the grid (1.3 to 1.5 times the points in each angle) gives, and
it takes 1.3 to 2 times the applications. It is the same fourth order: only the size
of the error changes, and the fluxes above are not converged on the finest grid with
any of the stencils. Counted as applications times grid points for the same flux, the
saving over the upwind stencil on the finer grid is at most a factor of 2 to 3 (the
`"4z+0.1d"` rows at 101 × 25 × 49 against `"4d"` at 141 × 35 × 69), and often there is
none; what remains in every case is the memory of the smaller grid, about a third.

The blend does not pay everywhere. The error falls in proportion to the upwind fraction
and the applications grow as it falls; with no upwinding at all the iteration fails.
The cost of `"4z+0.1d"` rises on fine grids at low collisionality, where the upwind
levels of the preconditioner match the operator less well: with the density divided by
ten (ν* ≈ 5 × 10⁻³), 335 applications against 121 at 141 × 35 × 69 and 1273 against 209
at 181 × 45 × 89 (these two from the Python code with the same stencils, which
reproduces the table above). `"4z+0.25d"` is the safer fraction. From the plateau
regime upwards the upwind stencil is already accurate and the blend gains nothing, and
with a radial electric field the gain is smaller. A preconditioner that converges with
centred stencils would be the real improvement; multigrid levels built with them
diverge. The defaults are unchanged (`"4d"`).

**Legendre moments as the coarse correction (experimental).** The coarse space of
`solve_dke_tokamak`, the first Legendre moments in pitch angle at every point of the
surface, speed and species, solved by a sparse LU, can replace the fluid solve:
`solve_dke(op; multigrid=(; correction=:moments, moments=4))`. It is not the default.
Operator applications to `rtol = 1e-5` for NCSX at 61 × 15 × 31 × 6, the density scaled
to vary the collisionality (`benchmark/stellarator_coarse.jl`; setup + solve time for
the default and for four moments):

| Species, ν* | Multigrid + fluid (default) | Multigrid alone | 2 moments | 4 moments | 6 moments | Smoothers + 4 moments, no coarse grids |
|---|---|---|---|---|---|---|
| one, 5 × 10⁻⁴ | 49 (4 + 20 s) | 49 | 64 | 80 (11 + 42 s) | 55 | 85 |
| one, 5 × 10⁻² | 21 (5 + 9 s) | 21 | 21 | 19 (11 + 9 s) | 17 | 37 |
| one, 5 | 27 (8 + 16 s) | 27 | 16 | 11 (11 + 5 s) | 9 | 17 |
| one, 5 × 10² | 60 (4 + 25 s) | no convergence | 7 | 6 (11 + 2 s) | 5 | 6 |
| two, 10⁻³ | 60 (8 + 49 s) | 60 | 72 | 95 (60 + 111 s) | 71 | 94 |
| two, 0.1 | 24 (8 + 18 s) | 24 | 22 | 20 (60 + 23 s) | 18 | 39 |
| two, 13 | 42 (8 + 35 s) | 41 | 18 | 11 (60 + 12 s) | 9 | 17 |

The moments take a half to a tenth of the applications of the fluid solve once ν* ≳ 1
but up to 60 % more at low collisionality, and their factorisation costs more to
set up and store (53 M nonzeros for one species and 238 M for two with four moments,
against under 4 M for the fluid solve), so they pay only for collisional cases solved
many times with one preconditioner. An odd number of moments is unreliable (three
moments: 293 applications in the first row, no convergence in the fifth). In the
two-species case at ν* ≈ 10³ every variant, the default included, stops at a relative
residual of 10⁻⁴ where the iteration reaches its rounding floor; that case is open.

## Differences from the Python code

**Solver for axisymmetric fields.** The Python code solves every case with a GCROT
Krylov method preconditioned by geometric multigrid. `solve_dke_tokamak` instead uses
GMRES with a two level preconditioner: a sparse coarse solve for the first four Legendre
moments in pitch angle at every poloidal point, speed and species, which carry the
conserved quantities and the coupling between speeds and species that dominates at
high collisionality, followed by an exact sparse LU of the two dimensional (pitch
angle, poloidal angle) problem at each speed and species. The iteration count is then
nearly independent of collisionality (6 to 9 for `rtol = 1e-6` from ν* = 10⁻³ to 10²).

**Centred differences.** The direct solve of the plane problems does not rely on the
diagonal dominance that multigrid smoothers need, which makes the centred stencil
`p1 = "4z"` (an option of yancc as well, though its multigrid solver does not converge
with it) practical. It reaches a given accuracy on a much coarser grid than the default
upwind stencil `"4d"`, and is recommended with `solve_dke_tokamak`. The defaults of
`DKEOperator` are those of yancc.

**Residual norm.** `rtol` of `solve_dke_tokamak` is measured in a norm that weighs all
species alike, so its values are not those of the Python `rtol`. At low collisionality
the fluxes are more sensitive to the residual than its size suggests, in either code;
the comparisons below use tolerances of 10⁻⁹ to 10⁻¹⁰ in both, tighter than the 10⁻⁸
of the benchmarks in the paper.

## Verification

Every stage of the port is tested against reference data written by the Python code
(`test/golden/generate.py`, yancc v0.0.3):

| Test | Agreement |
|---|---|
| Grids, stencils, collision frequencies | 1e-12 |
| Each term of the operator applied to a test state, 3-D field with and without electric field, tokamak with three species and a background species | 1e-8 to 1e-11 for each species |
| Fluxes, flows and bootstrap current of the dense solve, same cases | 1e-8 |
| `solve_dke_tokamak` against the dense solve | 1e-7 |
| `solve_dke_tokamak` against yancc at working resolution (D + C + e, 48 000 unknowns) | 1e-6 |
| DSHAPE tokamak, electrons and hydrogen with a radial electric field, against yancc (138 000 unknowns) | 1e-5 |
| The same case against SFINCS, at the two radii of the yancc test | within 2 % |
| Reversal of the toroidal field and of the plasma current; toroidally resolved grid for an axisymmetric field | 1e-7 |
| `solve_dke_tokamak` against the dense solve from the banana to the Pfirsch-Schlüter regime (ν*ₑ ≈ 0.1 to 10³) | 1e-6 (1e-4 at 10³, where rounding limits both) |
| Single species in a circular tokamak, ν* = 10⁻² to 10²: no particle flux, no fluxes from a density gradient, diamagnetic parallel flow | 1e-3 |
| The same case, ion heat flux against the Chang-Hinton formula | within 8 % |

## Resolution and cost for tokamaks

Fluxes relative to a converged solution for a circular surface with D + C + e
(`Zeff = 2`), with `p1 = "4z"` and `nx = 6` speeds; time for one cold solve to
`rtol = 1e-6` on one core (operator and preconditioner included):

| `nalpha` × `ntheta` | ν*ₑ = 10⁻¹ | ν*ₑ = 10⁻² | ν*ₑ = 10⁻³ | time |
|---|---|---|---|---|
| 65 × 25 | 3 % | 6 % | 10 % | 0.3 s |
| 65 × 41 | 1 % | 3 % | 4 % | 0.7 s |
| 97 × 41 | 1 % | 3 % | 4 % | 0.9 s |
| 257 × 61 | < 1 % | 1 % | 1 % | 4 s |

(inverse aspect ratio 0.3; at 0.1 the pitch angle grid matters more and `nalpha = 97`
is needed for the same accuracy). The upwind stencil `"4d"` needs about `ntheta = 81`
and `nalpha = 129` for the accuracy of the second row.

The cost grows with the number of species (about 1.2 s for four and 2 s for five at
65 × 41, mostly the coarse factorization). Between the iterations of a transport
solver, `solve_dke_tokamak!` with a `TokamakCache` reuses the preconditioner and starts
from the previous solution. For inputs within 10⁻⁵ of the last full solve it solves only
for the change, so that the fluxes vary smoothly and a transport solver can
differentiate them by finite differences without tightening `rtol`.

**High collisionality.** The speed grid has to grow with collisionality: the parallel
flow, which collisions determine only through small differences, is 4 % off at
ν* = 10² with `nx = 6` and 0.1 % off with `nx = 10`. Beyond ν* ≈ 10³ the system is too
ill conditioned for double precision; `solve_dke_tokamak` warns when rounding stops
the residual above 10⁻⁶. Both are properties of the discretization, not of the solver.

## Automatic differentiation

With ForwardDiff loaded, the species, `Erho` and `EparB` may be dual numbers, and the
fluxes, flows and bootstrap current carry the derivatives. Continuing the example:

```julia
using ForwardDiff

function ion_heat_flux(aLT)
    species = [
        from_scale_lengths(Deuterium, 2e3, 4.0e19, aLT, 1.0),
        from_scale_lengths(Carbon, 2e3, 0.17e19, aLT, 1.0),
        from_scale_lengths(Electron, 2e3, 5.0e19, 3.0, 1.0)
    ]
    op = DKEOperator(field, UniformPitchAngleGrid(65), MaxwellSpeedGrid(6), species; p1="4z")
    return solve_dke_tokamak(op).heat_flux[1]
end

ForwardDiff.derivative(ion_heat_flux, 3.0)
```

`solve_dke_tokamak` differentiates the solution implicitly: the kinetic equation is
solved once in plain numbers, and each direction of differentiation then costs one linear
solve with the same operator and preconditioner, to the tolerance `tangent_rtol`. With a
`TokamakCache`, `solve_dke_tokamak!` keeps the directions solved at the current plasma, so
that the successive chunks of a ForwardDiff Jacobian cost one solve for each dimension of
the space their directions span, e.g. six for the value and the gradient of three
profiles, however many unknowns of a transport solver these depend on.

For four species at 6 × 65 × 41 such a Jacobian takes about 2 s on one core and is accurate
to 10⁻⁴ to 10⁻³ of its largest entries. Finite differences through the cache cost about
1.5 s for every eight columns and are accurate to 10⁻³ for the ion energy flux and 10⁻¹ for
the electron particle flux.

The dense solver `solve_dke_reference` works with dual numbers as it is. The charge of a
species may be a dual number too, as for an average charge state that depends on the
temperature. The field is plain numbers, and reverse mode is not implemented.

## Many solves at once, on a GPU

`solve_dke_tokamak_batch` solves many flux surfaces or scan points together, as needed
for profiles and for databases:

```julia
using Yancc, CUDA, CUDSS          # without CUDA and CUDSS: device = :cpu

ops = [DKEOperator(field, UniformPitchAngleGrid(65), MaxwellSpeedGrid(6), species; p1="4z")
       for (field, species) in cases]
sols = solve_dke_tokamak_batch(ops; device=:cuda)    # one DKESolution per case
```

The cases must share the grids, the stencils and the options of the operator; the
field, the plasma and the electric field may differ. The method is that of
`solve_dke_tokamak`, with all cases iterated together and the matrices of the
preconditioner built, factored and solved as batches on the device: the coarse
matrices, and the plane matrices from 2500 unknowns (`nalpha × ntheta`) up, by a dense
block elimination in batched cuBLAS kernels, smaller plane matrices by cuDSS, which is
as fast for them. The operators and the fluxes are computed on the host, on all Julia
threads. Cases are solved in pieces that fit in the memory of the device (4 to 6 kB per
unknown and case; `batchsize` sets the size), and a case whose batched factorization
fails is solved again on the host.

CUDA.jl and CUDSS.jl are weak dependencies: they are loaded only when the user loads
them, and only NVIDIA GPUs are supported. A solve on its own does not gain from a GPU,
and on the host one `solve_dke_tokamak` per process and core is faster than
`device = :cpu`, which is there for testing.

Solves per second for D + C + e with `nx = 6`, to `rtol = 1e-6`, on a Perlmutter GPU
node (four A100 with 40 GB, one process per GPU) and on a CPU node (two EPYC 7763, one
single threaded process per core, 128 in all):

| `nalpha` × `ntheta` | unknowns | one A100 | four A100 | CPU node |
|---|---|---|---|---|
| 65 × 41 | 48 000 | 163 | 644 | 69 |
| 257 × 61 | 282 000 | 18.0 | 72 | 17 |

(1024 and 128 cases per GPU; the cases differ in aspect ratio, safety factor, density,
temperature and radial electric field and take 6 to 7 iterations each.) The GPU numbers
leave out the construction of the operators on the host, which takes 1.4 s for 1024
cases on 32 threads and lowers the first row to about 133 per GPU. With cuDSS for the
plane matrices instead of blocks the second row is about half as fast.
`benchmark/batch_throughput.jl` and `benchmark/single_throughput.jl` reproduce the
table; the GPU tests run with `YANCC_TEST_GPU=1`.

Two processes per GPU under CUDA MPS raise the node throughput to 743 and 80 solves
per second for the two rows. Start `nvidia-cuda-mps-control -d` before the processes,
set `JULIA_CUDA_USE_COMPAT=false`, and give each process a `batchsize` of about 0.8
times the single-process default.

## Use in FUSE

`NeoclassicalTransport.yancc` builds the Miller flux surface and the species
from an IMAS data dictionary and returns the fluxes in gyro-Bohm units; in FUSE it is
selected with `act.ActorNeoclassical.model = :yancc`. At the default resolution
(6 × 65 × 41) the energy fluxes of an ITER baseline case are 2 to 3 % above the
converged values at mid radius and 11 % above in the collisionless core, where
`nalpha = 129` brings them within 4 %.

## License

MIT, see `LICENSE`, which retains the copyright notice of yancc, and `NOTICE.md`.

## Citation

If you use Yancc.jl, please cite the paper that introduced the method:

> R. Conlin and M. Landreman, "yancc: a GPU-accelerated, differentiable solver for
> neoclassical transport in tokamaks and stellarators",
> *Plasma Phys. Control. Fusion* **68**, 115001 (2026).
> [doi:10.1088/1361-6587/aeb628](https://doi.org/10.1088/1361-6587/aeb628)

```bibtex
@article{Conlin2026yancc,
  author  = {Conlin, Rory and Landreman, Matt},
  title   = {yancc: a {GPU}-accelerated, differentiable solver for neoclassical
             transport in tokamaks and stellarators},
  journal = {Plasma Physics and Controlled Fusion},
  volume  = {68},
  number  = {11},
  pages   = {115001},
  year    = {2026},
  doi     = {10.1088/1361-6587/aeb628}
}
```
