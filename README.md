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
it is the one to use for stellarators, for differentiation, and for anything not listed as ported
below.

If you use Yancc.jl, please cite their paper, see [Citation](#citation).

## What is ported

| Part of yancc | Yancc.jl |
|---|---|
| Speed grid (Maxwell polynomials), pitch angle grid, finite difference stencils | yes |
| Species, Maxwellians, collision frequencies, Coulomb logarithms | yes |
| Field on a flux surface from arrays or Boozer spectra | yes |
| Field loaders for VMEC, DESC, BOOZ_XFORM | no (pass the arrays) |
| Drift kinetic operator: streaming, mirror force, E×B and speed terms | yes, 2-D and 3-D |
| Fokker-Planck operator: pitch angle and energy scattering, field particle part with Rosenbluth potentials, background species | yes |
| Sources, constraints, drive, fluxes, flows and bootstrap current | yes |
| Dense reference solver | yes (`solve_dke_reference`), for small problems in 2-D and 3-D |
| Solver for axisymmetric fields | yes (`solve_dke_tokamak`), specific to Yancc.jl, see below |
| GCROT Krylov solver with geometric multigrid, for stellarators | not yet |
| Monoenergetic equation and transport coefficients | not yet |
| Automatic differentiation | forward mode with ForwardDiff, with respect to the plasma profiles, see below |
| GPU | batches of tokamak solves (`solve_dke_tokamak_batch`), specific to Yancc.jl, see below |
| Ambipolar electric field | not yet |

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

## Differences from the Python code

**Solver for axisymmetric fields.** The Python code solves every case with a GCROT
Krylov method preconditioned by geometric multigrid. `solve_dke_tokamak` instead uses
flexible GMRES with a two level preconditioner: a sparse coarse solve for the first four Legendre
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
`DKEOperator` are those of yancc, except that `"4z"` is the default with `rotation`.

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

### Recommended grids

For core plasmas of present experiments, use `p1 = "4z"` with `nalpha = 129` and
`ntheta = 81`. Over about 400 core cases each of DIII-D, MAST-U and NSTX (r/a from 0.1 to
0.9, D + C + e, sonic rotation, `nx = 10`), 90 % of the cases are then within 0.9 %
(DIII-D) and 0.04 % (MAST-U, NSTX) of the solution with 513 pitch angle points, for the
worst of the particle and heat fluxes, parallel flows and bootstrap current. The centred
stencil `"4z"` is the default of `DKEOperator` with `rotation`.

Both grids matter. With 41 poloidal points a tail of cases stays 3 to 5 % off whatever
the pitch angle grid, while 81 points agree with 161 to 0.15 %. With 65 pitch angle
points the low aspect ratio cases are within 3 %, but DIII-D cases are up to 13 % off.

At low collisionality the pitch angle grid has to be finer. With the collisionality of
200 DIII-D cases divided by 100, `"4z"` is converged at `nalpha = 257` (0.03 % median
change to 513).

`"4z"` should be used with odd numbers of points. A few cases in a hundred stagnate from
`nalpha = 257` up at low aspect ratio, with either stencil; the solver status reports
them.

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

## Sonic toroidal rotation

For axisymmetric fields the plasma may rotate toroidally with an angular velocity `ω(ρ)` of the order
of the ion thermal speed over `R`, common to all species:

```julia
field = Field(ρ, B_sup_t, B_sup_z, B_sub_t, B_sub_z, Bmag, sqrtg; R_major, a_minor, iota, R=R, dRdrho=dRdρ)  # R(θ) and ∂R/∂ρ at fixed θ
op = DKEOperator(field, UniformPitchAngleGrid(97), MaxwellSpeedGrid(8), species, 0.0;
    rotation=Rotation(ω, dω_dρ))        # rad/s along +ζ, and its derivative in ρ
sol = solve_dke_tokamak(op)
sol.particle_flux, sol.heat_flux, sol.angular_momentum_flux
energy_flux(sol, op)                     # energy flux with the potential energy as NEO measures it (frame = :rotating, :laboratory)
nondissipative_fluxes(op)                # to be added on surfaces without up-down symmetry
```

The equations are solved in the rotating frame: Maxwellians whose densities vary on the surface with
the centrifugal potential and with the electrostatic potential that quasineutrality requires, the
parallel force of that potential energy, the radial drifts in its gradient and the Coriolis drift,
the collision operator about the local densities, and the drive by the rotation shear. The
densities and density gradients of the species are those at the outboard midplane. The solution
gives the fluxes of particles, energy and toroidal angular momentum. On a surface without up-down
symmetry the fluxes of the kinetic equation are not ambipolar by themselves; `nondissipative_fluxes`
returns the collisionless ("gyroviscous") part that completes them. ForwardDiff derivatives include
`ω` and `dω/dρ`. Without `rotation` the code and its results are those of the port.

The rotation model was written from the published literature, and benchmarked against NEO. The
source of NEO was not consulted, it was run as a black box to produce the reference data.

Agreement with NEO (`ROTATION_MODEL = 2`, full Fokker-Planck operator) at 12 speeds × 193 pitch
angles × 65 poloidal nodes against NEO's finest run of each case:

| Case | particle fluxes of D, C | energy fluxes of D, e | momentum fluxes of D, C |
|---|---|---|---|
| MAST-U H-mode sample case of FUSE, ρ = 0.65 to 0.85 (carbon Mach number 1.4) | within 1.1 % | within 0.6 % | within 1.6 % |
| the same, ρ = 0.25, 0.45, 0.55 | 2.2 to 5.7 % | 0.4 to 3.4 % | 0.7 to 7.3 % |
| ρ = 0.45 with the rotation halved, doubled, reversed, shear only, field directions reversed | 2 to 4.5 % | 1.5 to 2.2 % | within 3.1 % |
| collisional circular case, carbon Mach number 2.4, with and without shear | 1.6 %, 2.4 % | within 0.4 % | 0.5 %, 3 % |
| gyroviscous fluxes on surfaces without up-down symmetry | 1e-4 to 8e-4 | | |
| potential and densities on the surface | 6e-7 (neutral input) | | |

The differences at the inner radii are the same without rotation.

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
`nalpha = 129` brings them within 4 %. The wrapper passes the toroidal rotation of the
profiles (`rotation = true`) and returns the toroidal stress as well, with the conventions
of the fluxes that FUSE reads from NEO.

## License

MIT, see `LICENSE`, which retains the copyright notice of yancc, and `NOTICE.md`.

## Citation

If you use Yancc.jl, please cite the paper that introduced the method:

> R. Conlin and M. Landreman, "yancc: a GPU-accelerated, differentiable solver for
> neoclassical transport in tokamaks and stellarators",
> *Plasma Phys. Control. Fusion* **68**, 115001 (2026).
> [doi:10.1088/1361-6587/aeb628](https://doi.org/10.1088/1361-6587/aeb628)

The model of sonic toroidal rotation follows F.L. Hinton and S.K. Wong, *Phys. Fluids* **28**, 3082
(1985); H. Sugama and W. Horton, *Phys. Plasmas* **4**, 2215 (1997); E.A. Belli, J. Candy and
C. Angioni, *Plasma Phys. Control. Fusion* **56**, 124002 (2014); E.A. Belli and J. Candy,
*Phys. Plasmas* **25**, 032301 (2018).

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
