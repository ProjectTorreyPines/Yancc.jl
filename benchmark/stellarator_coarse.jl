# Experiment: the Legendre moment correction of the axisymmetric solver as a
# replacement for the fluid correction, or for the coarser multigrid levels, of the
# 3-D preconditioner. NCSX at rho = 0.5 (the fields of the tests), with the density
# scaled to scan the collisionality.
#
#   julia -t 32 --project=<env with Yancc, NPZ> benchmark/stellarator_coarse.jl [large]
#
# Prints one RESULT line per case and variant: operator applications, setup and solve
# time, peak size of the sparse factors.

using Yancc, LinearAlgebra, NPZ, Printf
include(joinpath(pkgdir(Yancc), "test", "golden", "layout.jl"))
const LARGE = "large" in ARGS

variants = [
    ("A  multigrid + fluid", (;)),
    ("A0 multigrid alone", (; correction=:none)),
    ("B  multigrid + moments 4", (; correction=:moments, moments=4)),
    ("D2 multigrid + moments 2", (; correction=:moments, moments=2)),
    ("D3 multigrid + moments 3", (; correction=:moments, moments=3)),
    ("D6 multigrid + moments 6", (; correction=:moments, moments=6)),
    ("C  smoothers + moments 4", (; correction=:moments, moments=4, smooth_only=true)),
]

d = golden("sfincs_ncsx")
cases = []
for tag in ("one", "two")
    for (factor, idx) in ((1e-2, 10), (1.0, 10), (1e2, 10), (1e4, 10), (1.0, 0))
        push!(cases, (tag, factor, idx))
    end
end

function run_case(tag, factor, idx, options)
    nx, na, ll = d[tag*"_params"]
    field = golden_field(d, tag * "_field_")
    pg = UniformPitchAngleGrid(Int(na))
    if LARGE
        field = Yancc.resample(field, 25, 49)
        pg = UniformPitchAngleGrid(101)
    end
    sp = [LocalMaxwellian(s.species, s.temperature, s.density * factor, s.dTdrho, s.dndrho * factor) for s in golden_species(d, tag * "_")]
    op = DKEOperator(field, pg, MaxwellSpeedGrid(Int(nx)), sp, d[tag*"_Erho"][idx+1]; lnlambda=ll)
    nustar = maximum(Yancc.thermal_collisionality(op))
    ts = @elapsed P = Yancc.dke_preconditioner(op; max_grids=3, coarse_N=2000, options...)
    t = @elapsed sol = redirect_stderr(devnull) do
        solve_dke(op; preconditioner=P, flexible=true)
    end
    nfac = P.fluid isa Yancc.MomentCorrection ? P.fluid.nnz_factors : P.fluid isa Yancc.FluidCorrection ? nnz(P.fluid.factors.L) + nnz(P.fluid.factors.U) : 0
    return nustar, ts, t, sol, nfac
end
using SparseArrays

run_case("one", 1.0, 10, (;))   # compile
run_case("one", 1.0, 10, (; correction=:moments, moments=2, smooth_only=true))
for (tag, factor, idx) in cases, (name, options) in variants
    nustar, ts, t, sol, nfac = run_case(tag, factor, idx, options)
    @printf("RESULT %-3s n x %-7.0e Er %2d nu* %8.2e | %-26s | nmv %4d res %7.1e %s | setup %6.1f s solve %6.1f s | factors %5.1f M\n",
        tag, factor, idx, nustar, name, sol.iterations, sol.residual, sol.residual < 1e-5 ? "ok  " : "FAIL", ts, t, nfac / 1e6)
    flush(stdout)
end
