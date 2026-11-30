# The ambipolar radial electric field of NCSX: the Newton type search with one solve at
# a time on the host against the search by batches (on the device with `cuda`).
#
#   julia -t 32 --project=<env> benchmark/stellarator_ambipolar.jl [cuda]

using Yancc, LinearAlgebra, NPZ, Printf
const USE_CUDA = "cuda" in ARGS
if USE_CUDA
    @eval using CUDA, CUDSS
end
include(joinpath(pkgdir(Yancc), "test", "golden", "layout.jl"))
const MG = (; max_grids=3, coarse_N=2000)
d = golden("sfincs_ncsx")

function case(tag)
    nx, na, ll = d[tag*"_params"]
    return (golden_field(d, tag * "_field_"), UniformPitchAngleGrid(Int(na)), MaxwellSpeedGrid(Int(nx)), golden_species(d, tag * "_")),
    (; bounds=extrema(d[tag*"_Erho"]), lnlambda=ll, multigrid=MG)
end

function report(tag, what, t, E, info)
    @printf("RESULT %-4s %-34s %7.1f s  roots %s V  current/scale %s  solves %3d  iterations %5d\n", tag, what, t,
        join((@sprintf("%.2f", e) for e in E), ", "), join((@sprintf("%.1e", abs(r)) for r in info.residual), ", "),
        info.evaluations, info.nmv_total)
    flush(stdout)
end

let (args, kw) = case("one")   # compile
    solve_dke_ambipolar(args..., 1; kw..., scan=3, device=USE_CUDA ? :cuda : :cpu, root=(; ftol=1e-1))
end
for tag in ("one", "two")
    args, kw = case(tag)
    for n in (8, 16, 32)
        device = USE_CUDA ? :cuda : :cpu
        t0 = time()
        E, sols, info = solve_dke_ambipolar(args..., 3; kw..., scan=n, device)
        t = time() - t0
        report(tag, "batches of $n on $device", t, E, info)
    end
    t0 = time()
    E, sols, info = solve_dke_ambipolar(args..., 3; kw...)
    t = time() - t0
    report(tag, "one at a time on the host", t, E, info)
    t0 = time()
    E, sols, info = solve_dke_ambipolar(args..., 3; kw..., reuse_preconditioner=true)
    t = time() - t0
    report(tag, "the same, one preconditioner", t, E, info)
end
