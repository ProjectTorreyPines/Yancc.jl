# A scan of the radial electric field on NCSX, one case at a time and as a batch with a
# shared preconditioner.
#
#   julia -t 32 --project=<env> benchmark/stellarator_batch.jl [cuda] [large]
#
# Prints RESULT lines: seconds for the whole scan and the range of iterations.

using Yancc, LinearAlgebra, NPZ, Printf
const USE_CUDA = "cuda" in ARGS
const LARGE = "large" in ARGS
if USE_CUDA
    @eval using CUDA, CUDSS
end
include(joinpath(pkgdir(Yancc), "test", "golden", "layout.jl"))
sync() = USE_CUDA ? CUDA.synchronize() : nothing
const DEVICE = USE_CUDA ? :cuda : :cpu
const MG = (; max_grids=3, coarse_N=2000)
d = golden("sfincs_ncsx")

function scan(tag, n)
    nx, na, ll = d[tag*"_params"]
    field = golden_field(d, tag * "_field_")
    LARGE && (field = Yancc.resample(field, 25, 49))
    pg = UniformPitchAngleGrid(LARGE ? 101 : Int(na))
    E = d[tag*"_Erho"]
    values = range(extrema(E)...; length=n)
    return [DKEOperator(field, pg, MaxwellSpeedGrid(Int(nx)), golden_species(d, tag * "_"), e; lnlambda=ll) for e in values]
end

function report(name, what, t, sols, ref=nothing)
    its = [s.iterations for s in sols]
    err = ref === nothing ? NaN : maximum(maximum(abs.(a.particle_flux .- b.particle_flux)) for (a, b) in zip(sols, ref)) /
                                  maximum(maximum(abs.(b.particle_flux)) for b in ref)
    @printf("RESULT %-24s %-30s %7.1f s  %6.2f s/case  iterations %3d to %3d  max residual %7.1e  flux difference %7.1e\n",
        name, what, t, t / length(sols), minimum(its), maximum(its), maximum(s.residual for s in sols), err)
    flush(stdout)
end

quiet(f) = redirect_stderr(f, devnull)
let ops = scan("one", 3)[1:2]   # compile
    quiet(() -> solve_dke_batch(ops; device=DEVICE, multigrid=MG))
    solve_dke(ops[1]; device=DEVICE, multigrid=MG)
end

for tag in ("one", "two"), n in (LARGE ? (8,) : (16, 37))
    ops = scan(tag, n)
    name = "$tag $(join(Yancc.state_size(ops[1]), 'x')) x$n"
    t = @elapsed (single = [solve_dke(op; device=DEVICE, multigrid=MG) for op in ops]; sync())
    report(name, "one at a time", t, single)
    for groups in (1, 2, 4)
        t = @elapsed (sols = quiet(() -> solve_dke_batch(ops; device=DEVICE, multigrid=MG, groups)); sync())
        report(name, "batch, $groups preconditioner(s)", t, sols, single)
    end
end
