# Timings of the 3-D solvers on the reference cases of the tests (W7-X monoenergetic,
# NCSX with one and two species), on the host and, with CUDA loaded, on the device.
#
#   julia -t 32 --project=<env> benchmark/stellarator.jl [cuda]
#
# The first solve of each kind is run twice, so compilation is not timed.

using Yancc, LinearAlgebra, NPZ, Printf
const USE_CUDA = "cuda" in ARGS
if USE_CUDA
    @eval using CUDA, CUDSS
end
include(joinpath(pkgdir(Yancc), "test", "golden", "layout.jl"))
sync() = USE_CUDA ? CUDA.synchronize() : nothing

function timed(f)
    f()
    sync()
    t = @elapsed (r = f(); sync())
    return t, r
end

function report(name, device, setup, solve, iterations)
    @printf("RESULT %-28s %-5s setup %6.2f s  solve %6.2f s  applications %s\n", name, device, setup, solve, iterations)
    flush(stdout)
end

devices = USE_CUDA ? (:cpu, :cuda) : (:cpu,)

let d = golden("monkes_w7x")
    field, pg = golden_field(d), UniformPitchAngleGrid(65)
    for (i, scale) in ((2, 1), (2, 2))
        nuhat, erhat = d["monkes"][i, 1:2]
        f = scale == 1 ? field : Yancc.resample(field, 33, 65)
        p = scale == 1 ? pg : UniformPitchAngleGrid(129)
        E = d["sign"] * erhat * f.a_minor
        for device in devices
            ts, M = timed(() -> Yancc.mdke_preconditioner(f, p, E, nuhat; coarse_N=1000))
            Mdev = device == :cpu ? M : Yancc.to_device(Val(device), M)
            t, sol = timed(() -> solve_mdke(f, p, E, nuhat; preconditioner=Mdev, device))
            report("W7-X mono $(p.nalpha)x$(f.ntheta)x$(f.nzeta)", device, ts, t, sol.iterations)
        end
    end
end

let d = golden("sfincs_ncsx")
    for tag in ("one", "two"), scale in (1, 2)
        nx, na, ll = d[tag*"_params"]
        field = golden_field(d, tag * "_field_")
        scale == 2 && (field = Yancc.resample(field, 25, 49))
        pg = UniformPitchAngleGrid(scale == 1 ? Int(na) : 101)
        op = DKEOperator(field, pg, MaxwellSpeedGrid(Int(nx)), golden_species(d, tag * "_"), d[tag*"_Erho"][11]; lnlambda=ll)
        for device in devices
            ts, P = timed(() -> Yancc.dke_preconditioner(op; max_grids=3, coarse_N=2000))
            Pdev = device == :cpu ? P : Yancc.to_device(Val(device), P)
            t, sol = timed(() -> solve_dke(op; preconditioner=Pdev, device))
            report("NCSX $tag $(join(Yancc.state_size(op), 'x'))", device, ts, t, sol.iterations)
        end
    end
end
