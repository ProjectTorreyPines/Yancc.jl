# Several 3-D cases solved together with one preconditioner (src/solve_dke_batch.jl),
# on host arrays.

function erho_scan(op, values)
    return [DKEOperator(op.field, op.pitchgrid, op.speedgrid, op.species, E) for E in values]
end

@testset "batched device operators" begin
    d = golden("multigrid_dke")
    op, cN = golden_dke_case(d, "a")
    dev = Val(:cpu)
    ops = erho_scan(op, op.Erho .* [0.0, 0.5, 1.0, 2.0])
    nb, N = length(ops), prod(Yancc.state_size(op))
    Pd = Yancc.to_device(dev, Yancc.dke_preconditioner(op; coarse_N=cN))
    X = reduce(hcat, [test_vector(N) .* k for k in 1:nb])
    # each column of a batched product is the product of its case
    bop = Yancc.to_device(dev, ops)
    Y = Yancc.apply!(similar(X), bop, X)
    for k in 1:nb
        @test Y[:, k] ≈ Yancc.apply!(zeros(N), ops[k], X[:, k]) rtol = 1e-12
    end
    L = Pd.multigrid.levels[end]
    Y = Yancc.apply!(similar(X), L.op, X)
    @test Y[:, 3] ≈ Yancc.apply!(zeros(N), L.op, X[:, 3]) rtol = 1e-12
    for S in L.smoothers
        Y = Yancc.smooth!(similar(X), S, X)
        @test all(Y[:, k] ≈ Yancc.smooth!(zeros(N), S, X[:, k]) for k in 1:nb)
    end
    V = vcat(X, reduce(hcat, [test_vector(2 * length(op.species)) .* 1e-3k for k in 1:nb]))
    Z = Yancc.precondition!(similar(V), Pd, V)
    W = Yancc.apply!(similar(V), Yancc.DeviceBorderedDKE(bop, Pd.B, Pd.C, N), V)
    for k in 1:nb
        @test Z[:, k] ≈ Yancc.precondition!(similar(V[:, k]), Pd, V[:, k]) rtol = 1e-10
        @test W[:, k] ≈ Yancc.apply_bordered!(similar(V[:, k]), ops[k], Yancc.DKEBorder(ops[k]), V[:, k]) rtol = 1e-12
    end
end

@testset "batched scan of the electric field $tag" for tag in ("a", "c")
    d = golden("multigrid_dke")
    op, cN = golden_dke_case(d, tag)
    ops = erho_scan(op, op.Erho .* [-1.0, 0.0, 0.5, 1.0, 1.5])
    sols = solve_dke_batch(ops; EparB=0.05, multigrid=(; coarse_N=cN), rtol=1e-8)
    for (o, s) in zip(ops, sols)
        ref = solve_dke(o; EparB=0.05, multigrid=(; coarse_N=cN), rtol=1e-8)
        @test s.residual < 1e-8
        @test s.particle_flux ≈ ref.particle_flux rtol = 1e-5
        @test s.heat_flux ≈ ref.heat_flux rtol = 1e-5
        @test s.JparB ≈ ref.JparB rtol = 1e-5
    end
    # groups and chunks change the preconditioners and the batches, not the answers
    split = solve_dke_batch(ops; EparB=0.05, multigrid=(; coarse_N=cN), rtol=1e-8, groups=2, batchsize=2)
    @test all(isapprox(a.heat_flux, b.heat_flux; rtol=1e-5) for (a, b) in zip(split, sols))
    # one case is the single solve with a plain GMRES
    one = solve_dke_batch(ops[4:4]; EparB=0.05, multigrid=(; coarse_N=cN), rtol=1e-8)[1]
    ref = solve_dke(ops[4]; EparB=0.05, multigrid=(; coarse_N=cN), rtol=1e-8)
    @test one.iterations <= ref.iterations
    @test isempty(solve_dke_batch(typeof(op)[]))
end

@testset "batched scan with the fluid correction, gradients and checks" begin
    d = golden("fluid_dke")
    nx, na, Erho, cN = d["f_params"]
    field, sp = golden_field(d), golden_species(d, "f_")
    grids = (UniformPitchAngleGrid(Int(na)), MaxwellSpeedGrid(Int(nx)))
    steeper = [LocalMaxwellian(s.species, s.temperature, s.density, 2 * s.dTdrho, s.dndrho) for s in sp]
    ops = [DKEOperator(field, grids..., sp, Erho), DKEOperator(field, grids..., steeper, Erho), DKEOperator(field, grids..., sp, 0.5 * Erho)]
    sols = solve_dke_batch(ops; EparB=[0.05, 0.0, 0.05], multigrid=(; coarse_N=Int(cN)))
    for (o, s, E) in zip(ops, sols, (0.05, 0.0, 0.05))
        ref = solve_dke(o; EparB=E, multigrid=(; coarse_N=Int(cN)))
        @test s.heat_flux ≈ ref.heat_flux rtol = 1e-3
        @test s.JparB ≈ ref.JparB rtol = 1e-3
    end
    denser = [LocalMaxwellian(s.species, s.temperature, 2 * s.density, s.dTdrho, s.dndrho) for s in sp]
    @test_throws ArgumentError solve_dke_batch([ops[1], DKEOperator(field, grids..., denser, Erho)])
    @test_throws ArgumentError solve_dke_batch(ops; EparB=[0.0, 0.0])
end

@testset "centred stencils with a fraction of upwinding" begin
    d = golden("multigrid_dke")
    upwind, cN = golden_dke_case(d, "a")
    blend, _ = golden_dke_case(d, "a"; p1_theta="4z+0.25d", p1_zeta="4z+0.25d")
    a = solve_dke(upwind; multigrid=(; coarse_N=cN), rtol=1e-8)
    b = solve_dke(blend; multigrid=(; coarse_N=cN), rtol=1e-8)
    # the multigrid of the upwind operator still preconditions it
    @test b.residual < 1e-8
    @test b.iterations <= 2 * a.iterations
    # the same equation: the answers differ by the truncation errors only
    @test b.heat_flux ≈ a.heat_flux rtol = 0.2
    @test !(b.heat_flux ≈ a.heat_flux)
    generic = solve_dke(blend; multigrid=(; coarse_N=cN), rtol=1e-8, device=:generic)
    @test generic.heat_flux ≈ b.heat_flux rtol = 1e-6
end
