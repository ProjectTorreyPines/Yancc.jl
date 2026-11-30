# The array-generic operators and preconditioner used on a device, run here on host
# arrays against the host implementation.

@testset "generic monoenergetic solve" begin
    d = golden("multigrid_mdke")
    field = golden_field(d)
    na, er, nu = d["b_params"]
    pg = UniformPitchAngleGrid(Int(na))
    dev = Val(:cpu)
    M = Yancc.mdke_preconditioner(field, pg, er, nu; coarse_N=125)
    Md = Yancc.to_device(dev, M)
    op = MDKEOperator(field, pg, er, nu)
    opd = Yancc.to_device(dev, op)
    n = prod(Yancc.state_size(op))
    x = test_vector(n)
    y, yd = similar(x), similar(x)
    Yancc.apply!(y, op, x)
    Yancc.apply!(yd, opd, x)
    @test yd ≈ y rtol = 1e-12
    for (S, Sd) in zip(M.levels[end].smoothers, Md.levels[end].smoothers)
        @test Yancc.smooth!(similar(x), Sd, x) ≈ Yancc.smooth!(similar(x), S, x) rtol = 1e-10
    end
    @test Yancc.precondition!(similar(x), Md, x) ≈ Yancc.precondition!(similar(x), M, x) rtol = 1e-9
    host = solve_mdke(field, pg, er, nu; multigrid=(; coarse_N=125), rtol=1e-9)
    generic = solve_mdke(field, pg, er, nu; multigrid=(; coarse_N=125), rtol=1e-9, device=:generic)
    @test generic.iterations == host.iterations
    @test monoenergetic_coefficients(generic) ≈ monoenergetic_coefficients(host) rtol = 1e-8
end

@testset "generic drift kinetic solve $tag" for tag in ("a", "c")
    d = golden("multigrid_dke")
    op, cN = golden_dke_case(d, tag)
    dev = Val(:cpu)
    P = Yancc.dke_preconditioner(op; coarse_N=cN)
    Pd = Yancc.to_device(dev, P)
    dims = Yancc.state_size(op)
    N = prod(dims)
    x = test_vector(N)
    y, yd = similar(x), similar(x)
    Yancc.apply!(y, op, x)
    Yancc.apply!(yd, Yancc.to_device(dev, op), x)
    @test yd ≈ y rtol = 1e-12
    Lf, Ld = P.multigrid.levels[end], Pd.multigrid.levels[end]
    Yancc.apply!(y, Lf.op, x)
    Yancc.apply!(yd, Ld.op, x)
    @test yd ≈ y rtol = 1e-12
    for (S, Sd) in zip(Lf.smoothers, Ld.smoothers)
        @test Yancc.smooth!(similar(x), Sd, x) ≈ Yancc.smooth!(similar(x), S, x) rtol = 1e-9
    end
    v = vcat(x, test_vector(2 * dims[5]) .* 1e-3)
    @test Yancc.precondition!(similar(v), Pd, v) ≈ Yancc.precondition!(similar(v), P, v) rtol = 1e-8
    border = Yancc.DKEBorder(op)
    w, wd = similar(v), similar(v)
    Yancc.apply_bordered!(w, op, border, v)
    Yancc.apply!(wd, Pd.system, v)
    @test wd ≈ w rtol = 1e-12
    host = solve_dke(op; EparB=0.05, multigrid=(; coarse_N=cN), rtol=1e-8)
    generic = solve_dke(op; EparB=0.05, multigrid=(; coarse_N=cN), rtol=1e-8, device=:generic)
    @test generic.iterations == host.iterations
    @test generic.heat_flux ≈ host.heat_flux rtol = 1e-7
    @test generic.JparB ≈ host.JparB rtol = 1e-7
end

@testset "generic solve with the fluid correction" begin
    d = golden("fluid_dke")
    nx, na, Erho, cN = d["f_params"]
    op = DKEOperator(golden_field(d), UniformPitchAngleGrid(Int(na)), MaxwellSpeedGrid(Int(nx)), golden_species(d, "f_"), Erho)
    host = solve_dke(op; EparB=0.05, multigrid=(; coarse_N=Int(cN)))
    generic = solve_dke(op; EparB=0.05, multigrid=(; coarse_N=Int(cN)), device=:generic)
    @test isapprox(generic.iterations, host.iterations; atol=3)
    @test generic.heat_flux ≈ host.heat_flux rtol = 1e-5
    @test_throws ErrorException solve_dke(op; device=:nodevice)
end
