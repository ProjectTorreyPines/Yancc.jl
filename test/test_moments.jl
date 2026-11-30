# Experimental Legendre moment correction of the 3-D preconditioner.

@testset "moment correction $tag" for tag in ("a", "c")
    d = golden("multigrid_dke")
    op, cN = golden_dke_case(d, tag)
    dims = Yancc.state_size(op)
    N = prod(dims)
    border = Yancc.DKEBorder(op)
    C = Yancc.MomentCorrection(op, border; moments=3)
    b = zeros(N + 2 * dims[5])
    b[1:N] .= vec(Yancc.dke_rhs(op, 0.05))
    z, t = similar(b), similar(b)
    Yancc.apply_fluid!(z, C, b)
    Yancc.apply_bordered!(t, op, border, z)
    # exact on its subspace: the first Legendre moments of the residual vanish
    moments(x) = C.W * reshape(x[1:N], dims[1], :)
    @test norm(moments(b .- t)) < 1e-8 * norm(moments(b))
    @test norm((b.-t)[(N+1):end]) < 1e-8 * norm(b)
    ref = solve_dke(op; EparB=0.05, multigrid=(; coarse_N=cN), rtol=1e-8)
    for options in ((; correction=:moments, moments=3), (; correction=:moments, moments=4, smooth_only=true), (; correction=:none))
        sol = solve_dke(op; EparB=0.05, multigrid=(; coarse_N=cN, options...), rtol=1e-8, flexible=true)
        @test sol.residual < 1e-8
        @test sol.heat_flux ≈ ref.heat_flux rtol = 1e-6
    end
    @test_throws ArgumentError Yancc.dke_preconditioner(op; correction=:other)
end

# the 3-D solver on an axisymmetric field against the solver specialized to it
@testset "solve_dke on a tokamak: $name" for name in ("tokamak", "tokamak_er")
    op, EparB = golden_operator(golden(name))
    ref = solve_dke_tokamak(op; EparB, rtol=1e-10)
    sol = solve_dke(op; EparB, rtol=1e-9, multigrid=(; coarse_N=500))
    @test sol.residual < 1e-9
    @test sol.particle_flux ≈ ref.particle_flux rtol = 1e-5
    @test sol.heat_flux ≈ ref.heat_flux rtol = 1e-5
    @test sol.JparB ≈ ref.JparB rtol = 1e-5
end
