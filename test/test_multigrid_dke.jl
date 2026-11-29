# Multigrid preconditioner of the drift kinetic equation, piece by piece against the
# Python code, and the iterative solve. Case "a" is a stellarator, "c" a tokamak.

function golden_dke_case(d, tag; kw...)
    nx, na, Erho, cN = d[tag*"_params"]
    field = golden_field(d, tag * "_field_")
    sp = golden_species(d, tag * "_")
    op = DKEOperator(field, UniformPitchAngleGrid(Int(na)), MaxwellSpeedGrid(Int(nx)), sp, Erho; kw...)
    return op, Int(cN)
end

@testset "DKE line blocks $name" for name in ("dke3d_er", "tokamak_er")
    # every block is the part of the dense matrix that couples one grid line
    op, _ = golden_operator(golden(name); energy_exchange=true)
    dims = Yancc.state_size(op)
    K = Yancc.dense_matrix(op)
    L = LinearIndices(dims)
    scale = maximum(abs, K)
    @test Yancc.diagonal(op) ≈ reshape(diag(K), dims) rtol = 1e-12
    for (dim, axis) in enumerate((:a, :t, :z, :x, :s))
        B = Yancc.line_blocks(op, axis)
        others = setdiff(1:5, dim)
        err = 0.0
        for (l, I) in enumerate(CartesianIndices(dims[others]))
            idx = [L[ntuple(k -> k == dim ? p : I[findfirst(==(k), others)], 5)...] for p in 1:dims[dim]]
            err = max(err, maximum(abs, B[:, :, l] .- K[idx, idx]))
        end
        @test err < 1e-13 * scale
    end
    Bt = Yancc.line_blocks(op, :a; bandwidth=2)
    @test all(Bt[i, j, 1] == 0 for i in 1:dims[1], j in 1:dims[1] if abs(i - j) > 2)
end

@testset "DKE multigrid $tag" for tag in ("a", "c")
    d = golden("multigrid_dke")
    op, cN = golden_dke_case(d, tag)
    P = Yancc.dke_preconditioner(op; coarse_N=cN)
    M = P.multigrid
    levels = Int.(d[tag*"_levels"])
    @test [collect(L.dims[1:3]) for L in M.levels] == [levels[k, :] for k in axes(levels, 1)]
    Lf, L1 = M.levels[end], M.levels[1]
    dims = Lf.dims
    N = prod(dims)
    x = pystate(test_vector(N), dims)
    @test relerr(pysub(Yancc.diagonal(Lf.op)), d[tag*"_diagonal"]) < 1e-12
    out = similar(x)
    Yancc.apply!(out, Lf.op, x)
    @test relerr(pysub(out), d[tag*"_level_mv"]) < 1e-11
    @test relerr(pysub(reshape(Yancc._rounding_scale(Lf.op)[1:N], dims)), d[tag*"_floor"]) < 1e-12
    @test Yancc._entropy_weights(op)[(N+1):end] ≈ d[tag*"_weights"] rtol = 1e-12
    dx = zeros(N)
    for (S, name) in zip(Lf.smoothers, ("plane", "s", "x", "a", "l01t", "l01z"))
        Yancc.smooth!(dx, S, vec(x))
        @test relerr(pysub(reshape(dx, dims)), d["$(tag)_smooth_$name"]) < 1e-8
    end
    xc = pystate(test_vector(prod(L1.dims)), L1.dims)
    @test !isempty(M.coarse_inverse.matrix) == (d[tag*"_coarse_refine"] == 1)
    @test relerr(pysub(reshape(M.coarse_inverse \ vec(xc), L1.dims)), d[tag*"_coarse"]) < 1e-6
    z = zeros(N)
    Yancc.precondition!(z, M, vec(x))
    @test relerr(pysub(reshape(z, dims)), d[tag*"_cycle"]) < 1e-6
    ns = dims[5]
    v = vcat(vec(x), test_vector(2ns) .* 1e-3)
    y = similar(v)
    Yancc.precondition!(y, P, v)
    @test relerr(pysub(reshape(y[1:N], dims)), d[tag*"_bordered_f"]) < 1e-6
    @test relerr(y[(N+1):end], d[tag*"_bordered_s"]) < 1e-8

    sol = solve_dke(op; EparB=0.05, multigrid=(; coarse_N=cN), rtol=1e-8)
    nmv, res = d[tag*"_solve_info"]
    @test sol.iterations == nmv
    @test sol.residual < 1e-8
    for k in (:particle_flux, :heat_flux, :VparB, :JparB, :J_rho, :particle_source, :heat_source)
        ref = d["$(tag)_solve_$k"]
        @test relerr(getfield(sol, k), ref) < 1e-6
    end
    ref = solve_dke_reference(op; EparB=0.05)
    @test relerr(sol.heat_flux, ref.heat_flux) < 1e-6
    @test relerr(sol.JparB, ref.JparB) < 1e-6
end

# Fluid correction of the preconditioner at high collisionality.
@testset "fluid correction $tag" for tag in ("f", "g")
    d = golden("fluid_dke")
    nx, na, Erho, cN = d[tag*"_params"]
    op = DKEOperator(golden_field(d), UniformPitchAngleGrid(Int(na)), MaxwellSpeedGrid(Int(nx)), golden_species(d, tag * "_"), Erho)
    @test Yancc.fluid_weights(op) ≈ d[tag*"_weights"] rtol = 1e-10
    F = Yancc.FluidCorrection(op)
    dims = Yancc.state_size(op)
    N = prod(dims)
    v = vcat(vec(pystate(test_vector(N), dims)), test_vector(4) .* 1e-3)
    z = similar(v)
    Yancc.apply_fluid!(z, F, v)
    @test relerr(pysub(reshape(z[1:N], dims)), d[tag*"_fluid_f"]) < 1e-8
    @test relerr(z[(N+1):end], d[tag*"_fluid_s"]) < 1e-8
    # exact on the fluid subspace: the fluid moments of the residual vanish
    F1 = Yancc.FluidCorrection(op; weights=ones(2))
    border = Yancc.DKEBorder(op)
    b = zeros(N + 4)
    b[1:N] .= vec(Yancc.dke_rhs(op, 0.05))
    Yancc.apply_fluid!(z, F1, b)
    t = similar(b)
    Yancc.apply_bordered!(t, op, border, z)
    moments(x) = Yancc._fluid_restrict(F1.Psi, reshape(x[1:N], dims))
    @test norm(moments(b .- t)) < 1e-9 * norm(moments(b))
    tag == "g" && continue
    for (fc, key) in ((false, "_solve"), (true, "_fluid"))
        sol = solve_dke(op; EparB=0.05, multigrid=(; coarse_N=Int(cN), fluid_correction=fc))
        @test sol.residual < 1e-5
        @test isapprox(sol.iterations, d[tag*key*"_info"][1]; atol=3)
        for k in (:particle_flux, :heat_flux, :VparB, :JparB)
            @test relerr(getfield(sol, k), d["$(tag)$(key)_$k"]) < 1e-5
        end
    end
end

# NCSX at rho = 0.5 against SFINCS scans of the radial electric field and the Python
# solves (yancc's test_solve_dke_ncsx_1species and _2species).
@testset "NCSX against SFINCS, $tag" for tag in ("one", "two")
    d = golden("sfincs_ncsx")
    nx, na, ll = d[tag*"_params"]
    field = golden_field(d, tag * "_field_")
    sp = golden_species(d, tag * "_")
    scale(k) = 5e-2 .* vec(sum(abs, d["$(tag)_sfincs_$k"]; dims=1)) ./ size(d["$(tag)_sfincs_$k"], 1)
    for idx in (0, 10, 20)
        op = DKEOperator(field, UniformPitchAngleGrid(Int(na)), MaxwellSpeedGrid(Int(nx)), sp, d[tag*"_Erho"][idx+1]; lnlambda=ll)
        sol = solve_dke(op; multigrid=(; max_grids=3, coarse_N=2000))
        key = "$(tag)_$(idx)_fluid"
        @test sol.residual < 1e-5
        @test isapprox(sol.iterations, d[key*"_info"][1]; atol=2)
        for k in (:particle_flux, :heat_flux, :VparB)
            ref = d["$(key)_$k"]
            @test all(abs.(getfield(sol, k) .- ref) .< 2e-4 .* maximum(abs, ref) .+ 1e-3 .* scale(k))
            @test all(abs.(getfield(sol, k) .- d["$(tag)_sfincs_$k"][idx+1, :]) .< scale(k))
        end
    end
end
