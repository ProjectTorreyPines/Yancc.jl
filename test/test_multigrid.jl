# Multigrid preconditioner of the monoenergetic equation, piece by piece against the
# Python code, and the iterative solve.

@testset "grid resolutions" begin
    d = golden("multigrid_mdke")
    for (i, row) in enumerate(eachrow(d["res_cases"]))
        ns, nx, na, nt, nz, cN, mg, cf = row
        res = Yancc.grid_resolutions(Int(na), Int(nt), Int(nz); prefix=Int(ns * nx), coarse_N=Int(cN),
            min_nz=nz == 1 ? 1 : 5, max_grids=mg == 0 ? nothing : Int(mg), coarsening_factor=cf == 0 ? nothing : cf)
        ref = Int.(d["res_$(i-1)"])
        @test length(res) == size(ref, 1)
        @test all(collect(res[k]) == ref[k, 3:5] for k in eachindex(res))
    end
    @test_throws ArgumentError Yancc.grid_resolutions(65, 17, 33; max_grids=3, coarsening_factor=2)
    for p1 in ("2d", "4d"), ax in (:a, :t, :z)
        w = [Yancc.mdke_smoothing_weight(p1, nu, ax) for nu in d["weight_nu"]]
        @test w ≈ d["weight_$(p1)_$ax"] rtol = 1e-7
    end
end

@testset "monoenergetic multigrid $tag" for tag in ("a", "b")
    d = golden("multigrid_mdke")
    field = golden_field(d)
    na, er, nu = d[tag*"_params"]
    pg = UniformPitchAngleGrid(Int(na))
    M = Yancc.mdke_preconditioner(field, pg, er, nu; coarse_N=125)
    levels = Int.(d[tag*"_levels"])
    @test [collect(L.dims) for L in M.levels] == [levels[k, :] for k in axes(levels, 1)]
    for k in 2:length(M.levels)
        L, below = M.levels[k], M.levels[k-1]
        P = L.transfer
        @test P.Pa ≈ d["$(tag)_Pa_$(k-2)"] atol = 1e-13
        @test P.Pt ≈ d["$(tag)_Pt_$(k-2)"] atol = 1e-13
        @test P.Pz ≈ d["$(tag)_Pz_$(k-2)"] atol = 1e-13
        nc, nf = prod(below.dims), prod(L.dims)
        @test relerr(Yancc.prolong(P, pystate3(test_vector(nc), below.dims)), pystate3(d["$(tag)_prolong_$(k-2)"], L.dims)) < 1e-13
        @test relerr(Yancc.restrict(P, pystate3(test_vector(nf), L.dims)), pystate3(d["$(tag)_restrict_$(k-2)"], below.dims)) < 1e-13
        x = vec(pystate3(test_vector(nf), L.dims))
        dx = similar(x)
        for (S, name) in zip(L.smoothers, ("plane", "a", "t", "z"))
            @test S.weight ≈ d["$(tag)_weight_$(k-1)_$name"][1] rtol = 1e-7
            Yancc.smooth!(dx, S, x)
            @test relerr(reshape(dx, L.dims), pystate3(d["$(tag)_smooth_$(k-1)_$name"], L.dims)) < 1e-9
        end
    end
    L1, Lf = M.levels[1], M.levels[end]
    xc = vec(pystate3(test_vector(prod(L1.dims)), L1.dims))
    @test relerr(reshape(M.coarse_inverse \ xc, L1.dims), pystate3(d[tag*"_coarse"], L1.dims)) < 1e-9
    xf = vec(pystate3(test_vector(prod(Lf.dims)), Lf.dims))
    z = similar(xf)
    Yancc.precondition!(z, M, xf)
    @test relerr(reshape(z, Lf.dims), pystate3(d[tag*"_cycle"], Lf.dims)) < 1e-8
    Mv = Yancc.mdke_preconditioner(field, pg, er, nu; coarse_N=125, cycle_index=1, v1=1, v2=2)
    Yancc.precondition!(z, Mv, xf)
    @test relerr(reshape(z, Lf.dims), pystate3(d[tag*"_vcycle"], Lf.dims)) < 1e-8
    # banded and dense line solves agree (long pitch lines use banded storage)
    opl = MDKEOperator(field, UniformPitchAngleGrid(41), er, nu; p1="2d", p2=2)
    dl = Yancc.state_size(opl)
    xl = test_vector(prod(dl))
    blocks = Yancc.line_blocks(opl, :a)
    Sb = Yancc.LineSmoother(copy(blocks), dl, 1, 0.6)
    Sd = Yancc.LineSmoother(copy(blocks), dl, 1, 0.6; banded=false)
    @test Sb.bandwidth == 4 && Sd.bandwidth == 0
    @test Yancc.smooth!(similar(xl), Sb, xl) ≈ Yancc.smooth!(similar(xl), Sd, xl) rtol = 1e-10

    sol = solve_mdke(field, pg, er, nu; multigrid=(; coarse_N=125), rtol=1e-9)
    nmv1, nmv2, res1, res2 = d[tag*"_info"]
    @test sol.iterations == [nmv1, nmv2]
    @test all(sol.residual .< 1e-9)
    @test relerr(monoenergetic_coefficients(sol), d[tag*"_Dij"]) < 1e-7
    ref = solve_mdke_reference(field, pg, er, nu)
    @test relerr(monoenergetic_coefficients(sol), monoenergetic_coefficients(ref)) < 1e-7
    # restart from the solution, with the same preconditioner
    again = solve_mdke(field, pg, er, nu; preconditioner=M, guess=sol, rtol=1e-8)
    @test again.iterations == [1, 1]
end

# W7-X (EIM configuration, s = 0.2) at 65 × 17 × 33 against the MONKES database and the
# Python solves. MONKES uses the magnitude of the Boozer Jacobian, which for this field
# reverses the electric field and the signs of D13 and D31.
@testset "W7-X monoenergetic coefficients" begin
    d = golden("monkes_w7x")
    field = golden_field(d)
    pg = UniformPitchAngleGrid(65)
    sgn = d["sign"]
    for (i, row) in enumerate(eachrow(d["monkes"]))
        nuhat, erhat, D11, D31, D13, D33 = row
        sol = solve_mdke(field, pg, sgn * erhat * field.a_minor, nuhat; multigrid=(; coarse_N=1000))
        D = monoenergetic_coefficients(sol; dkes=true)
        py = d["python"][i, :]
        @test sol.iterations == py[1:2]
        @test relerr(D, permutedims(reshape(py[3:11], 3, 3))) < 2e-4
        @test D[1, 1] ≈ D11 rtol = 5e-2
        @test sgn * D[3, 1] ≈ D31 rtol = 5e-2 atol = 1e-4
        @test sgn * D[1, 3] ≈ D13 rtol = 5e-2 atol = 1e-4
        @test D[3, 3] ≈ D33 rtol = 5e-2
        @test D[3, 1] ≈ -D[1, 3] rtol = 1e-2 atol = 1e-4   # Onsager symmetry
    end
end
