# Field resampling and the monoenergetic operator against the Python code.

@testset "resample" begin
    d = golden("resample")
    f0 = golden_field(d)
    keys = (:B_sup_t, :B_sup_z, :B_sub_t, :B_sub_z, :sqrtg, :Bmag, :dBdt, :dBdz)
    for (nt, nz) in ((6, 8), (9, 13), (5, 5), (4, 6), (5, 7))
        f1 = Yancc.resample(f0, nt, nz)
        @test size(f1.Bmag) == (nt, nz)
        for k in (keys..., :bdotgradB, :BxgradrhodotgradB)
            ref = d["r$(nt)x$(nz)_$k"]
            @test getfield(f1, k) ≈ ref atol = 1e-12 * maximum(abs, ref)
        end
        @test f1.Bmag_fsa ≈ d["r$(nt)x$(nz)_Bmag_fsa"] rtol = 1e-12
        @test f1.B2mag_fsa ≈ d["r$(nt)x$(nz)_B2mag_fsa"] rtol = 1e-12
    end
    fe = Yancc.resample(f0, 6, 8)
    for (nt, nz) in ((5, 7), (4, 4), (9, 12), (3, 5))
        f1 = Yancc.resample(fe, nt, nz)
        for k in keys
            ref = d["e$(nt)x$(nz)_$k"]
            @test getfield(f1, k) ≈ ref atol = 1e-12 * maximum(abs, ref)
        end
    end
end

function golden_mdke(d; gauge=true)
    na, erhohat, nuhat, p2 = d["params"]
    field = golden_field(d)
    return MDKEOperator(field, UniformPitchAngleGrid(Int(na)), erhohat, nuhat; p1=d["p1"], p2=Int(p2), gauge)
end

@testset "monoenergetic operator $name" for name in ("mdke", "mdke_er", "mdke_2d", "mdke_tok")
    d = golden(name)
    d["p1"] = name == "mdke_2d" ? "2d" : "4d"
    op = golden_mdke(d)
    dims = Yancc.state_size(op)
    n = prod(dims)
    x = pystate3(test_vector(n), dims)
    out = similar(x)
    for (k, w) in (("opa", (1, 0, 0, 0)), ("opt", (0, 1, 0, 0)), ("opz", (0, 0, 1, 0)), ("opp", (0, 0, 0, 1)))
        Yancc._apply_terms!(out, op, x, w)
        ref = pystate3(d[k*"_x"], dims)
        @test out ≈ ref atol = 1e-12 * max(maximum(abs, ref), 1e-300)
    end
    Yancc.apply!(out, golden_mdke(d; gauge=false), x)
    @test relerr(out, pystate3(d["A0_x"], dims)) < 1e-12
    Yancc.apply!(out, op, x)
    @test relerr(out, pystate3(d["A_x"], dims)) < 1e-12
    @test relerr(Yancc.diagonal(op), pystate3(d["diagonal"], dims)) < 1e-12
    for axis in (:a, :t, :z)
        @test relerr(Yancc.line_blocks(op, axis), pyblocks(d["blocks_"*string(axis)])) < 1e-12
    end
    # the blocks are the entries of the matrix that couple one line
    K = Yancc.dense_matrix(op)
    L = LinearIndices(dims)
    ba = Yancc.line_blocks(op, :a)
    bt = Yancc.line_blocks(op, :t)
    @test ba[:, :, 2] ≈ K[L[:, 2, 1], L[:, 2, 1]]
    @test bt[:, :, 3] ≈ K[L[3, :, 1], L[3, :, 1]]
    @test relerr(Yancc.mdke_rhs(op.field, op.pitchgrid), permutedims(reshape(d["rhs"]', 3, dims[3], dims[2], dims[1]), (4, 3, 2, 1))) < 1e-13

    sol = solve_mdke_reference(op.field, op.pitchgrid, op.erhohat, op.nuhat; p1=op.p1, p2=op.p2)
    @test relerr(sol.f[:, :, :, 1], pystate3(d["f1"], dims)) < 1e-9
    @test relerr(sol.f[:, :, :, 3], pystate3(d["f2"], dims)) < 1e-9
    @test relerr(monoenergetic_coefficients(sol), d["Dij"]) < 1e-9
    @test relerr(monoenergetic_coefficients(sol; dkes=true), d["Dij_DKES"]) < 1e-9
end
