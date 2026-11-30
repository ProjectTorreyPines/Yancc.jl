# GCROT(m,k) against the Python implementation on a small nonsymmetric system.

@testset "gcrotmk" begin
    d = golden("krylov")
    Amat, b, Mmat, w, floor = d["A"], d["b"], d["M"], d["w"], d["floor"]
    A!(y, x) = mul!(y, Amat, x)
    M!(z, r) = mul!(z, Mmat, r)
    cases = (
        "plain" => (nothing, (; m=6, k=3, rtol=1e-10, maxiter=60)),
        "nostab" => (nothing, (; m=6, k=3, rtol=1e-10, maxiter=60, stabilize_every=0)),
        "prec" => (M!, (; m=5, k=2, rtol=1e-11, maxiter=60)),
        "linear" => (M!, (; m=5, k=2, rtol=1e-11, maxiter=60, flexible=false)),
        "weights" => (M!, (; m=6, k=3, rtol=1e-9, maxiter=60, weights=w)),
        "floor" => (nothing, (; m=6, k=3, rtol=1e-9, maxiter=60, residual_floor=floor)),
        "long" => (nothing, (; m=40, k=4, rtol=1e-12, maxiter=5)),
    )
    results = Dict{String,Any}()
    for (name, (M, kw)) in cases
        x, info = Yancc.gcrotmk!(zeros(length(b)), A!, b, M; kw...)
        results[name] = (x, info, M, kw)
        outer, nmv, res, ok = d[name*"_info"]
        @test info.converged == (ok == 1)
        @test info.iterations == outer
        @test info.nmv == nmv
        @test info.residual ≈ res rtol = 1e-3
        @test relerr(x, d[name*"_x"]) < 1e-9
        # the recycled pair satisfies C = A U, and its first column is the solution
        @test info.U[:, 1] == x
        @test Amat * info.U ≈ info.C rtol = 1e-8
        @test info.U ≈ d[name*"_U"] rtol = 1e-6
    end
    # warm start on a nearby right hand side
    for (name, src) in (("warm", "plain"), ("warm_w", "weights"))
        x0, info0, M, kw = results[src]
        x, info = Yancc.gcrotmk!(copy(x0), A!, d["b2"], M; U=info0.U, C=info0.C, kw...)
        outer, nmv, res, ok = d[name*"_info"]
        @test info.converged
        @test info.iterations == outer
        @test info.nmv == nmv
        @test relerr(x, d[name*"_x"]) < 1e-9
        # C is recomputed when only U is given
        x2, info2 = Yancc.gcrotmk!(copy(x0), A!, d["b2"], M; U=info0.U, kw...)
        @test relerr(x2, x) < 1e-8
        @test info2.nmv == info.nmv + count(!iszero, eachcol(info0.U))   # unused columns are skipped
    end
    # exact solution as the initial guess, zero right hand side
    x, info = Yancc.gcrotmk!(Amat \ b, A!, b; rtol=1e-8)
    @test info.converged && info.iterations == 0
    x, info = Yancc.gcrotmk!(zeros(length(b)), A!, zeros(length(b)))
    @test info.converged && all(iszero, x)
end
