# Deflated root search and the ambipolar radial electric field, against the Python code.

root_cases() = (
    cubic=(x -> ((x + 2) * (x - 0.5) * (x - 3) / 10, ((x - 0.5) * (x - 3) + (x + 2) * (x - 3) + (x + 2) * (x - 0.5)) / 10), (-5.0, 5.0), 0.0, 3),
    pair=(x -> (((x - 1)^2 - 1e-4) * (x + 2) / 5, (2 * (x - 1) * (x + 2) + (x - 1)^2 - 1e-4) / 5), (-3.0, 3.0), 0.0, 3),
    saturated=(x -> (tanh(3 * (x - 1.2)) * (1 + 0.1 * x), 3 * sech(3 * (x - 1.2))^2 * (1 + 0.1 * x) + 0.1 * tanh(3 * (x - 1.2))), (-4.0, 4.0), -3.0, 2),
    currents=(x -> begin
            a, b = exp(0.8 * x), 1.5 + 0.9 * sin(1.3 * x)
            da, db = 0.8 * a, 0.9 * 1.3 * cos(1.3 * x)
            n, den = a - b, a + abs(b)
            (n / den, ((da - db) * den - n * (da + sign(b) * db)) / den^2)
        end, (-6.0, 4.0), -1.0, 3),
    none=(x -> (1 + x^2, 2x), (-2.0, 2.0), 0.5, 1),
)

@testset "deflated roots $name, $method" for name in keys(root_cases()), method in (:secant, :newton)
    d = golden("roots")
    f, bounds, x0, n = root_cases()[name]
    nev = Ref(0)
    fun(x, need) = (nev[] += 1; f(x))
    roots, info = Yancc.deflated_roots(fun, [x0], n; bounds, method)
    ref = d["$(name)_$(method)_x"]
    found = isfinite.(ref)
    @test isfinite.(roots) == found
    @test roots[found] ≈ ref[found] rtol = 1e-6
    refinfo = d["$(name)_$(method)_info"]
    @test info.searches == refinfo[1]
    @test info.steps == refinfo[2:end]
    @test all(abs.(info.residual[found]) .< 1e-4)
end

@testset "deflated roots: options" begin
    f, bounds, x0, n = root_cases().cubic
    @test_throws ArgumentError Yancc.deflated_roots((x, need) -> f(x), [x0], n; bounds, method=:bisect)
    @test_throws ArgumentError Yancc.deflated_roots((x, need) -> f(x), [x0], n; bounds=(1.0, -1.0))
    # guesses at the roots, tighter tolerance
    seen = Float64[]
    roots, info = Yancc.deflated_roots((x, need) -> f(x), [-2.1, 0.4, 3.2], n; bounds, ftol=1e-10, on_root=x -> push!(seen, x))
    @test sort(roots) ≈ [-2.0, 0.5, 3.0] atol = 1e-5
    @test seen == roots
end

@testset "ambipolar electric field $tag" for tag in ("a", "b")
    d = golden("ambipolar")
    field = golden_field(d)
    sp = golden_species(d, tag * "_")
    Erho, sols, info = solve_dke_ambipolar(field, UniformPitchAngleGrid(15), MaxwellSpeedGrid(3), sp, 3; multigrid=(; coarse_N=750))
    ref = d[tag*"_Erho"]
    found = isfinite.(ref)
    @test length(Erho) == count(found) == length(sols)
    @test Erho ≈ ref[found] rtol = 2e-3
    @test info.scale ≈ d[tag*"_scale"] rtol = 1e-3
    @test all(abs.(info.residual) .< 1e-4)
    charges = [s.species.charge for s in sp]
    for (j, sol) in enumerate(sols)
        @test abs(sum(charges .* sol.particle_flux)) < 1e-4 * info.scale
        # the fluxes at the root: the two species carry the same particle flux
        @test sol.particle_flux[1] ≈ sol.particle_flux[2] rtol = 1e-3
        @test sol.heat_flux ≈ d[tag*"_heat_flux"][j, :] rtol = 2e-2
        # the solution is that of a direct solve at the same field
        op = DKEOperator(field, UniformPitchAngleGrid(15), MaxwellSpeedGrid(3), sp, Erho[j])
        direct = solve_dke(op; multigrid=(; coarse_N=750), rtol=1e-8)
        @test sol.heat_flux ≈ direct.heat_flux rtol = 1e-3
    end
end

@testset "ambipolar electric field by batches $tag" for tag in ("a", "b")
    d = golden("ambipolar")
    field = golden_field(d)
    sp = golden_species(d, tag * "_")
    grids = (UniformPitchAngleGrid(15), MaxwellSpeedGrid(3))
    ref, _, rinfo = solve_dke_ambipolar(field, grids..., sp, 3; multigrid=(; coarse_N=750))
    Erho, sols, info = solve_dke_ambipolar(field, grids..., sp, 3; multigrid=(; coarse_N=750), scan=9)
    @test issorted(Erho)
    @test length(Erho) == length(ref) == length(sols)
    @test Erho ≈ sort(ref) rtol = 2e-3
    @test info.scale ≈ rinfo.scale rtol = 1e-2
    @test all(abs.(info.residual) .< 1e-4)
    @test info.evaluations <= 9 + sum(info.steps) * 9
    charges = [s.species.charge for s in sp]
    @test all(abs(sum(charges .* sol.particle_flux)) < 1e-4 * info.scale for sol in sols)
    # at most the number of roots asked for, and none where the current keeps its sign
    one, _, _ = solve_dke_ambipolar(field, grids..., sp, 1; multigrid=(; coarse_N=750), scan=9)
    @test length(one) == min(1, length(Erho))
    isempty(Erho) || @test one[1] ≈ Erho[1] rtol = 1e-6
    lo = isempty(Erho) ? 0.0 : maximum(Erho)
    none, nosols, _ = solve_dke_ambipolar(field, grids..., sp, 3; multigrid=(; coarse_N=750), scan=3,
        bounds=(lo + 1.0e3, lo + 1.2e3), scale=info.scale)
    @test isempty(none) && isempty(nosols)
end

@testset "ambipolar options" begin
    d = golden("ambipolar")
    args = (golden_field(d), UniformPitchAngleGrid(15), MaxwellSpeedGrid(3), golden_species(d, "a_"), 1)
    @test_throws ArgumentError solve_dke_ambipolar(args...; scan=1)
    @test_throws ArgumentError solve_dke_ambipolar(args...; device=:cuda)
    @test_throws ArgumentError solve_dke_ambipolar(args...; bounds=(1.0, -1.0), scan=5)
end
