# Fields from equilibrium files against the Python loaders, on small files cut from the
# NCSX files of the yancc repository (test/golden/tiny*). The NetCDF formats are read
# here from a copy of the file contents; test_netcdf.jl reads the files themselves.

const FIELD_KEYS = (:B_sup_t, :B_sup_z, :B_sub_t, :B_sub_z, :Bmag, :sqrtg, :dBdt, :dBdz, :Psi, :iota, :R_major, :a_minor, :B0, :I, :G)

function check_field(field, d, prefix; rtol=1e-10)
    @test field.NFP == d[prefix*"NFP"]
    for k in FIELD_KEYS
        ref = d[prefix*string(k)]
        @test all(isapprox.(getfield(field, k), ref; atol=rtol * maximum(abs, ref)))
    end
end

subdict(d, prefix) = Dict{String,Any}(k[(length(prefix)+1):end] => v for (k, v) in d if startswith(k, prefix) && !occursin("cases", k))

@testset "equilibrium loaders" begin
    d = golden("loaders")
    vmec = subdict(d, "vmec_")
    for (i, (rho, nt, nz)) in enumerate(eachrow(d["vmec_cases"]))
        check_field(field_from_vmec(vmec, rho, Int(nt), Int(nz)), d, "vmec$(i-1)_")
    end
    booz = subdict(d, "booz_")
    for (i, (rho, nt, nz, cutoff)) in enumerate(eachrow(d["booz_cases"]))
        check_field(field_from_booz_xform(booz, rho, Int(nt), Int(nz); cutoff), d, "booz$(i-1)_")
    end
    bc = joinpath(@__DIR__, "golden", "tiny.bc")
    for (i, (rho, nt, nz, cutoff)) in enumerate(eachrow(d["bc_cases"]))
        check_field(field_from_bc(bc, rho, Int(nt), Int(nz); cutoff), d, "bc$(i-1)_")
    end
    data = Yancc.read_bc(bc)
    @test (data.M, data.N, data.ns, data.nfp) == (3, 2, 4, 3)
    @test issorted(data.s)
    # interpolation in the radial coordinate reproduces the nodes and continues beyond them
    x = [0.0, 0.3, 0.5, 1.0]
    F = hcat(x .^ 2, 2 .* x .+ 1)
    @test Yancc._cubic_interp(0.3, x, F) ≈ F[2, :]
    @test Yancc._cubic_interp(0.7, x, F)[2] ≈ 2.4
    @test Yancc._cubic_interp(1.2, x, F)[2] ≈ 3.4
    @test Yancc._cubic_interp(0.4, x, x .^ 2) isa Float64
    # without NCDatasets the NetCDF formats give a clear error
    if Yancc.NETCDF_READER[] === nothing
        @test_throws ErrorException field_from_vmec("wout.nc", 0.5, 7, 9)
    end
    # a mirrored surface is left handed
    theta, zeta = Yancc._angle_grids(8, 6, 3)
    R = [3 + cos(t) for t in theta, z in zeta]
    Z = [sin(t) for t in theta, z in zeta]
    R_t, Z_t = [-sin(t) for t in theta, z in zeta], [cos(t) for t in theta, z in zeta]
    zero_, one_ = zeros(8, 6), ones(8, 6)
    @test Yancc._handedness(R, R_t, zero_, Z, Z_t, zero_, zero_, one_) == Yancc._handedness(R, -R_t, zero_, Z, -Z_t, zero_, zero_, -one_)
    @test Yancc._handedness(R, R_t, zero_, Z, Z_t, zero_, zero_, one_) == -Yancc._handedness(R, -R_t, zero_, Z, -Z_t, zero_, zero_, one_)
end
