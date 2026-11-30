# Opt-in: the NetCDF loaders reading files with NCDatasets (YANCC_TEST_NETCDF=1, in an
# environment that has NCDatasets). With YANCC_TEST_DATA pointing at the tests/data
# directory of the yancc repository, the fields of the reference cases are rebuilt from
# the original files as well.

using NCDatasets

@testset "NetCDF loaders" begin
    d = golden("loaders")
    dir = joinpath(@__DIR__, "golden")
    for (i, (rho, nt, nz)) in enumerate(eachrow(d["vmec_cases"]))
        check_field(field_from_vmec(joinpath(dir, "tiny_wout.nc"), rho, Int(nt), Int(nz)), d, "vmec$(i-1)_")
    end
    for (i, (rho, nt, nz, cutoff)) in enumerate(eachrow(d["booz_cases"]))
        check_field(field_from_booz_xform(joinpath(dir, "tiny_boozmn.nc"), rho, Int(nt), Int(nz); cutoff), d, "booz$(i-1)_")
    end
    data = get(ENV, "YANCC_TEST_DATA", "")
    if isdir(data)
        s = golden("sfincs_ncsx")
        check_field(field_from_vmec(joinpath(data, "wout_NCSX.nc"), 0.5, 15, 31), s, "one_field_"; rtol=1e-9)
        check_field(field_from_vmec(joinpath(data, "wout_NCSX.nc"), 0.5, 16, 30), s, "two_field_"; rtol=1e-9)
        w = golden("monkes_w7x")
        check_field(field_from_booz_xform(joinpath(data, "boozmn_wout_w7x_eim.nc"), sqrt(0.2), 17, 33; cutoff=1e-5), w, "field_"; rtol=1e-9)
        # the three formats describe the same NCSX surface
        fv = field_from_vmec(joinpath(data, "wout_NCSX.nc"), 0.5, 17, 37)
        fb = field_from_booz_xform(joinpath(data, "boozmn_wout_NCSX.nc"), 0.5, 17, 37)
        fc = field_from_bc(joinpath(data, "NCSX.bc"), 0.5, 17, 37)
        for f in (fb, fc)
            @test f.iota ≈ fv.iota rtol = 1e-3
            @test f.Bmag_fsa ≈ fv.Bmag_fsa rtol = 1e-3
            @test f.Psi ≈ fv.Psi rtol = 1e-3
            @test f.G ≈ fv.G rtol = 1e-2
        end
    end
end
