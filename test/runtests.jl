using Test
using LinearAlgebra
using Yancc

include(joinpath(@__DIR__, "golden", "layout.jl"))

@testset "Yancc" begin
    include("test_grids.jl")
    include("test_collisions.jl")
    include("test_dke.jl")
    include("test_tokamak.jl")
    include("test_ad.jl")
    include("test_batch.jl")
    include("test_loaders.jl")
    include("test_mdke.jl")
    include("test_krylov.jl")
    include("test_multigrid.jl")
    include("test_multigrid_dke.jl")
    include("test_ambipolar.jl")
    include("test_device.jl")
    include("test_batch3d.jl")
    include("test_moments.jl")
    # opt-in: needs an environment with NCDatasets
    if get(ENV, "YANCC_TEST_NETCDF", "0") == "1"
        include("test_netcdf.jl")
    end
    # opt-in: needs an NVIDIA GPU and an environment with CUDA and CUDSS
    if get(ENV, "YANCC_TEST_GPU", "0") == "1"
        include("test_cuda_ext.jl")
    end
end
