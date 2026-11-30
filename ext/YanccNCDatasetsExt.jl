# Reading the NetCDF equilibrium formats (VMEC wout, BOOZ_XFORM) with NCDatasets.

module YanccNCDatasetsExt

using Yancc
using NCDatasets

# The variables of `names` present in the file, with the dimensions in the order of the
# file (NCDatasets returns them reversed) and fill values removed.
function read_variables(path::AbstractString, names)
    out = Dict{String,Any}()
    NCDataset(path, "r") do ds
        for name in names
            haskey(ds, name) || continue
            a = Array(ds[name].var)
            out[name] = ndims(a) > 1 ? permutedims(a, ndims(a):-1:1) : a
        end
    end
    return out
end

function __init__()
    Yancc.NETCDF_READER[] = read_variables
end

end
