# Grid hierarchy of the geometric multigrid preconditioner (yancc/_multigrid.py).
# Only the pitch angle and the two angles on the surface are coarsened.

_stencil_reach(p1::AbstractString, p2::Integer) = max(length(fd_coefficients_1(p1)) ÷ 2, length(FD_COEFFS_2[p2]) ÷ 2)

# Shrink `sizes` so that their product drops by `ratio`, spread evenly in log space,
# without taking any axis below its floor. An axis that would fall below its floor is
# set to it and the rest of the reduction is shared by the others.
function _water_fill_coarsen(sizes::NTuple{3,Int}, floors::NTuple{3,Int}, ratio::Real)
    out = [0, 0, 0]
    remaining = float(ratio)
    order = sortperm([sizes[i] / floors[i] for i in 1:3])   # stable, like Python's sorted
    for (idx, i) in enumerate(order)
        s = remaining^(1 / (3 - idx + 1))
        if sizes[i] / s < floors[i]
            out[i] = floors[i]
            remaining = max(remaining / (sizes[i] / floors[i]), 1.0)
        else
            free = order[idx:end]
            s = remaining^(1 / length(free))
            for j in free
                out[j] = max(round(Int, sizes[j] / s), floors[j])
            end
            return (out[1], out[2], out[3])
        end
    end
    return (out[1], out[2], out[3])
end

"""
    grid_resolutions(na, nt, nz; prefix=1, coarse_N=8000, min_na=5, min_nt=5, min_nz=5,
                     max_grids=nothing, coarsening_factor=nothing)

Resolutions `(na, nt, nz)` of the multigrid levels, coarsest first. Each level scales
the three coordinates by the same factor (about 2 by default), subject to the floors
that keep the difference stencils resolvable, and the coarsest grid lands near
`coarse_N` unknowns. `prefix` is the number of unknowns per node of these grids
(species times speeds). At most one of `max_grids` and `coarsening_factor` may be given.
"""
function grid_resolutions(na::Integer, nt::Integer, nz::Integer; prefix::Integer=1, coarse_N::Integer=8000,
    min_na::Integer=5, min_nt::Integer=5, min_nz::Integer=5, max_grids=nothing, coarsening_factor=nothing)

    coarsening_factor !== nothing && max_grids !== nothing &&
        throw(ArgumentError("cannot specify both coarsening_factor and max_grids"))
    coarse_N = max(coarse_N, prefix * min_na * min_nt * min_nz)
    N = prefix * na * nt * nz
    dim = nz == 1 ? 2 : 3
    finest = (Int(na), Int(nt), Int(nz))
    N <= coarse_N && return [finest]
    R = N / coarse_N
    if coarsening_factor !== nothing
        nsteps = max(round(Int, log(R) / (dim * log(float(coarsening_factor)))), 1)
    else
        nsteps = max(round(Int, log(R) / (dim * log(2))), 1)
        max_grids !== nothing && (nsteps = min(nsteps, max(Int(max_grids) - 1, 1)))
    end
    resolutions = [finest]
    for i in 1:nsteps
        res = _water_fill_coarsen(finest, (Int(min_na), Int(min_nt), Int(min_nz)), R^(i / nsteps))
        res != resolutions[end] && push!(resolutions, res)
    end
    return reverse(resolutions)
end
