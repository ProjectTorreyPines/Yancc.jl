# Multigrid cycle (yancc/_multigrid.py, MultigridOperator).

"One level of the hierarchy: its operator, smoothers, the interpolation from the next coarser level, and work vectors."
struct MultigridLevel{O}
    op::O
    smoothers::Vector{Any}
    transfer::Union{Nothing,Prolongation}
    dims::Tuple
    x::Vector{Float64}
    r::Vector{Float64}
    dx::Vector{Float64}
    Ax::Vector{Float64}
end

function MultigridLevel(op, smoothers, transfer, dims)
    n = prod(dims)
    return MultigridLevel(op, Vector{Any}(smoothers), transfer, Tuple(dims), zeros(n), zeros(n), zeros(n), zeros(n))
end

"""
    Multigrid(levels, coarse_inverse; cycle_index=1, v1=1, v2=1, coarse_weight=1)

Geometric multigrid preconditioner. `levels` are ordered from coarse to fine;
`coarse_inverse` (anything supporting `ldiv!`-free `\\`) solves on the coarsest one.
Each cycle smooths `v1` times, then `cycle_index` times corrects from the next coarser
level and smooths `v2` times (`cycle_index = 1` is a V cycle, `2` a W cycle).
"""
struct Multigrid{O,C}
    levels::Vector{MultigridLevel{O}}
    coarse_inverse::C
    cycle_index::Int
    v1::Int
    v2::Int
    coarse_weight::Float64
end

Multigrid(levels, coarse_inverse; cycle_index::Integer=1, v1::Integer=1, v2::Integer=1, coarse_weight::Real=1.0) =
    Multigrid(levels, coarse_inverse, Int(cycle_index), Int(v1), Int(v2), Float64(coarse_weight))

# x ≈ A_k⁻¹ rhs on level k, starting from zero
function _cycle!(x::AbstractVector, mg::Multigrid, k::Int, rhs::AbstractVector)
    if k == 1 && mg.coarse_inverse !== nothing
        x .= mg.coarse_inverse \ rhs
        return x
    end
    L = mg.levels[k]
    if k == 1
        # no coarser grid and no direct solve: the smoothers alone
        fill!(x, 0)
        L.r .= rhs
        for _ in 1:(abs(mg.v1)+abs(mg.v2)), S in L.smoothers
            smooth!(L.dx, S, L.r)
            x .+= L.dx
            apply!(L.Ax, L.op, x)
            L.r .= rhs .- L.Ax
        end
        return x
    end
    below = mg.levels[k-1]
    nlev = length(mg.levels)
    # non-positive counts mean more smoothing on coarser levels
    nsteps(v) = v > 0 ? v : nlev - (k - 1) + abs(v)
    fill!(x, 0)
    r = L.r
    r .= rhs
    for n in 0:mg.cycle_index
        if n > 0
            rc = vec(restrict(L.transfer, reshape(r, L.dims)))
            yc = copy(_cycle!(below.x, mg, k - 1, rc))
            x .+= mg.coarse_weight .* vec(prolong(L.transfer, reshape(yc, below.dims)))
            apply!(L.Ax, L.op, x)
            r .= rhs .- L.Ax
        end
        for _ in 1:nsteps(n == 0 ? mg.v1 : mg.v2), S in L.smoothers
            smooth!(L.dx, S, r)
            x .+= L.dx
            apply!(L.Ax, L.op, x)
            r .= rhs .- L.Ax
        end
    end
    return x
end

"""
    precondition!(z, mg::Multigrid, r)

One multigrid cycle for `A z = r` from a zero initial guess.
"""
function precondition!(z::AbstractVector, mg::Multigrid, r::AbstractVector)
    k = length(mg.levels)
    # the cycle works in the level's own vectors; r may alias nothing there
    out = _cycle!(k == 1 && mg.coarse_inverse !== nothing ? z : mg.levels[k].x, mg, k, r)
    out === z || (z .= out)
    return z
end
