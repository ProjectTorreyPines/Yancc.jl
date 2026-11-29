# Transfer between adjacent multigrid levels: linear interpolation along each of the
# three coarsened coordinates (yancc/_multigrid.py, Prolongation and Restriction).

# M applied along dimension `dim` of f
function _mode_mul(M::AbstractMatrix, f::AbstractArray, dim::Int)
    sz = size(f)
    T = promote_type(eltype(M), eltype(f))
    if dim == 1
        return reshape(M * reshape(f, sz[1], :), size(M, 1), sz[2:end]...)
    end
    pre, post = prod(sz[1:(dim-1)]), prod(sz[(dim+1):end])
    F = reshape(f, pre, sz[dim], post)
    out = similar(f, T, pre, size(M, 1), post)
    Mt = copy(transpose(M))
    Threads.@threads for j in 1:post
        mul!(view(out, :, :, j), view(F, :, :, j), Mt)
    end
    return reshape(out, sz[1:(dim-1)]..., size(M, 1), sz[(dim+1):end]...)
end

"""
    interpolation_matrix(x_src, x_query; period=nothing)

Matrix of linear interpolation from the nodes `x_src` to the points `x_query`. With a
`period` the nodes are equally spaced over one period and the interpolation wraps
around; otherwise points outside the nodes are extrapolated linearly.
"""
function interpolation_matrix(x_src::AbstractVector, x_query::AbstractVector; period=nothing)
    n = length(x_src)
    P = zeros(length(x_query), n)
    if n == 1
        P .= 1
        return P
    end
    for (i, q) in enumerate(x_query)
        if period === nothing
            j = clamp(searchsortedlast(x_src, q), 1, n - 1)
            t = (q - x_src[j]) / (x_src[j+1] - x_src[j])
            P[i, j] += 1 - t
            P[i, j+1] += t
        else
            h = period / n
            u = mod(q - x_src[1], period) / h
            j = min(floor(Int, u), n - 1)
            t = u - j
            P[i, j+1] += 1 - t
            P[i, mod(j + 1, n)+1] += t
        end
    end
    return P
end

"Interpolation from a coarse to a fine `(α, θ, ζ)` grid; any further dimensions of the state are untouched."
struct Prolongation
    Pa::Matrix{Float64}
    Pt::Matrix{Float64}
    Pz::Matrix{Float64}
    volume_scale::Float64
end

function Prolongation(field_coarse::Field, field_fine::Field, pitch_coarse::UniformPitchAngleGrid, pitch_fine::UniformPitchAngleGrid)
    Pa = interpolation_matrix(pitch_coarse.alpha, pitch_fine.alpha)
    Pt = interpolation_matrix(field_coarse.theta, field_fine.theta; period=2π)
    Pz = interpolation_matrix(field_coarse.zeta, field_fine.zeta; period=2π / field_coarse.NFP)
    scale = (size(Pa, 2) / size(Pa, 1)) * (size(Pt, 2) / size(Pt, 1)) * (size(Pz, 2) / size(Pz, 1))
    return Prolongation(Pa, Pt, Pz, scale)
end

"Coarse to fine."
prolong(P::Prolongation, f::AbstractArray) = _mode_mul(P.Pz, _mode_mul(P.Pt, _mode_mul(P.Pa, f, 1), 2), 3)

"Fine to coarse: the transpose of the interpolation, scaled by the ratio of the grid sizes."
function restrict(P::Prolongation, f::AbstractArray)
    c = _mode_mul(copy(P.Pz'), _mode_mul(copy(P.Pt'), _mode_mul(copy(P.Pa'), f, 1), 2), 3)
    c .*= P.volume_scale
    return c
end
