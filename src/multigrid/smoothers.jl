# Smoothers of the multigrid preconditioner (yancc/_smoothers.py). Each one maps a
# residual r to a correction dx ≈ A⁻¹ r that is accurate for part of the spectrum.

# Relaxation weights of the monoenergetic line smoothers, tabulated against
# log10(ν̂) = -6, -4, -2, 0, 2 for each first derivative stencil and axis.
const SMOOTHING_WEIGHTS_MDKE = Dict{String,Dict{Symbol,Vector{Float64}}}(
    "1a" => Dict(:z => [0.73684211, 0.73684211, 0.68421053, 0.63157895, 0.63157895], :t => [0.52631579, 0.52631579, 0.63157895, 0.63157895, 0.63157895], :a => [0.52631579, 0.57894737, 0.68421053, 0.94736842, 1.00000000]),
    "2a" => Dict(:z => [0.57894737, 0.57894737, 0.68421053, 0.57894737, 0.57894737], :t => [0.42105263, 0.42105263, 0.52631579, 0.57894737, 0.57894737], :a => [0.42105263, 0.42105263, 0.52631579, 0.89473684, 0.94736842]),
    "2b" => Dict(:z => [0.52631579, 0.52631579, 0.68421053, 0.57894737, 0.57894737], :t => [0.31578947, 0.31578947, 0.47368421, 0.57894737, 0.57894737], :a => [0.31578947, 0.31578947, 0.52631579, 0.89473684, 0.94736842]),
    "2c" => Dict(:z => [0.42105263, 0.47368421, 0.68421053, 0.57894737, 0.57894737], :t => [0.21052632, 0.21052632, 0.47368421, 0.57894737, 0.57894737], :a => [0.21052632, 0.21052632, 0.42105263, 0.89473684, 0.89473684]),
    "2d" => Dict(:z => [0.52631579, 0.57894737, 0.63157895, 0.63157895, 0.63157895], :t => [0.52631579, 0.52631579, 0.63157895, 0.63157895, 0.63157895], :a => [0.47368421, 0.47368421, 0.57894737, 0.68421053, 0.78947368]),
    "3a" => Dict(:z => [0.42105263, 0.42105263, 0.57894737, 0.52631579, 0.52631579], :t => [0.26315789, 0.26315789, 0.36842105, 0.52631579, 0.52631579], :a => [0.26315789, 0.26315789, 0.36842105, 0.84210526, 0.94736842]),
    "3b" => Dict(:z => [0.47368421, 0.47368421, 0.68421053, 0.57894737, 0.57894737], :t => [0.26315789, 0.26315789, 0.47368421, 0.57894737, 0.57894737], :a => [0.26315789, 0.26315789, 0.47368421, 0.89473684, 0.89473684]),
    "3d" => Dict(:z => [0.68421053, 0.68421053, 0.68421053, 0.57894737, 0.57894737], :t => [0.47368421, 0.47368421, 0.63157895, 0.57894737, 0.57894737], :a => [0.47368421, 0.47368421, 0.63157895, 0.94736842, 0.94736842]),
    "4a" => Dict(:z => [0.26315789, 0.26315789, 0.47368421, 0.47368421, 0.47368421], :t => [0.15789474, 0.15789474, 0.26315789, 0.47368421, 0.47368421], :a => [0.15789474, 0.15789474, 0.26315789, 0.73684211, 0.84210526]),
    "4b" => Dict(:z => [0.47368421, 0.47368421, 0.63157895, 0.57894737, 0.57894737], :t => [0.26315789, 0.26315789, 0.47368421, 0.57894737, 0.57894737], :a => [0.26315789, 0.26315789, 0.47368421, 0.89473684, 0.94736842]),
    "4d" => Dict(:z => [0.63157895, 0.68421053, 0.68421053, 0.57894737, 0.57894737], :t => [0.47368421, 0.47368421, 0.57894737, 0.57894737, 0.57894737], :a => [0.47368421, 0.47368421, 0.63157895, 0.94736842, 0.94736842]),
)

# piecewise linear in x, constant beyond the ends
function _interp_clamped(x::Real, xs::AbstractVector, c::AbstractVector)
    x <= xs[1] && return c[1]
    x >= xs[end] && return c[end]
    j = searchsortedlast(xs, x)
    t = (x - xs[j]) / (xs[j+1] - xs[j])
    return (1 - t) * c[j] + t * c[j+1]
end

"Relaxation weight of the monoenergetic line smoother along `axis` for stencil `p1`."
function mdke_smoothing_weight(p1::AbstractString, nuhat::Real, axis::Symbol)
    haskey(SMOOTHING_WEIGHTS_MDKE, p1) || return 0.1
    c = SMOOTHING_WEIGHTS_MDKE[p1][axis]
    return clamp(_interp_clamped(log10(nuhat), -6:2:2, c), 0.1, 1.0)
end

"""
    LineSmoother(blocks, dims, dim, weight)

Block Jacobi smoother whose blocks are the grid lines along dimension `dim` of a state
of size `dims`: `dx = weight * B⁻¹ r` line by line. `blocks[:, :, l]` is the block of
line `l` (see `line_blocks`). Narrow banded blocks of long lines are factored in
banded storage, the others are inverted.
"""
struct LineSmoother{N}
    dims::NTuple{N,Int}
    dim::Int
    weight::Float64
    bandwidth::Int                 # 0 when the inverses are stored
    inverses::Array{Float64,3}     # (n, n, nlines), or empty
    banded::Array{Float64,3}       # LAPACK band storage (3bw+1, n, nlines), or empty
    pivots::Matrix{LinearAlgebra.BlasInt}
end

function LineSmoother(blocks::Array{Float64,3}, dims::NTuple{N,Int}, dim::Int, weight::Real; banded::Bool=true) where {N}
    n, _, nlines = size(blocks)
    @assert n == dims[dim] && nlines == prod(dims) ÷ n
    bw = 0
    for l in 1:nlines, j in 1:n, i in 1:n
        blocks[i, j, l] != 0 && (bw = max(bw, abs(i - j)))
    end
    if banded && n > 6bw + 1
        AB = zeros(3bw + 1, n, nlines)
        piv = zeros(LinearAlgebra.BlasInt, n, nlines)
        Threads.@threads for l in 1:nlines
            ab = view(AB, :, :, l)
            for j in 1:n, i in max(1, j - bw):min(n, j + bw)
                ab[2bw+1+i-j, j] = blocks[i, j, l]
            end
            _, p = LAPACK.gbtrf!(bw, bw, n, ab)
            piv[:, l] .= p
        end
        return LineSmoother{N}(dims, dim, weight, bw, zeros(0, 0, 0), AB, piv)
    end
    inverses = similar(blocks)
    Threads.@threads for l in 1:nlines
        inverses[:, :, l] .= inv(view(blocks, :, :, l))
    end
    return LineSmoother{N}(dims, dim, weight, 0, inverses, zeros(0, 0, 0), zeros(LinearAlgebra.BlasInt, 0, 0))
end

function smooth!(dx::AbstractVector, S::LineSmoother{N}, r::AbstractVector) where {N}
    n = S.dims[S.dim]
    nlines = length(r) ÷ n
    perm = (S.dim, setdiff(1:N, S.dim)...)
    R = S.dim == 1 ? reshape(r, n, nlines) : reshape(permutedims(reshape(r, S.dims), perm), n, nlines)
    X = S.dim == 1 ? reshape(dx, n, nlines) : similar(R)
    if S.bandwidth > 0
        X .= R
        Threads.@threads for l in 1:nlines
            LAPACK.gbtrs!('N', S.bandwidth, S.bandwidth, n, view(S.banded, :, :, l), view(S.pivots, :, l), view(X, :, l))
        end
    else
        Threads.@threads for l in 1:nlines
            mul!(view(X, :, l), view(S.inverses, :, :, l), view(R, :, l))
        end
    end
    X .*= S.weight
    if S.dim != 1
        permutedims!(reshape(dx, S.dims), reshape(X, S.dims[collect(perm)]...), invperm(perm))
    end
    return dx
end

"""
    FrozenPlaneSmoother

Smoother for the coupling within each `(θ, ζ)` plane. The advection speeds are frozen to
their average over the plane, which makes the plane block a circulant matrix; it is
inverted through its symbol in the two dimensional discrete Fourier transform.
Different pitch angles (and speeds, species) are not coupled.
"""
struct FrozenPlaneSmoother{N}
    dims::NTuple{N,Int}
    weight::Float64
    invsym::Array{ComplexF64,N}
    Ft::Matrix{ComplexF64}
    Fz::Matrix{ComplexF64}
    Fti::Matrix{ComplexF64}
    Fzi::Matrix{ComplexF64}
end

_dft_matrix(n::Integer) = [cis(-2π * j * k / n) for j in 0:(n-1), k in 0:(n-1)]

# wt, wz: advection speeds; d: operator diagonal; all of the size of the state.
# Dt, Dz: (forward, backward) difference matrices.
function FrozenPlaneSmoother(wt::AbstractArray{<:Real,N}, wz::AbstractArray{<:Real,N}, d::AbstractArray{<:Real,N},
    Dt::NTuple{2,<:AbstractMatrix}, Dz::NTuple{2,<:AbstractMatrix}, weight::Real) where {N}

    dims = size(d)
    nt, nz = dims[2], dims[3]
    plane_mean(a) = sum(a; dims=(2, 3)) ./ (nt * nz)
    ct, cz, dbar = plane_mean(wt), plane_mean(wz), plane_mean(d)
    Ft, Fz = _dft_matrix(nt), _dft_matrix(nz)
    # symbols of the circulant difference matrices, from their first columns
    et = (Ft * Dt[1][:, 1], Ft * Dt[2][:, 1])
    ez = (Fz * Dz[1][:, 1], Fz * Dz[2][:, 1])
    invsym = zeros(ComplexF64, dims)
    rest = CartesianIndices((dims[1], 1, 1, dims[4:end]...))
    for I in rest
        a, tail = I[1], Tuple(I)[4:end]
        up_t = ct[I] > 0 ? 2 : 1
        up_z = cz[I] > 0 ? 2 : 1
        # the diagonal of the frozen stencils is already in the operator diagonal
        d0 = dbar[I] - (ct[I] * Dt[up_t][1, 1] + cz[I] * Dz[up_z][1, 1])
        for kz in 1:nz, kt in 1:nt
            lam = ct[I] * et[up_t][kt] + cz[I] * ez[up_z][kz] + d0
            invsym[a, kt, kz, tail...] = abs(lam) > eps(Float64) ? 1 / lam : 0
        end
    end
    return FrozenPlaneSmoother{N}(dims, weight, invsym, Ft, Fz, conj.(Ft) ./ nt, conj.(Fz) ./ nz)
end

function smooth!(dx::AbstractVector, S::FrozenPlaneSmoother, r::AbstractVector)
    x = reshape(r, S.dims)
    xh = _mode_mul(S.Fz, _mode_mul(S.Ft, x, 2), 3)
    xh .*= S.invsym
    y = _mode_mul(S.Fzi, _mode_mul(S.Fti, xh, 2), 3)
    reshape(dx, S.dims) .= S.weight .* real.(y)
    return dx
end
