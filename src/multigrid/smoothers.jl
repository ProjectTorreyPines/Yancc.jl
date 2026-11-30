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

"Relaxation weight of the line smoothers of the full drift kinetic operator."
function dke_smoothing_weight(p1::AbstractString, axis::Symbol)
    p1 == "2d" && return axis in (:t, :z) ? 0.7 : 0.6
    p1 == "4d" && return 0.6
    return 0.01
end

# Largest eigenvalue allowed for the point Jacobi iteration matrix of the collision
# coupling across speed in the l = 0, 1 line smoothers (stable up to 2).
const L01_COLLISION_JACOBI_CAP = 2.0

# largest eigenvalue of a matrix with real spectrum, by power iteration
function _power_lambda_max(J::AbstractMatrix; iters::Integer=100)
    n = size(J, 1)
    v = [(-1.0)^(i - 1) * (1 + (i - 1) / n) for i in 1:n]
    v ./= norm(v)
    for _ in 1:iters
        w = J * v
        v = w ./ norm(w)
    end
    return dot(v, J * v)
end

"""
    L01LineSmoother(op, line; weight=1)

Line smoother along `line` (`:t` or `:z`) on the subspace of the first two Legendre
polynomials in pitch: for each species, speed and node of the other angle, the
operator restricted to one angle line and projected onto `P_0`, `P_1` is a `2n × 2n`
block, which is inverted. It corrects the density-like and flow-like parts of the
error, which the other smoothers leave almost untouched at low collisionality.
"""
struct L01LineSmoother
    dims::NTuple{5,Int}
    line::Int
    weight::Float64
    W::Matrix{Float64}      # (2, nalpha) projection
    Q::Matrix{Float64}      # (nalpha, 2) reconstruction
    inverses::Array{Float64,3}
end

function L01LineSmoother(op::DKEOperator{Float64}, line::Symbol; weight::Real=1.0)
    line in (:t, :z) || throw(ArgumentError("line must be :t or :z"))
    na, nt, nz, nx, ns = state_size(op)
    tr, C, w = op.trajectories, op.collisions, op.weights
    along_t = line == :t
    n, nother = along_t ? (nt, nz) : (nz, nt)
    xi, wxi = op.pitchgrid.xi, op.pitchgrid.wxi
    Q = hcat(ones(na), xi)
    W = permutedims(hcat(0.5 .* wxi, 1.5 .* wxi .* xi))

    blocks = line_blocks(op, line)                       # (n, n, na * nother * nx * ns)
    Da = _stencil_matrices(tr.Da)
    Dl = _stencil_matrices(along_t ? tr.Dt : tr.Dz)
    wind, line_weight = along_t ? (tr.wt, w[3]) : (tr.wz, w[4])

    # collision coupling across speed projected on P_l, per species: point Jacobi over
    # speed diverges once an eigenvalue of D⁻¹K exceeds 2, so the diagonal is scaled up
    # just enough to cap it
    WQ = W * Q
    WDQ = W * C.D * Q
    WT = W * C.Txi                                        # (2, nL)
    TQ = C.Txi_inv * Q                                    # (nL, 2)
    shift = zeros(2, nx, ns)
    for s in 1:ns, l in 1:2
        K = zeros(nx, nx)
        for x in 1:nx, y in 1:nx
            jy, jx = y + nx * (s - 1), x + nx * (s - 1)
            v = C.Klocal[jy, jx] * WQ[l, l]
            y == x && (v += -C.weights[1] * C.nus[x, s] / 2 * WDQ[l, l])
            for lp in 1:C.nL
                v += C.KGH[jy, jx, lp] * WT[l, lp] * TQ[lp, l]
            end
            K[y, x] = v
        end
        d = diag(K)
        scale = max(1.0, _power_lambda_max(K ./ d) / L01_COLLISION_JACOBI_CAP)
        shift[l, :, s] .= (scale - 1) .* d
    end

    inverses = zeros(2n, 2n, nother * nx * ns)
    for s in 1:ns, i in 1:nx
        j = i + nx * (s - 1)
        # pitch coupling of collisions, the same at every point
        col = (-C.weights[1] * C.nus[i, s] / 2) .* C.D
        for l in 1:C.nL
            col .+= C.KGH[j, j, l] .* (view(C.Txi, :, l) * transpose(view(C.Txi_inv, l, :)))
        end
        for o in 1:nother
            B = zeros(2n, 2n)
            for a in 1:na
                Dab = view(blocks, :, :, a + na * (o - 1 + nother * (i - 1 + nx * (s - 1))))
                for m in 1:2, l in 1:2
                    c = W[l, a] * Q[a, m]
                    for q in 1:n, p in 1:n
                        B[2(p-1)+l, 2(q-1)+m] += c * Dab[p, q]
                    end
                end
            end
            for p in 1:n
                t, z = along_t ? (p, o) : (o, p)
                P = w[2] .* _upwind_rows(view(tr.wa, :, t, z, i, s), Da) .+ col
                for a in 1:na
                    P[a, a] = 0
                end
                k2 = W * P * Q
                if nother == 1
                    # no upwind diagonal of the other direction to stiffen the modes
                    # that are constant along the line: the streaming diagonal along
                    # the line stands in for it
                    line_wind = along_t ? view(wind, :, p, o, i, s) : view(wind, :, o, p, i, s)
                    s_a = [abs(line_weight * v * (v > 0 ? Dl[2][p, p] : Dl[1][p, p])) for v in line_wind]
                    k2 .+= W * (s_a .* Q)
                end
                for m in 1:2, l in 1:2
                    B[2(p-1)+l, 2(p-1)+m] += k2[l, m] + (l == m ? shift[l, i, s] : 0.0)
                end
            end
            inverses[:, :, o+nother*(i-1+nx*(s-1))] .= inv(B)
        end
    end
    return L01LineSmoother((na, nt, nz, nx, ns), along_t ? 2 : 3, weight, W, Q, inverses)
end

function smooth!(dx::AbstractVector, S::L01LineSmoother, r::AbstractVector)
    na, nt, nz, nx, ns = S.dims
    c = reshape(S.W * reshape(r, na, :), 2, nt, nz, nx, ns)
    y = similar(c)
    n, nother = S.line == 2 ? (nt, nz) : (nz, nt)
    Threads.@threads for b in 1:(nother*nx*ns)
        o = (b - 1) % nother + 1
        tail = (b - 1) ÷ nother + 1
        cv = S.line == 2 ? view(reshape(c, 2, nt, nz, nx * ns), :, :, o, tail) : view(reshape(c, 2, nt, nz, nx * ns), :, o, :, tail)
        yv = S.line == 2 ? view(reshape(y, 2, nt, nz, nx * ns), :, :, o, tail) : view(reshape(y, 2, nt, nz, nx * ns), :, o, :, tail)
        yv .= reshape(view(S.inverses, :, :, b) * vec(collect(cv)), 2, n)
    end
    mul!(reshape(dx, na, :), S.Q, reshape(y, 2, :), S.weight, false)
    return dx
end
