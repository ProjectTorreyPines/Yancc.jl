# Array-generic form of the 3-D operators and of the multigrid preconditioner, for
# running a solve on a device (`solve_dke(...; device=:cuda)`).
#
# Everything here is written with whole-array operations only (products with small
# dense matrices along one dimension, broadcasts, batched small products), so it runs
# on any array type that supports them. The objects are built from the host ones by
# `to_device`, which moves their arrays through the `_to_device` seam of
# src/batch/backend.jl. On the host (`Val(:cpu)`) this gives a second implementation of
# the same mathematics, which the tests compare with the first.
#
# The dense solve on the coarsest grid and the fluid correction stay on the host: both
# act on vectors far smaller than the state, or (the fluid solve) are sparse direct
# solves.
#
# A state is a vector, or a matrix whose columns are the states of several cases solved
# together (src/solve_dke_batch.jl): the arrays then carry the cases as one more,
# trailing dimension, which every operation here leaves alone.

# number of cases of a state, and an array in the shape of a state
_ncases(x::AbstractVector) = 1
_ncases(x::AbstractMatrix) = size(x, 2)
_shape_like(a::AbstractArray, ref::AbstractVector) = vec(a)
_shape_like(a::AbstractArray, ref::AbstractMatrix) = reshape(a, :, size(ref, 2))
# the first N rows of a state and the rest (copies for a matrix: its rows are not contiguous)
_top(x::AbstractVector, N::Int) = view(x, 1:N)
_top(x::AbstractMatrix, N::Int) = x[1:N, :]
_bottom(x::AbstractVector, N::Int) = view(x, (N+1):length(x))
_bottom(x::AbstractMatrix, N::Int) = x[(N+1):end, :]

# M applied along dimension `dim` of f, for any array type
function _along(M::AbstractMatrix, f::AbstractArray, dim::Int)
    sz = size(f)
    dim == 1 && return reshape(M * reshape(f, sz[1], :), size(M, 1), sz[2:end]...)
    perm = (dim, setdiff(1:ndims(f), dim)...)
    fp = permutedims(f, perm)
    out = reshape(M * reshape(fp, sz[dim], :), size(M, 1), size(fp)[2:end]...)
    return permutedims(out, invperm(perm))
end

# upwinded advection along one dimension: speeds split by sign, with the backward and
# forward difference matrices
struct DeviceAdvection{A,M}
    dim::Int
    wplus::A
    wminus::A
    Dbackward::M
    Dforward::M
end

function DeviceAdvection(dev, dim::Int, w::AbstractArray, D::NTuple{2,<:AbstractMatrix}, weight::Real)
    return DeviceAdvection(dim, _to_device(dev, weight .* max.(w, 0.0)), _to_device(dev, weight .* min.(w, 0.0)),
        _to_device(dev, Matrix{Float64}(D[2])), _to_device(dev, Matrix{Float64}(D[1])))
end

_advect(a::DeviceAdvection, f) = a.wplus .* _along(a.Dbackward, f, a.dim) .+ a.wminus .* _along(a.Dforward, f, a.dim)

"Monoenergetic operator on a device."
struct DeviceMDKE{A,M,B}
    dims::NTuple{3,Int}
    advection::Vector{DeviceAdvection{A,M}}
    D::M
    gauge::B                 # mask of the gauge node, or nothing
    gauge_scale::Float64
end

function to_device(dev, op::MDKEOperator)
    adv = [DeviceAdvection(dev, 1, op.wa, op.Da, 1.0), DeviceAdvection(dev, 2, op.wt, op.Dt, 1.0)]
    state_size(op)[3] > 1 && push!(adv, DeviceAdvection(dev, 3, op.wz, op.Dz, 1.0))
    gauge = nothing
    if op.gauge
        mask = zeros(state_size(op))
        mask[gauge_index(op)] = 1
        gauge = _to_device(dev, mask)
    end
    return DeviceMDKE(state_size(op), adv, _to_device(dev, op.D), gauge, op.gauge_scale)
end

function apply!(out::AbstractVecOrMat, op::DeviceMDKE, x::AbstractVecOrMat)
    f = reshape(x, op.dims..., :)
    y = _advect(op.advection[1], f)
    for a in @view op.advection[2:end]
        y .+= _advect(a, f)
    end
    na = op.dims[1]
    F = reshape(f, na, :)
    y .+= reshape(op.D * (F .- sum(F; dims=1) ./ na), size(f))
    if op.gauge !== nothing
        y .= (1 .- op.gauge) .* y .+ op.gauge .* (op.gauge_scale .* f)
    end
    out .= reshape(y, size(out))
    return out
end

"""
Drift kinetic operator on a device. The speeds of the advection are arrays over the
state of one case, or carry the cases as a sixth dimension when they differ between
the cases of a batch.
"""
struct DeviceDKE{V<:AbstractVector,W,M,A,A3,S}
    dims::NTuple{5,Int}
    advection::V
    wx::W                    # nothing without advection in speed
    Dx::M
    Klocal_t::M              # transpose of the (speed, species) collision block
    D::M                     # Lorentz operator in pitch
    deflection::A            # -w_L ν_D / 2, of size (1, 1, 1, nx, ns)
    Txi::M
    Txi_inv::M
    KGH_t::A3                # (n, n, nL), transposed in the first two
    Kexchange::Union{Nothing,M}
    surface_weights::S
    krook::Float64
end

function to_device(dev, op::DKEOperator{Float64})
    na, nt, nz, nx, ns = state_size(op)
    tr, C, w = op.trajectories, op.collisions, op.weights
    adv = [DeviceAdvection(dev, 1, tr.wa, _stencil_matrices(tr.Da), w[2]),
        DeviceAdvection(dev, 2, tr.wt, _stencil_matrices(tr.Dt), w[3])]
    nz > 1 && push!(adv, DeviceAdvection(dev, 3, tr.wz, _stencil_matrices(tr.Dz), w[4]))
    wx = tr.has_speed && w[1] != 0 ? _to_device(dev, w[1] .* tr.wx) : nothing
    deflection = reshape((-C.weights[1] / 2) .* C.nus, 1, 1, 1, nx, ns)
    return DeviceDKE((na, nt, nz, nx, ns), adv, wx, _to_device(dev, Matrix(tr.Dx)), _to_device(dev, Matrix(transpose(C.Klocal))),
        _to_device(dev, C.D), _to_device(dev, Array(deflection)), _to_device(dev, C.Txi), _to_device(dev, C.Txi_inv),
        _to_device(dev, permutedims(C.KGH, (2, 1, 3))), isempty(C.exchange) ? nothing : _to_device(dev, C.Kexchange),
        _to_device(dev, vec(op.surface_weights)), w[8])
end

# The operators of several cases that differ only in the speeds of the advection (the
# radial electric field), applied to all of them at once.
function to_device(dev, ops::AbstractVector{<:DKEOperator{Float64}})
    base = to_device(dev, first(ops))
    length(ops) == 1 && return base
    tr, w = first(ops).trajectories, first(ops).weights
    nz = state_size(first(ops))[3]
    stacked(get) = cat((get(op.trajectories) for op in ops)...; dims=6)
    adv = [DeviceAdvection(dev, 1, stacked(t -> t.wa), _stencil_matrices(tr.Da), w[2]),
        DeviceAdvection(dev, 2, stacked(t -> t.wt), _stencil_matrices(tr.Dt), w[3])]
    nz > 1 && push!(adv, DeviceAdvection(dev, 3, stacked(t -> t.wz), _stencil_matrices(tr.Dz), w[4]))
    speed = w[1] != 0 && any(op.trajectories.has_speed for op in ops)
    wx = speed ? _to_device(dev, w[1] .* stacked(t -> t.has_speed ? t.wx : zero(t.wx))) : nothing
    return DeviceDKE(base.dims, adv, wx, base.Dx, base.Klocal_t, base.D, base.deflection, base.Txi, base.Txi_inv, base.KGH_t,
        base.Kexchange, base.surface_weights, base.krook)
end

# `f` is (nα, nθ, nζ, nx, ns, cases); the speeds of the advection are those of one case
# (five dimensions, shared by all) or of each case (six)
function _apply(op::DeviceDKE, f::AbstractArray{<:Any,6})
    na, nt, nz, nx, ns = op.dims
    nb = size(f, 6)
    y = _advect(op.advection[1], f)
    for a in @view op.advection[2:end]
        y .+= _advect(a, f)
    end
    op.wx === nothing || (y .+= op.wx .* _along(op.Dx, f, 4))
    op.krook != 0 && (y .+= op.krook .* f)
    # the collisions are local on the surface and the same for every case: the cases
    # are folded into the surface index
    if nb == 1
        y .+= reshape(_collide(op, reshape(f, op.dims)), size(f))
    else
        g = reshape(permutedims(f, (1, 2, 3, 6, 4, 5)), na, nt, nz * nb, nx, ns)
        y .+= permutedims(reshape(_collide(op, g), na, nt, nz, nb, nx, ns), (1, 2, 3, 5, 6, 4))
    end
    if op.Kexchange !== nothing
        # surface averaged exchange of the l = 0 moment
        c = _along(op.Txi_inv[1:1, :], f, 1)
        c = sum(reshape(op.surface_weights, 1, nt, nz) .* c; dims=(2, 3))
        d = op.Kexchange * reshape(c, nx * ns, nb)
        y .+= reshape(op.Txi[:, 1], na) .* reshape(d, 1, 1, 1, nx, ns, nb)
    end
    return y
end

# collisions without the exchange term: local in pitch; pitch angle scattering;
# Rosenbluth potentials by Legendre mode
function _collide(op::DeviceDKE, f::AbstractArray{<:Any,5})
    na, nt, nr2, nx, ns = size(f)
    nr, n, nL = nt * nr2, nx * ns, size(op.KGH_t, 3)
    y = reshape(reshape(f, na * nr, n) * op.Klocal_t, size(f))
    G = reshape(f, na, nr * n)
    y .+= op.deflection .* reshape(op.D * (G .- sum(G; dims=1) ./ na), size(f))
    Fm = reshape(op.Txi_inv * G, nL, nr, n)
    Fl = permutedims(Fm, (2, 3, 1))                     # (nr, n, nL)
    Y = similar(Fl)
    _batched_gemm!('N', 'N', 1.0, Fl, op.KGH_t, 0.0, Y)
    y .+= reshape(op.Txi * reshape(permutedims(Y, (3, 1, 2)), nL, nr * n), size(f))
    return y
end

function apply!(out::AbstractVecOrMat, op::DeviceDKE, x::AbstractVecOrMat)
    out .= reshape(_apply(op, reshape(x, op.dims..., :)), size(out))
    return out
end

# ---------------------------------------------------------------------- smoothers

"Line smoother with the inverse of every line block, applied as batched products."
struct DeviceLineSmoother{N,A3,W}
    dims::NTuple{N,Int}
    dim::Int
    weight::W
    inverses::A3
end

function to_device(dev, S::LineSmoother{N}) where {N}
    n = S.dims[S.dim]
    if S.bandwidth > 0
        nlines = size(S.banded, 3)
        inverses = zeros(n, n, nlines)
        Threads.@threads for l in 1:nlines
            X = Matrix{Float64}(I, n, n)
            LAPACK.gbtrs!('N', S.bandwidth, S.bandwidth, n, view(S.banded, :, :, l), view(S.pivots, :, l), X)
            inverses[:, :, l] .= X
        end
    else
        inverses = S.inverses
    end
    return DeviceLineSmoother{N,typeof(_to_device(dev, inverses)),Float64}(S.dims, S.dim, S.weight, _to_device(dev, inverses))
end

function smooth!(dx::AbstractVector, S::DeviceLineSmoother{N}, r::AbstractVector) where {N}
    n = S.dims[S.dim]
    perm = (S.dim, setdiff(1:N, S.dim)...)
    R = S.dim == 1 ? reshape(r, n, 1, :) : reshape(permutedims(reshape(r, S.dims), perm), n, 1, :)
    X = similar(R)
    _batched_gemm!('N', 'N', 1.0, S.inverses, R, 0.0, X)
    if S.dim == 1
        dx .= S.weight .* vec(X)
    else
        dx .= S.weight .* vec(permutedims(reshape(X, S.dims[collect(perm)]...), invperm(perm)))
    end
    return dx
end

# several cases: the cases are the columns of the right hand side of every line
function smooth!(dx::AbstractMatrix, S::DeviceLineSmoother{N}, r::AbstractMatrix) where {N}
    n, nb = S.dims[S.dim], size(r, 2)
    perm = (S.dim, N + 1, setdiff(1:N, S.dim)...)
    Rp = permutedims(reshape(r, S.dims..., nb), perm)
    R = reshape(Rp, n, nb, :)
    X = similar(R)
    _batched_gemm!('N', 'N', 1.0, S.inverses, R, 0.0, X)
    dx .= S.weight .* reshape(permutedims(reshape(X, size(Rp)), invperm(perm)), size(dx))
    return dx
end

struct DevicePlaneSmoother{N,AC,MC}
    dims::NTuple{N,Int}
    weight::Float64
    invsym::AC
    Ft::MC
    Fz::MC
    Fti::MC
    Fzi::MC
end

to_device(dev, S::FrozenPlaneSmoother{N}) where {N} = DevicePlaneSmoother(S.dims, S.weight, _to_device(dev, S.invsym),
    _to_device(dev, S.Ft), _to_device(dev, S.Fz), _to_device(dev, S.Fti), _to_device(dev, S.Fzi))

function smooth!(dx::AbstractVecOrMat, S::DevicePlaneSmoother, r::AbstractVecOrMat)
    x = complex.(reshape(r, S.dims..., :))
    xh = _along(S.Fz, _along(S.Ft, x, 2), 3)
    xh .*= S.invsym
    y = _along(S.Fzi, _along(S.Fti, xh, 2), 3)
    dx .= S.weight .* reshape(real.(y), size(dx))
    return dx
end

struct DeviceL01Smoother{M,A3}
    dims::NTuple{5,Int}
    line::Int
    weight::Float64
    W::M
    Q::M
    inverses::A3
end

to_device(dev, S::L01LineSmoother) =
    DeviceL01Smoother(S.dims, S.line, S.weight, _to_device(dev, S.W), _to_device(dev, S.Q), _to_device(dev, S.inverses))

function smooth!(dx::AbstractVector, S::DeviceL01Smoother, r::AbstractVector)
    na, nt, nz, nx, ns = S.dims
    c = reshape(S.W * reshape(r, na, :), 2, nt, nz, nx, ns)
    if S.line == 2
        v = reshape(c, 2nt, 1, nz * nx * ns)
        y = similar(v)
        _batched_gemm!('N', 'N', 1.0, S.inverses, v, 0.0, y)
        coef = reshape(y, 2, :)
    else
        v = reshape(permutedims(c, (1, 3, 2, 4, 5)), 2nz, 1, nt * nx * ns)
        y = similar(v)
        _batched_gemm!('N', 'N', 1.0, S.inverses, v, 0.0, y)
        coef = reshape(permutedims(reshape(y, 2, nz, nt, nx, ns), (1, 3, 2, 4, 5)), 2, :)
    end
    dx .= S.weight .* vec(S.Q * coef)
    return dx
end

function smooth!(dx::AbstractMatrix, S::DeviceL01Smoother, r::AbstractMatrix)
    na, nt, nz, nx, ns = S.dims
    nb = size(r, 2)
    c = reshape(S.W * reshape(r, na, :), 2, nt, nz, nx, ns, nb)
    if S.line == 2
        v = permutedims(reshape(c, 2nt, nz * nx * ns, nb), (1, 3, 2))
        y = similar(v)
        _batched_gemm!('N', 'N', 1.0, S.inverses, v, 0.0, y)
        coef = reshape(permutedims(y, (1, 3, 2)), 2, :)
    else
        v = permutedims(reshape(permutedims(c, (1, 3, 2, 4, 5, 6)), 2nz, nt * nx * ns, nb), (1, 3, 2))
        y = similar(v)
        _batched_gemm!('N', 'N', 1.0, S.inverses, v, 0.0, y)
        coef = reshape(permutedims(reshape(permutedims(y, (1, 3, 2)), 2, nz, nt, nx, ns, nb), (1, 3, 2, 4, 5, 6)), 2, :)
    end
    dx .= S.weight .* reshape(S.Q * coef, size(dx))
    return dx
end

# ------------------------------------------------------------------------ multigrid

struct DeviceTransfer{M}
    Pa::M
    Pt::M
    Pz::M
    Ra::M
    Rt::M
    Rz::M
    volume_scale::Float64
end

to_device(dev, P::Prolongation) = DeviceTransfer(_to_device(dev, P.Pa), _to_device(dev, P.Pt), _to_device(dev, P.Pz),
    _to_device(dev, Matrix(P.Pa')), _to_device(dev, Matrix(P.Pt')), _to_device(dev, Matrix(P.Pz')), P.volume_scale)

prolong(P::DeviceTransfer, f::AbstractArray) = _along(P.Pz, _along(P.Pt, _along(P.Pa, f, 1), 2), 3)
restrict(P::DeviceTransfer, f::AbstractArray) = P.volume_scale .* _along(P.Rz, _along(P.Rt, _along(P.Ra, f, 1), 2), 3)

struct DeviceLevel{O,T}
    op::O
    smoothers::Vector{Any}
    transfer::T
    dims::Tuple
end

"Multigrid cycle on a device; the coarsest level is solved on the host."
struct DeviceMultigrid{C,D}
    levels::Vector{Any}
    coarse_inverse::C
    cycle_index::Int
    v1::Int
    v2::Int
    coarse_weight::Float64
    device::D
end

function to_device(dev, mg::Multigrid)
    levels = Any[]
    for (k, L) in enumerate(mg.levels)
        # the coarsest operator is only used through its factorization
        op = k == 1 && length(mg.levels) > 1 ? nothing : to_device(dev, L.op)
        push!(levels, DeviceLevel(op, Any[to_device(dev, S) for S in L.smoothers],
            L.transfer === nothing ? nothing : to_device(dev, L.transfer), L.dims))
    end
    return DeviceMultigrid(levels, mg.coarse_inverse, mg.cycle_index, mg.v1, mg.v2, mg.coarse_weight, dev)
end

_coarse_solve(inv, b::Vector) = inv \ b
function _coarse_solve(inv, B::Matrix)
    X = similar(B)
    Threads.@threads for k in axes(B, 2)
        X[:, k] .= inv \ B[:, k]
    end
    return X
end

function _cycle(mg::DeviceMultigrid, k::Int, rhs::AbstractVecOrMat)
    if k == 1
        return _to_device(mg.device, _coarse_solve(mg.coarse_inverse, Array(rhs)))
    end
    L, below = mg.levels[k], mg.levels[k-1]
    nlev = length(mg.levels)
    nsteps(v) = v > 0 ? v : nlev - (k - 1) + abs(v)
    x = fill!(similar(rhs), 0)
    r = copy(rhs)
    dx, Ax = similar(rhs), similar(rhs)
    for n in 0:mg.cycle_index
        if n > 0
            rc = _shape_like(restrict(L.transfer, reshape(r, L.dims..., :)), r)
            yc = _cycle(mg, k - 1, rc)
            x .+= mg.coarse_weight .* _shape_like(prolong(L.transfer, reshape(yc, below.dims..., :)), r)
            apply!(Ax, L.op, x)
            r .= rhs .- Ax
        end
        for _ in 1:nsteps(n == 0 ? mg.v1 : mg.v2), S in L.smoothers
            smooth!(dx, S, r)
            x .+= dx
            apply!(Ax, L.op, x)
            r .= rhs .- Ax
        end
    end
    return x
end

precondition!(z::AbstractVecOrMat, mg::DeviceMultigrid, r::AbstractVecOrMat) = (z .= _cycle(mg, length(mg.levels), r); z)

# ------------------------------------------------------------- bordered DKE system

"Bordered drift kinetic operator `[A B; C 0]` on a device."
struct DeviceBorderedDKE{O,M}
    op::O
    B::M
    C::M
    N::Int
end

function apply!(y::AbstractVecOrMat, A::DeviceBorderedDKE, v::AbstractVecOrMat)
    N = A.N
    f, src = _top(v, N), _bottom(v, N)
    out = similar(f)
    apply!(out, A.op, f)
    out .+= A.B * src
    return _stack!(y, out, A.C * f)
end

_stack!(y::AbstractVector, top, bottom) = (y[1:length(top)] .= top; y[(length(top)+1):end] .= bottom; y)
_stack!(y::AbstractMatrix, top, bottom) = (y .= vcat(top, bottom); y)

struct DeviceDKEPreconditioner{G,A,M,F,D}
    multigrid::G
    system::A
    B::M
    C::M
    CBinv::M
    fluid::F                    # host FluidCorrection or nothing
    device::D
end

function to_device(dev, P::DKEPreconditioner)
    B, C = _to_device(dev, P.B), _to_device(dev, P.C)
    system = DeviceBorderedDKE(to_device(dev, P.op), B, C, size(P.B, 1))
    return DeviceDKEPreconditioner(to_device(dev, P.multigrid), system, B, C, _to_device(dev, P.CBinv), P.fluid, dev)
end

function _precondition_kinetic!(z::AbstractVecOrMat, P::DeviceDKEPreconditioner, r::AbstractVecOrMat)
    N = size(P.B, 1)
    x1, x2 = _top(r, N), _bottom(r, N)
    cb = P.CBinv * (P.C * x1)
    t = x1 .- P.B * cb
    y = similar(t)
    precondition!(y, P.multigrid, t)
    y .-= P.B * (P.CBinv * (P.C * y))
    y .+= P.B * (P.CBinv * x2)
    return _stack!(z, y, cb)
end

function precondition!(z::AbstractVecOrMat, P::DeviceDKEPreconditioner, r::AbstractVecOrMat)
    P.fluid === nothing && return _precondition_kinetic!(z, P, r)
    zh, rh = zeros(size(r)), Array(r)
    if r isa AbstractVector
        apply_fluid!(zh, P.fluid, rh)
    else
        Threads.@threads for k in axes(rh, 2)
            apply_fluid!(view(zh, :, k), P.fluid, rh[:, k])
        end
    end
    zf = _to_device(P.device, zh)
    t = similar(r)
    apply!(t, P.system, zf)
    t .= r .- t
    _precondition_kinetic!(z, P, t)
    z .+= zf
    return z
end

_needs_flexible(P::DeviceDKEPreconditioner) = P.fluid !== nothing
