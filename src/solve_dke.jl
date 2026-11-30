# Iterative solution of the drift kinetic equation in three dimensions: GCROT(m,k) on
# the bordered system, preconditioned by geometric multigrid (yancc/solve.py,
# solve_dke; yancc/_preconditioner.py, DKEPreconditioner).

apply!(out::AbstractVector, op::DKEOperator, f::AbstractVector) =
    (apply!(reshape(out, state_size(op)), op, reshape(f, state_size(op))); out)

"""
    level_operator(op, field, pitchgrid; p1, p2)

The operator of `op` on another angular and pitch grid, with other stencils. The
parts of the collision operator that do not depend on these grids are shared.
"""
function level_operator(op::DKEOperator{T}, field::Field, pitchgrid::UniformPitchAngleGrid;
    p1::AbstractString=DEFAULT_P1_MULTIGRID, p2::Integer=DEFAULT_P2_MULTIGRID) where {T}
    c = op.collisions
    Txi = legendre_vandermonde(pitchgrid.xi, c.nL)
    col = CollisionOperator{T}(c.nL, c.weights, c.nus, pitch_scattering_matrix(pitchgrid, p2), c.CE, c.CD, c.GH, Txi,
        pitch_projection(Txi, pitchgrid.wxi), c.exchange, c.Klocal, c.KGH, c.Kexchange)
    tr = Trajectories(field, pitchgrid, op.speedgrid, op.species, op.Erho; p1)
    dr = volume_element(field)
    return DKEOperator{T}(field, pitchgrid, op.speedgrid, op.species, op.background, op.Erho, op.weights, tr, col, dr ./ sum(dr), op.lnlambda)
end

"Dense matrix of the operator (without border), built column by column."
function dense_matrix(op::DKEOperator{Float64})
    n = prod(state_size(op))
    K = zeros(n, n)
    e = zeros(n)
    for j in 1:n
        e[j] = 1
        apply!(view(K, :, j), op, e)
        e[j] = 0
    end
    return K
end

"Sources `B` (N × 2ns) and constraints `C` (2ns × N) of the bordered system as dense matrices."
function border_matrices(op::DKEOperator{Float64}, border::DKEBorder=DKEBorder(op))
    na, nt, nz, nx, ns = state_size(op)
    nr = na * nt * nz
    N = nr * nx * ns
    B = zeros(N, 2ns)
    Cm = zeros(2ns, N)
    for s in 1:ns, i in 1:nx
        rows = (1:nr) .+ nr * (i - 1 + nx * (s - 1))
        B[rows, 2s-1] .= border.sources[i, s, 1]
        B[rows, 2s] .= border.sources[i, s, 2]
        Cm[2s-1, rows] .= vec(view(border.constraints, :, :, :, i, 1))
        Cm[2s, rows] .= vec(view(border.constraints, :, :, :, i, 2))
    end
    return B, Cm
end

# Dense matrix of the operator with its null space (a density and an energy mode per
# species) shifted away from zero: A + L diag(s) Rᵀ, with R an orthonormal basis of the
# null modes, L of the density and energy moments, and s the mean magnitude of the
# diagonal of each species.
function _shifted_matrix(op::DKEOperator{Float64})
    ns = length(op.species)
    B, Cm = border_matrices(op)
    R = Matrix(qr(B).Q)
    L = Matrix(qr(copy(Cm')).Q)
    d = reshape(abs.(diagonal(op)), :, ns)
    scale = repeat(vec(sum(d; dims=1)) ./ size(d, 1); inner=2)
    K = dense_matrix(op)
    mul!(K, L .* scale', R', true, true)
    return K
end

"""
    DKEPreconditioner

Preconditioner of the bordered drift kinetic system: a multigrid cycle on the kinetic
operator, with the sources and constraints handled by projection.
"""
struct DKEPreconditioner{M,O,F}
    multigrid::M
    B::Matrix{Float64}
    C::Matrix{Float64}
    CBinv::Matrix{Float64}
    op::O                       # operator and border the fluid correction was built for
    border::DKEBorder{Float64}
    fluid::F                    # FluidCorrection or nothing
end

"""
    dke_preconditioner(op; kw...)

Multigrid preconditioner for the operator `op`.

Keywords:
- `p1 = "2d"`, `p2 = 2`: stencils of the level operators and smoothers.
- `coarse_N = 8000`, `max_grids`, `coarsening_factor`, `min_na`, `min_nt`, `min_nz`,
  `resolutions`: the grid hierarchy, see [`grid_resolutions`](@ref).
- `smooth_type = "plane,s,x,a,l01t,l01z"`: smoothers applied in turn; `s`, `x`, `a`,
  `t`, `z` are line smoothers, `plane` the frozen `(θ, ζ)` plane smoother and `l01t`,
  `l01z` the angle line smoothers on the first two Legendre modes.
- `smooth_weights`: a relaxation weight for all smoothers, or a `Dict` from smoother
  name to weight; the others use their defaults.
- `v1 = 3`, `v2 = 3`, `cycle_index = 1`, `coarse_weight = 1`: the cycle.
- `fluid_correction = true`: solve exactly for the density, energy and parallel flow
  of the collisional species, see [`FluidCorrection`](@ref); `fluid_weights` overrides
  the weight of each species.
- `correction = :fluid`: experimental, `:moments` replaces the fluid correction by an
  exact solve for the first `moments` Legendre moments at every speed
  ([`MomentCorrection`](@ref)); with `smooth_only = true` the coarser grids are dropped
  and the multigrid cycle reduces to the smoothers of the finest grid.
"""
function dke_preconditioner(op::DKEOperator{Float64}; p1::AbstractString=DEFAULT_P1_MULTIGRID,
    p2::Integer=DEFAULT_P2_MULTIGRID, coarse_N::Integer=8000, max_grids=nothing, coarsening_factor=nothing,
    resolutions=nothing, min_na=nothing, min_nt=nothing, min_nz=nothing,
    smooth_type::AbstractString="plane,s,x,a,l01t,l01z", smooth_weights=nothing, v1::Integer=3, v2::Integer=3,
    cycle_index::Integer=1, coarse_weight::Real=1.0, fluid_correction::Bool=true, fluid_weights=nothing,
    correction::Symbol=:fluid, moments::Integer=4, smooth_only::Bool=false)

    na, nt, nz, nx, ns = state_size(op)
    min_n = _stencil_reach(p1, p2) + 1
    correction in (:fluid, :moments, :none) || throw(ArgumentError("correction must be :fluid, :moments or :none"))
    if smooth_only
        resolutions = [(na, nt, nz)]
    elseif resolutions === nothing
        resolutions = grid_resolutions(na, nt, nz; prefix=nx * ns, coarse_N, min_na=something(min_na, min_n),
            min_nt=something(min_nt, min_n), min_nz=something(min_nz, nz == 1 ? 1 : min_n), max_grids, coarsening_factor)
    end
    tokens = Symbol.(strip.(split(smooth_type, ",")))
    all(in((:plane, :s, :x, :a, :t, :z, :l01t, :l01z)), tokens) || throw(ArgumentError("unknown smoother in $smooth_type"))
    weight_of(tok) = smooth_weights isa AbstractDict ? get(smooth_weights, String(tok), nothing) : smooth_weights

    fields = [resample(op.field, t, z) for (_, t, z) in resolutions]
    grids = [a == na ? op.pitchgrid : UniformPitchAngleGrid(a) for (a, _, _) in resolutions]
    levels = MultigridLevel{DKEOperator{Float64}}[]
    for (k, res) in enumerate(resolutions)
        lop = level_operator(op, fields[k], grids[k]; p1, p2)
        dims = state_size(lop)
        smoothers = Any[]
        if k > 1 || smooth_only
            tr, w = lop.trajectories, lop.weights
            for tok in tokens
                wt = weight_of(tok)
                if tok == :plane
                    push!(smoothers, FrozenPlaneSmoother(w[3] .* tr.wt, w[4] .* tr.wz, diagonal(lop),
                        _stencil_matrices(tr.Dt), _stencil_matrices(tr.Dz), something(wt, 0.7)))
                elseif tok in (:l01t, :l01z)
                    push!(smoothers, L01LineSmoother(lop, tok == :l01t ? :t : :z; weight=something(wt, 1.0)))
                else
                    n = dims[_axis_dim(tok)]
                    # long pitch lines are solved in banded storage, which truncates the
                    # dense Rosenbluth potential coupling to the band of the stencils
                    bw = min(_stencil_reach(p1, p2), n ÷ 2)
                    banded = tok == :a && n > 6bw + 1
                    blocks = line_blocks(lop, tok; bandwidth=banded ? bw : nothing)
                    push!(smoothers, LineSmoother(blocks, dims, _axis_dim(tok), something(wt, dke_smoothing_weight(p1, tok)); banded))
                end
            end
        end
        transfer = k == 1 ? nothing : Prolongation(fields[k-1], fields[k], grids[k-1], grids[k])
        push!(levels, MultigridLevel(lop, smoothers, transfer, dims))
    end
    coarse = smooth_only ? nothing : DenseLUInverse(_shifted_matrix(levels[1].op))
    mg = Multigrid(levels, coarse; cycle_index, v1, v2, coarse_weight)
    border = DKEBorder(op)
    B, Cm = border_matrices(op, border)
    fw = fluid_weights === nothing ? Yancc.fluid_weights(op) : Float64.(fluid_weights)
    fluid = if correction == :moments
        MomentCorrection(op, border; moments)
    elseif correction == :fluid && fluid_correction && any(!iszero, fw)
        FluidCorrection(op, border; weights=fw)
    else
        nothing
    end
    return DKEPreconditioner(mg, B, Cm, pinv(Cm * B), op, border, fluid)
end

"""
    precondition!(z, P::DKEPreconditioner, r)

Approximate solution of the bordered system for the right hand side `r = [vec(f); sources]`:
the multigrid cycle acts between projections that remove the null space components.
"""
function precondition!(z::AbstractVector, P::DKEPreconditioner, r::AbstractVector)
    P.fluid === nothing && return _precondition_kinetic!(z, P, r)
    # F r + M (r - A F r)
    zf = similar(z)
    apply_fluid!(zf, P.fluid, r)
    t = similar(r)
    apply_bordered!(t, P.op, P.border, zf)
    t .= r .- t
    _precondition_kinetic!(z, P, t)
    z .+= zf
    return z
end

function _precondition_kinetic!(z::AbstractVector, P::DKEPreconditioner, r::AbstractVector)
    N = size(P.B, 1)
    x1, x2 = view(r, 1:N), view(r, (N+1):length(r))
    cb = P.CBinv * (P.C * x1)
    t = x1 .- P.B * cb
    y = similar(t)
    precondition!(y, P.multigrid, t)
    y .-= P.B * (P.CBinv * (P.C * y))
    y .+= P.B * (P.CBinv * x2)
    z[1:N] .= y
    z[(N+1):end] .= cb
    return z
end

# Weights of the entropy norm: each species' residual is measured relative to its own
# Maxwellian, so the norm is not dominated by the species with the largest one.
function _entropy_weights(op::DKEOperator{Float64})
    ns = length(op.species)
    ws = [sp.temperature * sp.v_thermal^6 / sp.density for sp in op.species]
    ws ./= maximum(ws)
    nf = prod(state_size(op)) ÷ ns
    return vcat(repeat(ws; inner=nf), repeat(ws; inner=2))
end

# Componentwise scale of the residual that rounding alone can leave: pitch angle
# scattering, whose deflection frequency can exceed the other terms by many orders of
# magnitude, dominates it.
function _rounding_scale(op::DKEOperator{Float64})
    na, nt, nz, nx, ns = state_size(op)
    C = op.collisions
    rowsum = vec(sum(abs, C.D; dims=2))
    s = zeros(na, nt, nz, nx, ns)
    for sp in 1:ns, i in 1:nx, a in 1:na
        s[a, :, :, i, sp] .= eps(Float64) * abs(C.weights[1]) * abs(C.nus[i, sp]) / 2 * rowsum[a]
    end
    return vcat(vec(s), zeros(2ns))
end

_needs_flexible(P::DKEPreconditioner) = P.fluid !== nothing
_needs_flexible(P) = true

# solve the bordered system; returns the solution vector and the solver information
function _solve_dke(op::DKEOperator{Float64}, EparB::Real, preconditioner; rtol, atol, m, k, maxiter, guess, recycle,
    entropy_norm::Bool, verbose::Bool, flexible::Bool=false, rhs=nothing, device=nothing)
    N = prod(state_size(op))
    if rhs === nothing
        b = zeros(system_size(op))
        b[1:N] .= vec(dke_rhs(op, EparB))
    else
        b = rhs
    end
    x = guess === nothing ? zeros(length(b)) : copy(guess)
    weights = entropy_norm ? _entropy_weights(op) : nothing
    bnorm = weights === nothing ? norm(b) : sqrt(sum(weights .* abs2.(b)))
    U, C = recycle === nothing ? (nothing, nothing) : recycle
    floor = _rounding_scale(op)
    if device === nothing
        border = DKEBorder(op)
        A! = (y, v) -> apply_bordered!(y, op, border, v)
        M! = (z, r) -> precondition!(z, preconditioner, r)
        _, info = gcrotmk!(x, A!, b, M!; rtol, atol, m, k, maxiter, flexible, weights, residual_floor=floor, U, C, verbose)
    else
        # the same iteration with every vector on the device
        P = preconditioner::DeviceDKEPreconditioner
        up(a) = a === nothing ? nothing : _to_device(device, a)
        system = DeviceBorderedDKE(to_device(device, op), P.B, P.C, N)
        A! = (y, v) -> apply!(y, system, v)
        M! = (z, r) -> precondition!(z, P, r)
        xd = up(x)
        _, info = gcrotmk!(xd, A!, up(b), M!; rtol, atol, m, k, maxiter, flexible, weights=up(weights), residual_floor=up(floor),
            U=up(U), C=up(C), verbose)
        x = Array(xd)
        info = merge(info, (; U=Array(info.U), C=Array(info.C)))
    end
    return x, merge(info, (; relative_residual=info.residual / bnorm))
end

# `nothing` for the host solver, otherwise the tag of the device the generic solver
# runs on (`:generic` runs it on host arrays)
_device_tag(device::Symbol) = device == :cpu ? nothing : device == :generic ? Val(:cpu) : _pick_device(device)

"""
    solve_dke(op; EparB=0, kw...)

Solve the drift kinetic equation for the operator `op` on any field, axisymmetric or
not, with GCROT(m,k) preconditioned by geometric multigrid, and return a
[`DKESolution`](@ref). For axisymmetric fields [`solve_dke_tokamak`](@ref) is faster.

Keywords:
- `EparB`: inductive electric field `⟨E∥B⟩` [V T / m].
- `rtol = 1e-5`, `atol = 0`: tolerance on the residual relative to the drive.
- `m = 150`, `k = 10`, `maxiter = 10`: GCROT(m,k) inner steps, recycled directions and
  outer iterations.
- `multigrid`: named tuple of options for [`dke_preconditioner`](@ref).
- `preconditioner`: one built earlier, for this or a nearby case.
- `entropy_norm = true`: weight each species' residual by `T v_th⁶ / n`.
- `flexible`: keep the preconditioned Krylov basis (twice the memory) instead of
  rebuilding the update with one more application of the preconditioner. On by default
  when the fluid correction is active: its output is large and nearly cancels in the
  residual, so the rebuilt update is not accurate enough to converge to tight tolerances.
- `device = :cpu`: `:cuda` runs the iteration on an NVIDIA GPU (after `using CUDA,
  CUDSS`): the operator, the smoothers and the Krylov vectors live on the device, the
  coarsest grid and the fluid correction are solved on the host.
- `verbose`.

`sol.iterations` is the number of operator applications and `sol.residual` the final
relative residual.
"""
function solve_dke(op::DKEOperator{Float64}; EparB::Real=0.0, rtol::Real=1e-5, atol::Real=0.0, m::Integer=150,
    k::Integer=10, maxiter::Integer=10, multigrid=(;), preconditioner=nothing, entropy_norm::Bool=true,
    flexible::Union{Nothing,Bool}=nothing, device::Symbol=:cpu, verbose::Bool=false)
    dev = _device_tag(device)
    P = preconditioner === nothing ? dke_preconditioner(op; multigrid...) : preconditioner
    dev === nothing || P isa DeviceDKEPreconditioner || (P = to_device(dev, P))
    x, info = _solve_dke(op, EparB, P; rtol, atol, m, k, maxiter, guess=nothing, recycle=nothing, entropy_norm, verbose,
        flexible=something(flexible, _needs_flexible(P)), device=dev)
    info.converged || @warn "solve_dke did not converge" residual = info.relative_residual
    return DKESolution(op, x; iterations=info.nmv, residual=info.relative_residual)
end
