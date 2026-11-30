# Iterative solution of the monoenergetic equation: GCROT(m,k) preconditioned by
# geometric multigrid (yancc/solve.py, solve_mdke; yancc/_preconditioner.py).

const DEFAULT_P1_MULTIGRID = "2d"
const DEFAULT_P2_MULTIGRID = 2

_axis_dim(axis::Symbol) = axis == :a ? 1 : axis == :t ? 2 : axis == :z ? 3 : axis == :x ? 4 : 5

"""
    mdke_preconditioner(field, pitchgrid, erhohat, nuhat; kw...)

Multigrid preconditioner of the monoenergetic operator.

Keywords:
- `p1 = "2d"`, `p2 = 2`: stencils of the level operators and smoothers.
- `coarse_N = 8000`, `max_grids`, `coarsening_factor`, `min_na`, `min_nt`, `min_nz`,
  `resolutions`: the grid hierarchy, see [`grid_resolutions`](@ref).
- `smooth_type = "plane,a,t,z"`: smoothers applied in turn; `a`, `t`, `z` are line
  smoothers and `plane` the frozen `(θ, ζ)` plane smoother.
- `smooth_weights`: a relaxation weight for all smoothers, or a `Dict` from smoother
  name to weight; the others use their defaults.
- `v1 = 3`, `v2 = 3`, `cycle_index = 3`, `coarse_weight = 1`: the cycle.
"""
function mdke_preconditioner(field::Field, pitchgrid::UniformPitchAngleGrid, erhohat::Real, nuhat::Real;
    p1::AbstractString=DEFAULT_P1_MULTIGRID, p2::Integer=DEFAULT_P2_MULTIGRID, gauge::Bool=true, coarse_N::Integer=8000,
    max_grids=nothing, coarsening_factor=nothing, resolutions=nothing, min_na=nothing, min_nt=nothing, min_nz=nothing,
    smooth_type::AbstractString="plane,a,t,z", smooth_weights=nothing, v1::Integer=3, v2::Integer=3,
    cycle_index::Integer=3, coarse_weight::Real=1.0)

    min_n = _stencil_reach(p1, p2) + 1
    if resolutions === nothing
        resolutions = grid_resolutions(pitchgrid.nalpha, field.ntheta, field.nzeta; coarse_N,
            min_na=something(min_na, min_n), min_nt=something(min_nt, min_n),
            min_nz=something(min_nz, field.nzeta == 1 ? 1 : min_n), max_grids, coarsening_factor)
    end
    tokens = Symbol.(strip.(split(smooth_type, ",")))
    all(in((:plane, :a, :t, :z)), tokens) || throw(ArgumentError("unknown smoother in $smooth_type"))
    weight_of(tok) = smooth_weights isa AbstractDict ? get(smooth_weights, String(tok), nothing) : smooth_weights

    fields = [resample(field, nt, nz) for (_, nt, nz) in resolutions]
    grids = [na == pitchgrid.nalpha ? pitchgrid : UniformPitchAngleGrid(na) for (na, _, _) in resolutions]
    levels = MultigridLevel{MDKEOperator}[]
    for (k, dims) in enumerate(resolutions)
        op = MDKEOperator(fields[k], grids[k], erhohat, nuhat; p1, p2, gauge)
        smoothers = Any[]
        if k > 1
            for tok in tokens
                w = weight_of(tok)
                if tok == :plane
                    push!(smoothers, FrozenPlaneSmoother(op.wt, op.wz, diagonal(op), op.Dt, op.Dz, something(w, 0.7)))
                else
                    push!(smoothers, LineSmoother(line_blocks(op, tok), dims, _axis_dim(tok),
                        something(w, mdke_smoothing_weight(p1, nuhat, tok))))
                end
            end
        end
        transfer = k == 1 ? nothing : Prolongation(fields[k-1], fields[k], grids[k-1], grids[k])
        push!(levels, MultigridLevel(op, smoothers, transfer, dims))
    end
    coarse = DenseLUInverse(dense_matrix(levels[1].op); refine=false)
    return Multigrid(levels, coarse; cycle_index, v1, v2, coarse_weight)
end

"""
    solve_mdke(field, pitchgrid, erhohat, nuhat; kw...)

Solve the monoenergetic drift kinetic equation for the electric field
`erhohat = E_ρ/v` [V s/m] and the collisionality `nuhat = ν/v` [1/m], and return an
[`MDKESolution`](@ref); [`monoenergetic_coefficients`](@ref) gives the transport matrix.

Keywords:
- `p1 = "4d"`, `p2 = 4`: first derivative stencil and order of the second derivatives.
- `rtol = 1e-5`, `atol = 0`: tolerance on the residual relative to the drive.
- `m = 150`, `k = 10`, `maxiter = 10`: GCROT(m,k) inner steps, recycled directions and
  outer iterations.
- `multigrid`: named tuple of options for [`mdke_preconditioner`](@ref).
- `preconditioner`: one built earlier for the same case.
- `guess`: an earlier solution to start from.
- `device = :cpu`: `:cuda` runs the iteration on an NVIDIA GPU (after `using CUDA, CUDSS`).
- `verbose`.

`sol.iterations` holds the number of operator applications of the two linear solves.
"""
function solve_mdke(field::Field, pitchgrid::UniformPitchAngleGrid, erhohat::Real, nuhat::Real;
    p1::AbstractString=DEFAULT_P1, p2::Integer=DEFAULT_P2, rtol::Real=1e-5, atol::Real=0.0, m::Integer=150,
    k::Integer=10, maxiter::Integer=10, multigrid=(;), preconditioner=nothing,
    guess::Union{Nothing,MDKESolution}=nothing, device::Symbol=:cpu, verbose::Bool=false)

    M = preconditioner === nothing ? mdke_preconditioner(field, pitchgrid, erhohat, nuhat; multigrid...) : preconditioner
    op = MDKEOperator(field, pitchgrid, erhohat, nuhat; p1, p2, gauge=true)
    rhs = mdke_rhs(field, pitchgrid)
    dims = state_size(op)
    f = zeros(size(rhs))
    dev = _device_tag(device)
    Aop, Mop = dev === nothing ? (op, M) : (to_device(dev, op), M isa DeviceMultigrid ? M : to_device(dev, M))
    up(a) = dev === nothing ? a : _to_device(dev, a)
    A!(y, x) = apply!(y, Aop, x)
    M!(z, r) = precondition!(z, Mop, r)
    nmv, res = Int[], Float64[]
    for j in (1, 3)
        b = vec(rhs[:, :, :, j])
        xd = up(guess === nothing ? zeros(length(b)) : vec(guess.f[:, :, :, j]))
        _, info = gcrotmk!(xd, A!, up(b), M!; rtol, atol, m, k, maxiter, flexible=false, verbose)
        info.converged || @warn "solve_mdke: drive $j did not converge" residual = info.residual / norm(b)
        x = Array(xd)
        f[:, :, :, j] .= reshape(x, dims)
        push!(nmv, info.nmv)
        push!(res, info.residual / norm(b))
    end
    f[:, :, :, 2] .= view(f, :, :, :, 1)
    return MDKESolution(f, rhs, field, pitchgrid, erhohat, nuhat, nmv, res)
end
