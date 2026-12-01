# Several cases on one flux surface solved together, with one preconditioner.

"""
    solve_dke_batch(ops; EparB=0, device=:cpu, groups=1, batchsize=nothing, kw...)

[`solve_dke`](@ref) for every operator of `ops` at once; returns their
[`DKESolution`](@ref)s. The operators must be on the same field, grids and stencils,
with species of the same density and temperature; the radial electric field and the
gradients may differ, as between the points of a scan in `Erho`.

The cases share a multigrid preconditioner, built for the case in the middle of their
range of `Erho`, and take the steps of a flexible GMRES together, so that every
operation acts on the states of all of them at once. That is what makes a batch pay on
a GPU (`device = :cuda`, after `using CUDA, CUDSS`), where one solve leaves the device
mostly idle and the setup of its preconditioner, done on the host, costs more than its
iteration. The price is more iterations for the cases far from the one the
preconditioner was built for.

Keywords:
- `EparB`: one value or one per case.
- `groups = 1`: split the cases, ordered by `Erho`, into this many groups, each with a
  preconditioner of its own.
- `batchsize`: number of cases iterated together (default: all of a group); the Krylov
  bases take `2 restart` states per case when `flexible`, half otherwise.
- `rtol = 1e-5`, `restart = 150`, `maxiter = 450`: GMRES tolerance on the residual
  relative to the drive, steps between restarts and steps in all.
- `multigrid`, `entropy_norm`, `flexible`: as for `solve_dke`.
- `preconditioner`: one built earlier by `dke_preconditioner`, used for all cases.

`sol.iterations` is the number of GMRES steps of the case.
"""
function solve_dke_batch(ops::AbstractVector{<:DKEOperator{Float64}}; kw...)
    sols, status = _solve_dke_batch(ops; kw...)
    bad = count(s -> s != :converged, status)
    if bad > 0
        worst = maximum(sol.residual for sol in sols)
        @warn "solve_dke_batch: $bad of $(length(sols)) cases did not converge, the largest residual is $worst"
    end
    return sols
end

function _solve_dke_batch(ops::AbstractVector{<:DKEOperator{Float64}}; EparB=0.0, device::Symbol=:cpu, groups::Integer=1,
    batchsize::Union{Nothing,Integer}=nothing, rtol::Real=1e-5, restart::Integer=150, maxiter::Integer=450, multigrid=(;),
    preconditioner=nothing, entropy_norm::Bool=true, flexible::Union{Nothing,Bool}=nothing)
    n = length(ops)
    sols = Vector{DKESolution{Float64}}(undef, n)
    status = fill(:converged, n)
    n == 0 && return sols, status
    _check_dke_batch(ops)
    dev = _pick_device(device)
    epar = EparB isa Real ? fill(Float64(EparB), n) : Float64.(EparB)
    length(epar) == n || throw(ArgumentError("EparB must be one value or one per case"))
    order = sortperm([op.Erho for op in ops])
    ngroups = preconditioner === nothing ? clamp(groups, 1, n) : 1
    for part in Iterators.partition(order, cld(n, ngroups))
        idx = collect(part)
        P = preconditioner
        if P === nothing
            # the case nearest the middle of the range of this group
            mid = (ops[first(idx)].Erho + ops[last(idx)].Erho) / 2
            ref = ops[idx[argmin([abs(ops[i].Erho - mid) for i in idx])]]
            P = dke_preconditioner(ref; multigrid...)
        end
        P isa DeviceDKEPreconditioner || (P = to_device(dev, P))
        for chunk in Iterators.partition(idx, something(batchsize, length(idx)))
            _solve_dke_chunk!(sols, status, ops, epar, collect(chunk), P, dev; rtol, restart, maxiter, entropy_norm,
                flexible=something(flexible, _needs_flexible(P)))
        end
        preconditioner === nothing && _free!(P)
    end
    return sols, status
end

function _check_dke_batch(ops)
    a = first(ops)
    same(b) = state_size(b) == state_size(a) && b.weights == a.weights && b.field.Bmag == a.field.Bmag &&
              b.field.iota == a.field.iota && b.collisions.nus == a.collisions.nus && b.collisions.Klocal == a.collisions.Klocal &&
              Matrix(b.trajectories.Dx) == Matrix(a.trajectories.Dx) &&
              all(_stencil_matrices(getfield(b.trajectories, D)) == _stencil_matrices(getfield(a.trajectories, D)) for D in (:Da, :Dt, :Dz)) &&
              all(x.density == y.density && x.temperature == y.temperature for (x, y) in zip(a.species, b.species))
    all(same, ops) || throw(ArgumentError("the operators of a batch must share the field, the grids, the stencils and the " *
                                          "densities and temperatures of the species; only Erho and the gradients may differ"))
    return nothing
end

function _solve_dke_chunk!(sols, status, ops, epar, idx::Vector{Int}, P::DeviceDKEPreconditioner, dev; rtol, restart, maxiter,
    entropy_norm::Bool, flexible::Bool)
    cases = ops[idx]
    nb = length(cases)
    N, M = prod(state_size(first(cases))), system_size(first(cases))
    Bh = zeros(M, nb)
    Threads.@threads for k in 1:nb
        Bh[1:N, k] .= vec(dke_rhs(cases[k], epar[idx[k]]))
    end
    system = DeviceBorderedDKE(to_device(dev, cases), P.B, P.C, N)
    # GMRES in the entropy norm: the rows are scaled by the square roots of its weights
    S = _to_device(dev, entropy_norm ? sqrt.(_entropy_weights(first(cases))) : ones(M))
    Bd = _to_device(dev, Bh)
    Bd = Bd .* S
    X = fill!(similar(Bd), 0)
    tmp = similar(Bd)
    A!(y, v) = (apply!(y, system, v); y .*= S; y)
    M!(z, v) = (tmp .= v ./ S; precondition!(z, P, tmp); z)
    X, iterations, residuals, stat = gmres_batched!(X, A!, Bd, M!; rtol, restart, maxiter, flexible)
    Xh = Array(X)
    foreach(_free!, (X, Bd, tmp))
    Threads.@threads for k in 1:nb
        sols[idx[k]] = DKESolution(cases[k], Xh[:, k]; iterations=iterations[k], residual=residuals[k])
    end
    status[idx] .= stat
    return nothing
end
