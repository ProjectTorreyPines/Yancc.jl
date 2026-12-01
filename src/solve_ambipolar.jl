# Ambipolar radial electric field (yancc/solve.py, solve_dke_ambipolar): the values of
# E_ρ at which the radial current Σ_s q_s Γ_s vanishes. A stellarator can have several
# (ion root, electron root and an unstable one in between).

# Loosest tolerance of the linear solves while the radial current is far from zero,
# and the factor relating the tolerance to the size of the current. The error of the
# fluxes can be 10-100 times the residual of the linear solve.
const AMBIPOLAR_RTOL_MAX = 1e-4
const AMBIPOLAR_RTOL_FACTOR = 1e-3
# Half-width of the default search bounds in units of E* = E_ρ / (a v_th ⟨B⟩) of the
# first species. As E* → 1 the model breaks down and gives unphysical roots.
const AMBIPOLAR_ESTAR_BOUND = 0.1

# the operator at another radial electric field; the collision operator is shared
function _with_erho(op::DKEOperator{Float64}, Erho::Real, stencils)
    tr = Trajectories(op.field, op.pitchgrid, op.speedgrid, op.species, Float64(Erho); stencils...)
    return DKEOperator{Float64}(op.field, op.pitchgrid, op.speedgrid, op.species, op.background, Float64(Erho), op.weights, tr,
        op.collisions, op.surface_weights, op.lnlambda)
end

"""
    solve_dke_ambipolar(field, pitchgrid, speedgrid, species, num_roots; kw...)

Search for up to `num_roots` radial electric fields `Erho = -∂Φ/∂ρ` [V] at which the
radial current vanishes, by a Newton type iteration with deflation
([`deflated_roots`](@ref)), each evaluation being a solve of the drift kinetic equation
warm started from the previous one.

Keywords:
- `bounds`: search interval [V]; by default `E* = ±0.1` for the first species.
- `Erho0`: initial guesses, one per search (default: the middle of the bounds).
- `EparB`: inductive electric field.
- `reuse_preconditioner = false`: build the preconditioner once, at the first guess,
  instead of at every electric field.
- `scale = :auto`: current the radial current is normalized by [A m⁻³]; by default
  `Σ_s |q_s Γ_s|` at the first guess.
- `adaptive_rtol = true`: solve loosely while the current is far from zero.
- `root`: named tuple of options for [`deflated_roots`](@ref) (`ftol = 1e-4`, ...).
- `rtol`: tolerance of the linear solves at the roots (default `1e-2 ftol`);
  `m`, `k` (default `10 num_roots`), `maxiter`, `multigrid`, `entropy_norm` as in
  [`solve_dke`](@ref).
- `scan = 0`: with `scan = n > 1`, search by batches instead: the current is evaluated
  at `n` fields across the bounds at once ([`solve_dke_batch`](@ref)), and every
  interval where it changes sign is narrowed by further batches of `n` until the
  current is below `ftol`. This is the search to use on a GPU (`device = :cuda`),
  where a batch costs little more than one solve. It finds the roots that the first
  scan separates: two roots between neighbouring points of it are missed. `groups`
  preconditioners are built for the first scan (default 2) and one for each root.
  `reuse_preconditioner`, `adaptive_rtol`, `Erho0`, `m` and `k` do not apply.
- all other keywords are passed to [`DKEOperator`](@ref).

Returns `(Erho, solutions, info)`: the roots found, in the order found (in increasing
order with `scan`), the solution at each, and
`info = (; residual, steps, nmv, scale, nmv_total, evaluations)`.
"""
function solve_dke_ambipolar(field::Field, pitchgrid::UniformPitchAngleGrid, speedgrid::MaxwellSpeedGrid,
    species::AbstractVector{<:LocalMaxwellian}, num_roots::Integer; bounds=nothing, Erho0=nothing, EparB::Real=0.0,
    reuse_preconditioner::Bool=false, scale=:auto, adaptive_rtol::Bool=true, root=(;), multigrid=(;),
    rtol=nothing, m::Integer=150, k::Integer=10 * num_roots, maxiter::Integer=10, entropy_norm::Bool=true,
    verbose::Bool=false, scan::Integer=0, device::Symbol=:cpu, groups::Integer=2, restart::Integer=150, operator...)

    ftol = get(root, :ftol, 1e-4)
    rtol = something(rtol, 1e-2 * ftol)
    if bounds === nothing
        Escale = field.a_minor * species[1].v_thermal * field.Bmag_fsa
        bounds = (-AMBIPOLAR_ESTAR_BOUND * Escale, AMBIPOLAR_ESTAR_BOUND * Escale)
    end
    lower, upper = Float64.(bounds)
    lower < upper || throw(ArgumentError("bounds must be increasing"))
    if scan != 0
        scan > 1 || throw(ArgumentError("scan must be at least 2 points"))
        return _ambipolar_scan(field, pitchgrid, speedgrid, species, num_roots, (lower, upper); EparB, scale, scan, device, groups,
            ftol, xatol=get(root, :xatol, 0.0), xrtol=get(root, :xrtol, 1e-6), rounds=get(root, :maxiter, 20), rtol, restart,
            maxiter=restart * maxiter, multigrid, entropy_norm, verbose, operator)
    end
    device == :cpu || throw(ArgumentError("device = :$device needs the batched search: set scan"))
    starts = Erho0 === nothing ? [(lower + upper) / 2] : Float64.(collect(Erho0))
    all(x -> lower <= x <= upper, starts) || throw(ArgumentError("Erho0 must be within bounds"))

    p1 = get(operator, :p1, DEFAULT_P1)
    stencils = (; p1, p1_theta=get(operator, :p1_theta, p1), p1_zeta=get(operator, :p1_zeta, p1), p1_alpha=get(operator, :p1_alpha, p1))
    op0 = DKEOperator(field, pitchgrid, speedgrid, species, starts[1]; operator...)
    charges = [sp.species.charge for sp in op0.species]
    border = DKEBorder(op0)
    N = prod(state_size(op0))
    P0 = reuse_preconditioner ? dke_preconditioner(op0; multigrid...) : nothing
    delta = 1e-6 * (upper - lower)

    # state carried from one evaluation to the next
    st = (; x=Ref{Any}(nothing), U=Ref{Any}(nothing), fprev=Ref(Inf), nmv=Ref(0), scale=Ref(NaN), last=Ref{Any}(nothing))
    function solve_at(E, tol)
        op = _with_erho(op0, E, stencils)
        P = P0 === nothing ? dke_preconditioner(op; multigrid...) : P0
        recycle = st.U[] === nothing ? nothing : (st.U[], nothing)
        x, info = _solve_dke(op, EparB, P; rtol=tol, atol=0.0, m, k, maxiter, guess=st.x[], recycle, entropy_norm, verbose=false,
            flexible=true)
        st.x[], st.U[] = x, info.U
        st.nmv[] += info.nmv
        return op, P, x, info
    end
    current(op, x) = sum(charges .* DKESolution(op, x).particle_flux)

    if scale === :auto
        # the scale must be the same for every search, so it is set before searching;
        # this solve also warm starts the search
        op, _, x, _ = solve_at(starts[1], rtol)
        st.scale[] = sum(abs, charges .* DKESolution(op, x).particle_flux)
    else
        scale > 0 || throw(ArgumentError("scale must be positive"))
        st.scale[] = scale
    end

    function residual(E, need_derivative)
        tol = adaptive_rtol ? clamp(AMBIPOLAR_RTOL_FACTOR * st.fprev[], rtol, max(rtol, AMBIPOLAR_RTOL_MAX)) : rtol
        op, P, x, info = solve_at(E, tol)
        f = current(op, x) / st.scale[]
        st.fprev[] = abs(f)
        st.last[] = (; E, op, x, info)
        verbose && println("  Erho = ", E, " V: current / scale = ", f, "  (", info.nmv, " operator applications)")
        need_derivative || return f, NaN
        # The operator and the drive are linear in E (for a fixed upwind direction), so
        # the derivative of the solution solves A dx = d(drive)/dE - (dA/dE) x.
        op2 = _with_erho(op0, E + delta, stencils)
        b1, b2 = zeros(length(x)), zeros(length(x))
        b1[1:N] .= vec(dke_rhs(op, EparB))
        b2[1:N] .= vec(dke_rhs(op2, EparB))
        y1, y2 = similar(x), similar(x)
        apply_bordered!(y1, op, border, x)
        apply_bordered!(y2, op2, border, x)
        rhs = ((b2 .- b1) .- (y2 .- y1)) ./ delta
        dx, dinfo = _solve_dke(op, EparB, P; rtol=tol, atol=0.0, m, k, maxiter, guess=nothing, recycle=(info.U, info.C),
            entropy_norm, verbose=false, flexible=true, rhs)
        st.nmv[] += dinfo.nmv
        return f, current(op, dx) / st.scale[]
    end

    solutions = DKESolution{Float64}[]
    nmv_at_root = Int[]
    function on_root(E)
        l = st.last[]
        push!(solutions, DKESolution(l.op, l.x; iterations=l.info.nmv, residual=l.info.relative_residual))
        push!(nmv_at_root, st.nmv[])
    end
    roots, info = deflated_roots(residual, starts, num_roots; bounds=(lower, upper), on_root, verbose, root...)
    found = isfinite.(roots)
    return roots[found], solutions, (; residual=info.residual[found], steps=info.steps[found], nmv=diff(vcat(0, nmv_at_root)),
        scale=st.scale[], nmv_total=st.nmv[], evaluations=info.evaluations)
end

# Search by batches: a scan of the bounds, then every interval with a sign change is
# narrowed by batches that hold the secant estimate of the root and points spread over
# the interval. Each root keeps one preconditioner, built for the middle of its interval.
function _ambipolar_scan(field, pitchgrid, speedgrid, species, num_roots::Integer, (lower, upper); EparB, scale, scan, device, groups,
    ftol, xatol, xrtol, rounds, rtol, restart, maxiter, multigrid, entropy_norm, verbose, operator)
    p1 = get(operator, :p1, DEFAULT_P1)
    stencils = (; p1, p1_theta=get(operator, :p1_theta, p1), p1_zeta=get(operator, :p1_zeta, p1), p1_alpha=get(operator, :p1_alpha, p1))
    op0 = DKEOperator(field, pitchgrid, speedgrid, species, (lower + upper) / 2; operator...)
    charges = [sp.species.charge for sp in op0.species]
    dev = _pick_device(device)
    count = (; evaluations=Ref(0), iterations=Ref(0))
    function evaluate(Es, tol; kw...)
        ops = [_with_erho(op0, E, stencils) for E in Es]
        sols, status = _solve_dke_batch(ops; EparB, device, rtol=tol, restart, maxiter, multigrid, entropy_norm, kw...)
        all(==(:converged), status) || @warn "solve_dke_ambipolar: a solve of the scan did not converge" Erho = Es[findall(!=(:converged), status)]
        count.evaluations[] += length(Es)
        count.iterations[] += sum(sol.iterations for sol in sols)
        return sols
    end

    # the signs are all the first scan is for
    Es = collect(range(lower, upper; length=scan))
    sols = evaluate(Es, max(rtol, AMBIPOLAR_RTOL_MAX); groups)
    if scale === :auto
        middle = argmin(abs.(Es .- (lower + upper) / 2))
        scale = sum(abs, charges .* sols[middle].particle_flux)
    else
        scale > 0 || throw(ArgumentError("scale must be positive"))
    end
    f = [sol.J_rho / scale for sol in sols]
    verbose && println("  scan: Erho = ", Es, " V, current / scale = ", f)
    brackets = [(Es[i], Es[i+1], f[i], f[i+1]) for i in 1:(scan-1) if f[i] == 0 || f[i] * f[i+1] < 0]
    f[end] == 0 && push!(brackets, (Es[end-1], Es[end], f[end-1], f[end]))
    length(brackets) > num_roots && (brackets = brackets[1:num_roots])

    roots, solutions, residuals, steps, used = Float64[], DKESolution{Float64}[], Float64[], Int[], Int[]
    for (a, b, fa, fb) in brackets
        before = count.iterations[]
        P = to_device(dev, dke_preconditioner(_with_erho(op0, (a + b) / 2, stencils); multigrid...))
        found = false
        for round in 1:rounds
            secant = fa == fb ? (a + b) / 2 : clamp(a - fa * (b - a) / (fb - fa), a, b)
            points = collect(range(a, b; length=scan + 1))[2:(end-1)]
            points = sort(unique(vcat(secant, points)))
            psols = evaluate(points, rtol; preconditioner=P)
            pf = [sol.J_rho / scale for sol in psols]
            verbose && println("  root in [", a, ", ", b, "] V, round ", round, ": smallest current / scale = ", minimum(abs, pf))
            best = argmin(abs.(pf))
            width = b - a
            # the narrowest interval that still holds the sign change
            allE, allf = vcat(a, points, b), vcat(fa, pf, fb)
            i = findfirst(j -> allf[j] == 0 || allf[j] * allf[j+1] < 0, 1:(length(allE)-1))
            i === nothing || ((a, b, fa, fb) = (allE[i], allE[i+1], allf[i], allf[i+1]))
            if abs(pf[best]) <= ftol || i === nothing || b - a <= xatol + xrtol * max(abs(a), abs(b)) || b - a >= width
                push!(roots, points[best]); push!(solutions, psols[best]); push!(residuals, pf[best]); push!(steps, round)
                found = abs(pf[best]) <= ftol
                break
            end
        end
        found || @warn "solve_dke_ambipolar: the current at a root is above ftol" Erho = last(roots) current = last(residuals)
        push!(used, count.iterations[] - before)
        _free!(P)
    end
    return roots, solutions, (; residual=residuals, steps, nmv=used, scale, nmv_total=count.iterations[], evaluations=count.evaluations[])
end
