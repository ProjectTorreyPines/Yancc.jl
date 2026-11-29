# Several roots of a scalar function on an interval (yancc/_root.py).
#
# Roots are found one at a time by a Newton type iteration. Roots already found are
# deflated, so the iteration does not converge to them again, and the points where the
# function was evaluated are recorded: a sign change that the known roots do not
# explain starts the next search inside that interval.

# Shifted deflation factor prod_i (L/(x - r_i) + 1) and its derivative. Distances are
# measured against the length L of the search domain, so away from the known roots the
# factor is of order one whatever the units of x. The signed distance makes the sign
# change of the factor cancel that of f at a simple root, so the deflated function is
# continuous there.
function _deflation(x::Real, roots::AbstractVector, L::Real)
    r, dlog = 1.0, 0.0
    for ri in roots
        isfinite(ri) || continue
        dx = x - ri
        dx == 0 && (dx = eps(Float64) * L)
        t = L / dx + 1
        r *= t
        dlog += (-L / dx^2) / t
    end
    return r, r * dlog
end

_isclose(a, b, rtol, atol) = isfinite(b) && abs(a - b) <= atol + rtol * abs(b)

# One Newton search from y0 on the function fn(y, need_derivative) -> (f, df), within
# [lower, upper]. Once the iterates bracket a root, a step leaving the bracket is
# replaced by bisection. With `secant` the derivative is estimated from the last two
# evaluations while the iteration is making progress and requested otherwise.
# Returns the last point evaluated, the value there, the last step, the number of
# evaluations and whether the search converged.
function _newton_search(fn, y0::Float64, roots::AbstractVector; lower::Float64, upper::Float64, maxstep::Real,
    maxiter::Integer, ftol::Real, xatol::Real, xrtol::Real, max_stall::Real, secant::Bool, kappa::Real=1e-6,
    verbose::Bool=false)

    y = y0
    sy, sf, fprev, diff = y0, Inf, Inf, Inf
    step, nstall, fbest = 0, 0, Inf
    oob = [0, 0]
    clipped = bisected = false
    xpos = xneg = NaN
    converged = false
    spans(lo, hi) = any(r -> lo < r < hi, roots)
    while true
        blo, bhi = min(xpos, xneg), max(xpos, xneg)
        has_bracket = isfinite(blo) && isfinite(bhi) && !spans(blo, bhi)
        y_converged = abs(diff) < xatol + xrtol * abs(y) && !clipped
        f_converged = abs(sf) < ftol
        if y_converged || f_converged
            converged = true
            break
        end
        # iterates that stop reducing |f| without a bracket are going nowhere
        ((nstall > max_stall && !has_bracket) || step >= maxstep || step >= maxiter) && break

        last = step + 1 >= maxstep       # the last allowed step only records f
        has_prev = isfinite(sf) && sy != y
        # a secant is a good estimate of the slope only while the iteration converges
        use_secant = secant && has_prev && !clipped && !bisected && abs(sf) < abs(fprev)
        if use_secant || last
            fx, _ = fn(y, false)
            df = has_prev ? (fx - sf) / (y - sy) : 0.0
        else
            fx, df = fn(y, true)
        end
        nstall = abs(fx) < fbest ? 0 : nstall + 1
        fbest = min(fbest, abs(fx))
        # the newest point on each side of the root; points at a known root are not
        # used, since deflation cancels it only to the tolerance it was found with
        at_root = any(r -> _isclose(y, r, xrtol, xatol), roots)
        if !at_root && isfinite(fx)
            fx > 0 && (xpos = y)
            fx < 0 && (xneg = y)
        end
        blo, bhi = min(xpos, xneg), max(xpos, xneg)
        has_bracket = isfinite(xpos) && isfinite(xneg) && !spans(blo, bhi)
        # the sign of the slope sets the direction, its magnitude is regularized
        new_y = y - (df == 0 ? 1.0 : sign(df)) * fx / (abs(df) + kappa)
        bisected = has_bracket && (new_y <= blo || new_y >= bhi)
        bisected && (new_y = (xpos + xneg) / 2)
        # The first step leaving through a bound goes halfway to it; if the iterates
        # keep leaving through the same side they are moved progressively towards the
        # other bound, to explore the rest of the domain.
        oob_lower, oob_upper = new_y < lower, new_y > upper
        clipped = oob_lower || oob_upper
        oob[1] += oob_lower
        oob[2] += oob_upper
        if oob_lower
            new_y = oob[1] == 1 ? y + (lower - y) / 2 : lower + oob[1] * (upper - lower) / (oob[1] + 1)
        end
        if oob_upper
            new_y = oob[2] == 1 ? y + (upper - y) / 2 : upper - oob[2] * (upper - lower) / (oob[2] + 1)
        end
        verbose && println("    Newton step ", step, "  x=", y, "  f=", fx, "  df=", df, "  next=", new_y)
        diff = (last && !use_secant) ? Inf : y - new_y
        sy, fprev, sf = y, sf, fx
        step += 1
        y = new_y
    end
    return sy, sf, diff, step, converged
end

# narrowest interval between recorded points holding an odd number of unfound roots:
# the sign change across it is not accounted for by the known roots inside
function _find_bracket(hx::Vector{Float64}, hf::Vector{Float64}, roots::Vector{Float64}, ftol, xrtol, xatol)
    keep = [i for i in eachindex(hx) if abs(hf[i]) >= ftol && !any(r -> _isclose(hx[i], r, xrtol, xatol), roots)]
    best = nothing
    for k in 1:(length(keep)-1)
        a, b, fa, fb = hx[keep[k]], hx[keep[k+1]], hf[keep[k]], hf[keep[k+1]]
        inside = count(r -> isfinite(r) && a < r < b, roots)
        sign(fa) * sign(fb) * (iseven(inside) ? 1 : -1) < 0 || continue
        if best === nothing || b - a < best[2] - best[1]
            best = (a, b, fa, fb, inside)
        end
    end
    best === nothing && return false, NaN, NaN, NaN
    a, b, fa, fb, inside = best
    width = b - a
    start = inside == 0 ? clamp(a - fa * width / (fb != fa ? fb - fa : 1.0), a + 0.1 * width, b - 0.1 * width) : (a + b) / 2
    return true, start, a, b
end

# Blind samples are biased towards the first guess: intervals are compared in a
# coordinate that is linear within SAMPLE_SCALE of it (as a fraction of the domain) and
# logarithmic beyond, mixed with the plain distance so the whole domain stays covered.
const SAMPLE_SCALE = 1e-3
const SAMPLE_MIX = 0.5
_sample_coordinate(x, center, L) =
    SAMPLE_MIX * (x - center) / L + (1 - SAMPLE_MIX) * asinh((x - center) / (SAMPLE_SCALE * L)) / asinh(0.5 / SAMPLE_SCALE)

# midpoint, in the sampling coordinate, of the widest interval between recorded points
function _widest_gap(hx::Vector{Float64}, lower, upper, center, L)
    xs = sort!(filter(isfinite, vcat(hx, lower, upper)))
    u = _sample_coordinate.(xs, center, L)
    j = argmax(diff(u))
    target = (u[j] + u[j+1]) / 2
    a, b = xs[j], xs[j+1]
    for _ in 1:60
        m = (a + b) / 2
        _sample_coordinate(m, center, L) < target ? (a = m) : (b = m)
    end
    return (a + b) / 2
end

"""
    deflated_roots(fun, x0, num_roots; bounds, kw...)

Find up to `num_roots` roots of `fun` in `bounds = (lower, upper)`.

`fun(x, need_derivative)` returns `(f, df)`; `df` is only used when `need_derivative`
is true. It may keep state between calls (a warm start for an iterative solver, say):
it is called in sequence, and `on_root(x)` is called right after the evaluation at
each accepted root.

The first searches start from the guesses `x0`, one each. Then, while the recorded
values show a sign change the known roots do not explain, the next search starts
inside that interval and is restricted to it. When none is left, each bound is
sampled and then searched from, the widest unexplored intervals are sampled (a pair of
close roots shows no sign change until a point falls between them), and finally the
recorded point closest to zero is searched from.

Keywords: `ftol = 1e-4` (tolerance on `|f|`), `xatol = 0`, `xrtol = 1e-6` (on the
step), `maxiter = 20` (evaluations per search), `max_stall = 3` (evaluations without
improvement before an unbracketed search is abandoned), `probe_steps = 1`,
`interior_samples = 6`, `best_searches = 2`, `method = :secant` (or `:newton`, which
asks for the derivative at every step), `verbose`.

Returns `(roots, info)` with the roots in the order found and
`info = (; residual, steps, searches)`.
"""
function deflated_roots(fun, x0, num_roots::Integer; bounds::Tuple{Real,Real}, ftol::Real=1e-4, xatol::Real=0.0,
    xrtol::Real=1e-6, maxiter::Integer=20, max_stall::Integer=3, probe_steps::Integer=1, interior_samples::Integer=6,
    best_searches::Integer=2, method::Symbol=:secant, on_root=nothing, verbose::Bool=false)

    method in (:secant, :newton) || throw(ArgumentError("method must be :secant or :newton"))
    starts = Float64.(collect(x0))
    lower, upper = Float64(bounds[1]), Float64(bounds[2])
    lower < upper && isfinite(lower) && isfinite(upper) || throw(ArgumentError("bounds must be finite, with lower < upper"))
    L = upper - lower
    center = clamp(starts[1], lower, upper)
    nguess = length(starts)
    max_searches = num_roots + nguess + 4 + interior_samples + best_searches

    hx, hf = Float64[], Float64[]
    function recorded(x, need)
        local f, df = fun(x, need)
        if isfinite(f) && isfinite(x) && !(x in hx)
            local pos = searchsortedfirst(hx, x)
            insert!(hx, pos, x)
            insert!(hf, pos, f)
        end
        return f, df
    end

    roots = fill(Inf, num_roots)
    residual = fill(Inf, num_roots)
    steps = zeros(Int, num_roots)
    probed, tried = [false, false], [false, false]
    nfound = nscan = nbest = i = 0
    failed = has_bracket = false
    while i < max_searches && nfound < num_roots
        exhausted = failed && !has_bracket && all(probed) && all(tried) && nscan >= interior_samples &&
                    nbest >= best_searches && i >= nguess
        exhausted && break
        has_bracket, bracket_start, blo, bhi = _find_bracket(hx, hf, roots, ftol, xrtol, xatol)
        use_guess = i < nguess
        loose = !use_guess && !has_bracket
        probe_lower = loose && !probed[1]
        probe_upper = loose && probed[1] && !probed[2]
        probing = probe_lower || probe_upper
        use_lower = loose && !probing && !tried[1]
        use_upper = loose && !probing && tried[1] && !tried[2]
        sampling = loose && !probing && all(tried) && nscan < interior_samples
        # recorded point closest to zero that is not at a known root
        usable = [k for k in eachindex(hx) if abs(hf[k]) >= ftol && !any(r -> _isclose(hx[k], r, xrtol, xatol), roots)]
        from_best = loose && !probing && !sampling && all(tried) && !isempty(usable) && nbest < best_searches

        start = starts[clamp(i + 1, 1, nguess)]
        from_best && (start = hx[usable[argmin(abs.(hf[usable]))]])
        sampling && (start = _widest_gap(hx, lower, upper, center, L))
        (probe_upper || use_upper) && (start = upper)
        (probe_lower || use_lower) && (start = lower)
        lo, hi = lower, upper
        if !use_guess && has_bracket
            start, lo, hi = bracket_start, blo, bhi
        end
        probed[1] |= probe_lower
        probed[2] |= probe_upper
        tried[1] |= use_lower
        tried[2] |= use_upper
        budget = probing || sampling ? probe_steps : maxiter

        # first on the deflated function, then polished on the function itself
        x, f, dx, k, ok = start, Inf, Inf, 0, true
        for known in (roots, Float64[])
            deflated(y, need) = begin
                fy, dfy = recorded(y, need)
                r, dr = _deflation(y, known, L)
                (r * fy, dr * fy + r * dfy)
            end
            xn, fn_, dn, kn, conv = _newton_search(deflated, x, known; lower=lo, upper=hi, maxstep=ok ? budget : 0, maxiter,
                ftol, xatol, xrtol, max_stall, secant=method == :secant, verbose)
            if ok
                f = fn_ / _deflation(xn, known, L)[1]
                dx = dn
            end
            x = xn
            k += kn
            ok &= conv
        end
        # two searches reaching the same root agree to within the error |f|/slope
        slope = abs(f) / max(abs(dx), floatmin(Float64))
        dedup = xatol + 3 * ftol / max(slope, floatmin(Float64))
        status = ok && !any(r -> _isclose(x, r, xrtol, dedup), roots)
        verbose && println("Search ", i, ": start=", start, " bounds=(", lo, ", ", hi, ") success=", status, " x=", x, " f=", f,
            " steps=", k)
        if status
            nfound += 1
            roots[nfound], residual[nfound], steps[nfound] = x, f, k
            on_root === nothing || on_root(x)
        end
        failed = !status
        has_bracket = _find_bracket(hx, hf, roots, ftol, xrtol, xatol)[1]
        nscan += sampling
        nbest += from_best
        i += 1
    end
    return roots, (; residual, steps, searches=i, evaluations=length(hx))
end
