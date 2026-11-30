# GCROT(m,k): flexible, restarted Krylov solver with recycling (yancc/_krylov.py).
#
# E. de Sturler, SIAM J. Numer. Anal. 36, 864 (1999); J.E. Hicken and D.W. Zingg,
# SIAM J. Sci. Comput. 32, 172 (2010).
#
# Each outer iteration runs up to m (+ k - lc) steps of FGMRES on the operator projected
# orthogonally to the recycled directions C = A U, then adds the resulting update to
# the recycled set. Only products, sums and inner products of whole vectors are used, so
# the vectors may live on a device.

_host(a::Array) = a
_host(a) = Array(a)
# a small host vector next to the arrays of `ref`
_beside(ref::Array, y::Array) = y
_beside(ref, y::AbstractArray) = copyto!(similar(ref, size(y)...), y)

# orthogonalize w against the first k columns of Q (classical Gram-Schmidt, twice)
function _cgs2!(w::AbstractVector, Q::AbstractMatrix, k::Integer, h::AbstractVector)
    fill!(h, 0)
    k == 0 && return h
    Qk = view(Q, :, 1:k)
    for _ in 1:2
        c = Qk' * w
        mul!(w, Qk, c, -1, true)
        view(h, 1:k) .+= _host(c)
    end
    return h
end

function _givens(a, b)
    b == 0 && return one(a), zero(a)
    if abs(b) > abs(a)
        t = -a / b
        s = 1 / sqrt(1 + t^2)
        return s * t, s
    else
        t = -b / a
        c = 1 / sqrt(1 + t^2)
        return c, c * t
    end
end

# Inner iteration: FGMRES for (I - C Cᵀ) A M, started from the unit vector v0.
# Returns (H, B, V, y, j, nmv, res, dx) with A dx = C B y + V H y and dx = Z y.
function _fgmres_projected(A!, M!, v0::AbstractVector{T}, C::AbstractMatrix, lc::Int, m::Int, k::Int,
    atol::Real, flexible::Bool, stabilize_every::Int, verbose::Bool, res_scale::Real) where {T}

    n = length(v0)
    maxiter = m + max(k - lc, 0)
    size = m + k
    V = similar(v0, n, size + 1)
    fill!(V, 0)
    view(V, :, 1) .= v0
    Z = flexible ? fill!(similar(v0, n, size), 0) : similar(v0, 0, 0)
    H = zeros(T, size + 1, size)       # Hessenberg matrix, by columns
    R = zeros(T, size + 1, size)       # its triangular factor
    B = zeros(T, Base.size(C, 2), size)
    givens = zeros(T, size, 2)
    beta = zeros(T, size + 1)
    res = norm(v0)
    beta[1] = res
    eps_ = eps(real(T))
    h = zeros(T, size + 1)
    hc = zeros(T, Base.size(C, 2))
    z = similar(v0)
    w = similar(v0)
    dx = fill!(similar(v0), 0)
    nmv = 0
    j = 0
    breakdown = false

    solve_y(j) = j == 0 ? zeros(T, 0) : UpperTriangular(R[1:j, 1:j]) \ beta[1:j]
    function increment!(dx, y, j)
        if flexible
            mul!(dx, view(Z, :, 1:j), _beside(dx, y))
        else
            mul!(w, view(V, :, 1:j), _beside(dx, y))
            M!(dx, w)
        end
        return dx
    end

    while j < maxiter && res > atol && !breakdown
        vj = view(V, :, j + 1)
        M!(z, vj)
        flexible && (view(Z, :, j + 1) .= z)
        A!(w, z)
        nmv += 1
        w_norm = norm(w)
        _cgs2!(w, C, lc, hc)
        B[:, j+1] .= hc
        fill!(h, 0)
        _cgs2!(w, V, j + 1, h)
        w_norm_1 = norm(w)
        if w_norm_1 > eps_ * w_norm
            view(V, :, j + 2) .= w ./ w_norm_1
        else
            w_norm_1 = zero(w_norm_1)
        end
        h[j+2] = w_norm_1
        H[:, j+1] .= h
        # triangularize the new column
        for i in 1:j
            c, s = givens[i, 1], givens[i, 2]
            h[i], h[i+1] = c * h[i] - s * h[i+1], s * h[i] + c * h[i+1]
        end
        c, s = _givens(h[j+1], h[j+2])
        givens[j+1, 1], givens[j+1, 2] = c, s
        h[j+1] = c * h[j+1] - s * h[j+2]
        h[j+2] = 0
        R[:, j+1] .= h
        beta[j+1], beta[j+2] = c * beta[j+1], s * beta[j+1]
        res = abs(beta[j+2])
        breakdown = w_norm_1 <= eps_ * w_norm
        j += 1
        if stabilize_every > 0 && j % stabilize_every == 0
            # the recursively updated residual can drift below the true one
            y = solve_y(j)
            increment!(dx, y, j)
            A!(w, dx)
            nmv += 1
            _cgs2!(w, C, lc, hc)
            w .= v0 .- w
            res = norm(w)
        end
        verbose && println("    FGMRES ", lpad(j, 4), "  ", res * res_scale)
    end
    y = solve_y(j)
    j > 0 ? increment!(dx, y, j) : fill!(dx, 0)
    return H, B, V, y, j, nmv, res, dx
end

# Orthonormalize the supplied recycled pair so that C = A U has orthonormal columns;
# directions beyond the numerical rank are dropped.
function _recycle_init(U0::AbstractMatrix, C0::AbstractMatrix, k::Int)
    lc0 = size(U0, 2)
    F = qr(_host(C0), ColumnNorm())
    Rf = F.R
    tol = eps(eltype(Rf)) * abs(Rf[1, 1]) * max(size(C0, 1), lc0)
    rank = count(i -> abs(Rf[i, i]) > tol, 1:lc0)
    k = max(k, lc0)
    U = fill!(similar(U0, size(U0, 1), k), 0)
    C = fill!(similar(C0, size(C0, 1), k), 0)
    if rank > 0
        # C0 P = Q R  =>  C = Q[:, 1:rank],  U = U0 P R⁻¹
        Rinv = inv(UpperTriangular(Rf[1:rank, 1:rank]))
        Mx = zeros(eltype(Rf), lc0, rank)
        Mx[F.p[1:rank], :] .= Rinv
        Mdev = _beside(U0, Mx)
        mul!(view(U, :, 1:rank), U0, Mdev)
        mul!(view(C, :, 1:rank), C0, Mdev)
    end
    return U, C, rank, k
end

"""
    gcrotmk!(x, A!, b, M! = nothing; rtol=1e-5, atol=0, maxiter=1000, m=20, k=m, ...)

Solve `A x = b` with GCROT(m,k), right preconditioned by `M!(z, r)` (which may change
between applications when `flexible = true`). `A!(y, x)` applies the operator. `x`
holds the initial guess and is overwritten with the solution.

Keywords:
- `m`, `k`: inner FGMRES steps per outer iteration and number of recycled directions.
- `maxiter`: outer iterations.
- `U`, `C`: recycled directions from an earlier solve with the same or a nearby
  operator (`C = A U` is recomputed if only `U` is given).
- `weights`: positive vector `w`; residual norms are `sqrt(sum(w .* r.^2))`.
- `residual_floor`: nonnegative vector `s`; convergence is tested on the part of the
  residual above `s .* abs.(x)`, the level rounding alone can leave.
- `refine`: damp an update that would increase the residual.
- `flexible`: store the preconditioned basis (needed if `M!` is not a fixed linear map).
- `stabilize_every`: period, in inner steps, of recomputing the true residual.

Returns `(x, info)`, `info = (; iterations, nmv, residual, converged, U, C)` with the
absolute residual norm and the recycled directions including the solution itself.
"""
function gcrotmk!(x::AbstractVector{T}, A!, b::AbstractVector, M! = nothing; rtol::Real=1e-5, atol::Real=0.0,
    maxiter::Integer=1000, m::Integer=20, k::Integer=m, U=nothing, C=nothing, refine::Bool=true,
    flexible::Bool=true, stabilize_every::Integer=10, weights=nothing, residual_floor=nothing,
    verbose::Bool=false) where {T}

    # weighted problem: D A x = D b with D = diag(sqrt(w)); the right preconditioner
    # then acts on D⁻¹ r
    if weights === nothing
        Aw! = A!
        bw = b
        Mw! = M! === nothing ? ((z, r) -> copyto!(z, r)) : M!
        floorw = residual_floor
    else
        sqrtw = sqrt.(weights)
        tmp = similar(b)
        Aw! = (y, v) -> (A!(y, v); y .*= sqrtw; y)
        bw = b .* sqrtw
        Mw! = M! === nothing ? ((z, r) -> (z .= r ./ sqrtw; z)) : ((z, r) -> (tmp .= r ./ sqrtw; M!(z, tmp)))
        floorw = residual_floor === nothing ? nothing : residual_floor .* sqrtw
        C = C === nothing ? nothing : C .* sqrtw
    end
    excess(r, beta) = floorw === nothing ? beta : sqrt(sum(abs2, max.(abs.(r) .- floorw .* abs.(x), 0)))

    n = length(b)
    b_norm = norm(bw)
    tol = max(atol, rtol * b_norm)
    r = similar(bw)
    Aw!(r, x)
    r .= bw .- r
    nmv = 1
    beta = norm(r)

    if U === nothing
        Um = fill!(similar(bw, n, k), 0)
        Cm = fill!(similar(bw, n, k), 0)
        lc = 0
    else
        U0 = reshape(U, n, :)
        if C === nothing
            C0 = similar(U0)
            for i in axes(U0, 2)
                if iszero(view(U0, :, i))      # unused column
                    fill!(view(C0, :, i), 0)
                else
                    Aw!(view(C0, :, i), U0[:, i])
                    nmv += 1
                end
            end
        else
            C0 = reshape(C, n, :)
        end
        Um, Cm, lc, k = _recycle_init(U0, C0, k)
        if lc > 0
            # x += U Cᵀ r minimizes the residual over the recycled directions
            y0 = view(Cm, :, 1:lc)' * r
            mul!(x, view(Um, :, 1:lc), y0, true, true)
            mul!(r, view(Cm, :, 1:lc), y0, -1, true)
            beta = norm(r)
        end
    end
    age = collect(0:-1:(1-k))
    beta_c = excess(r, beta)
    verbose && println("GCROT ", 0, "  ", beta / b_norm)

    v0 = similar(bw)
    u = similar(bw)
    c = similar(bw)
    x1 = similar(x)
    r1 = similar(bw)
    ptol_max = 1.0
    j_outer = 0
    while j_outer < maxiter && beta_c > tol
        v0 .= r ./ beta
        ptol = min(ptol_max, tol / beta)
        H, B, V, y, j, nmv_inner, pres, dx = _fgmres_projected(Aw!, Mw!, v0, Cm, lc, m, k, ptol, flexible,
            stabilize_every, verbose, beta / b_norm)
        nmv += nmv_inner
        ptol_max = pres > ptol ? min(1.0, 1.5 * ptol_max) : max(eps(Float64), 0.25 * ptol_max)
        y .*= beta
        # u = (Z - U B) y,  c = V H y = A u
        u .= dx .* beta
        if j > 0
            By = B[:, 1:j] * y
            mul!(u, Um, _beside(u, By), -1, true)
            Hy = H[1:(j+1), 1:j] * y
            mul!(c, view(V, :, 1:(j+1)), _beside(c, Hy))
        else
            fill!(c, 0)
        end
        x1 .= x .+ u
        Aw!(r1, x1)
        r1 .= bw .- r1
        nmv += 1
        beta1 = norm(r1)
        if refine && beta1 > beta
            # rounding in the inner solve: fall back to the best step along u
            Aw!(r1, u)
            nmv += 1
            den = dot(r1, r1)
            damp = den == 0 ? zero(den) : dot(r1, r) / den
            u .*= damp
            c .*= damp
            x .+= u
            Aw!(r, x)
            r .= bw .- r
            nmv += 1
            beta = norm(r)
        else
            x .= x1
            r .= r1
            beta = beta1
        end
        cn = norm(c)
        alpha = cn == 0 ? zero(cn) : 1 / cn
        slot = lc < k ? lc + 1 : argmin(age)
        view(Um, :, slot) .= alpha .* u
        view(Cm, :, slot) .= alpha .* c
        age[slot] = j_outer + 1
        lc = min(lc + 1, k)
        j_outer += 1
        beta_c = excess(r, beta)
        verbose && println("GCROT ", j_outer, "  ", beta / b_norm)
    end

    # recycled set for a later solve: the solution first, then the newest directions
    order = sortperm(age; rev=true)[1:(k-1)]
    Uout = similar(Um)
    Cout = similar(Cm)
    view(Uout, :, 1) .= x
    view(Cout, :, 1) .= bw .- r
    for (i, o) in enumerate(order)
        view(Uout, :, i + 1) .= view(Um, :, o)
        view(Cout, :, i + 1) .= view(Cm, :, o)
    end
    weights === nothing || (Cout ./= sqrt.(weights))
    return x, (; iterations=j_outer, nmv, residual=beta, converged=beta_c <= tol, U=Uout, C=Cout)
end
