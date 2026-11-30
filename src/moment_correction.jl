# Experimental: correction of the 3-D preconditioner on the first Legendre moments in
# pitch angle, the coarse space of the axisymmetric solver (src/solve_tokamak.jl)
# carried over to fields that depend on ζ. An alternative to the fluid correction of
# src/fluid.jl: the space holds the first `nl` Legendre moments at every point of the
# surface, speed and species, so it contains the fluid moments at any collisionality,
# at the cost of a larger sparse factorization. See benchmark/stellarator_coarse.jl.

"""
    MomentCorrection(op, border; moments=4)

Exact solve of the bordered operator projected on the first `moments` Legendre
polynomials in pitch angle at every `(θ, ζ, x, s)`.
"""
struct MomentCorrection{F}
    dims::NTuple{5,Int}
    nl::Int
    P::Matrix{Float64}        # P_l(ξ_a), [α, l]
    W::Matrix{Float64}        # projection, [l, α]
    factors::F
    r::Vector{Float64}        # equilibration of the factored matrix
    c::Vector{Float64}
    nnz_factors::Int
end

function MomentCorrection(op::DKEOperator{Float64}, border::DKEBorder=DKEBorder(op); moments::Integer=4)
    na, nt, nz, nx, ns = state_size(op)
    tr, col, w = op.trajectories, op.collisions, op.weights
    n, nl, nr = nx * ns, Int(moments), nt * nz
    @assert nl <= col.nL
    P = col.Txi[:, 1:nl]
    W = [(2l - 1) / 2 * op.pitchgrid.wxi[a] * P[a, l] for l in 1:nl, a in 1:na]
    cidx(l, t, z, j) = (t - 1 + nt * (z - 1)) * nl * n + (l - 1) * n + j
    aux(j) = nl * nr * n + j
    src(s, k) = nl * nr * n + n + 2 * (s - 1) + k
    nc = nl * nr * n + n + 2ns
    rows, cols, vals = Int[], Int[], Float64[]
    add(r, c, v) = (v != 0 && (push!(rows, r); push!(cols, c); push!(vals, v)); nothing)

    dP = zeros(na, nl, 2)
    for d in 1:2, l in 1:nl, a in 1:na
        st = tr.Da[d]
        dP[a, l, d] = sum(st.val[k] * P[st.idx[k], l] for k in st.ptr[a]:(st.ptr[a+1]-1); init=0.0)
    end
    WDP = W * col.D * P
    M = W * P
    blk = zeros(nl, nl)
    for s in 1:ns, i in 1:nx
        j = i + nx * (s - 1)
        for z in 1:nz, t in 1:nt
            # advection along the surface, upwinded node by node
            for (wind_all, D, weight, along_t) in ((tr.wt, tr.Dt, w[3], true), (tr.wz, tr.Dz, w[4], false))
                along_t || nz > 1 || continue
                for d in 1:2
                    st = D[d]
                    fill!(blk, 0)
                    for a in 1:na
                        wind = wind_all[a, t, z, i, s]
                        (wind > 0) == (d == 2) || continue
                        for lp in 1:nl, l in 1:nl
                            blk[lp, l] += W[lp, a] * weight * wind * P[a, l]
                        end
                    end
                    p = along_t ? t : z
                    for k in st.ptr[p]:(st.ptr[p+1]-1), lp in 1:nl, l in 1:nl
                        q = st.idx[k]
                        add(cidx(lp, t, z, j), along_t ? cidx(l, q, z, j) : cidx(l, t, q, j), blk[lp, l] * st.val[k])
                    end
                end
            end
            # mirror term and pitch angle scattering
            fill!(blk, 0)
            for a in 1:na
                wind = tr.wa[a, t, z, i, s]
                d = wind > 0 ? 2 : 1
                for lp in 1:nl, l in 1:nl
                    blk[lp, l] += W[lp, a] * w[2] * wind * dP[a, l, d]
                end
            end
            blk .-= col.weights[1] * col.nus[i, s] / 2 .* WDP
            for lp in 1:nl, l in 1:nl
                add(cidx(lp, t, z, j), cidx(l, t, z, j), blk[lp, l])
            end
            # speed term
            if tr.has_speed && w[1] != 0
                for ip in 1:nx
                    fill!(blk, 0)
                    for a in 1:na, lp in 1:nl, l in 1:nl
                        blk[lp, l] += W[lp, a] * w[1] * tr.wx[a, t, z, ip, s] * P[a, l]
                    end
                    for lp in 1:nl, l in 1:nl
                        add(cidx(lp, t, z, ip + nx * (s - 1)), cidx(l, t, z, j), blk[lp, l] * tr.Dx[ip, i])
                    end
                end
            end
            # sources and constraints, surface average
            for k in 1:2, l in 1:nl
                add(cidx(l, t, z, j), src(s, k), M[l, 1] * border.sources[i, s, k])
                add(src(s, k), cidx(l, t, z, j), sum(border.constraints[a, t, z, i, k] * P[a, l] for a in 1:na))
            end
            add(aux(j), cidx(1, t, z, j), -op.surface_weights[t, z])
        end
        add(aux(j), aux(j), 1.0)
    end
    # coupling of speeds and species, local on the surface; exchange through the averages
    for z in 1:nz, t in 1:nt, l in 1:nl, lp in 1:nl, j in 1:n, jp in 1:n
        add(cidx(lp, t, z, jp), cidx(l, t, z, j), M[lp, l] * (col.Klocal[jp, j] + col.KGH[jp, j, l] + (jp == j ? w[8] : 0.0)))
    end
    if !isempty(col.exchange)
        for z in 1:nz, t in 1:nt, lp in 1:nl, j in 1:n, jp in 1:n
            add(cidx(lp, t, z, jp), aux(j), M[lp, 1] * col.Kexchange[jp, j])
        end
    end
    K = sparse(rows, cols, vals, nc, nc)
    r, c = _ruiz_scale(K)
    F = lu(Diagonal(r) * K * Diagonal(c))
    return MomentCorrection((na, nt, nz, nx, ns), nl, P, W, F, r, c, nnz(F.L) + nnz(F.U))
end

function apply_fluid!(z::AbstractVector, C::MomentCorrection, r::AbstractVector)
    na, nt, nz, nx, ns = C.dims
    n, nl, nr = nx * ns, C.nl, nt * nz
    N = na * nr * n
    R = reshape(view(r, 1:N), na, nr * n)
    cm = permutedims(reshape(C.W * R, nl, nr, n), (3, 1, 2))          # [j, l, point]
    rhs = vcat(vec(cm), zeros(n), view(r, (N+1):length(r)))
    u = C.c .* (C.factors \ (C.r .* rhs))
    cu = permutedims(reshape(view(u, 1:(nl*nr*n)), n, nl, nr), (2, 3, 1))   # [l, point, j]
    z[1:N] .= vec(C.P * reshape(cu, nl, nr * n))
    z[(N+1):end] .= view(u, (nl*nr*n+n+1):length(u))
    return z
end
