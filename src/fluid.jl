# Galerkin correction of the preconditioner on the fluid subspace (yancc/_fluid.py).
#
# At high collisionality the slow modes of the operator are the density, energy and
# parallel flow of each species at every point of the surface. F = P W K⁻¹ R solves for
# them exactly: P maps the amplitudes of these three shapes (and the sources) to a
# distribution function, R takes the corresponding moments, K = R A P is the bordered
# operator projected on this space, and W weights each species by its collisionality.
# A preconditioner M is corrected by composing F + M (I - A F).

# Collisionality at which a species gets half the correction, and how sharply the
# weight switches around it; weights below the minimum are set to zero, since at low
# collisionality the fluid solve has a large norm and slows the iteration.
const FLUID_NUSTAR_CROSSOVER = 20.0
const FLUID_NUSTAR_POWER = 2.0
const FLUID_MIN_WEIGHT = 5e-2
# steps of iterative refinement of the fluid solve
const FLUID_REFINEMENT_STEPS = Ref(1)

"Collisionality `ν* = ν_D R / (v ι)` of each species at its thermal speed."
function thermal_collisionality(op::DKEOperator)
    f = op.field
    return [f.R_major * sum(nuD_ab(sp, b, sp.v_thermal, op.lnlambda) for b in Iterators.flatten((op.species, op.background))) /
            sp.v_thermal / abs(f.iota) for sp in op.species]
end

"Weight of the fluid correction of each species: 0 when collisionless, 1 when collisional."
function fluid_weights(op::DKEOperator)
    r = (thermal_collisionality(op) ./ FLUID_NUSTAR_CROSSOVER) .^ FLUID_NUSTAR_POWER
    w = r ./ (1 .+ r)
    return [v >= FLUID_MIN_WEIGHT ? v : 0.0 for v in w]
end

# Fluid shapes V[x, α, i, s] = (F, (x² - a) F, ξ x F) and moments Psi[x, α, i, s], with
# moment i of shape j equal to δ_ij.
function _fluid_basis(op::DKEOperator{Float64})
    x, xi = op.speedgrid.x, op.pitchgrid.xi
    nx, na, ns = length(x), length(xi), length(op.species)
    wv = (x .^ 2 .* op.speedgrid.wx) .* op.pitchgrid.wxi'
    V = zeros(nx, na, 3, ns)
    Psi = zeros(nx, na, 3, ns)
    for (s, sp) in enumerate(op.species)
        F = sp.(x .* sp.v_thermal)
        a = sum(x .^ 4 .* op.speedgrid.wx .* F) / sum(x .^ 2 .* op.speedgrid.wx .* F)
        psi = zeros(nx, na, 3)
        for k in 1:na, i in 1:nx
            V[i, k, :, s] .= (F[i], (x[i]^2 - a) * F[i], x[i] * F[i] * xi[k])
            psi[i, k, :] .= (1.0, x[i]^2 - a, x[i] * xi[k])
        end
        G = [sum(psi[:, :, i] .* wv .* V[:, :, j, s]) for i in 1:3, j in 1:3]
        Gi = inv(G)
        for i in 1:3, j in 1:3
            Psi[:, :, i, s] .+= Gi[i, j] .* psi[:, :, j] .* wv
        end
    end
    return V, Psi
end

"""
    FluidCorrection(op, border)

Exact solve of the bordered operator projected on the fluid subspace: three amplitudes
per species at every point of the flux surface, plus the sources.
"""
struct FluidCorrection{F}
    dims::NTuple{5,Int}
    V::Array{Float64,4}
    Psi::Array{Float64,4}
    weights::Vector{Float64}
    factors::F                  # of the equilibrated matrix r .* K .* c'
    matrix::SparseMatrixCSC{Float64,Int}   # the equilibrated matrix, for refinement
    r::Vector{Float64}
    c::Vector{Float64}
    nfluid::Int
end

# Ruiz equilibration of a sparse matrix: the species differ by orders of magnitude, and
# without balancing rows and columns the factorization loses the accuracy the
# correction relies on (its output is large and nearly cancels in the residual).
function _ruiz_scale(A::SparseMatrixCSC; iters::Integer=5)
    n = size(A, 1)
    r, c = ones(n), ones(n)
    rows, vals = rowvals(A), nonzeros(A)
    for _ in 1:iters
        rmax, cmax = zeros(n), zeros(n)
        for j in 1:n, k in nzrange(A, j)
            v = abs(r[rows[k]] * vals[k] * c[j])
            v > rmax[rows[k]] && (rmax[rows[k]] = v)
            v > cmax[j] && (cmax[j] = v)
        end
        r .*= ifelse.(rmax .> 0, 1 ./ sqrt.(rmax), 1.0)
        c .*= ifelse.(cmax .> 0, 1 ./ sqrt.(cmax), 1.0)
    end
    return r, c
end

# amplitudes c[i, s, θ, ζ] to a state f[α, θ, ζ, x, s], and the moments back
function _fluid_prolong(V, c::AbstractArray{<:Any,4}, dims)
    na, nt, nz, nx, ns = dims
    f = zeros(dims)
    for s in 1:ns, i in 1:3, x in 1:nx, z in 1:nz, t in 1:nt
        @views f[:, t, z, x, s] .+= V[x, :, i, s] .* c[i, s, t, z]
    end
    return f
end

function _fluid_restrict(Psi, f::AbstractArray{<:Any,5})
    na, nt, nz, nx, ns = size(f)
    c = zeros(3, ns, nt, nz)
    for s in 1:ns, i in 1:3, x in 1:nx, z in 1:nz, t in 1:nt
        @views c[i, s, t, z] += dot(Psi[x, :, i, s], f[:, t, z, x, s])
    end
    return c
end

function FluidCorrection(op::DKEOperator{Float64}, border::DKEBorder=DKEBorder(op); weights=fluid_weights(op))
    dims = state_size(op)
    na, nt, nz, nx, ns = dims
    V, Psi = _fluid_basis(op)
    tr, C, w = op.trajectories, op.collisions, op.weights
    nb = 3ns
    nf = nb * nt * nz
    idx(i, s, t, z) = i + 3 * (s - 1) + nb * (t - 1 + nt * (z - 1))
    # unknowns: fluid amplitudes, their surface averages (for the exchange term), sources
    aux = nf .+ (1:nb)
    src = nf + nb .+ (1:2ns)
    I_, J_, X_ = Int[], Int[], Float64[]
    add(i, j, v) = (v != 0 && (push!(I_, i); push!(J_, j); push!(X_, v)); nothing)

    # terms acting pointwise on the surface, and the surface averaged exchange: the
    # response to each fluid shape held constant on the surface
    local_C = CollisionOperator{Float64}(C.nL, C.weights, C.nus, C.D, C.CE, C.CD, C.GH, C.Txi, C.Txi_inv,
        zeros(0, 0, 0, 0), C.Klocal, C.KGH, C.Kexchange)
    out = zeros(dims)
    for s in 1:ns, i in 1:3
        c = zeros(3, ns, nt, nz)
        c[i, s, :, :] .= 1
        f = _fluid_prolong(V, c, dims)
        fill!(out, 0)
        apply_trajectories!(out, tr, f, (w[1], w[2], 0.0, 0.0))
        apply_collisions!(out, local_C, f, op.surface_weights)
        w[8] != 0 && (out .+= w[8] .* f)
        Kloc = _fluid_restrict(Psi, out)
        for z in 1:nz, t in 1:nt, sp in 1:ns, ip in 1:3
            add(idx(ip, sp, t, z), idx(i, s, t, z), Kloc[ip, sp, t, z])
        end
        if !isempty(C.exchange)
            fill!(out, 0)
            apply_collisions!(out, C, f, op.surface_weights)
            apply_collisions!(out, local_C, -f, op.surface_weights)
            G0 = _fluid_restrict(Psi, out)
            for z in 1:nz, t in 1:nt, sp in 1:ns, ip in 1:3
                add(idx(ip, sp, t, z), aux[i+3*(s-1)], G0[ip, sp, 1, 1])
            end
        end
    end
    for z in 1:nz, t in 1:nt, k in 1:nb
        add(aux[k], k + nb * (t - 1 + nt * (z - 1)), -op.surface_weights[t, z])
    end
    for k in 1:nb
        add(aux[k], aux[k], 1.0)
    end

    # advection along the surface: the moments of the positive and negative parts of
    # the speed multiply the backward and forward difference matrices
    Dt, Dz = _stencil_matrices(tr.Dt), _stencil_matrices(tr.Dz)
    for s in 1:ns, i in 1:3, ip in 1:3
        PV = [Psi[x, a, ip, s] * V[x, a, i, s] for a in 1:na, x in 1:nx]
        for z in 1:nz, t in 1:nt
            row = idx(ip, s, t, z)
            for (wind, D, weight, along_t) in ((tr.wt, Dt, w[3], true), (tr.wz, Dz, w[4], false))
                along_t || nz > 1 || continue
                ap = am = 0.0
                for x in 1:nx, a in 1:na
                    v = wind[a, t, z, x, s]
                    v > 0 ? (ap += PV[a, x] * v) : (am += PV[a, x] * v)
                end
                n = along_t ? nt : nz
                p = along_t ? t : z
                for q in 1:n
                    v = weight * (ap * D[2][p, q] + am * D[1][p, q])
                    add(row, along_t ? idx(i, s, q, z) : idx(i, s, t, q), v)
                end
            end
        end
    end

    # sources and constraints
    for s in 1:ns, j in 1:2
        fsrc = zeros(dims)
        for x in 1:nx
            fsrc[:, :, :, x, s] .= border.sources[x, s, j]
        end
        Bf = _fluid_restrict(Psi, fsrc)
        for z in 1:nz, t in 1:nt, sp in 1:ns, ip in 1:3
            add(idx(ip, sp, t, z), src[2(s-1)+j], Bf[ip, sp, t, z])
        end
        for z in 1:nz, t in 1:nt, i in 1:3
            v = sum(V[x, a, i, s] * border.constraints[a, t, z, x, j] for a in 1:na, x in 1:nx)
            add(src[2(s-1)+j], idx(i, s, t, z), v)
        end
    end
    n = nf + nb + 2ns
    K = sparse(I_, J_, X_, n, n)
    r, c = _ruiz_scale(K)
    Ks = Diagonal(r) * K * Diagonal(c)
    return FluidCorrection(dims, V, Psi, Float64.(weights), lu(Ks), Ks, r, c, nf)
end

"`z = F r` for bordered vectors `[vec(f); sources]`."
function apply_fluid!(z::AbstractVector, F::FluidCorrection, r::AbstractVector)
    na, nt, nz, nx, ns = F.dims
    N = prod(F.dims)
    c = _fluid_restrict(F.Psi, reshape(view(r, 1:N), F.dims))
    rhs = vcat(vec(c), zeros(3ns), view(r, (N+1):length(r)))
    rs = F.r .* rhs
    us = F.factors \ rs
    for _ in 1:FLUID_REFINEMENT_STEPS[]
        us .+= F.factors \ (rs .- F.matrix * us)
    end
    u = F.c .* us
    cu = reshape(u[1:F.nfluid], 3, ns, nt, nz)
    for s in 1:ns
        cu[:, s, :, :] .*= F.weights[s]
    end
    z[1:N] .= vec(_fluid_prolong(F.V, cu, F.dims))
    z[(N+1):end] .= repeat(F.weights; inner=2) .* u[(end-2ns+1):end]
    return z
end
