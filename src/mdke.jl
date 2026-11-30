# Monoenergetic drift kinetic equation (yancc/_trajectories.py, MDKE classes): one
# species at one speed, pitch angle scattering only, incompressible E×B drift as in
# DKES. The state is f[α, θ, ζ].
#
#   dθ/dt = ξ B^θ/B + Ê B_ζ/(⟨B²⟩ √g)
#   dζ/dt = ξ B^ζ/B - Ê B_θ/(⟨B²⟩ √g)
#   dα/dt = -sinα b·∇B/(2B)
#   C f   = -ν̂/2 (∂²f/∂α² + cot α ∂f/∂α)
#
# with Ê = E_ρ/v and ν̂ = ν/v.

"""
    MDKEOperator(field, pitchgrid, erhohat, nuhat; p1="4d", p2=4, gauge=true)

Monoenergetic drift kinetic operator for the electric field `erhohat = E_ρ/v` [V s/m]
and collisionality `nuhat = ν/v` [1/m]. With `gauge = true` the equation at one node,
`(α, θ, ζ) = (nalpha÷2 + 1, 1, 1)`, is replaced by `f = 0` there, which removes the
constant null vector.
"""
struct MDKEOperator
    field::Field
    pitchgrid::UniformPitchAngleGrid
    erhohat::Float64
    nuhat::Float64
    p1::String
    p2::Int
    gauge::Bool
    wa::Array{Float64,3}
    wt::Array{Float64,3}
    wz::Array{Float64,3}
    Da::NTuple{2,Matrix{Float64}}   # (forward, backward) difference matrices
    Dt::NTuple{2,Matrix{Float64}}
    Dz::NTuple{2,Matrix{Float64}}
    Sa::NTuple{2,RowStencil}
    St::NTuple{2,RowStencil}
    Sz::NTuple{2,RowStencil}
    D::Matrix{Float64}              # pitch angle scattering, (nalpha, nalpha)
    gauge_scale::Float64
end

function MDKEOperator(field::Field, pitchgrid::UniformPitchAngleGrid, erhohat::Real, nuhat::Real;
    p1::AbstractString=DEFAULT_P1, p2::Integer=DEFAULT_P2, gauge::Bool=true)

    na, nt, nz = pitchgrid.nalpha, field.ntheta, field.nzeta
    half = max(length(fd_coefficients_1(p1)) ÷ 2, length(FD_COEFFS_2[p2]) ÷ 2)
    @assert na > half "nalpha must exceed $half for stencils $p1, $p2"
    @assert nt > half "ntheta must exceed $half for stencils $p1, $p2"
    @assert nz == 1 || nz > half "nzeta must be 1 or exceed $half for stencils $p1, $p2"

    wa, wt, wz = (zeros(na, nt, nz) for _ in 1:3)
    B = field.Bmag
    for z in 1:nz, t in 1:nt, a in 1:na
        xi = pitchgrid.xi[a]
        exb = erhohat / (field.B2mag_fsa * field.sqrtg[t, z])
        wt[a, t, z] = field.B_sup_t[t, z] / B[t, z] * xi + field.B_sub_z[t, z] * exb
        wz[a, t, z] = field.B_sup_z[t, z] / B[t, z] * xi - field.B_sub_t[t, z] * exb
        wa[a, t, z] = -field.bdotgradB[t, z] / (2 * B[t, z]) * sqrt(1 - xi^2)
    end

    ha, ht, hz = π / na, 2π / nt, 2π / nz / field.NFP
    Da = (fdfwd_matrix(p1, na, ha, :symmetric), fdbwd_matrix(p1, na, ha, :symmetric))
    Dt = (fdfwd_matrix(p1, nt, ht, :periodic), fdbwd_matrix(p1, nt, ht, :periodic))
    Dz = nz > 1 ? (fdfwd_matrix(p1, nz, hz, :periodic), fdbwd_matrix(p1, nz, hz, :periodic)) : (zeros(1, 1), zeros(1, 1))

    D = mdke_pitch_scattering_matrix(pitchgrid, nuhat, p2)
    mean_abs(w) = sum(abs, w) / length(w)
    gauge_scale = mean_abs(wa) / ha + mean_abs(wt) / ht + mean_abs(wz) / hz + nuhat / ha^2
    return MDKEOperator(field, pitchgrid, erhohat, nuhat, p1, p2, gauge, wa, wt, wz, Da, Dt, Dz,
        RowStencil.(Da), RowStencil.(Dt), RowStencil.(Dz), D, gauge_scale)
end

"""
    mdke_pitch_scattering_matrix(pitchgrid, nuhat, p2)

`-ν̂/2 (∂²/∂α² + cot α ∂/∂α)` on the pitch angle grid, with row sums set to zero so
that isotropic functions are annihilated exactly.
"""
function mdke_pitch_scattering_matrix(pitchgrid::UniformPitchAngleGrid, nuhat::Real, p2::Integer)
    na = pitchgrid.nalpha
    h = π / na
    D1 = fdfwd_matrix(string(p2, "z"), na, h, :symmetric)
    D2 = fd2_matrix(p2, na, h, :symmetric)
    cot = [-xi / sqrt(1 - xi^2) for xi in pitchgrid.xi]
    D = -(nuhat / 2) .* (cot .* D1 .+ D2)
    return D - Diagonal(vec(sum(D; dims=2)))
end

state_size(op::MDKEOperator) = (op.pitchgrid.nalpha, op.field.ntheta, op.field.nzeta)

"Linear index of the node whose equation is replaced by the gauge condition."
gauge_index(op::MDKEOperator) = op.pitchgrid.nalpha ÷ 2 + 1

# weights scale the (α, θ, ζ) advection and the scattering; used by the tests
function _apply_terms!(out::AbstractArray{<:Any,3}, op::MDKEOperator, f::AbstractArray{<:Any,3}, weights)
    na, nt, nz = state_size(op)
    fill!(out, 0)
    f5, o5 = reshape(f, na, nt, nz, 1, 1), reshape(out, na, nt, nz, 1, 1)
    r5(w) = reshape(w, na, nt, nz, 1, 1)
    _advect!(o5, f5, r5(op.wa), op.Sa, 1, weights[1])
    _advect!(o5, f5, r5(op.wt), op.St, 2, weights[2])
    nz > 1 && _advect!(o5, f5, r5(op.wz), op.Sz, 3, weights[3])
    if weights[4] != 0
        # D annihilates constants; removing the pitch mean first keeps the rounding
        # error proportional to the anisotropic part of f
        F = reshape(f, na, nt * nz)
        O = reshape(out, na, nt * nz)
        mul!(O, op.D, F .- sum(F; dims=1) ./ na, weights[4], true)
    end
    return out
end

"""
    apply!(out, op::MDKEOperator, f)

`out = A f` for the state `f[α, θ, ζ]`.
"""
function apply!(out::AbstractArray{<:Any,3}, op::MDKEOperator, f::AbstractArray{<:Any,3})
    _apply_terms!(out, op, f, (1, 1, 1, 1))
    if op.gauge
        g = gauge_index(op)
        out[g] = op.gauge_scale * f[g]
    end
    return out
end

apply!(out::AbstractVector, op::MDKEOperator, f::AbstractVector) =
    (apply!(reshape(out, state_size(op)), op, reshape(f, state_size(op))); out)

# upwinded advection matrix along one line: rows with w > 0 use the backward stencil
_upwind_rows(w::AbstractVector, D::NTuple{2,Matrix{Float64}}) = ifelse.(w .> 0, w, 0.0) .* D[2] .+ ifelse.(w .> 0, 0.0, w) .* D[1]

"""
    diagonal(op::MDKEOperator)

Diagonal of the operator, as an array of the shape of the state.
"""
function diagonal(op::MDKEOperator)
    na, nt, nz = state_size(op)
    d = zeros(na, nt, nz)
    dg(D) = (diag(D[1]), diag(D[2]))
    da, dt, dz = dg(op.Da), dg(op.Dt), dg(op.Dz)
    up(w, d, i) = w * (w > 0 ? d[2][i] : d[1][i])
    for z in 1:nz, t in 1:nt, a in 1:na
        d[a, t, z] = up(op.wa[a, t, z], da, a) + up(op.wt[a, t, z], dt, t) + up(op.wz[a, t, z], dz, z) + op.D[a, a]
    end
    op.gauge && (d[gauge_index(op)] = op.gauge_scale)
    return d
end

"""
    line_blocks(op::MDKEOperator, axis)

Diagonal blocks of the operator that couple the nodes of each grid line along `axis`
(`:a`, `:t` or `:z`), as an `(n, n, nlines)` array. The lines are numbered over the two
other coordinates, in the order of the state with the first one fastest.
"""
function line_blocks(op::MDKEOperator, axis::Symbol)
    na, nt, nz = state_size(op)
    d = diagonal(op)
    g = CartesianIndices(d)[gauge_index(op)]
    if axis == :a
        blocks = zeros(na, na, nt * nz)
        for z in 1:nz, t in 1:nt
            b = view(blocks, :, :, t + nt * (z - 1))
            b .= _upwind_rows(view(op.wa, :, t, z), op.Da) .+ op.D
            for a in 1:na
                b[a, a] = d[a, t, z]
            end
            op.gauge && (t, z) == (g[2], g[3]) && (b[g[1], :] .= 0; b[g[1], g[1]] = op.gauge_scale)
        end
    elseif axis == :t
        blocks = zeros(nt, nt, na * nz)
        for z in 1:nz, a in 1:na
            b = view(blocks, :, :, a + na * (z - 1))
            b .= _upwind_rows(view(op.wt, a, :, z), op.Dt)
            for t in 1:nt
                b[t, t] = d[a, t, z]
            end
            op.gauge && (a, z) == (g[1], g[3]) && (b[g[2], :] .= 0; b[g[2], g[2]] = op.gauge_scale)
        end
    elseif axis == :z
        blocks = zeros(nz, nz, na * nt)
        for t in 1:nt, a in 1:na
            b = view(blocks, :, :, a + na * (t - 1))
            b .= _upwind_rows(view(op.wz, a, t, :), op.Dz)
            for z in 1:nz
                b[z, z] = d[a, t, z]
            end
            op.gauge && (a, t) == (g[1], g[2]) && (b[g[3], :] .= 0; b[g[3], g[3]] = op.gauge_scale)
        end
    else
        throw(ArgumentError("axis must be :a, :t or :z"))
    end
    return blocks
end

"""
    mdke_rhs(field, pitchgrid)

The three drives of the monoenergetic equation, `rhs[α, θ, ζ, j]`: the radial magnetic
drift (`j = 1, 2`, identical) and the parallel streaming `ξ B` (`j = 3`).
"""
function mdke_rhs(field::Field, pitchgrid::UniformPitchAngleGrid)
    na, nt, nz = pitchgrid.nalpha, field.ntheta, field.nzeta
    rhs = zeros(na, nt, nz, 3)
    for z in 1:nz, t in 1:nt, a in 1:na
        xi = pitchgrid.xi[a]
        s1 = (1 + xi^2) / (2 * field.Bmag[t, z]^3) * field.BxgradrhodotgradB[t, z]
        rhs[a, t, z, 1] = s1
        rhs[a, t, z, 2] = s1
        rhs[a, t, z, 3] = xi * field.Bmag[t, z]
    end
    return rhs
end

"""
    MDKESolution

Solution of the monoenergetic equation: `f[α, θ, ζ, j]` for the three drives
`rhs[α, θ, ζ, j]`. `iterations` and `residual` hold one entry per linear solve
(drives 1 and 3; drive 2 equals drive 1).
"""
struct MDKESolution
    f::Array{Float64,4}
    rhs::Array{Float64,4}
    field::Field
    pitchgrid::UniformPitchAngleGrid
    erhohat::Float64
    nuhat::Float64
    iterations::Vector{Int}
    residual::Vector{Float64}
end

"""
    monoenergetic_coefficients(sol; dkes=false)

The 3×3 matrix of monoenergetic transport coefficients `D[i, j] = ∫dξ ⟨s_i f_j⟩`.
With `dkes = true` it is scaled to the normalization of DKES, in which `D[1,1]`,
`D[1,3]`, `D[3,1]` and `D[3,3]` are the usual D11, D13, D31 and D33.
"""
function monoenergetic_coefficients(sol::MDKESolution; dkes::Bool=false)
    field = sol.field
    na, nt, nz = sol.pitchgrid.nalpha, field.ntheta, field.nzeta
    weight = field.sqrtg ./ sum(field.sqrtg)
    D = zeros(3, 3)
    for j in 1:3, i in 1:3, z in 1:nz, t in 1:nt, a in 1:na
        D[i, j] += sol.pitchgrid.wxi[a] * weight[t, z] * sol.rhs[a, t, z, i] * sol.f[a, t, z, j]
    end
    dkes || return D
    a = field.a_minor
    sa = sign(field.Psi) * a
    B0 = field.B0
    return D .* [a^2 sa sa/B0; sa sa sa/B0; sa/B0 sa/B0 1/B0^2]
end

"Dense matrix of the monoenergetic operator, built column by column."
function dense_matrix(op::MDKEOperator)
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

"""
    solve_mdke_reference(field, pitchgrid, erhohat, nuhat; p1="4d", p2=4)

Solve the monoenergetic equation by dense LU. For verification and small problems.
"""
function solve_mdke_reference(field::Field, pitchgrid::UniformPitchAngleGrid, erhohat::Real, nuhat::Real; kw...)
    op = MDKEOperator(field, pitchgrid, erhohat, nuhat; gauge=true, kw...)
    rhs = mdke_rhs(field, pitchgrid)
    F = lu(dense_matrix(op))
    n = prod(state_size(op))
    f = zeros(size(rhs))
    f1 = F \ vec(view(rhs, :, :, :, 1))
    f[:, :, :, 1] .= reshape(f1, state_size(op))
    f[:, :, :, 2] .= reshape(f1, state_size(op))
    f[:, :, :, 3] .= reshape(F \ vec(view(rhs, :, :, :, 3)), state_size(op))
    return MDKESolution(f, rhs, field, pitchgrid, erhohat, nuhat, [0, 0], [0.0, 0.0])
end
