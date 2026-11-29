# Diagonal and line blocks of the drift kinetic operator, for the smoothers of the
# multigrid preconditioner (the block_diagonal methods of yancc/_trajectories.py and
# yancc/_collisions.py).
#
# Both are those of the terms local on the flux surface. The surface averaged exchange
# correction couples every point to the average, so each of its entries is smaller
# than the local ones by the number of points on the surface, and it is left out.

"Dense matrix of a compressed stencil."
function Base.Matrix(st::RowStencil)
    n = length(st.ptr) - 1
    M = zeros(n, n)
    for i in 1:n, k in st.ptr[i]:(st.ptr[i+1]-1)
        M[i, st.idx[k]] = st.val[k]
    end
    return M
end

_stencil_matrices(D::NTuple{2,RowStencil}) = (Matrix(D[1]), Matrix(D[2]))

# Txi[a, l] Txi_inv[l, a]: weight of Legendre mode l in the pitch diagonal of the
# Rosenbluth potential term
_legendre_diagonal(C::CollisionOperator) = [C.Txi[a, l] * C.Txi_inv[l, a] for a in axes(C.Txi, 1), l in 1:C.nL]

"""
    diagonal(op::DKEOperator)

Diagonal of the operator (without the surface averaged exchange correction), as an
array of the shape of the state.
"""
function diagonal(op::DKEOperator{Float64})
    na, nt, nz, nx, ns = state_size(op)
    tr, C, w = op.trajectories, op.collisions, op.weights
    Da, Dt, Dz = _stencil_matrices(tr.Da), _stencil_matrices(tr.Dt), _stencil_matrices(tr.Dz)
    up(wind, D, i) = wind * (wind > 0 ? D[2][i, i] : D[1][i, i])
    tl = _legendre_diagonal(C)
    d = zeros(na, nt, nz, nx, ns)
    for s in 1:ns, i in 1:nx
        j = i + nx * (s - 1)
        for a in 1:na
            # collisions: the same at every point of the surface
            c = C.Klocal[j, j] - C.weights[1] * C.nus[i, s] / 2 * C.D[a, a]
            for l in 1:C.nL
                c += tl[a, l] * C.KGH[j, j, l]
            end
            for z in 1:nz, t in 1:nt
                v = w[8] + c + w[2] * up(tr.wa[a, t, z, i, s], Da, a) + w[3] * up(tr.wt[a, t, z, i, s], Dt, t)
                nz > 1 && (v += w[4] * up(tr.wz[a, t, z, i, s], Dz, z))
                tr.has_speed && (v += w[1] * tr.wx[a, t, z, i, s] * tr.Dx[i, i])
                d[a, t, z, i, s] = v
            end
        end
    end
    return d
end

"""
    line_blocks(op::DKEOperator, axis; bandwidth=nothing)

Diagonal blocks of the operator that couple the nodes of each grid line along `axis`
(`:a`, `:t`, `:z`, `:x` or `:s`), as an `(n, n, nlines)` array, with the lines numbered
over the other four coordinates in the order of the state. With a `bandwidth`, entries
further from the diagonal are dropped (the pitch blocks are dense through the
Rosenbluth potentials, but dominated by a narrow band).
"""
function line_blocks(op::DKEOperator{Float64}, axis::Symbol; bandwidth=nothing)
    na, nt, nz, nx, ns = state_size(op)
    tr, C, w = op.trajectories, op.collisions, op.weights
    d = diagonal(op)
    tl = _legendre_diagonal(C)
    keep(i, j) = bandwidth === nothing || abs(i - j) <= bandwidth
    if axis == :a
        Da = _stencil_matrices(tr.Da)
        blocks = zeros(na, na, nt * nz * nx * ns)
        Threads.@threads for s in 1:ns
            for i in 1:nx
                j = i + nx * (s - 1)
                # pitch angle scattering and the Rosenbluth potential term
                col = (-C.weights[1] * C.nus[i, s] / 2) .* C.D
                for l in 1:C.nL
                    col .+= C.KGH[j, j, l] .* (view(C.Txi, :, l) * transpose(view(C.Txi_inv, l, :)))
                end
                for z in 1:nz, t in 1:nt
                    b = view(blocks, :, :, t + nt * (z - 1 + nz * (i - 1 + nx * (s - 1))))
                    b .= w[2] .* _upwind_rows(view(tr.wa, :, t, z, i, s), Da) .+ col
                    for q in 1:na, p in 1:na
                        keep(p, q) || (b[p, q] = 0)
                    end
                    for a in 1:na
                        b[a, a] = d[a, t, z, i, s]
                    end
                end
            end
        end
    elseif axis == :t || axis == :z
        along_t = axis == :t
        D = _stencil_matrices(along_t ? tr.Dt : tr.Dz)
        wind, weight = along_t ? (tr.wt, w[3]) : (tr.wz, w[4])
        n, nother = along_t ? (nt, nz) : (nz, nt)
        blocks = zeros(n, n, na * nother * nx * ns)
        for s in 1:ns, i in 1:nx, o in 1:nother, a in 1:na
            b = view(blocks, :, :, a + na * (o - 1 + nother * (i - 1 + nx * (s - 1))))
            line = along_t ? view(wind, a, :, o, i, s) : view(wind, a, o, :, i, s)
            (along_t || nz > 1) && (b .= weight .* _upwind_rows(line, D))
            for q in 1:n, p in 1:n
                keep(p, q) || (b[p, q] = 0)
            end
            for p in 1:n
                b[p, p] = along_t ? d[a, p, o, i, s] : d[a, o, p, i, s]
            end
        end
    elseif axis == :x
        blocks = zeros(nx, nx, na * nt * nz * ns)
        for s in 1:ns
            r = (1:nx) .+ nx * (s - 1)
            for a in 1:na
                col = C.Klocal[r, r]
                for l in 1:C.nL
                    col .+= tl[a, l] .* view(C.KGH, r, r, l)
                end
                for z in 1:nz, t in 1:nt
                    b = view(blocks, :, :, a + na * (t - 1 + nt * (z - 1 + nz * (s - 1))))
                    b .= col
                    tr.has_speed && (b .+= w[1] .* view(tr.wx, a, t, z, :, s) .* tr.Dx)
                    for i in 1:nx
                        b[i, i] = d[a, t, z, i, s]
                    end
                end
            end
        end
    elseif axis == :s
        blocks = zeros(ns, ns, na * nt * nz * nx)
        for i in 1:nx
            r = i .+ nx .* (0:(ns-1))
            for a in 1:na
                col = C.Klocal[r, r]
                for l in 1:C.nL
                    col .+= tl[a, l] .* view(C.KGH, r, r, l)
                end
                for z in 1:nz, t in 1:nt
                    b = view(blocks, :, :, a + na * (t - 1 + nt * (z - 1 + nz * (i - 1))))
                    b .= col
                    for s in 1:ns
                        b[s, s] = d[a, t, z, i, s]
                    end
                end
            end
        end
    else
        throw(ArgumentError("axis must be :a, :t, :z, :x or :s"))
    end
    return blocks
end
