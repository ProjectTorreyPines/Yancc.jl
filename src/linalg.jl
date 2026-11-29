# Dense direct solve for the coarsest multigrid level (yancc/_linalg.py,
# DenseLUInverseOperator).

# Ruiz iteration: row and column factors r, c such that the row and column maxima of
# r .* A .* c' are close to one. With several species the entries span many orders of
# magnitude, and an unscaled LU has an error floor that swamps the nearly singular
# directions of the heavy species.
function _ruiz_scale(A::AbstractMatrix; iters::Integer=5)
    n = size(A, 1)
    r, c = ones(n), ones(n)
    for _ in 1:iters
        rmax, cmax = zeros(n), zeros(n)
        @inbounds for j in 1:n, i in 1:n
            v = abs(r[i] * A[i, j] * c[j])
            v > rmax[i] && (rmax[i] = v)
            v > cmax[j] && (cmax[j] = v)
        end
        r .*= ifelse.(rmax .> 0, 1 ./ sqrt.(rmax), 1.0)
        c .*= ifelse.(cmax .> 0, 1 ./ sqrt.(cmax), 1.0)
    end
    return r, c
end

# Hager/Higham estimate (a lower bound) of the 1-norm of a matrix given through its
# action and that of its transpose, in a fixed number of iterations.
function _hager_1norm(apply, apply_transpose, n::Integer; iters::Integer=5)
    x = fill(1 / n, n)
    est = 0.0
    for _ in 1:iters
        y = apply(x)
        est = max(est, sum(abs, y))
        z = apply_transpose([v >= 0 ? 1.0 : -1.0 for v in y])
        x = zeros(n)
        x[argmax(abs.(z))] = 1
    end
    b = [(1 + (i - 1) / max(n - 1, 1)) * (isodd(i) ? 1.0 : -1.0) for i in 1:n]
    return max(est, 2 * sum(abs, apply(b)) / (3n))
end

const REFINE_CONDITION = 5e12

"""
    DenseLUInverse(K; refine=true)

Factorization of the dense matrix `K` after row and column equilibration. `F \\ b`
solves `K x = b`, followed by one step of iterative refinement when `refine` is set
and the estimated condition number is large enough for the rounding error of the solve
to matter. `K` is kept for the refinement.
"""
struct DenseLUInverse
    factors::LU{Float64,Matrix{Float64},Vector{LinearAlgebra.BlasInt}}
    r::Vector{Float64}
    c::Vector{Float64}
    matrix::Matrix{Float64}     # empty unless refining
    condition::Float64          # estimate, NaN if not computed
end

function DenseLUInverse(K::Matrix{Float64}; refine::Bool=true)
    r, c = _ruiz_scale(K)
    F = lu!(r .* K .* c')
    solve(b) = c .* (F \ (r .* b))
    solve_transpose(b) = r .* (F' \ (c .* b))
    refine || return DenseLUInverse(F, r, c, zeros(0, 0), NaN)
    condition = opnorm(K, 1) * _hager_1norm(solve, solve_transpose, size(K, 1))
    # negated comparison so that a non-finite estimate also refines
    return DenseLUInverse(F, r, c, !(condition <= REFINE_CONDITION) ? K : zeros(0, 0), condition)
end

function Base.:\(D::DenseLUInverse, b::AbstractVector)
    x = D.c .* (D.factors \ (D.r .* b))
    if !isempty(D.matrix)
        x .+= D.c .* (D.factors \ (D.r .* (b .- D.matrix * x)))
    end
    return x
end
