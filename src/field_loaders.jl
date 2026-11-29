# Fields from equilibrium files (yancc/field.py: from_vmec, from_booz_xform,
# from_ipp_bc).
#
# The angles of every field are right handed, with ζ increasing counter-clockwise seen
# from above. The orientation of the angles in a file is found from the geometry of the
# surface, and the poloidal angle is reversed where needed: θ = -θ_file. The field
# itself is never changed.
#
# The NetCDF formats need the NCDatasets package to be loaded.

const MU_0 = 1.25663706127e-6

# C1 cubic interpolation of the rows of F, given at the nodes x, to the point xq, with
# node slopes from the mean of the adjacent difference quotients (interpax "cubic").
# Outside the nodes the end polynomial is continued.
function _cubic_interp(xq::Real, x::AbstractVector, F::AbstractVecOrMat)
    n = length(x)
    slope(i) = (selectdim(F, 1, i + 1) .- selectdim(F, 1, i)) ./ (x[i+1] - x[i])
    deriv(i) = i == 1 ? slope(1) : i == n ? slope(n - 1) : (slope(i - 1) .+ slope(i)) ./ 2
    i = clamp(searchsortedlast(x, xq), 1, n - 1)
    dx = x[i+1] - x[i]
    t = (xq - x[i]) / dx
    f0, f1 = selectdim(F, 1, i), selectdim(F, 1, i + 1)
    d0, d1 = deriv(i) .* dx, deriv(i + 1) .* dx
    out = @. f0 + d0 * t + (-3 * f0 + 3 * f1 - 2 * d0 - d1) * t^2 + (2 * f0 - 2 * f1 + d0 + d1) * t^3
    return F isa AbstractVector ? out[] : out
end

# sum over modes of xc cos(mθ - nζ) + xs sin(mθ - nζ) on a (θ, ζ) grid, or its
# derivative with respect to θ (dt = 1) or ζ (dz = 1)
function _fourier_eval(theta::AbstractVector, zeta::AbstractVector, xc, xs, m::AbstractVector, n::AbstractVector;
    dt::Int=0, dz::Int=0)
    out = zeros(length(theta), length(zeta))
    c(k) = xc isa Number ? Float64(xc) : xc[k]
    s(k) = xs isa Number ? Float64(xs) : xs[k]
    for k in eachindex(m)
        ck, sk = c(k) * m[k]^dt * n[k]^dz, s(k) * m[k]^dt * n[k]^dz
        ck == 0 && sk == 0 && continue
        for (j, z) in enumerate(zeta), (i, t) in enumerate(theta)
            arg = m[k] * t - n[k] * z + (dt - dz) * π / 2
            out[i, j] += ck * cos(arg) + sk * sin(arg)
        end
    end
    return out
end

# Orientation of (ρ, θ, ζ) on a surface: +1 if right handed. e_θ × e_ζ is normal to the
# surface and points outward exactly when the coordinates are right handed, and the
# flux of the position vector through the outward normal is positive.
function _handedness(R, R_t, R_z, Z, Z_t, Z_z, phi_t, phi_z)
    normal_R = @. R * phi_t * Z_z - Z_t * R * phi_z
    normal_Z = @. R_t * R * phi_z - R * phi_t * R_z
    return sign(sum(R .* normal_R .+ Z .* normal_Z))
end

_angle_grids(ntheta, nzeta, nfp) = ([2π * i / ntheta for i in 0:(ntheta-1)], [2π / nfp * j / nzeta for j in 0:(nzeta-1)])

# Field from Boozer spectra in the angles of the source: |B| = Σ b cos(mθ - nζ), the
# surface R, Z, and the cylindrical angle φ = ζ + Σ dphi sin(mθ - nζ). I and G are
# the covariant poloidal and toroidal components of B in the source angles.
function _boozer_field(rho, nfp, ntheta, nzeta, b_mnc, r_mnc, z_mns, dphi_mns, xm, xn, I, G, iota, Psi, a_minor, R_major, B0)
    theta, zeta = _angle_grids(ntheta, nzeta, nfp)
    ev(xc, xs; kw...) = _fourier_eval(theta, zeta, xc, xs, xm, xn; kw...)
    h = _handedness(ev(r_mnc, 0), ev(r_mnc, 0; dt=1), ev(r_mnc, 0; dz=1), ev(0, z_mns), ev(0, z_mns; dt=1),
        ev(0, z_mns; dz=1), ev(0, dphi_mns; dt=1), 1 .+ ev(0, dphi_mns; dz=1))
    t = h > 0 ? theta : 2π .- theta
    Bmag = _fourier_eval(t, zeta, b_mnc, 0, xm, xn)
    dBdt = h .* _fourier_eval(t, zeta, b_mnc, 0, xm, xn; dt=1)
    dBdz = _fourier_eval(t, zeta, b_mnc, 0, xm, xn; dz=1)
    # reversing θ reverses the poloidal covariant component and the rotational transform
    I, iota = h * I, h * iota
    # in right handed coordinates the toroidal flux has the sign of B^ζ
    Psi = sign(G + iota * I) * abs(Psi)
    return field_from_boozer(rho, Bmag, I, G, iota, Psi; a_minor, R_major, NFP=Int(nfp), dBdt, dBdz, B0)
end

# reader of NetCDF variables, set by the NCDatasets extension: (path, names) -> Dict of
# the variables present, with the dimensions in the order of the file
const NETCDF_READER = Ref{Any}(nothing)

function _read_netcdf(path::AbstractString, names)
    NETCDF_READER[] === nothing && error("reading $path needs the NCDatasets package: run `using NCDatasets` first")
    return NETCDF_READER[](path, names)
end

const VMEC_VARIABLES = ["ns", "nfp", "bmns", "Aminor_p", "Rmajor_p", "gmnc", "bmnc", "bsupumnc", "bsupvmnc", "bsubumnc",
    "bsubvmnc", "rmnc", "zmns", "iotaf", "phi", "xm", "xn", "xm_nyq", "xn_nyq"]

"""
    field_from_vmec(wout, rho, ntheta, nzeta)

Field on the surface `rho = sqrt(s)` of a VMEC equilibrium, from its `wout` NetCDF file
(needs `using NCDatasets`). ζ is the VMEC toroidal angle, the cylindrical angle. VMEC
angles are usually left handed, in which case θ = -θ_VMEC. Stellarator symmetric
equilibria only.
"""
field_from_vmec(wout::AbstractString, rho::Real, ntheta::Integer, nzeta::Integer) =
    field_from_vmec(_read_netcdf(wout, VMEC_VARIABLES), rho, ntheta, nzeta)

# `d` holds the variables of the file, radial index first
function field_from_vmec(d::AbstractDict, rho::Real, ntheta::Integer, nzeta::Integer)
    haskey(d, "bmns") && error("VMEC equilibria without stellarator symmetry are not supported")
    s = rho^2
    ns, nfp = Int(d["ns"][]), Int(d["nfp"][])
    s_full = collect(range(0, 1; length=ns))
    s_half = s_full[1:(end-1)] .+ 1 / (ns - 1) / 2
    half(k) = _cubic_interp(s, s_half, d[k][2:end, :])
    g, b = half("gmnc"), half("bmnc")
    bsupu, bsupv, bsubu, bsubv = half("bsupumnc"), half("bsupvmnc"), half("bsubumnc"), half("bsubvmnc")
    iota = _cubic_interp(s, s_full, vec(d["iotaf"]))
    r_mnc, z_mns = _cubic_interp(s, s_full, d["rmnc"]), _cubic_interp(s, s_full, d["zmns"])
    phi = d["phi"][end]
    theta, zeta = _angle_grids(ntheta, nzeta, nfp)
    xm, xn = vec(d["xm"]), vec(d["xn"])
    geo(xc, xs; kw...) = _fourier_eval(theta, zeta, xc, xs, xm, xn; kw...)
    h = _handedness(geo(r_mnc, 0), geo(r_mnc, 0; dt=1), geo(r_mnc, 0; dz=1), geo(0, z_mns), geo(0, z_mns; dt=1),
        geo(0, z_mns; dz=1), zeros(ntheta, nzeta), 1.0)
    t = h > 0 ? theta : 2π .- theta
    xmn, xnn = vec(d["xm_nyq"]), vec(d["xn_nyq"])
    ev(xc; kw...) = _fourier_eval(t, zeta, xc, 0, xmn, xnn; kw...)
    # reversing θ reverses the Jacobian, the poloidal components of B and iota
    sqrtg = h .* ev(g)
    B_sup_z = ev(bsupv)
    phi = sign(sum(sqrtg .* B_sup_z)) * abs(phi)
    return Field(rho, h .* ev(bsupu), B_sup_z, h .* ev(bsubu), ev(bsubv), ev(b), sqrtg .* (2 * rho); Psi=phi, iota=h * iota,
        R_major=Float64(d["Rmajor_p"][]), a_minor=Float64(d["Aminor_p"][]), NFP=nfp, dBdt=h .* ev(b; dt=1), dBdz=ev(b; dz=1),
        B0=maximum(abs, b))
end

const BOOZ_XFORM_VARIABLES = ["lasym__logical__", "ns_b", "nfp_b", "aspect_b", "bmnc_b", "gmn_b", "rmnc_b", "zmns_b", "pmns_b",
    "iota_b", "buco_b", "bvco_b", "jlist", "phi_b", "ixm_b", "ixn_b"]

"""
    field_from_booz_xform(file, rho, ntheta, nzeta; cutoff=0)

Field in Boozer coordinates on the surface `rho = sqrt(s)`, from a BOOZ_XFORM NetCDF
file (needs `using NCDatasets`). Modes with `|b_mn| < cutoff * max|b_mn|` are dropped.
When the Boozer angles of the file are left handed, θ = -θ_file. Stellarator symmetric
equilibria only.
"""
field_from_booz_xform(file::AbstractString, rho::Real, ntheta::Integer, nzeta::Integer; kw...) =
    field_from_booz_xform(_read_netcdf(file, BOOZ_XFORM_VARIABLES), rho, ntheta, nzeta; kw...)

function field_from_booz_xform(d::AbstractDict, rho::Real, ntheta::Integer, nzeta::Integer; cutoff::Real=0.0)
    Bool(d["lasym__logical__"][] != 0) && error("BOOZ_XFORM files without stellarator symmetry are not supported")
    s = rho^2
    ns, nfp = Int(d["ns_b"][]), Int(d["nfp_b"][])
    s_full = collect(range(0, 1; length=ns))
    hs = 1 / (ns - 1)
    s_half = s_full[1:(end-1)] .+ hs / 2
    aspect = Float64(d["aspect_b"][])
    Psi = d["phi_b"][end]
    # the major radius from the volume, to match the VMEC definition
    V = abs(sum(d["gmn_b"][:, 1]) * Psi / (2π) * hs) * 4π^2
    R0 = (V * aspect^2 / (2π^2))^(1 / 3)
    # jlist holds the (one based, offset by one) half grid surfaces that were transformed
    s_j = s_half[Int.(vec(d["jlist"])).-1]
    b_mnc = _cubic_interp(s, s_j, d["bmnc_b"])
    r_mnc, z_mns, p_mns = _cubic_interp(s, s_j, d["rmnc_b"]), _cubic_interp(s, s_j, d["zmns_b"]), _cubic_interp(s, s_j, d["pmns_b"])
    # profiles are on the half grid, with an extra zero in front
    prof(k) = _cubic_interp(s, s_half, vec(d[k])[2:end])
    B0 = maximum(abs, b_mnc)
    return _boozer_field(rho, nfp, ntheta, nzeta, b_mnc .* (abs.(b_mnc) .> cutoff * B0), r_mnc, z_mns, p_mns,
        vec(d["ixm_b"]), vec(d["ixn_b"]), prof("buco_b"), prof("bvco_b"), prof("iota_b"), Psi, R0 / aspect, R0, B0)
end

"Read an IPP `.bc` Boozer file: global parameters and the spectra of every surface."
function read_bc(path::AbstractString)
    lines = [l for l in readlines(path) if !startswith(l, "CC")]
    startswith(strip(lines[1]), "m0b") || error("$path: cannot find the global parameters of the bc file")
    g = parse.(Float64, split(lines[2]))
    M, N, ns, nfp = Int.(g[1:4])
    Psi, a, R = g[5], g[6], g[7]
    avol, Rvol = length(g) > 7 ? (g[8], g[9]) : (a, R)
    starts = [i for i in 3:length(lines) if startswith(replace(lines[i], " " => ""), "siota")]
    length(starts) == ns || error("$path: found $(length(starts)) surfaces, expected $ns")
    push!(starts, length(lines) + 1)
    s, iota, G, I = (zeros(ns) for _ in 1:4)
    m = collect(0:M)
    n = vcat(0:N, -N:-1) .* nfp
    col(nn) = nn >= 0 ? nn + 1 : 2N + 2 + nn       # column of toroidal mode number nn (in units of nfp)
    Bmn, Rmn, Zmn, numn = (zeros(ns, M + 1, 2N + 1) for _ in 1:4)
    for k in 1:ns
        v = parse.(Float64, split(lines[starts[k]+2]))
        s[k], iota[k], G[k], I[k] = v[1], v[2], v[3], v[4]
        for i in (starts[k]+4):(starts[k+1]-1)
            isempty(strip(lines[i])) && continue
            w = parse.(Float64, split(lines[i]))
            mm, nn = Int(w[1]) + 1, col(Int(w[2]))
            Rmn[k, mm, nn], Zmn[k, mm, nn], numn[k, mm, nn], Bmn[k, mm, nn] = w[3], w[4], w[5], w[6]
        end
    end
    p = sortperm(s)
    return (; M, N, ns, nfp, Psi, a, R, avol, Rvol, s=s[p], iota=iota[p], I=I[p] .* (MU_0 / 2π), G=G[p] .* (MU_0 / 2π * nfp), m, n,
        Bmn=Bmn[p, :, :], Rmn=Rmn[p, :, :], Zmn=Zmn[p, :, :], numn=numn[p, :, :])
end

"""
    field_from_bc(path, rho, ntheta, nzeta; cutoff=0)

Field in Boozer coordinates on the surface `rho = sqrt(s)`, from an IPP `.bc` file.
Modes with `|b_mn| < cutoff * max|b_mn|` are dropped. When the Boozer angles of the
file are left handed, θ = -θ_file.
"""
function field_from_bc(path::AbstractString, rho::Real, ntheta::Integer, nzeta::Integer; cutoff::Real=0.0)
    d = read_bc(path)
    s = rho^2
    flat(A) = vec(permutedims(_cubic_interp(s, d.s, reshape(A, d.ns, :)) |> x -> reshape(x, d.M + 1, 2 * d.N + 1)))
    b_mnc, r_mnc, z_mns, nu_mns = flat(d.Bmn), flat(d.Rmn), flat(d.Zmn), flat(d.numn)
    xm = repeat(d.m; inner=2 * d.N + 1)
    xn = repeat(d.n; outer=d.M + 1)
    B0 = maximum(abs, b_mnc)
    # In the angles of the file B_θ = -I and B_ζ = -G, and ν = (φ_B - φ) nfp / 2π with
    # φ the cylindrical angle.
    return _boozer_field(rho, d.nfp, ntheta, nzeta, b_mnc .* (abs.(b_mnc) .> cutoff * B0), r_mnc, z_mns, (-2π / d.nfp) .* nu_mns,
        xm, xn, -_cubic_interp(s, d.s, d.I), -_cubic_interp(s, d.s, d.G), _cubic_interp(s, d.s, d.iota), d.Psi, d.avol, d.Rvol, B0)
end
