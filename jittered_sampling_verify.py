"""Check periodic timing-skew formulas and the continuous LP threshold."""

from fractions import Fraction
from math import comb

import numpy as np


def analytic_norm(omega, delta):
    """Continuous L2 operator norm, with the nominal sample period T=1."""
    if omega <= np.pi / 2:
        return 2 * np.sin(omega * delta / 2)
    b = np.pi * delta
    u, v = np.cos(b / 2), np.sin(b / 2)
    t, s = omega * delta, b - omega * delta
    z = np.cos((t - s) / 2)
    # Equivalent to 1 + u*u - 2*u*z, without cancellation near delta=0.
    radicand = (1 - u) ** 2 + 2 * u * (1 - z)
    return np.sqrt(2 * (1 - u * z + v * np.sqrt(radicand)))


def direct_metrics(omega, delta, n):
    """Direct sampling, DFT projection, and SVD without pairing frequencies."""
    k = 2 * np.pi * np.fft.fftfreq(n)
    active = np.abs(k) < omega  # omit boundary-only modes of the L2 model
    k = k[active]
    j = np.arange(n)
    eps = np.where(j % 2 == 0, delta, -delta)
    basis = np.exp(1j * j[:, None] * k)
    diff = basis * np.expm1(1j * eps[:, None] * k) / np.sqrt(n)
    full_error = np.fft.fft(diff, axis=0, norm="ortho")
    # Nominal sinc synthesis retains every Nyquist-zone output bin; only the
    # additional ideal low-pass projection restricts rows to the input band.
    projected = full_error[active, :]
    sampled = basis * np.exp(1j * eps[:, None] * k) / np.sqrt(n)
    sample_singular_values = np.linalg.svd(sampled, compute_uv=False)
    full_norm = np.linalg.svd(full_error, compute_uv=False)[0]
    projected_norm = np.linalg.svd(projected, compute_uv=False)[0]

    # Compare each isolated input tone against its direct sampled DFT output.
    full_cols = np.linalg.norm(full_error, axis=0)
    lp_cols = np.linalg.norm(projected, axis=0)
    main = 2 * np.sin(k * delta / 2) ** 2
    image_in_band = active[(np.flatnonzero(active) + n // 2) % n]
    np.testing.assert_allclose(full_cols, 2 * np.abs(np.sin(k * delta / 2)),
                               atol=2e-12, rtol=0)
    np.testing.assert_allclose(lp_cols, np.hypot(main, image_in_band * np.sin(k * delta)),
                               atol=2e-12, rtol=0)
    factor = np.sqrt(1 + np.sin(np.pi * delta / 2))
    assert full_cols.max() - 2e-12 <= full_norm <= factor * full_cols.max() + 2e-12
    assert lp_cols.max() - 2e-12 <= projected_norm <= factor * lp_cols.max() + 2e-12
    return (full_norm, projected_norm,
            sample_singular_values[-1] ** 2, sample_singular_values[0] ** 2)


def periodic_jitter_matrix(omega, offsets, n):
    """Finite periodic-record error matrix for q-periodic sample offsets."""
    q = len(offsets)
    if n % q:
        raise ValueError("record length must be divisible by jitter period")
    k = 2 * np.pi * np.fft.fftfreq(n)
    active = np.abs(k) < omega
    k = k[active]
    j = np.arange(n)
    eps = np.asarray(offsets, dtype=float)[j % q]
    basis = np.exp(1j * j[:, None] * k) / np.sqrt(n)
    actual = basis * np.exp(1j * eps[:, None] * k)
    output = np.fft.fft(actual, axis=0, norm="ortho")
    error = output[:, :]
    # Remove the ideal uniform-grid embedding (rows in the Nyquist DFT grid).
    for col, idx in enumerate(np.flatnonzero(active)):
        error[idx, col] -= 1.0
    return error


def periodic_block_formula(omega, offsets, n):
    """Build the theorem's residue-class matrix formula independently."""
    q = len(offsets)
    if n % q:
        raise ValueError("record length must be divisible by jitter period")
    freq = 2 * np.pi * np.fft.fftfreq(n)
    active_idx = np.flatnonzero(np.abs(freq) < omega)
    eps = np.asarray(offsets, dtype=float)
    out = np.zeros((n, len(active_idx)), dtype=complex)
    for col, kidx in enumerate(active_idx):
        k = int(kidx)
        for ridx in range(n):
            r = int(ridx)
            if (k - r) % (n // q) == 0:
                phase = np.exp(2j * np.pi * (k - r) * np.arange(q) / n)
                jitter = np.exp(1j * freq[k] * eps)
                out[r, col] = np.mean(phase * jitter)
                if r == k:
                    out[r, col] -= 1.0
    return out


def fiber_intervals(bandwidth_ratio, q):
    """Exact open cells in normalized frequency; use Fraction for rational edges."""
    band = Fraction(bandwidth_ratio)
    if not 0 < band <= 1 or q < 1:
        raise ValueError("require 0 < bandwidth_ratio <= 1 and q >= 1")
    spacing = Fraction(2, q)
    base = Fraction(-1)
    moves = [k * spacing for k in range(q)]
    cuts = {base, base + spacing}
    for move in moves:
        for edge in (-band - move, band - move):
            if base < edge < base + spacing:
                cuts.add(edge)
    cuts = sorted(cuts)
    for left, right in zip(cuts[:-1], cuts[1:]):
        mid = (left + right) / 2
        cols = np.asarray([k for k, move in enumerate(moves)
                           if abs(mid + move) < band], dtype=int)
        if len(cols):
            yield left, right, cols


def periodic_fiber_bounds(bandwidth_ratio, offsets, grid_size=4096, lowpass=False):
    """Bound the continuous fiber norm at T=1 (up to floating-point error)."""
    eps = np.asarray(offsets, dtype=float)
    q = len(eps)
    nrm_lo = nrm_hi = 0.0
    for left, right, cols in fiber_intervals(bandwidth_ratio, q):
        rows = cols if lowpass else np.arange(q)
        # Use the interior mask at both endpoints: only one-sided limits count.
        width = float(right - left)
        n_seg = max(1, int(np.ceil(grid_size * width * q / 2)))
        shift_left = np.array([float(left + Fraction(2 * int(k), q)) for k in cols])
        xi = np.pi * (shift_left + np.linspace(0, width, n_seg + 1)[:, None])
        arg = xi[:, None, :] * eps[None, :, None]
        phase = -2 * np.sin(arg / 2) ** 2 + 1j * np.sin(arg)
        coeff = np.fft.fft(phase, axis=1) / q
        shift = (rows[:, None] - cols[None, :]) % q
        mats = coeff[:, shift, np.arange(len(cols))[None, :]]
        local = np.linalg.svd(mats, compute_uv=False)[:, 0].max()
        lipschitz = np.linalg.norm(eps) * np.sqrt(len(cols) / q)
        nrm_lo = max(nrm_lo, local)
        nrm_hi = max(nrm_hi, local + lipschitz * np.pi * width / (2 * n_seg))
    return nrm_lo, nrm_hi


def lp_derivative_norm(bandwidth_ratio, pattern, order):
    """Norm of the order-m derivative operator, before the Taylor factorial."""
    if order not in (1, 2):
        raise ValueError("supported derivative orders: 1 and 2")
    a = np.asarray(pattern, dtype=float)
    q = len(a)
    alpha = np.fft.fft(a ** order) / q
    best = 0.0
    for left, right, cols in fiber_intervals(bandwidth_ratio, q):
        # Output row r, input column k: modulation coefficient alpha_(r-k).
        coeff = alpha[(cols[:, None] - cols[None, :]) % q]
        for endpoint in (left, right):
            xi = np.pi * np.array([float(endpoint + Fraction(2 * int(k), q))
                                   for k in cols])
            mat = coeff * (1j * xi) ** order
            best = max(best, np.linalg.svd(mat, compute_uv=False)[0])
    return best


def majority_response(theta, m):
    """Odd-order maximally-flat half-band polynomial in zero-phase form."""
    if m < 1 or m % 2 != 1:
        raise ValueError("m must be a positive odd integer")
    x = (1 + np.cos(theta)) / 2
    return sum(comb(m, j) * x**j * (1-x)**(m-j)
               for j in range((m+1)//2, m+1))


def fir_error_grid(p, a, m, points=200001):
    """Dense-grid check of (F1) for the order-2m majority FIR."""
    theta = np.linspace(-p, p, points)
    hp = majority_response(theta, m)
    hi = majority_response(theta + np.pi, m)
    direct = np.cos(a * theta / p) * hp - 1
    image = np.sin(a * theta / p) * hi
    return np.max(np.hypot(direct, image))


def fejer_majority_response(theta, p, a):
    """Uniform-guard FIR construction: Fejer-smoothed halfband then majority."""
    g = np.pi / 2 - p
    if not (0 < p < np.pi / 2) or not (0 < a <= 0.01):
        raise ValueError("requires 0<p<pi/2 and 0<a<=0.01")
    L = int(np.ceil(4 * np.pi / g))
    m = 1
    while 0.5 * (np.sqrt(3) / 2) ** m > a * a / 2:
        m += 2
    theta = np.asarray(theta)
    G = np.full(theta.shape, 0.5)
    for n in range(1, L):
        coeff = (1 - n / L) * np.sin(n * np.pi / 2) / (np.pi * n)
        G += 2 * coeff * np.cos(n * theta)
    return majority_response_from_x(G, m), L, m


def majority_response_from_x(x, m):
    return sum(comb(m, j) * x**j * (1-x)**(m-j)
               for j in range((m+1)//2, m+1))


def fir_chebyshev_lower_bound(p, a, kappa):
    """Exact Chebyshev inequality on the passband subarc [kappa*p, p]."""
    if not (np.pi/3 <= p < np.pi/2 and 0 < a <= 0.01 and 0.25 <= kappa < 1):
        raise ValueError("outside the refined lower bound's parameter range")
    a2 = a*a
    A = 4*a2*(1-a2) + (2*a2/np.sin(kappa*a))**2
    B = (4*a2*(1+a2) + np.sin(a)**2) / np.cos(a)**2
    eps = max(A*(2-A), B*(2+B))
    ratio = np.cos(p) / np.cos(kappa*p)
    return np.arccosh(1/eps) / (2*np.arctanh(ratio))


def fir_delay_lower_bound(p, a, gain, u, kappa):
    """Poisson two-constants lower bound on target delay (F6)."""
    g = np.pi/2 - p
    radial = np.tanh(u/2)
    def weight(b):
        return (np.arctan(radial/np.tan(g/2))
                - np.arctan(radial/np.tan(b/2)))/np.pi

    ep = (2*a*a + 2*np.sin(a/2)**2)/np.cos(a)
    es = min(gain, 2*a*a/np.sin(kappa*a))
    log_stop = np.log(gain) + weight(np.pi/2-kappa*p)*np.log(es/gain)
    log_pass = np.log(gain+1) + weight(np.pi-g)*np.log(ep/(gain+1))
    return -np.logaddexp(log_stop, log_pass)/u


def zero_delay_arc_weights(p, r):
    """Pass and image harmonic measures at z = -r."""
    t = np.tan(p/2)
    kmax = (1+r)/(1-r)
    return 2/np.pi*np.arctan(t/kmax), 2/np.pi*np.arctan(t*kmax)


def zero_delay_log_gain_lower_bound(p, a, r=0.0):
    """Lower bound on log(1 + peak gain) for D=0 and E <= 2*a*a."""
    P = p/np.pi
    wp, ws = zero_delay_arc_weights(p, r)
    kmax = (1+r)/(1-r)
    ep = (2*a*a + 2*np.sin(a/2)**2)/np.cos(a)
    b = 2*a*a/np.sin(a)
    mirror_mean = (1+b)*np.log1p(b) - b*np.log(b)
    log_c = np.logaddexp(wp*np.log1p(ep)+ws*np.log(b)+P*kmax,
                         wp*np.log(ep)+P*kmax*mirror_mean)
    return -log_c/(1-wp-ws)


def check_zero_delay_gain():
    a = 0.01
    b = 2*a*a/np.sin(a)
    nodes, weights = np.polynomial.legendre.leggauss(96)
    t = (nodes+1)/2
    # x=t**4 regularizes the logarithmic endpoint in each integral.
    means = [np.dot(weights/2, 4*t**3*f(t**4)) for f in
             (lambda x: np.log(b/x), lambda x: np.log1p(b/x))]
    assert np.allclose(means, [1+np.log(b), (1+b)*np.log1p(b)-b*np.log(b)],
                       rtol=0, atol=2e-12)
    gain_lower = zero_delay_log_gain_lower_bound(np.pi/2-0.01, a)/np.log(10)
    assert abs(gain_lower-93.9154275386) < 2e-9
    weighted_lower = zero_delay_log_gain_lower_bound(np.pi/2-0.01, a, 0.35)/np.log(10)
    assert abs(weighted_lower-111.4007916559) < 2e-9

    # Integrate the boundary data directly; compare with the analytic majorant.
    for p in (np.pi/6, np.pi/3, np.pi/2-0.01):
        for r in (0.0, 0.1, 0.35, 0.5):
            x = t**4
            measure = p/np.pi * (weights/2) * 4*t**3
            kernel = lambda c: (1-r*r)/(1+r*r+2*r*c)
            kp, ks = kernel(np.cos(p*x)), kernel(-np.cos(p*x))
            wp, ws = zero_delay_arc_weights(p, r)
            assert np.allclose([measure @ kp, measure @ ks], [wp, ws],
                               rtol=0, atol=3e-13)
            ep = (2*a*a + 2*np.sin(a/2)**2)/np.cos(a)
            term1 = wp*np.log1p(ep) + (measure*ks) @ np.log(b/x)
            term2 = wp*np.log(ep) + (measure*ks) @ np.log1p(b/x)
            exact_majorant = -np.logaddexp(term1, term2)/(1-wp-ws)
            bound = zero_delay_log_gain_lower_bound(p, a, r)
            assert bound <= exact_majorant + 3e-10
            if r == 0:
                assert abs(bound-exact_majorant) < 3e-10

    p = np.pi/6
    k = np.arange(25)
    theta = np.linspace(0, p, 601)
    freqs = np.r_[theta, theta+np.pi]
    target = np.r_[1/np.cos(a*theta/p), np.zeros_like(theta)]
    fit = np.exp(-1j*freqs[:, None]*k)
    taps = np.linalg.lstsq(np.r_[fit.real, fit.imag],
                           np.r_[target, np.zeros_like(target)], rcond=1e-15)[0]
    theta = np.linspace(0, p, 50001)
    z = np.exp(-1j*theta)
    polyval = np.polynomial.polynomial.polyval
    error = np.hypot(np.abs(np.cos(a*theta/p)*polyval(z, taps)-1),
                     np.abs(np.sin(a*theta/p)*polyval(-z, taps)))
    # A second derivative bound for the vector error controls linear interpolation.
    curvature = np.sqrt(2)*np.dot(np.abs(taps), (k+a/p)**2)
    upper = np.max(error) + curvature*(p/(len(theta)-1))**2/8
    assert upper < 2*a*a
    gain_sample = abs(polyval(1j, taps))
    gain_upper = np.sum(np.abs(taps))
    assert gain_sample > 170 and gain_upper < 180
    residual = check_fir_time_domain(p, a, taps, 0, n=128, tol=3e-12)
    return gain_lower, weighted_lower, upper, gain_sample, gain_upper, residual


def check_poisson_weights():
    # Independent Gauss-Legendre quadrature, with a change of variable x = g*y.
    nodes, weights = np.polynomial.legendre.leggauss(256)
    errors = []
    for g in (np.pi/6, 0.17, 0.01):
        p = np.pi/2 - g
        for u in (0.5*g, g, 2*g):
            for b in (np.pi/2-0.75*p, np.pi-g):
                half = (b/g - 1)/2
                x = g*(1 + half*(nodes+1))
                denominator = 2*(np.sinh(u/2)**2 + np.sin(x/2)**2)
                integral = g*half*np.dot(weights, np.sinh(u)/(2*np.pi*denominator))
                radial = np.tanh(u/2)
                exact = (np.arctan(radial/np.tan(g/2))
                         - np.arctan(radial/np.tan(b/2)))/np.pi
                errors.append(abs(integral-exact))
    assert max(errors) < 2e-13
    return len(errors), max(errors)


def legendre_halfband_response(theta, gamma, m):
    """Truncated Legendre sign approximation evaluated by recurrence."""
    x = np.cos(theta)
    u = (1 + gamma**2 - 2*x*x) / (1 - gamma**2)
    q = (1 - gamma) / (1 + gamma)
    prev, curr = np.ones_like(x), q*u
    series = prev.copy()
    for k in range(1, m + 1):
        series += curr
        if k < m:
            prev, curr = curr, ((2*k+1)*q*u*curr - k*q*q*prev) / (k+1)
    return 0.5 + x * series / (1 + gamma)


def legendre_guard_fir_check(p, a, points=50001):
    gamma = np.cos(p)
    decay = 2*np.arctanh(gamma)
    m = max(0, int(np.ceil((2*np.log(1/a)-np.log(gamma))/decay)) - 1)
    ripple = np.exp(-(m+1)*decay)/(2*gamma)
    theta = np.linspace(-p, p, points)
    H = legendre_halfband_response(theta, gamma, m)
    Hi = legendre_halfband_response(theta + np.pi, gamma, m)
    assert np.max(np.abs(H+Hi-1)) < 2e-13
    assert max(np.max(np.abs(H-1)), np.max(np.abs(Hi))) <= ripple + 2e-13
    error = np.max(np.hypot(np.cos(a*theta/p)*H - 1, np.sin(a*theta/p)*Hi))
    assert error <= np.hypot(a*a/2+ripple, a*ripple) + 2e-13 < 2*a*a
    return 4*m+2, m, ripple, error


def check_legendre_taps(p, a, m):
    """Fourier-extract the taps and check the discrete time-domain operator."""
    delay = 2*m+1
    size = 4*m+3
    theta = 2*np.pi*np.arange(size)/size
    H = legendre_halfband_response(theta, np.cos(p), m)
    centered = np.fft.ifft(H)[np.arange(-delay, delay+1) % size]
    assert np.max(np.abs(centered.imag)) < 2e-13
    taps = centered.real
    assert np.max(np.abs(taps - taps[::-1])) < 2e-13
    off_center_even = (np.arange(-delay, delay+1) % 2 == 0)
    off_center_even[delay] = False
    assert abs(taps[delay] - 0.5) < 2e-13
    assert np.max(np.abs(taps[off_center_even]), initial=0) < 2e-13
    grid = np.linspace(-np.pi, np.pi, 257)
    via_taps = np.exp(-1j*grid[:, None]*np.arange(-delay, delay+1)) @ taps
    assert np.max(np.abs(via_taps-legendre_halfband_response(grid, np.cos(p), m))) < 2e-13
    return check_fir_time_domain(p, a, taps, delay)


def chebyshev_resolvent_fir_check(p, a, points=50001):
    """Interpolate s**(-1/2) at Chebyshev roots on [gamma**2, 1]."""
    gamma = np.cos(p)
    decay = 2*np.arctanh(gamma)
    m = int(np.ceil(np.arccosh(a**-2)/decay))
    delay = 2*m-1
    nodes = np.pi*(np.arange(m) + 0.5)/m
    s = gamma**2 + (1-gamma**2)*np.sin(nodes/2)**2
    coeff = (2.0/m)*np.cos(np.arange(m)[:, None]*nodes) @ (1/np.sqrt(s))
    coeff[0] /= 2

    def response(theta):
        x = np.cos(theta)
        u = (1 + gamma**2 - 2*x*x) / (1 - gamma**2)
        return 0.5 + 0.5*x*np.polynomial.chebyshev.chebval(u, coeff)

    z = m*decay
    ripple = np.exp(-z)/(1 + np.exp(-2*z))
    theta = np.linspace(-p, p, points)
    hp, hi = response(theta), response(theta + np.pi)
    assert max(np.max(np.abs(hp-1)), np.max(np.abs(hi))) < ripple + 2e-12
    error = np.max(np.hypot(np.cos(a*theta/p)*hp - 1, np.sin(a*theta/p)*hi))
    assert error < np.hypot(a*a/2+ripple, a*ripple) + 2e-12 < 2*a*a

    # Extract real causal taps on a full-circle grid, including the transition.
    size = 2*delay+1
    angle = 2*np.pi*np.arange(size)/size
    taps = np.fft.ifft(response(angle))[np.arange(-delay, delay+1) % size]
    assert np.max(np.abs(taps.imag)) < 2e-12
    taps = 0.5*(taps.real + taps.real[::-1])
    even = (np.arange(-delay, delay+1) % 2 == 0)
    assert abs(taps[delay] - 0.5) < 2e-12
    taps[even] = 0
    taps[delay] = 0.5
    edge = np.linspace(p, np.pi-p, 1025)
    h_edge = response(edge)
    assert np.min(h_edge) >= -2e-12 and np.max(h_edge) <= 1+2e-12
    angle = np.r_[np.linspace(-p, p, 1025), np.linspace(-p, p, 1025) + np.pi, edge]
    via_taps = np.exp(-1j*angle[:, None]*np.arange(-delay, delay+1)) @ taps
    assert np.max(np.abs(via_taps - response(angle))) < 2e-12
    residual = check_fir_time_domain(p, a, taps, delay)

    scale = 1+a*a/2
    normalized_error = np.max(np.hypot(np.cos(a*theta/p)*hp/scale - 1,
                                       np.sin(a*theta/p)*hi/scale))
    assert np.max(np.abs(via_taps/scale)) <= 1+2e-12
    assert normalized_error < 2*a*a
    normalized_residual = check_fir_time_domain(p, a, taps/scale, delay)
    return 2*delay, ripple, error, max(residual, normalized_residual), normalized_error


def uniform_guard_fir_check(p, a, points=200001):
    theta = np.linspace(-p, p, points)
    H, L, m = fejer_majority_response(theta, p, a)
    Hi, _, _ = fejer_majority_response(theta + np.pi, p, a)
    err = np.max(np.hypot(np.abs(np.cos(a*theta/p)*H - 1),
                          np.abs(np.sin(a*theta/p)*Hi)))
    M = m * (L - 1)
    assert err <= 2*a*a, (p, a, L, m, err)
    g = np.pi / 2 - p
    assert 2*M <= 8*np.pi*m/g
    ratio = np.cos(p) / np.cos(p / 2)
    lower = np.log(1 / (225*a*a)) / (2*np.arctanh(ratio))
    fixed_subarc = fir_chebyshev_lower_bound(p, a, 0.5)
    stronger = max(fir_chebyshev_lower_bound(p, a, kappa)
                   for kappa in (0.25, 1/3, 0.5, 2/3, 0.75, 0.8, 0.9))
    assert 0.1*np.log(1/a)/g <= lower < fixed_subarc <= stronger <= 2*M
    return 2*M, 2*M + 1, err, lower, stronger


def majority_taps(m):
    """Expand z^m H_m as a polynomial in z=exp(-i*theta) for small m."""
    xp = [np.ones(1)]
    yp = [np.ones(1)]
    for _ in range(m):
        xp.append(np.convolve(xp[-1], [0.25, 0.5, 0.25]))
        yp.append(np.convolve(yp[-1], [-0.25, 0.5, -0.25]))
    return sum(comb(m, j) * np.convolve(xp[j], yp[m-j])
               for j in range((m+1)//2, m+1))


def check_fir_time_domain(p, a, taps, delay, n=128, tol=2e-13):
    """Compare direct sample/convolution singular values to (F1) on the same bins."""
    freqs = 2 * np.pi * np.fft.fftfreq(n)
    theta = freqs[np.abs(freqs) < p]
    j = np.arange(n)
    eps = np.where(j % 2 == 0, a / p, -a / p)
    shifted = np.exp(1j * (j + eps)[:, None] * theta) / np.sqrt(n)
    filtered = sum(g * np.roll(shifted, k, axis=0) for k, g in enumerate(taps))
    target = np.exp(1j * (j - delay)[:, None] * theta) / np.sqrt(n)
    observed = np.linalg.svd(filtered - target, compute_uv=False)
    indices = np.arange(len(taps)) - delay
    hp = np.exp(-1j * theta[:, None] * indices) @ taps
    hi = np.exp(-1j * (theta[:, None] + np.pi) * indices) @ taps
    expected = np.hypot(np.abs(np.cos(a * theta/p)*hp - 1),
                        np.abs(np.sin(a * theta/p)*hi))
    residual = np.max(np.abs(observed - np.sort(expected)[::-1]))
    assert residual < tol, (p, a, delay, residual)
    return residual


def check_complementary_halfband_objective():
    """Distinguish the classic complementary class from the unrestricted optimum."""
    defects = []
    for p in (np.pi/3, 1.4, np.pi/2):
        theta = np.linspace(-p, p, 1025)
        for a in (0.0, 0.01, 0.5, np.pi/3, np.pi/2):
            c, s = np.cos(a*theta/p), np.sin(a*theta/p)
            for k in (0.0, 0.25, 0.8):
                hp = 0.5 + k*np.cos(theta) - 0.125*(k != 0)*np.cos(3*theta)
                hi = 0.5 + k*np.cos(theta+np.pi) - 0.125*(k != 0)*np.cos(3*(theta+np.pi))
                actual = (c*hp-1)**2 + (s*hi)**2
                defects.append(np.max(np.abs(actual - ((hp-c-s*s)**2 + (s*(1-c))**2))))
                if p == np.pi/2:
                    defects.append(abs(actual[-1] - (1.25-np.cos(a))))
                    if k == 0:
                        defects.append(abs(np.max(actual) - np.sin(a)**2 - (np.cos(a)-0.5)**2))
    assert max(defects) < 5e-14
    print(f"Complementary half-band ADC objective: max residual {max(defects):.3e}")


def check_touching_gain_cap(n=64):
    """Direct cyclic samples with capped pure-delay and two-sided multipliers."""
    p = np.pi / 2
    freqs = 2 * np.pi * np.fft.fftfreq(n)
    keep = np.abs(freqs) < p
    theta = freqs[keep]
    omega_edge = np.max(theta)
    j = np.arange(n)
    residuals = []
    for a in (0.0, 0.01, 0.5, p):
        eps = (1 - 2 * (j % 2)) * a / p
        skewed = np.exp(1j * (j + eps)[:, None] * theta) / np.sqrt(n)
        target = np.exp(1j * j[:, None] * theta) / np.sqrt(n)
        skewed_dft = np.fft.fft(skewed, axis=0, norm="ortho")
        c_edge = np.cos(a * omega_edge / p)
        for cap in (0.0, 0.5, 1.0, 2.0):
            for delay in (0, 3):
                gain = min(cap, np.cos(a))
                pure = gain * np.roll(skewed, delay, axis=0)
                ideal = np.zeros(n)
                ideal[keep] = np.minimum(cap, 1 / np.cos(a * theta / p))
                two_sided = np.fft.ifft(ideal[:, None] * skewed_dft, axis=0, norm="ortho")
                reference = np.roll(target, delay, axis=0)
                error_pure = np.linalg.svd(pure - reference, compute_uv=False)[0]
                error_two = np.linalg.svd(np.roll(two_sided, delay, axis=0) - reference,
                                          compute_uv=False)[0]
                value_pure = np.hypot(1 - gain*c_edge, gain*np.sin(a*omega_edge/p))
                value_two = max(0.0, 1 - cap*c_edge)
                residuals.extend((abs(error_pure - value_pure), abs(error_two - value_two)))
    assert max(residuals) < 2e-13, max(residuals)
    print(f"{len(residuals)} capped touching-band response checks, max residual {max(residuals):.3e}")


def check_projected_gain(n=128):
    """Distinguish post-projection error from the full-band FIR objective."""
    residuals = []
    freqs = 2*np.pi*np.fft.fftfreq(n)
    j = np.arange(n)
    for p in (np.pi/3, 1.4, np.pi/2):
        keep = np.abs(freqs) < p
        theta = freqs[keep]
        ideal = np.exp(1j*j[:, None]*theta) / np.sqrt(n)
        for a in (0.0, 0.01, 0.4, p):
            eps = (-1.0)**j * a/p
            actual = np.exp(1j*(j+eps)[:, None]*theta) / np.sqrt(n)
            spectrum = np.fft.fft(actual, axis=0, norm="ortho")
            reference = np.fft.fft(ideal, axis=0, norm="ortho")[keep]
            c = np.cos(a)
            for gain in (1.0, 2/(1+c), 0.7+0.25j):
                measured = np.linalg.norm(gain*spectrum[keep]-reference, ord=2)
                expected = np.max(np.abs(gain*np.cos(a*theta/p)-1))
                residuals.append(abs(measured-expected))
                assert max(abs(gain-1), abs(c*gain-1)) >= (1-c)/(1+c)-1e-14
            gain = 2/(1+c)
            residuals.append(abs(max(abs(gain-1), abs(c*gain-1))-(1-c)/(1+c)))
    assert max(residuals) < 2e-13, max(residuals)
    print(f"36 projected gain FFT/SVD checks, max residual {max(residuals):.3e}")


def check_weighted_touching_error(n=128):
    """Compare weighted direct sample/FFT errors and the continuous edge bounds."""
    p = np.pi / 2
    freqs = 2*np.pi*np.fft.fftfreq(n)
    keep = np.abs(freqs) < p
    theta = freqs[keep]
    j = np.arange(n)
    reference = np.fft.fft(np.exp(1j*j[:, None]*theta)/np.sqrt(n),
                           axis=0, norm="ortho")
    residuals = []
    for a in (0.0, 0.001, 0.01, 0.4, 1.2):
        eps = (-1.0)**j * a/p
        actual = np.fft.fft(np.exp(1j*(j+eps)[:, None]*theta)/np.sqrt(n),
                            axis=0, norm="ortho")
        c, s = np.cos(a), np.sin(a)
        t = a*theta/p
        for weight in (0.0, a/2, 0.5, 1.0, 2.0, 4.0):
            q = c*c+(weight*s)**2
            gain = c/q if weight >= 1 else 1.0
            error = gain*actual-reference
            error[~keep] *= weight
            actual_norm = np.linalg.svd(error, compute_uv=False)[0]
            expected = np.max(np.hypot(gain*np.cos(t)-1, weight*gain*np.sin(t)))
            residuals.append(abs(actual_norm-expected))
            lower = weight*s/np.sqrt(q)
            edge = np.hypot(gain*c-1, weight*gain*s)
            assert actual_norm <= edge + 2e-13
            if weight >= 1:
                residuals.append(abs(edge-lower))
            else:
                assert lower <= edge + 2e-13
                residuals.append(abs(edge-np.hypot(1-c, weight*s)))
    assert max(residuals) < 2e-13, max(residuals)
    print(f"30 weighted touching-band FFT/SVD cases, max residual {max(residuals):.3e}")


def check_touching_image_cap(n=128):
    """Check the hard-cap construction against direct skewed samples and FFT/SVD."""
    p = np.pi / 2
    freqs = 2*np.pi*np.fft.fftfreq(n)
    keep = np.abs(freqs) < p
    theta = freqs[keep]
    j = np.arange(n)
    ideal = np.exp(1j*j[:, None]*theta)/np.sqrt(n)
    defects = []
    cases = 0
    for a in (0.001, 0.01, 0.4, 1.2, p):
        skew = (-1.0)**j * a/p
        actual = np.exp(1j*(j+skew)[:, None]*theta)/np.sqrt(n)
        c, s = np.cos(a), np.sin(a)
        for rho in (0.0, s*c/3, s*c, 2*s*c, 1.0):
            gain = min(c, rho/s)
            for delay in (0, 3):
                residual = np.fft.fft(np.roll(gain*actual-ideal, delay, axis=0),
                                      axis=0, norm="ortho")
                measured = np.linalg.svd(residual, compute_uv=False)[0]
                image = np.linalg.svd(residual[~keep], compute_uv=False)[0]
                t = a*np.max(theta)/p
                defects.extend((abs(measured-np.hypot(1-gain*np.cos(t), gain*np.sin(t))),
                                abs(image-gain*np.sin(t))))
                assert image <= rho + 2e-13
                edge = np.hypot(1-gain*c, gain*s)
                optimum = np.hypot(s, max(0.0, c-rho/s))
                defects.append(abs(edge-optimum))
                assert measured <= optimum + 2e-13
                cases += 1
    assert max(defects) < 2e-13, max(defects)
    print(f"{cases} hard image-cap FFT/SVD cases, max residual {max(defects):.3e}")


def check_touching_componentwise_minimax(n=128):
    """Compare scalar peak and energy criteria on direct skewed samples."""
    p = np.pi / 2
    freqs = 2*np.pi*np.fft.fftfreq(n)
    keep = np.abs(freqs) < p
    theta = freqs[keep]
    j = np.arange(n)
    ideal = np.exp(1j*j[:, None]*theta)/np.sqrt(n)
    defects = []
    cases = 0
    for a in (0.001, 0.01, 0.4, 0.9, 1.4):
        c, s = np.cos(a), np.sin(a)
        skew = (-1.0)**j * a/p
        actual = np.exp(1j*(j+skew)[:, None]*theta)/np.sqrt(n)
        t = a*np.max(np.abs(theta))/p
        for k in (c, 1/(c+s)):
            for delay in (0, 3):
                error = np.fft.fft(np.roll(k*actual-ideal, delay, axis=0),
                                   axis=0, norm="ortho")
                baseband = np.linalg.svd(error[keep], compute_uv=False)[0]
                mirror = np.linalg.svd(error[~keep], compute_uv=False)[0]
                joint = np.linalg.svd(error, compute_uv=False)[0]
                scalar = max(baseband, mirror)
                defects.extend((abs(baseband-(1-k*np.cos(t))),
                                abs(mirror-k*np.sin(t)),
                                abs(joint-np.hypot(1-k*np.cos(t), k*np.sin(t)))))
                assert scalar <= joint + 2e-13
                assert joint <= np.sqrt(2)*scalar + 2e-13
                if k == c:
                    assert joint <= s + 2e-13
                else:
                    assert scalar <= s/(c+s) + 2e-13
                cases += 1
        k = 1/(c+s)
        defects.extend((abs(1-k*c-s/(c+s)), abs(k*s-s/(c+s))))
        assert max(1-c*c, s*c) > s/(c+s)
        assert np.hypot(1-k*c, k*s) > s
    assert max(defects) < 2e-13, max(defects)
    print(f"{cases} componentwise minimax FFT/SVD cases, max residual {max(defects):.3e}")


def check_touching_scalar_projection():
    """Verify the pointwise scalar reduction on both half-circles."""
    p = np.pi / 2
    theta = np.linspace(-np.pi, np.pi, 8192, endpoint=False) + np.pi / 8192
    inside = np.abs(theta) < p
    base = (theta + p) % np.pi - p
    sign = np.where(inside, 1.0, -1.0)
    n = np.arange(8)
    rng = np.random.default_rng(2026)
    max_residual = 0.0
    for a in (0.0, 0.01, 0.5, p):
        c, s = np.cos(a * base / p), np.abs(np.sin(a * base / p))
        for delay in (0, 3, 8):
            taps = rng.normal(size=n.size) + 1j * rng.normal(size=n.size)
            h = np.exp(1j * theta[:, None] * (delay - n)) @ taps
            hi = np.exp(1j * (theta[:, None] + np.pi) * (delay - n)) @ taps
            hp, hm = np.where(inside, h, hi), np.where(inside, hi, h)
            r1, r2 = c * hp - 1, s * hm
            scalar = c * s * (h - hi) - sign * s
            residual = np.max(np.abs(scalar - sign * (s * r1 - c * r2)))
            assert np.all(np.abs(scalar) <= np.hypot(np.abs(r1), np.abs(r2)) + 1e-13)
            max_residual = max(max_residual, residual)
    assert max_residual < 1e-13, max_residual
    print(f"12 touching-band scalar projection checks, max residual {max_residual:.3e}")


def check_touching_grid_interpolation():
    """Interpolate interior nodes exactly, then check the touching edges."""
    p = np.pi / 2
    dense = np.linspace(-p, p, 4097)
    residuals = []
    for size in (2, 3, 4, 7):
        grid = p * ((2 * np.arange(size) + 1) / size - 1)
        z = np.exp(-1j * grid)
        nodes = np.r_[z, -z]
        lag = np.arange(2 * size)
        fill_distance = p / size
        for a in (0.01, 0.3, p):
            for delay in (0, 3):
                values = np.r_[z**delay / np.cos(a * grid / p), np.zeros(size)]
                complex_taps = np.linalg.solve(nodes[:, None]**lag, values)
                assert np.max(np.abs(complex_taps.imag)) < 1e-12
                taps = complex_taps.real

                def error_at(theta):
                    h = np.exp(1j * theta[:, None] * (delay - lag)) @ taps
                    hi = np.exp(1j * (theta[:, None] + np.pi) * (delay - lag)) @ taps
                    return np.hypot(np.abs(np.cos(a * theta / p) * h - 1),
                                    np.abs(np.sin(a * theta / p) * hi))

                grid_error = np.max(error_at(grid))
                edge_error = np.max(error_at(np.array([-p, p])))
                margin = fill_distance * ((a / p) * np.sum(np.abs(taps)) +
                                          np.sum(np.abs((delay - lag) * taps)))
                assert edge_error >= np.sin(a) - 1e-12
                assert np.max(error_at(dense)) <= grid_error + margin + 1e-12
                residuals.append(grid_error)
    assert max(residuals) < 1e-12, max(residuals)
    print(f"{len(residuals)} touching interior-grid interpolation checks, "
          f"max grid residual {max(residuals):.3e}; edge lower bound retained")


def check_chan_shared_fir(n=128):
    """Compare the equal-branch bank with shared FIR and its two residuals."""
    j = np.arange(n)
    taps = np.array([0.8, -0.2, 0.15, 0.05])
    delay = 1
    even = (j % 2 == 0)[:, None]
    omega = 2 * np.pi * np.fft.fftfreq(n)
    f = np.fft.fft(taps, n=n)
    h = f * np.exp(1j * delay * omega)
    residuals = []
    for p in (np.pi / 3, np.pi / 2):
        cols = np.flatnonzero(np.abs(omega) < p)
        images = (cols + n//2) % n
        theta = omega[cols]
        for a in (0.01, 0.3, 1.2):
            skew = (1 - 2 * (j % 2)) * a / p
            y = np.exp(1j * (j + skew)[:, None] * theta) / np.sqrt(n)
            y0, y1 = (np.fft.fft(mask * y, axis=0, norm="ortho")
                      for mask in (even, ~even))
            bank = f[:, None] * y0 + f[:, None] * y1
            shared = f[:, None] * np.fft.fft(y, axis=0, norm="ortho")
            error = np.exp(1j * delay * omega[:, None]) * bank
            k = np.arange(cols.size)
            error[cols, k] -= 1
            expected = np.zeros_like(error)
            expected[cols, k] = h[cols] * np.cos(a * theta / p) - 1
            expected[images, k] = 1j * h[images] * np.sin(a * theta / p)
            residuals.extend((np.max(np.abs(bank - shared)),
                              np.max(np.abs(error - expected))))
    assert max(residuals) < 2e-13, max(residuals)
    print(f"6 Chan equal-branch reductions, max residual {max(residuals):.3e}")


def check_shared_fir_polyphase(n=128):
    """Check the half-rate matrix constraints imposed by one full-rate FIR."""
    rng = np.random.default_rng(129)
    residuals = []
    for size in (1, 2, 3, 4, 9, 10):
        taps = rng.normal(size=size)
        for real in (True, False):
            y = rng.normal(size=n)
            if not real:
                y = y + 1j * rng.normal(size=n)
            even, odd = y[::2], y[1::2]
            p_even = np.fft.fft(taps[::2], n=n//2)
            q_odd = np.fft.fft(taps[1::2], n=n//2)
            ye, yo = np.fft.fft(even), np.fft.fft(odd)
            z = np.exp(-2j * np.pi * np.fft.fftfreq(n//2))
            parallel = np.empty(n, dtype=complex)
            parallel[::2] = np.fft.ifft(p_even * ye + z * q_odd * yo)
            parallel[1::2] = np.fft.ifft(q_odd * ye + p_even * yo)
            direct = sum(coef * np.roll(y, k) for k, coef in enumerate(taps))
            residuals.append(np.max(np.abs(parallel - direct)))
    assert max(residuals) < 1e-13, max(residuals)
    print(f"{len(residuals)} shared FIR polyphase checks, max residual {max(residuals):.3e}")


def check_nguyen_do_synthesis_convention(n=128):
    """Check the Eq. (12) synthesis convention against direct zero insertion."""
    rng = np.random.default_rng(715504)
    residuals = []
    for length in (1, 2, 5, 8):
        taps = rng.normal(size=length)
        p_even = np.fft.fft(taps[::2], n=n//2)
        q_odd = (np.fft.fft(taps[1::2], n=n//2) if length > 1
                 else np.zeros(n//2))
        half_delay = np.exp(-2j * np.pi * np.fft.fftfreq(n//2))
        for _ in range(3):
            phases = rng.normal(size=(2, n//2))
            first, second = np.fft.fft(phases, axis=1)
            bank = np.empty(n, dtype=complex)
            bank[::2] = np.fft.ifft(p_even * first + half_delay * q_odd * second)
            bank[1::2] = np.fft.ifft(q_odd * first + p_even * second)
            first_up, second_up = np.zeros((2, n))
            first_up[::2], second_up[::2] = phases
            direct = sum(coef * (np.roll(first_up, k) + np.roll(second_up, k+1))
                         for k, coef in enumerate(taps))
            residuals.append(np.max(np.abs(bank - direct)))
    assert max(residuals) < 1e-13, max(residuals)
    print(f"{len(residuals)} Nguyen-Do synthesis convention checks, max residual {max(residuals):.3e}")


def check_ponnuru_madhow_shared_equalizer(n=120):
    """Check the common-filter specialization of the phase harmonics in (6)-(7)."""
    rng = np.random.default_rng(5506642)
    residuals = []
    for phases in (2, 3, 4, 5):
        assert n % phases == 0
        phase_ids = np.arange(phases)
        weights = np.exp(-2j * np.pi * np.outer(phase_ids, phase_ids) / phases) / phases
        for length in (1, 4, 9):
            taps = rng.normal(size=length)
            signal = rng.normal(size=n)
            response = np.fft.fft(taps, n=n)
            spectrum = np.fft.fft(signal)
            shifts = [-k * (n // phases) for k in phase_ids]
            shifted_response = np.stack([np.roll(response, shift) for shift in shifts])
            shifted_spectrum = np.stack([np.roll(spectrum, shift) for shift in shifts])
            harmonics = (weights @ np.broadcast_to(response, (phases, n)))
            for k, shift in enumerate(shifts):
                harmonics[k] = np.roll(harmonics[k], shift)
            lifted = np.fft.ifft(np.sum(harmonics * shifted_spectrum, axis=0))
            direct = sum(tap * np.roll(signal, k) for k, tap in enumerate(taps))
            residuals.append(max(np.max(np.abs(lifted - direct)),
                                 np.max(np.abs(harmonics[1:])),
                                 np.max(np.abs(harmonics[0] - shifted_response[0]))))
    assert max(residuals) < 1e-13, max(residuals)
    print(f"{len(residuals)} Ponnuru-Madhow shared equalizer checks, max residual {max(residuals):.3e}")


def check_finite_error_normalization(n=128):
    """Compare ideal-input and actual-sample denominators with the same residual."""
    omega_bins = 2 * np.pi * np.fft.fftfreq(n)
    sample_indices = np.arange(n)
    residuals = []
    for omega in (np.pi / 3, np.pi / 2, 3 * np.pi / 4):
        omega_active = omega_bins[np.abs(omega_bins) < omega]
        ideal = np.exp(1j * sample_indices[:, None] * omega_active) / np.sqrt(n)
        for delta in (0.05, 0.23, 0.41):
            times = sample_indices + delta * (-1.0)**sample_indices
            actual = np.exp(1j * times[:, None] * omega_active) / np.sqrt(n)
            error = actual - ideal
            singular = np.linalg.svd(actual, compute_uv=False)
            values, vectors = np.linalg.eigh(actual.conj().T @ actual)
            weighted = np.linalg.norm((error @ vectors) / np.sqrt(values), ord=2)
            _, triangle = np.linalg.qr(actual, mode="reduced")
            qr_norm = np.linalg.norm(np.linalg.solve(triangle.T, error.T).T, ord=2)
            unweighted = np.linalg.norm(error, ord=2)
            residuals.append(abs(weighted - qr_norm))
            assert unweighted / singular[0] - 2e-12 <= weighted
            assert weighted <= unweighted / singular[-1] + 2e-12
            if omega <= np.pi / 2:
                residuals.append(abs(weighted - unweighted))
    assert max(residuals) < 1e-12, max(residuals)
    print(f"9 finite normalization cases, max residual {max(residuals):.3e}")


def check_diagonal_half_rate_fir(n=128):
    """Compare per-phase convolutions and the end-to-end two-band norm."""
    p = np.pi / 2
    theta_all = 2 * np.pi * np.fft.fftfreq(n)
    bins = np.flatnonzero(np.abs(theta_all) < p)
    theta = theta_all[bins]
    j = np.arange(n)
    phase_sign = (-1.0)**j
    rng = np.random.default_rng(201334)
    residuals = []
    for a in (0.01, 0.2, 0.7, p):
        actual = np.exp(1j * (j + (a / p) * phase_sign)[:, None] * theta) / np.sqrt(n)
        for delay in (0, 1, 4, 5):
            target = np.exp(1j * (j - delay)[:, None] * theta) / np.sqrt(n)
            d, odd = divmod(delay, 2)
            gain = np.sin(a) if odd else np.cos(a)
            floor = np.cos(a) if odd else np.sin(a)
            pure = (np.r_[np.zeros(d + odd), gain], np.r_[np.zeros(d), gain])
            for taps in (pure, (rng.normal(size=5), rng.normal(size=7))):
                output = np.empty_like(actual)
                for r, branch in enumerate(taps):
                    output[r::2] = sum(h * np.roll(actual[r::2], k, axis=0)
                                        for k, h in enumerate(branch))
                direct = np.linalg.norm(output - target, ord=2)

                def aligned_response(t):
                    return np.array([np.exp(1j * (delay - 2*np.arange(len(h))) * t[:, None]) @ h
                                     for h in taps])

                signs = np.array([[1], [-1]])
                phase_errors = aligned_response(theta) * np.exp(1j * signs * a * theta / p) - 1
                predicted = np.sqrt(np.mean(np.abs(phase_errors)**2, axis=0)).max()
                residuals.append(abs(direct - predicted))
                boundary = np.array([-p, p])
                at_edge = aligned_response(boundary)
                edge_diff = at_edge * np.exp(1j * signs * a * boundary / p) - 1
                lhs = np.mean(np.abs(edge_diff)**2)
                midpoint = ((-1)**d) * gain * np.array([-1, 1]) if odd else ((-1)**d) * gain * np.ones(2)
                raw_edge = at_edge[:, 1] * np.exp(-1j * delay * p)
                rhs = floor**2 + np.mean(np.abs(raw_edge - midpoint)**2)
                residuals.append(abs(lhs - rhs))
                assert lhs >= floor**2 - 2e-13
                if taps is pure:
                    residuals.append(abs(lhs - floor**2))
                    assert predicted <= floor + 2e-13
    assert max(residuals) < 2e-13, max(residuals)
    print(f"32 diagonal half-rate FIR checks, max residual {max(residuals):.3e}")


def check_phase_dependence(n=128):
    """Check one-sample shift averaging and a modulated FIR commutator."""
    rng = np.random.default_rng(732)
    shift = np.roll(np.eye(n), 1, axis=0)
    parity = (-1.0)**np.arange(n)
    residuals = []
    for size in (2, 5, 9):
        for gain in (-0.31, 0.0, 0.07, 1.2):
            taps = rng.normal(size=size)
            derivative = sum(tap * np.roll(np.eye(n), k, axis=0)
                             for k, tap in enumerate(taps))
            operation = np.eye(n) - gain * parity[:, None] * derivative
            averaged = (operation + shift @ operation @ shift.T) / 2
            commutator = operation @ shift - shift @ operation
            expected = 2 * abs(gain) * np.max(np.abs(np.fft.fft(taps, n)))
            residuals.extend((np.max(np.abs(averaged - np.eye(n))),
                              abs(np.linalg.norm(commutator, 2) - expected),
                              abs(np.linalg.norm(operation - averaged, 2) - expected/2)))
    assert max(residuals) < 1e-12, max(residuals)
    print(f"12 phase-dependence matrix checks, max residual {max(residuals):.3e}")


def check_cascade_shift_invariance(n=128):
    """Compare the cascade commutator with twice its image gain."""
    theta_all = 2 * np.pi * np.fft.fftfreq(n)
    samples = np.arange(n)
    residuals = []
    for p in (np.pi / 3, np.pi / 2):
        indices = np.flatnonzero(np.abs(theta_all) < p)
        theta = theta_all[indices]
        images = (indices + n // 2) % n
        target = np.exp(1j * samples[:, None] * theta) / np.sqrt(n)
        for offset in (0.0, 0.07, 0.31):
            actual_times = samples + offset * (-1.0)**samples
            skewed = np.exp(1j * actual_times[:, None] * theta) / np.sqrt(n)
            for taps in ([0.8, -0.2, 0.15], [0.75]):
                cascade = sum(c * np.roll(skewed, k, axis=0) for k, c in enumerate(taps))
                com = cascade * np.exp(-1j * theta) - np.roll(cascade, 1, axis=0)
                image_gain = np.max(np.abs(np.fft.fft(cascade, axis=0, norm="ortho")[
                    images, np.arange(theta.size)]))
                residuals.append(abs(np.linalg.norm(com, 2) - 2 * image_gain))
                if offset == 0.0 and len(taps) == 1:
                    # Zero commutator does not ensure fidelity to the target.
                    assert np.linalg.norm(com, 2) < 1e-13
                    assert abs(np.linalg.norm(cascade - target, 2) - 0.25) < 1e-13
    assert max(residuals) < 1e-13, max(residuals)
    print(f"{len(residuals)} cascade shift-invariance checks, max residual {max(residuals):.3e}")


def check_reference_phase_fir(n=128):
    """Compare straight-through even phase and a truly shared FIR by FFT."""
    j = np.arange(n)
    taps = np.array([0.8, -0.2, 0.15, 0.05])
    lag = np.arange(taps.size)
    residuals = []
    for bins in (3, 11, n // 4 - 1):
        theta = 2 * np.pi * bins / n
        ideal = np.exp(1j * theta * j)
        exp_lag = np.exp(-1j * theta * lag)
        for eps in (-0.31, 0.07, 0.29):
            sampled = np.exp(1j * theta * (j + eps * (j % 2)))
            shared = sum(tap * np.roll(sampled, k) for k, tap in enumerate(taps))
            even = lag % 2 == 0
            phase0 = (exp_lag * taps) @ np.where(even, 1, np.exp(1j * eps * theta))
            phase1 = (exp_lag * taps) @ np.where(even, np.exp(1j * eps * theta), 1)
            for out, h0 in ((shared, phase0), (np.where(j % 2, shared, sampled), 1)):
                errors = np.fft.fft(out - ideal) / n
                expected = np.zeros(n, dtype=complex)
                expected[bins] = (h0 + phase1) / 2 - 1
                expected[bins + n // 2] = (h0 - phase1) / 2
                residuals.append(np.max(np.abs(errors - expected)))
    assert max(residuals) < 1e-13, max(residuals)
    print(f"{len(residuals)} reference-phase FIR FFT checks, max residual {max(residuals):.3e}")


def check_coherent_pair(n=128):
    """Test the positive-frequency quadrature recipe with direct real samples."""
    j = np.arange(n)
    parity = 1 - 2 * (j % 2)
    max_residual = 0.0
    for k in (n // 4 + 1, 9 * n // 32, 45 * n // 128, n // 2 - 1):
        high = 2 * np.pi * k / n
        low = np.pi - high
        for delta in (0.01, 0.21, 0.37, 1.0):
            v = np.sin(np.pi * delta / 2)
            c1, c2 = 2 * np.sin(delta * np.array([high, low]) / 2)
            cross = v * c1 * c2
            d0 = (c1**2 - c2**2) / 2
            r = cross / (d0 + np.hypot(d0, cross))
            shifted = j + delta * parity
            # Cosine phases +pi/2 and -pi/2 on the lower positive frequency.
            target = np.cos(high * j) - r * np.sin(low * j)
            observed = np.cos(high * shifted) - r * np.sin(low * shifted)
            ratio = np.linalg.norm(observed - target) / np.linalg.norm(target)
            expected = analytic_norm(high, delta)
            residual = abs(ratio - expected)
            assert residual < 2e-13, (k, delta, residual)
            opposite_target = np.cos(high * j) + r * np.sin(low * j)
            opposite_observed = np.cos(high * shifted) + r * np.sin(low * shifted)
            opposite = np.linalg.norm(opposite_observed - opposite_target) / np.linalg.norm(opposite_target)
            assert ratio > c1 > opposite, (k, delta, ratio, c1, opposite)
            max_residual = max(max_residual, residual)
    return max_residual


def check_finite_energy_band_edge_packets(n=2**18):
    """Check real sinc packets via direct time samples with a summable tail bound."""
    j = np.arange(-n, n + 1)
    parity = 1 - 2 * (j % 2)
    p = np.pi / 2
    max_deficit = 0.0
    max_tail = 0.0
    for d in (0.04, 0.15, 0.4):
        w = d / 2

        def packet(t):
            return np.sinc(w * t / np.pi) * (np.cos((p + d) * t) - np.sin((p - d) * t))

        total_input = np.pi / w  # Parseval for four disjoint packets and T=1.
        target = packet(j)
        assert 0 <= total_input - np.dot(target, target) <= 8 / (w**2 * n)
        for delta in (0.01, 0.24, 0.37, 1.0):
            u, v = np.cos(p * delta), np.sin(p * delta)
            expected = 2 * (1 - u * v) + 2 * (v - u) * np.cos(delta * d) * np.sinc(delta * w / np.pi)
            resid = packet(j + delta * parity) - target
            partial = np.dot(resid, resid) / total_input
            # |resid[n]| <= 4/(w*(|n|-1)); sum the squared tails by an integral.
            tail = 32 / (w**2 * (n - 1) * total_input)
            deficit = expected - partial
            assert -5e-13 <= deficit <= tail + 5e-13, (d, delta, deficit, tail)
            edge = (1 - u + v)**2
            assert abs(expected - edge) <= abs(u - v) * (delta * (d + w))**2 + 5e-13
            max_deficit = max(max_deficit, deficit)
            max_tail = max(max_tail, tail)
    return max_deficit, max_tail


def check_fixed_magnitude_phases(n=128):
    """Check error energy with fixed real tone magnitudes and varied phases."""
    j = np.arange(n)
    parity = 1 - 2 * (j % 2)
    phases = 2 * np.pi * np.arange(8) / 8
    solo, solo_amplitude = 2 * np.pi / n, 0.8
    worst = 0.0
    for k in (n // 4 + 1, 9 * n // 32, 45 * n // 128):
        l = n // 2 - k
        high, low = 2 * np.pi * np.array([k, l]) / n
        for delta, ratio in ((0.01, 1.0), (0.37, 0.6), (1.0, 1.7)):
            shifted = j + delta * parity
            target = np.cos(high * j) + ratio * np.cos(low * j + phases[:, None])
            target += solo_amplitude * np.cos(solo * j)
            actual = np.cos(high * shifted) + ratio * np.cos(low * shifted + phases[:, None])
            actual += solo_amplitude * np.cos(solo * shifted)
            ref = np.fft.fft(target, axis=-1, norm="ortho")
            err = np.fft.fft(actual - target, axis=-1, norm="ortho")
            power = np.sum(np.abs(ref)**2, axis=-1)
            assert np.max(np.abs(np.abs(ref) - np.abs(ref[0]))) < 2e-13
            c1, c2 = 2 * np.sin(delta * np.array([high, low]) / 2)
            scale = 1 + ratio**2 + solo_amplitude**2
            paired_energy = c1**2 + (ratio * c2)**2
            solo_cols = (2 * np.sin(solo * delta / 2), 1 - np.cos(solo * delta))
            cross = 2 * np.sin(np.pi * delta / 2) * ratio * c1 * c2 / scale
            in_band = np.abs(np.fft.fftfreq(n) * n) <= k
            energies = (np.sum(np.abs(err)**2, axis=-1), np.sum(np.abs(err[:, in_band])**2, axis=-1))
            assert np.all(energies[0] > energies[1])
            for energy, solo_col in zip(energies, solo_cols):
                q = (paired_energy + (solo_amplitude * solo_col)**2) / scale
                expected = q + cross * np.sin(phases)
                values = energy / power
                residual = max(np.max(np.abs(values - expected)), abs(np.mean(values) - q))
                assert residual < 3e-13, (k, delta, ratio, residual)
                worst = max(worst, residual)
    return worst


def check_residual_inner_product(n=128):
    """Check exact skew-error correlation on nonoverlapping spectra."""
    j = np.arange(n)
    parity = 1 - 2 * (j % 2)
    rng = np.random.default_rng(417)
    worst = 0.0
    for edge in (n // 8, 3 * n // 16, n // 4 - 1):
        theta = 2 * np.pi * np.arange(1, edge + 1) / n
        amplitudes = rng.normal(size=(4, theta.size))
        phases = rng.uniform(-np.pi, np.pi, amplitudes.shape)
        nominal = np.einsum("bk,bnk->bn", amplitudes,
                            np.cos(j[None, :, None] * theta + phases[:, None, :]))
        power = np.sum(nominal**2, axis=-1)
        for delta in (0.01, 0.37, 1.0):
            shifted = j + delta * parity
            actual = np.einsum("bk,bnk->bn", amplitudes,
                               np.cos(shifted[None, :, None] * theta + phases[:, None, :]))
            values = np.sum(nominal * (actual - nominal), axis=-1) / power
            expected = (amplitudes**2 @ (-2 * np.sin(delta * theta / 2)**2)
                        / np.sum(amplitudes**2, axis=-1))
            residual = np.max(np.abs(values - expected))
            assert np.all(values < 0) and residual < 2e-13, (edge, delta, residual)
            worst = max(worst, residual)
    return worst


def check_reference_clock(n=128):
    """Compare two reference grids against the same skewed sample matrix."""
    k = 2 * np.pi * np.fft.fftfreq(n)
    j = np.arange(n)[:, None]
    max_residual = 0.0
    for p in (np.pi / 4, 0.4 * np.pi, np.pi / 2):
        theta = k[np.abs(k) < p]
        nominal = np.exp(1j * j * theta) / np.sqrt(n)
        for delta in (0.0, 0.01, 0.3, 1.0):
            skewed = np.exp(1j * (j + 2 * delta * (j % 2)) * theta) / np.sqrt(n)
            in_band = nominal.conj().T @ skewed
            t = delta * theta
            for target, formula in ((np.ones_like(theta), np.abs(np.sin(t))),
                                    (np.exp(1j * t), 2 * np.sin(t / 2)**2)):
                measured = np.linalg.svd(in_band - np.diag(target), compute_uv=False)
                residual = np.max(np.abs(measured - np.sort(formula)[::-1]))
                assert residual < 2e-13, (p, delta, residual)
                max_residual = max(max_residual, residual)
    return max_residual


def check_noisy_minimax(n=128):
    """Check the regularized inverse and the zero-observation witness."""
    frequencies = 2 * np.pi * np.fft.fftfreq(n)
    j = np.arange(n)[:, None]
    parity = 1 - 2 * (j % 2)
    max_residual = 0.0
    for p in (0.4 * np.pi, np.pi / 2, 0.72 * np.pi):
        theta = frequencies[np.abs(frequencies) < p]
        identity = np.eye(theta.size)
        for delta in (0.0, 0.21, 0.5, 0.99):
            sampling = np.exp(1j * (j + delta * parity) * theta) / np.sqrt(n)
            gram = sampling.conj().T @ sampling
            v = np.linalg.svd(sampling, full_matrices=False)[2][-1].conj()
            lam = 1 - abs(np.sin(np.pi * delta)) if p > np.pi / 2 else 1.0
            for sigma in (0.01, 0.4, 2.0):
                inverse = np.linalg.solve(gram + sigma**2 * identity, sampling.conj().T)
                error = np.hstack((inverse @ sampling - identity, sigma * inverse))
                measured = np.linalg.svd(error, compute_uv=False)[0]
                target = sigma / np.sqrt(lam + sigma**2)
                sv = sampling @ v
                f = v / np.hypot(1, np.linalg.norm(sv) / sigma)
                w = -(sampling @ f) / sigma
                assert abs(np.linalg.norm(f)**2 + np.linalg.norm(w)**2 - 1) < 1e-13
                assert np.linalg.norm(sampling @ f + sigma * w) < 1e-13
                residual = max(abs(measured - target), abs(np.linalg.norm(f) - target))
                assert residual < 2e-12, (p, delta, sigma, residual)
                max_residual = max(max_residual, residual)
    return max_residual


def check_period_two_correction(a, n=128, *, design_a=None, estimated_a=None):
    """Compare the zero-guard period-two FIR with its continuous bound."""
    p = np.pi / 2
    eps = a / p
    design_a = a if design_a is None else design_a
    estimated_a = a if estimated_a is None else estimated_a
    estimate = estimated_a / p
    assert 0 < design_a <= 0.01 and 0 <= a <= design_a
    assert abs(estimated_a) <= 2*design_a
    m = int(np.ceil(np.log2(4 / (p*design_a))))
    central = np.array([comb(2*k, k) / 4**k for k in range(m)])
    coeff = np.convolve(central / (2*np.arange(m) + 1), central)[:m]
    poly = np.array([coeff[-1]])
    for c in coeff[-2::-1]:
        poly = np.convolve(poly, [-0.25, 0.5, -0.25])
        poly[len(poly)//2] += c
    taps = np.convolve(poly, [0.5, 0, -0.5])

    def d(theta):
        y = np.sin(theta/2)**2
        return np.sin(theta) * np.polynomial.polynomial.polyval(y, coeff)

    def error(theta):
        t = eps*theta
        return np.hypot(-2*np.sin(t/2)**2 + estimate*d(theta+np.pi)*np.sin(t),
                        np.sin(t) - estimate*d(theta)*np.cos(t))

    theta = 2*np.pi*np.fft.fftfreq(n)
    theta = theta[np.abs(theta) < p]
    j = np.arange(n)
    parity = 1 - 2*(j % 2)
    raw = np.exp(1j*(j + eps*parity)[:, None]*theta) / np.sqrt(n)
    derivative = sum(c*np.roll(raw, k, axis=0) for k, c in enumerate(taps))
    corrected = np.roll(raw, m, axis=0) - estimate*np.roll(parity, m)[:, None]*derivative
    target = np.exp(1j*(j - m)[:, None]*theta) / np.sqrt(n)
    observed = np.linalg.svd(corrected - target, compute_uv=False)
    residual = np.max(np.abs(observed - np.sort(error(theta))[::-1]))
    dense = np.linspace(-p, p, 50001)
    assert np.max(np.abs(d(dense)-dense)) <= p*design_a/2 + 1e-14
    grid_error = np.max(error(dense))
    lower, upper = period_two_error_bracket(a, estimated_a, m)
    assert lower <= grid_error + 1e-14 and grid_error <= upper + 1e-14
    assert residual < 2e-13
    assert abs(grid_error - abs(a-estimated_a)) <= 3*design_a**2 + 1e-14
    if estimated_a == a == design_a:
        assert grid_error <= 2*a*a < np.sin(a)
    return 2*m, grid_error, residual


def period_two_error_bracket(a, estimated_a, m):
    """Evaluate the analytic endpoint lower bound and uniform upper bound."""
    p = np.pi / 2
    c = 1.0
    edge_d = c
    for k in range(1, m+1):
        c *= 2*k / (2*k+1)
        if k < m:
            edge_d += c * 2.0**(-k)
    tail = c * 2.0**(1-m)
    edge_product = estimated_a * edge_d / p
    lower = np.hypot(-2*np.sin(a/2)**2 - edge_product*np.sin(a),
                     np.sin(a) - edge_product*np.cos(a))
    upper = np.hypot(a*a/2 + abs(estimated_a)*a,
                     abs(a-estimated_a) + abs(estimated_a)*tail/p
                     + a**3/6 + abs(estimated_a)*a*a/2)
    return lower, upper


def check_period_two_exact_thresholds():
    """Check the manuscript's two strict comparisons with rational arithmetic."""
    a = Fraction(1, 100)
    bias = Fraction(1, 10000)
    p_lower = Fraction(157, 100)
    c8 = Fraction(1)
    for k in range(1, 9):
        c8 *= Fraction(2*k, 2*k+1)
    tail_bound = Fraction(2341, 1000000)
    assert c8 / 128 < tail_bound
    b_max = a + bias
    x = a*a/2 + b_max*a
    y = bias + b_max*tail_bound/p_lower + a**3/6 + b_max*a*a/2
    assert x*x + y*y < Fraction(191, 1000000)**2 < (2*a*a)**2
    b = Fraction(11, 1000)
    mirror_lower = b*(1-tail_bound/p_lower)*(1-a*a/2) - a
    assert mirror_lower > Fraction(98, 100000) > 2*a*a

    center = Fraction(99, 10000)
    left, right = center-center**2, center+center**2
    assert 4 < 256*p_lower*right and 128*Fraction(8, 5)*right < 4
    x = right**2/2 + center*right
    y = center**2 + center*tail_bound/p_lower + right**3/6 + center*right**2/2
    assert x*x+y*y < Fraction(1873, 10**7)**2 < (2*left**2)**2


def check_period_two_second_order():
    """Check pointwise and interval-uniform small-skew asymptotics."""
    max_error = 0.0
    max_width = 0.0
    cases = 0
    for a in (1e-3, 1e-5, 1e-7):
        for scale in (1, 2):
            for bias in (-1.5, -1., 0., 1., 1.5):
                b = a + bias*a*a
                order, grid, _ = check_period_two_correction(
                    a, design_a=scale*a, estimated_a=b)
                lo, hi = np.array(period_two_error_bracket(a, b, order//2))/a**2
                assert lo - 1e-8 <= grid/a**2 <= hi + 1e-8
                cases += 1
                if a == 1e-7:
                    assert lo > 2 if abs(bias) == 1.5 else hi < 2
                    max_error = max(max_error, abs(grid/a**2-np.hypot(1.5, bias)))
                    max_width = max(max_width, hi-lo)

    count = 0
    interval_width = 0.0
    interval_error = 0.0
    p = np.pi/2
    for center in (1e-3, 1e-5, 1e-7):
        for kappa in (0., .5, 1., 1.5, np.sqrt(7)/2, 2.):
            left = center-kappa*center**2
            right = center+kappa*center**2
            m = int(np.ceil(np.log2(4/(p*right))))
            c_m = np.prod([2*k/(2*k+1) for k in range(1, m+1)])
            tail = c_m*2.0**(1-m)
            for bias in (-1., 0., 1.):
                b = center+bias*center**2
                lo = max(period_two_error_bracket(a, b, m)[0] for a in (left, right))
                worst_bias = max(abs(left-b), abs(right-b))
                hi = np.hypot(right**2/2+abs(b)*right,
                              worst_bias+abs(b)*tail/p+right**3/6+abs(b)*right**2/2)
                observed = 0.0
                for a in np.unique(np.linspace(left, right, 5)):
                    _, grid, _ = check_period_two_correction(
                        a, design_a=right, estimated_a=b)
                    observed = max(observed, grid)
                assert (lo-observed)/center**2 <= 1e-8
                assert (observed-hi)/center**2 <= 1e-8
                count += 1
                if center == 1e-7:
                    limit = np.hypot(1.5, kappa+abs(bias))
                    interval_width = max(interval_width, (hi-lo)/center**2)
                    interval_error = max(interval_error, abs(observed/center**2-limit))
                    if bias == 0 and kappa < np.sqrt(7)/2:
                        assert hi < 2*left**2
                    if bias == 0 and kappa > np.sqrt(7)/2:
                        assert lo > 2*right**2
    assert max_error < .12 and max_width < .25
    assert interval_error < .12 and interval_width < .25
    return cases, max_error, max_width, count, interval_error, interval_width


def check_period_two_critical_width():
    """Two-witness feasibility check at kappa=sqrt(7)/2 in scaled coordinates."""
    p = np.pi/2
    kappa = np.sqrt(7)/2
    gaps = []
    for m in (128, 512, 1024):
        # p*center = 6*2**(-m) realizes the prescribed order m.
        center = np.ldexp(6/p, -m)
        coeff = np.empty(m+64)
        coeff[0] = 1
        for k in range(1, len(coeff)):
            coeff[k] = coeff[k-1]*2*k/(2*k+1)

        def allowed_bias(s, theta):
            x = np.sin(theta/2)**2
            tail = np.polynomial.polynomial.polyval(x, coeff[m:])
            tail /= np.polynomial.polynomial.polyval(x, coeff)
            # Keep tau/center representable even when center**2 underflows.
            scaled_tau = tail*np.exp(m*np.log(2*x))*p/6
            ratio = theta/p
            image = -(np.pi-theta)
            image_d = np.sin(image)*np.polynomial.polynomial.polyval(
                np.sin(image/2)**2, coeff[:m])
            # At these scales, dropping O(center) after normalization is
            # far below floating-point resolution. Evaluate the two components
            # as a vector affine in beta=(b-center)/center**2.
            direct = -ratio**2/2 + ratio*image_d/p
            mirror = ratio*(s+scaled_tau)
            assert abs(direct) < 2
            span = np.sqrt(4-direct**2)
            return (mirror-span)/ratio, (mirror+span)/ratio

        lower, _ = allowed_bias(kappa, p)
        _, upper = allowed_bias(-kappa, p-np.log(m)/(2*m))
        assert center < 1e-36
        gaps.append(lower-upper)
    assert gaps[-1] > 0
    return gaps


def extract_periodic_blocks(matrix, omega, n, q):
    """Partition the computed direct matrix and verify off-block sparsity."""
    k_all = 2 * np.pi * np.fft.fftfreq(n)
    active_idx = np.flatnonzero(np.abs(k_all) < omega)
    pos = {int(idx): j for j, idx in enumerate(active_idx)}
    classes = {}
    for idx in range(n):
        classes.setdefault(int(idx) % (n // q), []).append(int(idx))
    blocks = []
    covered = []
    for inds in classes.values():
        cols = [idx for idx in inds if idx in pos]
        if not cols:
            continue
        row_loc = inds
        col_loc = [pos[idx] for idx in cols]
        blocks.append(matrix[np.ix_(row_loc, col_loc)])
        covered.extend(col_loc)
    # All entries outside the same residue class must vanish by q-periodicity.
    labels_rows = np.array([int(idx) % (n // q) for idx in range(n)])
    labels_cols = np.array([int(idx) % (n // q) for idx in active_idx])
    off = labels_rows[:, None] != labels_cols[None, :]
    if np.max(np.abs(matrix[off]), initial=0.0) > 2e-12:
        raise AssertionError("periodic Fourier matrix is not block diagonal")
    return blocks


def main():
    n = 512
    for delta in (0.0, 0.04, 0.37, 0.5, 0.91, 1.0):
        # At the half-band and full-Nyquist endpoints, both branches
        # simplify to these closed forms (T=1).
        assert np.isclose(analytic_norm(np.pi / 2, delta),
                          2 * np.sin(np.pi * delta / 4), atol=1e-12)
        assert np.isclose(analytic_norm(np.pi, delta),
                          2 * np.sin(np.pi * delta / 2), atol=1e-12)
    fractions = (0.23, 0.5, 0.51, 0.7, 0.95, 1.0)
    deltas = (0.0, 0.04, 0.37, 0.5, 0.91, 1.0)
    max_full_gap = max_lp_gap = max_frame_error = 0.0
    for frac in fractions:
        for delta in deltas:
            omega = frac * np.pi
            exact = analytic_norm(omega, delta)
            exact_lp = 2 * np.sin(omega * delta / 2) ** 2 if frac <= 0.5 else exact
            direct, direct_lp, frame_lo, frame_hi = direct_metrics(omega, delta, n)
            gaps = (exact - direct, exact_lp - direct_lp)
            # The nearest discrete frequency below the band edge is within
            # 2*pi/n. In a paired block each column derivative has norm delta,
            # so the Frobenius Lipschitz bound is sqrt(2)*delta per radian.
            slack = np.sqrt(2) * delta * 2 * np.pi / n
            assert all(-1e-10 <= gap <= slack + 1e-10 for gap in gaps), (
                frac, delta, gaps, slack)
            max_full_gap = max(max_full_gap, gaps[0])
            max_lp_gap = max(max_lp_gap, gaps[1])
            frame_dev = abs(np.sin(np.pi * delta)) if frac > 0.5 else 0.0
            frame_error = max(abs(frame_lo - (1 - frame_dev)),
                              abs(frame_hi - (1 + frame_dev)))
            assert frame_error <= 1e-10, (frac, delta, frame_lo, frame_hi)
            max_frame_error = max(max_frame_error, frame_error)
            if frac == 0.7 and delta == 0.37:
                fixed = 2 * np.sin(omega * delta / 2)
                assert direct > fixed
                print(f"strict counterexample: alternating={direct:.8f}, fixed={fixed:.8f}")
    print(f"{len(fractions) * len(deltas)} cases, N={n}: "
          f"max norm gaps full={max_full_gap:.8f}, low-pass={max_lp_gap:.8f}; "
          f"max squared frame-bound residual={max_frame_error:.3e}")
    print("Isolated tone column formulas and coherent gain bound passed in all 36 cases")

    # A real tone at exactly fs/4 is a coherent two-column input in the DFT.
    phase = np.array([-np.pi / 4, 0.0, 0.3, np.pi / 4])
    sample = np.arange(4)[:, None]
    nominal = np.cos(np.pi / 2 * sample + phase)
    for delta in deltas:
        shifted = np.cos(np.pi / 2 * (sample + (-1) ** sample * delta) + phase)
        rms_ratio = np.linalg.norm(shifted - nominal, axis=0) / np.linalg.norm(nominal, axis=0)
        u, v = np.cos(np.pi * delta / 2), np.sin(np.pi * delta / 2)
        np.testing.assert_allclose(rms_ratio ** 2, 2 * (1 - u) * (1 + v * np.sin(2 * phase)),
                                   atol=2e-14, rtol=0)
        assert abs(rms_ratio[-1] - (1 - u + v)) <= 2e-14
    print("24 real fs/4 tone phase cases passed using direct samples")
    print(f"16 coherent real two-tone cases passed, max residual={check_coherent_pair():.3e}")
    packet_deficit, packet_tail = check_finite_energy_band_edge_packets()
    print(f"12 finite-energy edge packets passed, max truncation difference={packet_deficit:.3e}, "
          f"max analytic tail allowance={packet_tail:.3e}")
    print(f"72 fixed-magnitude phase cases passed (both outputs), max residual={check_fixed_magnitude_phases():.3e}")
    print(f"36 below-threshold residual inner products passed, max residual={check_residual_inner_product():.3e}")
    print(f"24 reference-clock cases passed, max residual={check_reference_clock():.3e}")
    print(f"36 noisy minimax cases passed, max residual={check_noisy_minimax():.3e}")

    # Finite-record q-periodic extension: direct matrix versus its exact blocks.
    periodic_cases = (
        (2, (0.37, -0.37)),
        (3, (0.0, 0.25, -0.25)),
        (4, (0.0, 0.22, 0.0, -0.22)),
        (4, (0.18, -0.18, 0.18, -0.18)),
    )
    periodic_rows = []
    for q, offsets in periodic_cases:
        for frac in (0.35, 0.7, 0.95):
            omega = frac * np.pi
            periodic_n = 516  # divisible by both q=3 and q=4
            full = periodic_jitter_matrix(omega, offsets, periodic_n)
            formula = periodic_block_formula(omega, offsets, periodic_n)
            assert np.allclose(full, formula, atol=2e-12), (
                q, offsets, frac, np.max(np.abs(full - formula)))
            full_norm = np.linalg.svd(full, compute_uv=False)[0]
            blocks = extract_periodic_blocks(full, omega, periodic_n, q)
            block_norm = max(np.linalg.svd(b, compute_uv=False)[0]
                             for b in blocks)
            assert np.isclose(full_norm, block_norm, atol=2e-12), (
                q, offsets, frac, full_norm, block_norm)
            if (q, frac) in ((2, 0.7), (3, 0.7), (4, 0.7)):
                periodic_rows.append((q, frac, full_norm, block_norm))
    for row in periodic_rows:
        print(f"q={row[0]}, bandwidth/pi={row[1]:.2f}: "
              f"direct={row[2]:.8f}, block={row[3]:.8f}")
    print("12 periodic-jitter matrix/block cases passed")

    # These include the exact half-band boundary that a grid with <= misread.
    for frac in fractions:
        for delta in deltas:
            omega = frac * np.pi
            exact = analytic_norm(omega, delta)
            exact_lp = 2 * np.sin(omega * delta / 2) ** 2 if frac <= 0.5 else exact
            for lowpass, target in ((False, exact), (True, exact_lp)):
                lo, hi = periodic_fiber_bounds(frac, (delta, -delta), lowpass=lowpass)
                assert lo - 2e-12 <= target <= hi + 2e-12, (
                    frac, delta, lowpass, lo, target, hi)
    print("72 continuous q=2 closed-form checks inside analytic grid bounds")

    for q, offsets in periodic_cases:
        lo, hi = periodic_fiber_bounds(0.7, offsets)
        print(f"continuous q={q}, bandwidth/pi=0.70: {lo:.8f} <= norm <= {hi:.8f}")

    # The second pattern has minimal period six and harmonics 2, 3 and 4.
    patterns = ((1, -0.5, -0.5),
                (1.25, -0.75, -0.25, 0.75, -0.25, -0.75),
                (1, -1, 1, -1))
    for pattern in patterns:
        q = len(pattern)
        a = np.asarray(pattern, dtype=float)
        alpha = np.fft.fft(a) / q
        active_h = [j for j in range(1, q) if abs(alpha[j]) > 1e-10]
        d = min(min(j, q - j) for j in active_h)
        threshold = Fraction(d, q)
        if q == 6:
            assert threshold == Fraction(1, 3)
            assert all(not np.array_equal(a, np.roll(a, p)) for p in range(1, q))
        for frac in (Fraction(9, 10) * threshold, threshold, Fraction(101, 100) * threshold):
            tau = 0.001
            power = 2 if frac <= threshold else 1
            c1 = lp_derivative_norm(frac, a, 1)
            assert (c1 < 1e-10 if power == 2 else c1 > 1e-4), (q, frac, c1)
            coef = c1 if power == 1 else lp_derivative_norm(frac, a, 2) / 2
            if power == 2:
                assert coef + 1e-12 >= (np.pi * float(frac)) ** 2 * np.mean(a ** 2) / 2
            for scale in (tau, 2 * tau):
                lo, hi = periodic_fiber_bounds(frac, scale * a, lowpass=True)
                x = np.pi * float(frac) * np.max(np.abs(a)) * scale
                remainder = np.exp(x) * x ** (power + 1) / (2 if power == 1 else 6)
                assert lo <= coef * scale ** power + remainder + 1e-12, (q, frac, lo)
                assert hi >= coef * scale ** power - remainder - 1e-12, (q, frac, hi)
            print(f"q={q}, bandwidth/pi={float(frac):.6f}: "
                  f"leading order={power}, coefficient={coef:.8f}")

    # Closed-form first-order coefficient just above the lowest harmonic edge.
    # For a real zero-mean pattern with shortest harmonic d, only the pair of
    # fibers separated by d can overlap when Ω <= (d+1)h/q.
    coefficient_cases = (
        (np.asarray((1, -0.5, -0.5), dtype=float),
         (Fraction(17, 50), Fraction(2, 3))),
        (np.asarray((1.25, -0.75, -0.25, 0.75, -0.25, -0.75)),
         (Fraction(101, 300), Fraction(1, 2))),
        (np.asarray((1, 0, -1, 0), dtype=float),
         (Fraction(2, 5), Fraction(1, 2))),
    )
    for a, bandwidths in coefficient_cases:
        q = len(a)
        alpha = np.fft.fft(a) / q
        d = min(min(j, q-j) for j in range(1, q)
                if abs(alpha[j]) > 1e-10)
        for frac in bandwidths:
            assert Fraction(d, q) < frac <= Fraction(d + 1, q)
            exact_c = np.pi * float(frac) * abs(alpha[d])
            computed_c = lp_derivative_norm(frac, a, 1)
            assert np.isclose(computed_c, exact_c, rtol=2e-12), (
                q, d, frac, computed_c, exact_c)
    print("six exact first-order coefficient checks passed "
          "for q=3,4,6, including upper endpoints")

    # Regression: keep tiny positive-width cells, but never create spurious ones.
    a = np.r_[1.0, -1.0, np.zeros(15)]
    edge = Fraction(1, 17)
    tiny = Fraction(1, 2 ** 60)
    for frac in (edge - tiny, edge):
        assert max(len(cols) for _, _, cols in fiber_intervals(frac, 17)) == 1
        assert lp_derivative_norm(frac, a, 1) < 1e-15
        lo, hi = periodic_fiber_bounds(frac, 1e-6 * a, lowpass=True)
        target = 4 * np.sin(np.pi * float(frac) * 1e-6 / 2) ** 2 / 17
        assert np.isclose(lo, target, rtol=1e-10, atol=0) and hi < 2e-11, (lo, hi, target)
    assert max(len(cols) for _, _, cols in fiber_intervals(edge + tiny, 17)) == 2
    assert lp_derivative_norm(edge + tiny, a, 1) > 3e-3
    assert periodic_fiber_bounds(edge + tiny, 1e-6 * a, lowpass=True)[0] > 3e-9
    frac = Fraction(1, 2) + tiny
    assert np.isclose(lp_derivative_norm(frac, [1, -1, 1, -1], 1), np.pi / 2)
    print("Narrow-overlap regressions passed on both sides of the threshold")

    # The touching-band optimum uses pure gain, not the guarded majority FIR.
    for a in (0.01, 0.1, 0.5):
        theta = np.linspace(-np.pi/2, np.pi/2, 200001)
        h0 = np.full_like(theta, np.cos(a))
        direct = np.cos(a * theta / (np.pi/2)) * h0 - 1
        image = np.sin(a * theta / (np.pi/2)) * h0
        assert np.max(np.hypot(direct, image)) <= np.sin(a) + 2e-12
        assert abs(np.hypot(direct[0], image[0]) - np.sin(a)) < 2e-12

    # Guarded FIR: degree 2m and delay m give error <= 2 a^2.
    for p in (np.pi/6, np.pi/3, 1.4):
        for a in (0.01, 0.05, 0.1):
            m = 1
            while np.sin(p)**m > a**2:
                m += 2
            err = fir_error_grid(p, a, m, points=50001)
            assert err <= 2*a*a + 2e-7, (p, a, m, err)
            print(f"FIR guard p={p:.4f}, a={a:g}: order={2*m}, taps={2*m+1}, "
                  f"grid error={err:.8g}, target={2*a*a:.8g}")
    print("FIR touching-edge and logarithmic-order regressions passed")
    check_complementary_halfband_objective()
    check_touching_gain_cap()
    check_projected_gain()
    check_weighted_touching_error()
    check_touching_image_cap()
    check_touching_componentwise_minimax()
    check_touching_scalar_projection()
    check_touching_grid_interpolation()
    check_chan_shared_fir()
    check_shared_fir_polyphase()
    check_nguyen_do_synthesis_convention()
    check_ponnuru_madhow_shared_equalizer()
    check_finite_error_normalization()
    check_diagonal_half_rate_fir()
    check_phase_dependence()
    check_cascade_shift_invariance()
    check_reference_phase_fir()

    # Exercise nonzero delay and nonsymmetric FIRs as well as the construction.
    err = []
    for p in (np.pi/6, np.pi/3, np.pi/2):
        for a in (0.01, 0.3):
            err.append(check_fir_time_domain(p, a, [0.8, -0.2, 0.15, 0.05], 1))
            err.append(check_fir_time_domain(p, a, [0.0, 0.0, np.cos(a)], 2))
            for m in (1, 3, 9):
                taps = majority_taps(m)
                grid = np.linspace(-np.pi, np.pi, 129)
                zero_phase = np.exp(-1j * grid[:, None] * (np.arange(2*m+1)-m)) @ taps
                assert np.max(np.abs(zero_phase - majority_response(grid, m))) < 2e-13
                err.append(check_fir_time_domain(p, a, taps, m))
    print(f"{len(err)} direct sampling/convolution FIR checks, max SVD residual {max(err):.3e}")

    # Uniform two-parameter guard construction (the dense grid is a check,
    # while the theorem's continuous bound is analytic).
    weight_cases, weight_residual = check_poisson_weights()
    print(f"{weight_cases} Poisson arc quadratures, max residual {weight_residual:.3e}")
    gain_lower, weighted_lower, upper, sampled, gain_upper, residual = check_zero_delay_gain()
    print(f"D=0 gain lower bounds at a=g=0.01: log10(1+M)>={gain_lower:.6f} "
          f"(center), >={weighted_lower:.6f} (weighted); 12 quadrature checks passed")
    print(f"D=0 example at p=pi/6, a=0.01: order=24, error with grid margin={upper:.8g}, "
          f"gain in [{sampled:.6f}, {gain_upper:.6f}], direct SVD residual={residual:.3e}")
    legendre_full_residuals = []
    for p, expected_integer in ((np.pi/3, 5), (1.4, 15), (np.pi/2 - 0.01, 241)):
        order, taps_count, err, lower, stronger = uniform_guard_fir_check(p, 0.01, points=50001)
        integer_lower = 2 * int(np.ceil((stronger - 1) / 2)) + 1
        assert taps_count == order + 1 and err < 2e-4 and integer_lower == expected_integer
        print(f"uniform guard p={p:.6f}: order={order}, taps={taps_count}, "
              f"grid error={err:.8g}, target=0.0002, "
              f"order lower bounds={lower:.6f} (simple), {stronger:.6f} (refined), "
              f"{integer_lower} (rounded)")
        legendre_order, m, ripple, legendre_err = legendre_guard_fir_check(p, 0.01)
        assert integer_lower <= legendre_order < order
        legendre_full_residuals.append(check_legendre_taps(p, 0.01, m))
        print(f"Legendre guard p={p:.6f}: order={legendre_order}, m={m}, "
              f"ripple bound={ripple:.8g}, grid error={legendre_err:.8g}")
        ch_order, ch_ripple, ch_err, ch_residual, norm_err = chebyshev_resolvent_fir_check(p, 0.01)
        assert integer_lower <= ch_order <= legendre_order
        g = np.pi/2 - p
        assert ch_order <= 5*np.log(100)/g
        print(f"Chebyshev resolvent guard p={p:.6f}: order={ch_order}, "
              f"ripple bound={ch_ripple:.8g}, grid error={ch_err:.8g}, "
              f"direct SVD residual={ch_residual:.3e}")
        delay_lower = fir_delay_lower_bound(p, 0.01, 1, 2*g, 0.75)
        assert delay_lower <= ch_order//2
        if np.isclose(g, 0.01):
            assert np.ceil(delay_lower) == 49 and ch_order//2 == 991
        print(f"Unit-gain guard g={g:.6f}: delay lower bound={delay_lower:.6f}, "
              f"constructed delay={ch_order//2}, grid error={norm_err:.8g}")
    print("uniform guard Fejer-majority FIR checks passed")
    legendre_residuals = [check_legendre_taps(p, 0.01, m)
                          for p in (np.pi/3, 1.4, np.pi/2-0.01)
                          for m in (1, 3, 8)]
    print(f"9 Legendre tap/DFT/SVD checks, max residual {max(legendre_residuals):.3e}")
    print(f"3 full-order Legendre tap/DFT/SVD checks, max residual "
          f"{max(legendre_full_residuals):.3e}")

    for a in (0.01, 0.003, 0.001):
        order, grid_error, residual = check_period_two_correction(a)
        print(f"zero-guard period-two FIR a={a:g}: order={order}, "
              f"grid error={grid_error:.8g}, direct SVD residual={residual:.3e}")

    calibration_residuals = []
    for design_a in (0.01, 0.001, 0.0001):
        for a, estimated_a in ((0., 0.), (0., design_a),
                               (design_a/2, -2*design_a),
                               (design_a, 0.9*design_a),
                               (design_a, 1.1*design_a),
                               (design_a, design_a - design_a**2),
                               (design_a, design_a + design_a**2),
                               (design_a, 2*design_a)):
            order, e, residual = check_period_two_correction(
                a, design_a=design_a, estimated_a=estimated_a)
            calibration_residuals.append(residual)
            lower, upper = period_two_error_bracket(a, estimated_a, order//2)
            if a == design_a == 0.01:
                if estimated_a == design_a + design_a**2:
                    assert upper < 2*a*a
                if estimated_a == 1.1*design_a:
                    assert lower > 2*a*a
            if a == design_a and estimated_a > a:
                print(f"calibration a={a:g}, estimate={estimated_a:g}: "
                      f"grid error={e:.8g}, bracket=[{lower:.8g}, {upper:.8g}]")
    print(f"{len(calibration_residuals)} calibration mismatch cases passed, "
          f"max direct SVD residual={max(calibration_residuals):.3e}")
    check_period_two_exact_thresholds()
    print("Pointwise and full-interval calibration certificates checked with rational arithmetic")
    cases, deviation, gap, n_intervals, int_dev, int_gap = check_period_two_second_order()
    print(f"{cases} pointwise and {n_intervals} interval second-order cases passed")
    print(f"At a or center=1e-7, max normalized grid-to-limit differences "
          f"pointwise={deviation:.6g}, interval={int_dev:.6g}; "
          f"max normalized bracket widths={gap:.6g}, {int_gap:.6g}")
    critical_gaps = check_period_two_critical_width()
    print("Critical-width two-witness scaled bias gaps (m=128, 512, 1024): "
          + ", ".join(f"{gap:.6g}" for gap in critical_gaps))


if __name__ == "__main__":
    main()
