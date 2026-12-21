"""
Independent Numerical & Monte Carlo Verification of
"Recovering a planar Brownian range from half-plane times"
(Adversarial referee audit script for PPPY Conjecture 1.3 disproof draft)
"""
import math
import numpy as np


def simulate_bm_path(n_steps: int, rng: np.random.Generator):
    """Simulate standard 2D Brownian motion on [0, 1] with n_steps increments."""
    dt = 1.0 / n_steps
    dB = rng.normal(0.0, math.sqrt(dt), size=(n_steps, 2))
    B = np.zeros((n_steps + 1, 2), dtype=np.float64)
    np.cumsum(dB, axis=0, out=B[1:])
    return B, dB, dt


def compute_polar_and_frames(B: np.ndarray, dB: np.ndarray):
    """Compute R_t, Theta_t in [0, 2pi), and orthonormal polar increments dbeta^r, dbeta^theta."""
    B_left = B[:-1]
    R = np.hypot(B_left[:, 0], B_left[:, 1])
    Theta = np.mod(np.arctan2(B_left[:, 1], B_left[:, 0]), 2.0 * math.pi)

    cos_t = np.where(R > 0.0, B_left[:, 0] / np.where(R > 0.0, R, 1.0), 1.0)
    sin_t = np.where(R > 0.0, B_left[:, 1] / np.where(R > 0.0, R, 1.0), 0.0)

    # e_r = (cos, sin), e_theta = (-sin, cos) (counterclockwise)
    dbeta_r = cos_t * dB[:, 0] + sin_t * dB[:, 1]
    dbeta_th = -sin_t * dB[:, 0] + cos_t * dB[:, 1]

    R1 = math.hypot(B[-1, 0], B[-1, 1])
    Theta1 = math.atan2(B[-1, 1], B[-1, 0]) % (2.0 * math.pi)
    return R, Theta, dbeta_r, dbeta_th, R1, Theta1


def ito_Lk_grid(a_grid: np.ndarray, k: int, R, Theta, dbeta_r, dbeta_th, R1, Theta1, dt: float, _cache=None):
    """
    Evaluate the manuscript's Section 1 formula (F_k / L_k) for L_k(a) at all a in a_grid:
      (1/(2pi)) int R^{m-2} dt + 2 R_1^m G_a(Theta_1) - m^2 int R^{m-2} G_a(Theta_t) dt
      - 2m int R^{m-1} G_a(Theta_t) dbeta^r_t - 2 int R^{m-1} G'_a(Theta_t) dbeta^theta_t
    with m = 2k + 2, G_a(theta) = u/2 - u^2/(4pi), G'_a(theta) = 1/2 - u/(2pi),
    u = (theta - a) mod 2pi.

    Uses exact piecewise-polynomial prefix sums over sorted Theta in O(N log N + M),
    exploiting for a, theta in [0, 2pi):
      G_a(theta)  = (theta-a)/2 - (theta-a)^2/(4pi) - (theta-a) * 1_{theta < a}
      G'_a(theta) = 1/2 - (theta-a)/(2pi) - 1_{theta < a}.
    """
    m = 2 * k + 2
    if _cache is not None and "th_s" in _cache:
        th_s = _cache["th_s"]
        R_s = _cache["R_s"]
        dr_s = _cache["dr_s"]
        dth_s = _cache["dth_s"]
    else:
        order = np.argsort(Theta)
        th_s = Theta[order]
        R_s = R[order]
        dr_s = dbeta_r[order]
        dth_s = dbeta_th[order]
        if _cache is not None:
            _cache["th_s"] = th_s
            _cache["R_s"] = R_s
            _cache["dr_s"] = dr_s
            _cache["dth_s"] = dth_s

    Rm2 = R_s ** (m - 2) if m > 2 else np.ones_like(R_s)
    Rm1 = R_s ** (m - 1)
    term0 = (1.0 / (2.0 * math.pi)) * float(np.sum(Rm2)) * dt

    wG = -(m * m) * (Rm2 * dt) - (2.0 * m) * (Rm1 * dr_s)
    wGp = -2.0 * (Rm1 * dth_s)

    a_mod = np.mod(a_grid, 2.0 * math.pi)
    idx = np.searchsorted(th_s, a_mod, side="left")

    wG_th = wG * th_s
    tot_wG = float(np.sum(wG))
    tot_wG_th = float(np.sum(wG_th))
    tot_wG_th2 = float(np.sum(wG_th * th_s))

    cs_wG = np.empty(len(th_s) + 1, dtype=np.float64)
    cs_wG[0] = 0.0
    np.cumsum(wG, out=cs_wG[1:])

    cs_wG_th = np.empty(len(th_s) + 1, dtype=np.float64)
    cs_wG_th[0] = 0.0
    np.cumsum(wG_th, out=cs_wG_th[1:])

    sum_G = (
        0.5 * (tot_wG_th - a_mod * tot_wG)
        - (1.0 / (4.0 * math.pi)) * (tot_wG_th2 - 2.0 * a_mod * tot_wG_th + (a_mod * a_mod) * tot_wG)
        - (cs_wG_th[idx] - a_mod * cs_wG[idx])
    )

    tot_wGp = float(np.sum(wGp))
    tot_wGp_th = float(np.sum(wGp * th_s))
    cs_wGp = np.empty(len(th_s) + 1, dtype=np.float64)
    cs_wGp[0] = 0.0
    np.cumsum(wGp, out=cs_wGp[1:])

    sum_Gp = (0.5 + a_mod / (2.0 * math.pi)) * tot_wGp - (1.0 / (2.0 * math.pi)) * tot_wGp_th - cs_wGp[idx]

    u1 = np.mod(Theta1 - a_mod, 2.0 * math.pi)
    G1 = 0.5 * u1 - (u1 * u1) / (4.0 * math.pi)

    return term0 + 2.0 * (R1 ** m) * G1 + sum_G + sum_Gp


def ito_Lk_grid_bruteforce(a_grid: np.ndarray, k: int, R, Theta, dbeta_r, dbeta_th, R1, Theta1, dt: float):
    """Reference brute-force O(N*M) evaluator to verify the O(N log N + M) prefix-sum implementation."""
    m = 2 * k + 2
    Rm2 = R ** (m - 2) if m > 2 else np.ones_like(R)
    Rm1 = R ** (m - 1)
    term0 = (1.0 / (2.0 * math.pi)) * np.sum(Rm2) * dt
    u = np.mod(Theta[None, :] - a_grid[:, None], 2.0 * math.pi)
    G = 0.5 * u - (u * u) / (4.0 * math.pi)
    Gp = 0.5 - u / (2.0 * math.pi)
    u1 = np.mod(Theta1 - a_grid, 2.0 * math.pi)
    G1 = 0.5 * u1 - (u1 * u1) / (4.0 * math.pi)
    return (
        term0
        + 2.0 * (R1 ** m) * G1
        - (m * m) * (G @ (Rm2 * dt))
        - (2.0 * m) * (G @ (Rm1 * dbeta_r))
        - 2.0 * (Gp @ (Rm1 * dbeta_th))
    )


def hist_Lk_grid(edges: np.ndarray, k: int, R, Theta, dt: float):
    """Direct binned angular occupation density of R^{2k} dt on uniform bin edges."""
    weights = (R ** (2 * k)) * dt if k > 0 else np.full_like(R, dt)
    counts, _ = np.histogram(Theta, bins=edges, weights=weights)
    return counts / np.diff(edges)


def direct_H(a_grid: np.ndarray, th_sorted: np.ndarray, dt: float):
    """Compute H(a) = int_0^1 1_{Theta_t in (a, a+pi)} dt via sorted angles."""
    N = len(th_sorted)
    out = np.empty(len(a_grid), dtype=np.float64)
    for idx, a in enumerate(a_grid):
        a0 = a % (2.0 * math.pi)
        a1 = (a0 + math.pi) % (2.0 * math.pi)
        if a0 < a1:
            c = np.searchsorted(th_sorted, a1, side="left") - np.searchsorted(th_sorted, a0, side="right")
        else:
            c = (N - np.searchsorted(th_sorted, a0, side="right")) + np.searchsorted(th_sorted, a1, side="left")
        out[idx] = c * dt
    return out


def test_section1_ito_vs_histogram(rng):
    print("=" * 72)
    print("CHECK 1: Section 1 Angular Increment / Ito Formula (F_k / L_k)")
    print("=" * 72)
    B_s, dB_s, dt_s = simulate_bm_path(2_000, rng)
    R_s, Th_s, dr_s, dth_s, R1_s, Th1_s = compute_polar_and_frames(B_s, dB_s)
    ag_s = np.linspace(0.0, 2.0 * math.pi, 17)
    for k in [0, 1, 2]:
        fast = ito_Lk_grid(ag_s, k, R_s, Th_s, dr_s, dth_s, R1_s, Th1_s, dt_s)
        brute = ito_Lk_grid_bruteforce(ag_s, k, R_s, Th_s, dr_s, dth_s, R1_s, Th1_s, dt_s)
        assert float(np.max(np.abs(fast - brute))) < 1e-11
    print("  Prefix-sum evaluator verified against brute-force formula (max diff < 1e-11).")

    n_steps = 500_000
    B, dB, dt = simulate_bm_path(n_steps, rng)
    R, Theta, dbeta_r, dbeta_th, R1, Theta1 = compute_polar_and_frames(B, dB)
    cache = {}

    M = 64
    sub = 64
    edges = np.linspace(0.0, 2.0 * math.pi, M + 1)
    fine_a = np.linspace(0.0, 2.0 * math.pi, M * sub, endpoint=False) + (math.pi / (M * sub))

    for k in [0, 1, 2]:
        m = 2 * k + 2
        L_hist = hist_Lk_grid(edges, k, R, Theta, dt)
        L_ito_fine = ito_Lk_grid(fine_a, k, R, Theta, dbeta_r, dbeta_th, R1, Theta1, dt, _cache=cache)
        # Bin-averaged Ito formula directly comparable to bin-averaged empirical density L_hist
        L_ito_avg = L_ito_fine.reshape(M, sub).mean(axis=1)
        corr = float(np.corrcoef(L_hist, L_ito_avg)[0, 1])
        rel_l2 = float(np.linalg.norm(L_ito_avg - L_hist) / np.linalg.norm(L_hist))
        int_ito = float(np.mean(L_ito_fine) * 2.0 * math.pi)
        exact_int = float(np.sum((R ** (2 * k)) * dt))
        Rm2 = R ** (m - 2) if m > 2 else np.ones_like(R)
        ito_res = 2.0 * (R1 ** m) - (m * m) * float(np.sum(Rm2)) * dt - 2.0 * m * float(np.sum((R ** (m - 1)) * dbeta_r))
        print(
            f"  k={k}: corr={corr:.6f}, bin_avg_rel_L2={rel_l2:.5f}, "
            f"int_ito-exact={int_ito - exact_int:+.5f} (pred (pi^2/3)*ito_res={(math.pi**2/3)*ito_res:+.5f})"
        )

    # Check D_0(a) = -H'(a) vs L_0(a) - L_0(a+pi) (bin-averaged over dh)
    a_test = np.linspace(0.0, math.pi, 32, endpoint=False) + math.pi / 64.0
    dh = math.pi / 32.0
    th_sorted = cache["th_s"]
    D0_from_H = -(direct_H(a_test + dh / 2.0, th_sorted, dt) - direct_H(a_test - dh / 2.0, th_sorted, dt)) / dh
    # Average L_0(a)-L_0(a+pi) over the exact same intervals [a-dh/2, a+dh/2]
    fine_half = np.linspace(0.0, math.pi, 32 * 64, endpoint=False) + math.pi / (32 * 128)
    D0_ito_fine = (
        ito_Lk_grid(fine_half, 0, R, Theta, dbeta_r, dbeta_th, R1, Theta1, dt, _cache=cache)
        - ito_Lk_grid(fine_half + math.pi, 0, R, Theta, dbeta_r, dbeta_th, R1, Theta1, dt, _cache=cache)
    )
    D0_ito_avg = D0_ito_fine.reshape(32, 64).mean(axis=1)
    corr_d0 = float(np.corrcoef(D0_from_H, D0_ito_avg)[0, 1])
    rel_d0 = float(np.linalg.norm(D0_from_H - D0_ito_avg) / np.linalg.norm(D0_ito_avg))
    print(f"  D0 = -H' vs L0(a)-L0(a+pi) (matched bin avg): corr={corr_d0:.6f}, rel_L2={rel_d0:.5f}")


def test_section2_mixed_qv(rng):
    print("\n" + "=" * 72)
    print("CHECK 2: Section 2 Mixed Spatial Quadratic Variation eq. (2)")
    print("  Testing sum_{I subset (0,x]} Delta_I D_0 * Delta_I D_k  vs  4 * int_0^x D_{k+1}(a) da")
    print("=" * 72)

    # Part A: 40-path unbiasedness check for k = 0, 1, 2 at x = pi/2 and x = pi (verifying factor 4 and signs)
    n_paths = 40
    n_steps = 250_000
    n_cells = 256  # h = pi * 2^-8
    a_grid = np.linspace(0.0, math.pi, n_cells + 1)

    print(f"\n  --- Part A: {n_paths}-path test at h = pi*2^-8 (N={n_steps:,} steps/path) ---")
    for k in [0, 1, 2]:
        eps_next = (-1) ** (k + 2)
        ratios_half, ratios_full = [], []
        signed_match = 0
        total_nondeg = 0
        for _ in range(n_paths):
            B, dB, dt = simulate_bm_path(n_steps, rng)
            R, Theta, dbeta_r, dbeta_th, R1, Theta1 = compute_polar_and_frames(B, dB)
            c = {}
            D0 = ito_Lk_grid(a_grid, 0, R, Theta, dbeta_r, dbeta_th, R1, Theta1, dt, _cache=c) - ito_Lk_grid(
                a_grid + math.pi, 0, R, Theta, dbeta_r, dbeta_th, R1, Theta1, dt, _cache=c
            )
            if k == 0:
                Dk = D0
            else:
                Dk = ito_Lk_grid(a_grid, k, R, Theta, dbeta_r, dbeta_th, R1, Theta1, dt, _cache=c) + (
                    (-1) ** (k + 1)
                ) * ito_Lk_grid(a_grid + math.pi, k, R, Theta, dbeta_r, dbeta_th, R1, Theta1, dt, _cache=c)
            qv_cum = np.concatenate([[0.0], np.cumsum(np.diff(D0) * np.diff(Dk))])

            for xf, bucket in [(0.5, ratios_half), (1.0, ratios_full)]:
                idx = int(round(xf * n_cells))
                x = xf * math.pi
                lhs = float(qv_cum[idx])
                in1 = (Theta > 0.0) & (Theta <= x)
                in2 = (Theta > math.pi) & (Theta <= x + math.pi)
                rhs = 4.0 * float(np.sum((R ** (2 * k + 2)) * (in1.astype(np.float64) + eps_next * in2.astype(np.float64))) * dt)
                if abs(rhs) > 0.05:
                    bucket.append(lhs / rhs)
                    total_nondeg += 1
                    if lhs * rhs > 0:
                        signed_match += 1
        rh = np.array(ratios_half)
        rf = np.array(ratios_full)
        print(
            f"    k={k} (eps_{k+1}={eps_next:+d}): "
            f"x=0.5pi mean(LHS/RHS)={rh.mean():.4f} +/- {rh.std()/math.sqrt(len(rh)):.4f} (med={np.median(rh):.4f}, n={len(rh)}); "
            f"x=1.0pi mean(LHS/RHS)={rf.mean():.4f} +/- {rf.std()/math.sqrt(len(rf)):.4f} (med={np.median(rf):.4f}, n={len(rf)}); "
            f"sign_match={signed_match}/{total_nondeg}"
        )

    # Part B: Multi-path L^2 convergence rate check across dyadic levels n = 4..9 (verify O(h^{1/2}) RMSE!)
    n_paths_rate = 30
    n_steps_rate = 300_000
    levels = [4, 5, 6, 7, 8, 9]
    sq_errs = {k: {ng: [] for ng in levels} for k in [0, 1]}
    ratios_by_lvl = {k: {ng: [] for ng in levels} for k in [0, 1]}
    for _ in range(n_paths_rate):
        B, dB, dt = simulate_bm_path(n_steps_rate, rng)
        R, Theta, dbeta_r, dbeta_th, R1, Theta1 = compute_polar_and_frames(B, dB)
        c = {}
        # Evaluate once on finest grid 2^9 and subsample for coarser dyadic grids
        ag_fine = np.linspace(0.0, math.pi, (1 << 9) + 1)
        D0_fine = ito_Lk_grid(ag_fine, 0, R, Theta, dbeta_r, dbeta_th, R1, Theta1, dt, _cache=c) - ito_Lk_grid(
            ag_fine + math.pi, 0, R, Theta, dbeta_r, dbeta_th, R1, Theta1, dt, _cache=c
        )
        D1_fine = ito_Lk_grid(ag_fine, 1, R, Theta, dbeta_r, dbeta_th, R1, Theta1, dt, _cache=c) + ito_Lk_grid(
            ag_fine + math.pi, 1, R, Theta, dbeta_r, dbeta_th, R1, Theta1, dt, _cache=c
        )
        in1 = (Theta > 0.0) & (Theta <= math.pi)
        in2 = Theta > math.pi
        rhs0 = 4.0 * float(np.sum((R ** 2) * (in1.astype(np.float64) + in2.astype(np.float64))) * dt)
        rhs1 = 4.0 * float(np.sum((R ** 4) * (in1.astype(np.float64) - in2.astype(np.float64))) * dt)
        for ng in levels:
            step = 1 << (9 - ng)
            D0 = D0_fine[::step]
            D1 = D1_fine[::step]
            lhs0 = float(np.sum(np.diff(D0) * np.diff(D0)))
            lhs1 = float(np.sum(np.diff(D0) * np.diff(D1)))
            sq_errs[0][ng].append((lhs0 - rhs0) ** 2)
            sq_errs[1][ng].append((lhs1 - rhs1) ** 2)
            if abs(rhs0) > 0.05:
                ratios_by_lvl[0][ng].append(lhs0 / rhs0)
            if abs(rhs1) > 0.05:
                ratios_by_lvl[1][ng].append(lhs1 / rhs1)

    print(f"\n  --- Part B: {n_paths_rate}-path L^2 convergence rate across dyadic levels n=4..9 (x=pi, theory: RMSE ~ 2^(-n/2)) ---")
    for k in [0, 1]:
        rmses = [math.sqrt(float(np.mean(sq_errs[k][ng]))) for ng in levels]
        means = [float(np.mean(ratios_by_lvl[k][ng])) for ng in levels]
        # Empirical slope of log2(RMSE) vs n (theoretical slope = -0.50)
        slope = float(np.polyfit(levels, np.log2(rmses), 1)[0])
        parts = [f"n={ng}: RMSE={r:.4f} (mean_ratio={m:.3f})" for ng, r, m in zip(levels, rmses, means)]
        print(f"    k={k} (empirical slope={slope:.3f}, theory=-0.500): " + "; ".join(parts))

    # Part C: Pure end-to-end check from ONLY H(a) finite differences (no Ito formula at all!)
    print("\n  --- Part C: Pure end-to-end check from H(a) ONLY (no Ito formula): 15 paths ---")
    # Choose QV mesh h = pi/128 and derivative stencil delta = h/16 = pi/2048 on N=1,000,000 steps
    # Theory for boxcar-smoothed derivative at ratio delta/h: E[QV(D0_H)/QV(D0_ito)] ~ 1 - delta/(3h) = 47/48 = 0.9792
    nc_qv = 128
    ag_qv = np.linspace(0.0, math.pi, nc_qv + 1)
    delta = (math.pi / nc_qv) / 16.0
    ratios_H, ratios_ito, ratios_H_over_ito = [], [], []
    for _ in range(15):
        B, dB, dt = simulate_bm_path(1_000_000, rng)
        R, Theta, dbeta_r, dbeta_th, R1, Theta1 = compute_polar_and_frames(B, dB)
        c = {}
        D0_ito = ito_Lk_grid(ag_qv, 0, R, Theta, dbeta_r, dbeta_th, R1, Theta1, dt, _cache=c) - ito_Lk_grid(
            ag_qv + math.pi, 0, R, Theta, dbeta_r, dbeta_th, R1, Theta1, dt, _cache=c
        )
        th_sorted = c["th_s"]
        D0_H = -(direct_H(ag_qv + 0.5 * delta, th_sorted, dt) - direct_H(ag_qv - 0.5 * delta, th_sorted, dt)) / delta
        lhs_H = float(np.sum(np.diff(D0_H) ** 2))
        lhs_ito = float(np.sum(np.diff(D0_ito) ** 2))
        rhs = 4.0 * float(np.sum(R ** 2) * dt)
        ratios_H.append(lhs_H / rhs)
        ratios_ito.append(lhs_ito / rhs)
        ratios_H_over_ito.append(lhs_H / lhs_ito)
    rH = np.array(ratios_H)
    rI = np.array(ratios_ito)
    rHI = np.array(ratios_H_over_ito)
    print(
        f"    x=pi (h=pi/128, delta=h/16): "
        f"mean(QV_H/RHS)={rH.mean():.4f} +/- {rH.std()/math.sqrt(len(rH)):.4f}, "
        f"mean(QV_ito/RHS)={rI.mean():.4f} +/- {rI.std()/math.sqrt(len(rI)):.4f}, "
        f"mean(QV_H/QV_ito)={rHI.mean():.4f} (boxcar theory 47/48=0.9792)"
    )


def test_section3_signed_measure_moments(rng):
    print("\n" + "=" * 72)
    print("CHECK 3: Section 3 Signed Measure Moment Identity eq. (3)")
    print("=" * 72)
    n_steps = 250_000
    B, dB, dt = simulate_bm_path(n_steps, rng)
    R, Theta, dbeta_r, dbeta_th, R1, Theta1 = compute_polar_and_frames(B, dB)
    cache = {}

    sigma = np.where(Theta < math.pi, 1.0, -1.0)
    a_t = np.where(Theta < math.pi, Theta, Theta - math.pi)
    y_t = sigma * (R ** 2)

    B_rec_x = np.sign(y_t) * np.sqrt(np.abs(y_t)) * np.cos(a_t)
    B_rec_y = np.sign(y_t) * np.sqrt(np.abs(y_t)) * np.sin(a_t)
    max_rec_err = float(np.max(np.hypot(B_rec_x - B[:-1, 0], B_rec_y - B[:-1, 1])))
    print(f"  Max pointwise reconstruction error |sgn(y)sqrt(|y|)e^(ia) - B_t|: {max_rec_err:.3e}")

    tests = [
        ("q(a)=1", lambda a: np.ones_like(a)),
        ("q(a)=cos(a)", np.cos),
        ("q(a)=a^2", lambda a: a * a),
        ("q(a)=sin(3a)", lambda a: np.sin(3.0 * a)),
    ]
    a_grid = np.linspace(0.0, math.pi, 1024, endpoint=False) + math.pi / 2048.0
    da = math.pi / 1024.0
    for k in [0, 1, 2, 3]:
        Lk_a = ito_Lk_grid(a_grid, k, R, Theta, dbeta_r, dbeta_th, R1, Theta1, dt, _cache=cache)
        Lk_api = ito_Lk_grid(a_grid + math.pi, k, R, Theta, dbeta_r, dbeta_th, R1, Theta1, dt, _cache=cache)
        Dk_grid = Lk_a + ((-1) ** (k + 1)) * Lk_api
        max_diff = 0.0
        for _, qfn in tests:
            lhs_rho = float(np.sum(sigma * qfn(a_t) * (y_t ** k)) * dt)
            rhs_exact = float(np.sum(qfn(a_t) * (sigma ** (k + 1)) * (R ** (2 * k))) * dt)
            rhs_Dk_quad = float(np.sum(qfn(a_grid) * Dk_grid) * da)
            assert abs(lhs_rho - rhs_exact) < 1e-12
            max_diff = max(max_diff, abs(lhs_rho - rhs_Dk_quad))
        print(f"  k={k}: exact algebraic diff=0.0, max quadrature diff vs Ito D_k (1024 pts) = {max_diff:.5f}")


def test_section6_gaussian_kernel_product(rng):
    print("\n" + "=" * 72)
    print("CHECK 4: Section 6 Gaussian Kernel Product Formula (Section 6)")
    print("=" * 72)
    pairs = [
        ((0.125, 0.75), (0.20, 0.85), 0.02),
        ((0.15, 0.80), (0.15, 0.80), 0.05),
        ((0.125, 0.875), (0.25, 0.75), 0.01),
        ((0.18, 0.76), (0.22, 0.82), 0.005),
    ]
    n_mc = 400_000
    for (s, t), (sp, tp), eps in pairs:
        lenI = t - s
        lenIp = tp - sp
        ov = max(0.0, min(t, tp) - max(s, sp))
        formula_val = ((2.0 * math.pi) ** -2) / ((lenI + eps) * (lenIp + eps) - ov * ov)

        denom_diff = abs(s - sp) + abs(t - tp)
        bound_val = 1.0 / (2.0 * (math.pi ** 2) * denom_diff) if denom_diff > 0 else float("inf")

        cov = np.array([[lenI, ov], [ov, lenIp]], dtype=np.float64)
        L = np.linalg.cholesky(cov)
        Z1 = rng.standard_normal((n_mc, 2)) @ L.T
        Z2 = rng.standard_normal((n_mc, 2)) @ L.T
        normX2 = Z1[:, 0] ** 2 + Z2[:, 0] ** 2
        normY2 = Z1[:, 1] ** 2 + Z2[:, 1] ** 2
        pX = (1.0 / (2.0 * math.pi * eps)) * np.exp(-normX2 / (2.0 * eps))
        pY = (1.0 / (2.0 * math.pi * eps)) * np.exp(-normY2 / (2.0 * eps))
        prod = pX * pY
        mc_mean = float(np.mean(prod))
        mc_se = float(np.std(prod) / math.sqrt(n_mc))
        z_score = (mc_mean - formula_val) / mc_se
        print(
            f"  I=[{s},{t}], I'=[{sp},{tp}], eps={eps}: "
            f"formula={formula_val:.6f}, MC={mc_mean:.6f} +/- {mc_se:.6f} (z={z_score:+.2f}), "
            f"bound={bound_val:.6f} (ok={formula_val <= bound_val + 1e-12})"
        )


if __name__ == "__main__":
    rng = np.random.default_rng(20261221)
    test_section1_ito_vs_histogram(rng)
    test_section2_mixed_qv(rng)
    test_section3_signed_measure_moments(rng)
    test_section6_gaussian_kernel_product(rng)
