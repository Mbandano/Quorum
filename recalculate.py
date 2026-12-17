"""
recalculate
===========

Encapsulation of the notebook's ``recalculate`` driver: it loads the
sweep produced by :func:`fg_hadamard.run_main_calculation` (the quantum
"reference"), evaluates deterministic and Monte-Carlo references of the
same characteristic function, compares the NILT-folded results (CDF and
mean-square difference) and writes the figures / results file.

All subroutines required by ``recalculate`` are defined here:

* ``strip_near_zero``          -- drop (practically) zero entries
* ``annulus_pdf``, ``rayleigh_pdf``, ``uniform_angle_pdf``
* ``check_discrete_pdfs``      -- verify that the discrete PDFs integrate to 1
* ``_inner_integrand``         -- exp(i * B * H * P_fit * cos(th) * w)
* ``_integral_gamma``          -- deterministic mid-point 3-D integral
* ``omega_integral_array``     -- vectorised wrapper
* ``flip_and_conjugate``       -- symmetrise (f, +f)
* ``IntSig_full`` / ``RandXn_full``  -- Monte-Carlo interferer samples
* ``power_cdf``                -- Gil-Pelaez CDF from the 1-D characteristic
                                  function (trapezoidal rule with J1)
* ``compute_msd``              -- mean-square difference of complex arrays

External dependency
-------------------
``MultiInt`` and ``ChFun`` are provided by the project's separate
``MonteCarlo`` module (together with the plotting helpers
``plot_interference`` / ``plot_montecarlo``).  They are imported lazily
inside :func:`recalculate`; compatible callables can also be injected
directly (``multiint=`` / ``chfun=``).

Conventions kept identical to the notebook
------------------------------------------
* the quantum characteristic function is recovered as
  ``Phi = -results_cos + 1j * results_sin``;
* the Monte-Carlo / "original" power-law exponent is ``2 * gamma``
  (see the call to ``MultiInt`` and to ``RandXn_full``);
* both references are rescaled by ``max(Phi)`` before comparison, as
  in the notebook.
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from scipy.special import j1
from scipy.interpolate import interp1d
from scipy.stats import rayleigh, uniform

from fg_hadamard import ModelConfig, scale_s_to_x

__all__ = ["recalculate"]


# ======================================================================
# PDF helpers (one-liners, no square-root tricks)
# ======================================================================
def annulus_pdf(r, xmin, xmax):
    """Uniform-in-area annulus pdf."""
    return 2.0 * np.abs(r) / (xmax ** 2 - xmin ** 2)


def rayleigh_pdf(h, sigma):
    """Rayleigh pdf with scale sigma (truncated later by the grid)."""
    return rayleigh.pdf(h, scale=sigma)


def uniform_angle_pdf(th):
    """Uniform pdf on [0, 2*pi)."""
    return uniform.pdf(th, loc=0.0, scale=2.0 * np.pi)


# ======================================================================
# Tiny utilities
# ======================================================================
def strip_near_zero(val: np.ndarray, omg: np.ndarray,
                    eps: float = 1e-8):
    """Drop values that are (practically) zero."""
    mask = np.abs(val) > eps
    return val[mask], omg[mask]


def compute_msd(a: np.ndarray, b: np.ndarray) -> float:
    """Mean-square difference between two complex arrays."""
    return float(np.mean((np.abs(a) - np.abs(b)) ** 2))


# ======================================================================
# Discrete-PDF consistency check
# ======================================================================
def check_discrete_pdfs(
    d_grid: np.ndarray,
    H_grid: np.ndarray,
    th_grid: np.ndarray,
    dd: float,
    dH: float,
    dth: float,
    xmin: float,
    xmax: float,
    sigma: float,
    max_fading: float,
    eps: float = 1e-6,
) -> None:
    """
    Verify that the discretised PDFs sum to unity (or to the truncated
    Rayleigh integral, for the fading variable).

    Raises a warning if any of the summed probabilities deviates from
    the expected value by more than *eps*.
    """
    import warnings

    w_d = annulus_pdf(d_grid, xmin, xmax) * dd
    w_H = rayleigh_pdf(H_grid, sigma) * dH
    w_th = uniform_angle_pdf(th_grid) * dth

    sum_d = w_d.sum()
    sum_H = w_H.sum()
    sum_th = w_th.sum()

    # The distance and angle PDFs are defined on the whole support,
    # therefore their sums must be about 1.
    if not np.isclose(sum_d, 1.0, atol=eps):
        warnings.warn(
            f"Discrete distance probabilities sum to {sum_d:.6f} "
            f"(expected 1). Check dd or the grid limits."
        )
    if not np.isclose(sum_th, 1.0, atol=eps):
        warnings.warn(
            f"Discrete angle probabilities sum to {sum_th:.6f} "
            f"(expected 1). Check dth or the angular range."
        )

    # The Rayleigh pdf is truncated at max_fading.  Its analytical
    # integral over [0, max_fading] is 1 - exp(-max_fading^2/(2 sigma^2));
    # the sum of the discretised weights should be close to that value.
    rayleigh_trunc_integral = 1.0 - np.exp(-max_fading ** 2 / (2.0 * sigma ** 2))
    if not np.isclose(sum_H, rayleigh_trunc_integral, atol=eps):
        warnings.warn(
            f"Discrete Rayleigh probabilities (truncated at max_fading) "
            f"sum to {sum_H:.6f} (expected {rayleigh_trunc_integral:.6f}). "
            "If you need a unit-mass pdf, renormalise w_H = w_H / sum_H."
        )

    # ----- 3-D joint check ------------------------------------------------
    joint_sum = (w_d[:, None, None]
                 * w_H[None, :, None]
                 * w_th[None, None, :]).sum()
    expected_joint = sum_d * sum_H * sum_th
    if not np.isclose(joint_sum, expected_joint, atol=eps):
        warnings.warn(
            f"Joint probability mass = {joint_sum:.6f}, "
            f"expected {expected_joint:.6f}. "
            "Check that the three grids use consistent step sizes."
        )


# ======================================================================
# Deterministic mid-point integral of the characteristic function
# ======================================================================
def _inner_integrand(w, d, th, H, cheb_power, max_power, B, xmin, xmax):
    """exp(i * phase) with phase = B * H * P_fit(y) * cos(theta) * w."""
    # map distance back to y in [-1, 1] (positive branch here)
    d_ = (np.abs(d) - xmin) / (xmax - xmin)
    P_fit = np.polynomial.chebyshev.chebval(d_, cheb_power) * max_power
    phase = B * H * P_fit * np.cos(th) * w
    return np.exp(1j * phase)


def _integral_gamma(w, cheb_power, cfg: ModelConfig,
                    nbits_x=None, nbits_y=None, nbits_z=None) -> complex:
    """
    Phi(w) via the deterministic mid-point rule, with the same
    discretisation as the original MultiInt routine.
    """
    if nbits_x is None:
        nbits_x = cfg.nbits_x
    if nbits_y is None:
        nbits_y = cfg.nbits_y
    if nbits_z is None:
        nbits_z = cfg.nbits_z

    # 1) 1-D grids
    d_grid = np.linspace(-1.0, 1.0, 2 ** nbits_y, endpoint=False)   # distance
    d_grid = scale_s_to_x(d_grid, cfg.xmin, cfg.xmax)
    H_grid = np.linspace(0.0, cfg.max_fading, 2 ** nbits_z, endpoint=True)
    th_grid = np.linspace(0.0, 2.0 * np.pi, 2 ** nbits_x, endpoint=False)

    # 2) PDF weights (step * pdf)
    dd = (cfg.xmax - cfg.xmin) / 2 ** nbits_y
    dH = cfg.max_fading / 2 ** nbits_z
    dth = 2.0 * np.pi / 2 ** nbits_x
    w_d = annulus_pdf(d_grid, cfg.xmin, cfg.xmax) * dd
    w_H = rayleigh_pdf(H_grid, cfg.sigma) * dH
    w_th = uniform_angle_pdf(th_grid) * dth

    check_discrete_pdfs(d_grid, H_grid, th_grid, dd, dH, dth,
                        cfg.xmin, cfg.xmax, cfg.sigma, cfg.max_fading)

    # 3) Broadcast the three axes
    D, H, TH = np.meshgrid(d_grid, H_grid, th_grid, indexing="ij")
    W = np.meshgrid(w_d, w_H, w_th, indexing="ij")
    weight = W[0] * W[1] * W[2]

    # 4) Integrand
    integrand = _inner_integrand(w, D, TH, H, cheb_power,
                                 cfg.max_power, cfg.B, cfg.xmin, cfg.xmax)
    return (integrand * weight).sum()


def omega_integral_array(omegas, cheb_power, cfg: ModelConfig,
                         nbits: int | None = None) -> np.ndarray:
    """Apply ``_integral_gamma`` to every omega in *omegas*."""
    return np.fromiter(
        (_integral_gamma(w, cheb_power, cfg,
                         nbits_x=nbits, nbits_y=nbits, nbits_z=nbits)
         for w in omegas),
        dtype=complex,
    )


def flip_and_conjugate(freq: np.ndarray, val: np.ndarray):
    """Create a symmetric (-f, +f) frequency vector and the matching CF."""
    f_pos, v_pos = np.asarray(freq, dtype=float), np.asarray(val, dtype=complex)
    f_neg, v_neg = -np.flip(f_pos), np.conj(np.flip(v_pos))
    return np.concatenate((f_neg, f_pos)), np.concatenate((v_neg, v_pos))


# ======================================================================
# Monte-Carlo interferer model
# ======================================================================
def IntSig_full(B, H, theta=0.0, chi=0.0, d=0.0, gamma=1.0, Xi=0.0):
    """
    New interference signal function.

    Xn = B * exp(i chi) * d^(-gamma/2) * H * exp(i (theta + Xi));
    returns the in-phase + quadrature sum.
    """
    Xn = B * np.exp(1j * chi) * d ** (-gamma / 2) * H * np.exp(1j * (theta + Xi))
    return np.real(Xn) + 1j * np.imag(Xn)


def RandXn_full(n_snapshots, n_ilts, xmin=500.0, xmax=3000.0,
                gamma=2.27, sigma=4.0, B=1.0):
    """
    Return ``n_snapshots`` samples of the aggregate signal
    Xn = sum over ``n_ilts`` interferers.

    (The notebook named these parameters ``N_snapshots, NILT_`` but
    called them as ``RandXn_full(NILT, 100000, ...)``; the behaviour is
    identical here: 100000 snapshots, each a sum of NILT interferers.)
    """
    if n_ilts < 1:
        raise ValueError("n_ilts must be >= 1")
    total_number = n_snapshots * n_ilts
    # distances uniformly distributed in area, xmin..xmax
    distances_ = np.sqrt((xmax ** 2 - xmin ** 2)
                         * np.random.rand(total_number) + xmin ** 2)
    # angles uniformly distributed between 0 and 2 pi
    theta_ = 2.0 * np.pi * np.random.rand(total_number)
    chi_ = 2.0 * np.pi * np.random.rand(total_number)
    Xi_ = 2.0 * np.pi * np.random.rand(total_number)
    # fast fading amplitude H, Rayleigh distributed
    H_ = np.random.rayleigh(sigma, total_number)

    # signal for all instances
    y = IntSig_full(B, H_, theta_, chi_, distances_, gamma, Xi_)

    # reshape as (n_ilts, n_snapshots) and sum over the interferers
    Xn0 = np.reshape(y, (n_ilts, n_snapshots))
    Xn = np.sum(Xn0, axis=0)
    return Xn


# ======================================================================
# Gil-Pelaez CDF from the 1-D characteristic function
# ======================================================================
def power_cdf(phi1, omega, N, ell):
    """
    P(|S| <= ell) and P(|S| > ell) from the 1-D characteristic function.

    phi1  : single-interferer CF, real, even, phi1(0) = 1;
            one-sided (starts at 0) or two-sided (symmetric).
    omega : uniform grid matching phi1.
    N     : number of interferers.
    ell   : scalar or array of thresholds.
    """
    omega = np.asarray(omega, float)
    phi1 = np.asarray(phi1, float)

    # Reduce to one-sided, starting at 0
    if omega[0] < 0:
        p = omega > 0
        omega = np.r_[0.0, omega[p]]
        phi1 = np.r_[1.0, phi1[p]]
    elif omega[0] > 1e-12:
        omega = np.r_[0.0, omega]
        phi1 = np.r_[1.0, phi1]

    phiN = np.clip(phi1, 0, 1) ** N
    ell = np.atleast_1d(np.asarray(ell, float))

    # F_R(ell_k) = ell_k * trapz( J1(ell_k * omega) * phiN, omega )
    # np.trapezoid handles the non-uniform first interval correctly.
    F = np.array([
        e * np.trapezoid(j1(e * omega) * phiN, omega)
        for e in ell
    ])
    return F, 1 - F


# ======================================================================
# The recalculate driver
# ======================================================================
def recalculate(
    cfg: ModelConfig = ModelConfig(),
    cheb_power: np.ndarray | None = None,
    data_path: str | None = None,
    nbits: int | None = None,
    deg_power_law: int | None = None,
    deg_cos: int | None = None,
    deg_sin: int | None = None,
    nilt: int = 1,
    nilt_evals=(10,),
    n_snapshots: int = 100000,
    n_omega: int = 512,
    omega_range: tuple[float, float] = (-10.0, 10.0),
    threshold_grid=(0.1, 10.0, 101),
    results_file: str = "approx_results.txt",
    output_dir: str = "./results",
    seed: int | None = None,
    show_plots: bool = True,
    save_plots: bool = True,
    multiint=None,
    chfun=None,
):
    """
    Encapsulated version of the notebook's ``recalculate`` function,
    with every required subroutine local to this module.

    Loads the quantum sweep (``data NILT_..._ny_....npz`` produced by
    :func:`fg_hadamard.run_main_calculation`), evaluates the
    deterministic and Monte-Carlo references of the characteristic
    function, compares the NILT-folded magnitudes (figures, Gil-Pelaez
    CDF and mean-square differences) and appends the MSD line to
    ``results_file``.

    Parameters
    ----------
    cfg : ModelConfig
        Model constants (distance range, gamma, sigma, B, ...).
    cheb_power : ndarray, optional
        Chebyshev coefficients of the power law used in the quantum run.
        If None, they are rebuilt from ``cfg`` via
        :func:`fg_hadamard.build_power_law_chebyshev`.
    data_path : str, optional
        Path of the .npz sweep.  If None, the notebook's naming
        convention is used (with the ``deg_power_law`` / ``nbits``
        values passed here).
    nbits : int, optional
        Width of each register used by the deterministic integral
        (default: ``cfg.nbits_y``).
    deg_power_law, deg_cos, deg_sin : int, optional
        Degrees recorded in the file names (defaults from ``cfg``).
    multiint, chfun : callables, optional
        Overrides for the external ``MonteCarlo`` routines.  If None,
        they are imported from the ``MonteCarlo`` module.
    """
    import os

    # ---- external Monte-Carlo routines --------------------------------
    if multiint is None or chfun is None:
        try:
            from MonteCarlo import MultiInt, ChFun
        except ImportError as e:
            raise ImportError(
                "The 'MonteCarlo' module (MultiInt, ChFun) is required by "
                "recalculate(). It is a separate module of the original "
                "project; either install it or pass compatible callables "
                "via multiint= / chfun=."
            ) from e
        if multiint is None:
            multiint = MultiInt
        if chfun is None:
            chfun = ChFun

    # ---- parameters with notebook defaults ----------------------------
    if deg_power_law is None:
        deg_power_law = cfg.deg_power_law
    if deg_cos is None:
        deg_cos = cfg.deg_cos
    if deg_sin is None:
        deg_sin = cfg.deg_sin
    if nbits is None:
        nbits = cfg.nbits_y
    if seed is not None:
        np.random.seed(seed)

    if cheb_power is None:
        from fg_hadamard import build_power_law_chebyshev
        cheb_power = build_power_law_chebyshev(cfg)

    if data_path is None:
        data_path = (f"data NILT_{nilt}_deg_cos_{deg_cos}_deg_sin_{deg_sin}"
                     f"_deg_power_law_{deg_power_law}_ny_{nbits}.npz")
    if not os.path.isabs(data_path):
        data_path = os.path.join(output_dir, data_path)

    tag = (f"NILT_{nilt}_deg_cos_{deg_cos}_deg_sin_{deg_sin}"
           f"_deg_power_law_{deg_power_law}_ny_{nbits}")

    # ---- Load reference data ------------------------------------------
    with np.load(data_path) as data:
        omega_ref_raw, phi_ref_raw = (data["arr_0"],
                                      -data["arr_1"] + 1j * data["arr_2"])
    # (strip_near_zero / max-normalisation of the raw data are kept
    #  commented out, as in the latest version of the notebook)

    # ---- Frequency vectors ---------------------------------------------
    omega_vals = np.linspace(-np.max(omega_ref_raw),
                             np.max(omega_ref_raw), n_omega)
    omega_vals_ = np.linspace(omega_range[0], omega_range[1], n_omega)

    # ---- Monte-Carlo reference ------------------------------------------
    phi_mc = multiint(nilt,
                      omega_vals_,
                      cfg.xmin,
                      cfg.xmax,
                      2 * cfg.gamma,        # note the original factor 2*gamma
                      cfg.sigma,
                      cfg.B,
                      steps=[2 ** nbits, 2 ** nbits, 2 ** nbits])

    # ---- Deterministic (mid-point) evaluation ---------------------------
    phi_det = omega_integral_array(omega_vals_, cheb_power, cfg, nbits=nbits)
    # normalisation needed for consistent results (Rayleigh truncation) ==> IT IS LOAD BEARING
    phi_det = phi_det / np.max(phi_det)

    # ---- Symmetrise the quantum reference --------------------------------
    omega_ref, phi_ref = flip_and_conjugate(omega_ref_raw, phi_ref_raw)

    # ---- Interpolate real and imaginary parts independently --------------
    real_interp = interp1d(omega_ref, phi_ref.real)
    imag_interp = interp1d(omega_ref, phi_ref.imag)
    phi_ref = real_interp(omega_vals) + 1j * imag_interp(omega_vals)
    phi_ref = phi_ref / np.max(phi_ref)     # same normalisation as above
    omega_ref = omega_vals

    # ---- Plots and metrics for each NILT ---------------------------------
    for nilt_i in nilt_evals:
        tag = (f"NILT_{nilt_i}_deg_cos_{deg_cos}_deg_sin_{deg_sin}"
           f"_deg_power_law_{deg_power_law}_ny_{nbits}")
        # Monte-Carlo aggregate signal (2*gamma convention, as in the notebook)
        Xn = RandXn_full(n_snapshots, nilt_i,
                         xmin=cfg.xmin, xmax=cfg.xmax,
                         gamma=2 * cfg.gamma,
                         sigma=cfg.sigma, B=cfg.B)
        phi_xn = chfun(np.real(Xn), omega_vals)   # characteristic function

        # |Phi| comparison
        plt.figure(figsize=(5, 5))
        plt.plot(omega_vals_*np.max(phi_mc), np.abs(phi_mc) ** nilt_i,
                 label="Numerical integral", lw=1.5)
        plt.plot(omega_vals*np.max(phi_xn), np.abs(phi_xn),
                 label="Monte Carlo", lw=2)
        plt.plot(omega_ref**np.max(phi_ref), np.abs(phi_ref) ** nilt_i,
                 label="Quantum Integral", lw=1.5, ls=":")
        plt.axhline(0, color="gray", lw=0.5, ls="-")
        plt.xlabel(r"$\omega \times \phi_M $")
        plt.ylabel(r"$|\Phi(\omega)|$")
        plt.legend(loc="center left")
        plt.grid(True, which="both", ls=":", alpha=0.6)
        plt.tight_layout()
        if save_plots:
            plt.savefig(os.path.join(output_dir, f"ABSVAL_{tag}.eps"),
                        dpi=300, bbox_inches="tight", format="eps")
        if show_plots:
            plt.show()

        # CDF via the Gil-Pelaez integral (DFT / trapezoidal) and Monte Carlo
        t_min, t_max, t_num = threshold_grid
        t_grid = np.linspace(t_min, t_max, t_num)
        F_fft, _ = power_cdf(phi_ref.real, omega_vals, nilt_i, t_grid)

        R = np.abs(Xn)   # |S| = sqrt(I^2 + Q^2)
        F_mc = np.searchsorted(np.sort(R), t_grid, side="right") / len(R)

        plt.figure(figsize=(7, 5))
        ell0 = cfg.B * cfg.xmin ** cfg.alpha * cfg.max_fading   # or sqrt(nilt_i * sigma_eff2)
        plt.semilogy(t_grid/ell0, 1 - F_mc, "--", color="C0", label="Empirical (MC)")
        plt.semilogy(t_grid/ell0, 1 - F_fft, "g-", label=f"Discrete integral, N={nilt_i}")
        plt.xlim(0, t_max/ell0)
        plt.ylim(1e-3, 1)
        plt.xlabel(r"Threshold $20\,\log_{10}(\ell/\ell_0)$ [dB]")
        plt.ylabel(r"$P(X > t)$")
        plt.legend()
        plt.grid(True, which="both", alpha=0.3)
        if save_plots:
            plt.savefig(os.path.join(output_dir, f"PROB {tag}.eps"),
                        dpi=300, bbox_inches="tight", format="eps")
        if show_plots:
            plt.show()

        # MSD calculation -- final step
        msd_ref = compute_msd(phi_ref ** nilt_i, phi_xn)
        msd_mc = compute_msd(phi_mc ** nilt_i, phi_xn)
        msd_det = compute_msd(phi_det ** nilt_i, phi_xn)
        with open(results_file, "a") as out_file:
            print(
                f"nbits_y = {nbits},"
                f"deg_power = {deg_power_law:>2}:"
                f"deg_cos = {deg_cos:>2}:"
                f"deg_sin = {deg_sin:>2}:"
                f"NILT = {nilt_i:>2}: "
                f"MSD(phi_ref) = {msd_ref:.3e}, "
                f"MSD(phi_mc) = {msd_mc:.3e}, "
                f"MSD(phi_det) = {msd_det:.3e}", file=out_file
            )

    return data_path


if __name__ == "__main__":
    # Example invocations, mirroring the notebook's driver cell.
    recalculate(deg_power_law=10, nbits=4)
    recalculate(deg_power_law=20, nbits=4)
    recalculate(deg_power_law=40, nbits=4)
    recalculate(deg_power_law=40, nbits=5)
