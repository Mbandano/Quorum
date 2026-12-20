"""
qsvt_fg_resources
=================

Resource-estimation library for a QSVT-based fg (path-loss × fading) block.

Refactored from the original notebook so that the Chebyshev degrees of the
power-law and cosine polynomials, the qubit counts and the physical model
parameters can be specified programmatically or from the command line.

Typical usage
-------------
    from qsvt_fg_resources import FGConfig, FGResourceStudy

    cfg = FGConfig(deg_power_law=2, deg_cos=2, qbits_values=[2, 4, 6])
    study = FGResourceStudy(cfg)
    resources, n_vals = study.run(save_prefix="resources")

Command line
------------
    python qsvt_fg_resources.py --deg-power 2 --deg-cos 2 \
        --qbits 2 4 6 8 --out resources
"""

from __future__ import annotations

import argparse
import pickle
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np
from scipy.stats import rayleigh

import pennylane as qml
import pennylane.estimator as qre

from pyqsp.angle_sequence import QuantumSignalProcessingPhases
from pyqsp.poly import PolyTaylorSeries

# PlotQSPResponse needs matplotlib; make it optional.
try:
    from pyqsp.response import PlotQSPResponse
    _HAS_PLOT = True
except ImportError:  # pragma: no cover
    _HAS_PLOT = False


# =====================================================================
# 1.  Configuration
# =====================================================================
@dataclass
class FGConfig:
    """All user-tunable parameters of the study."""

    # ---- Chebyshev / QSP degrees (the two headline parameters) ----
    deg_power_law: int = 2          # degree of the power-law Chebyshev series
    deg_cos: int = 2                # degree of the cosine Chebyshev series

    # ---- Physical model constants (notebook defaults) ----
    xmin: float = 600.0             # inner annulus radius (m)
    xmax: float = 3000.0            # outer annulus radius (m)
    gamma: float = 2.27             # path-loss exponent (alpha = -gamma)
    sigma: float = 4.0              # Rayleigh fading scale (dB-ish, truncated at 3*sigma)
    f: float = 5.3                  # carrier frequency (GHz)

    # ---- Numerical / QSP settings ----
    qsp_err: float = 1e-4           # target error for sym_qsp phase finding
    ry_precision: float = 1e-5      # RY synthesis precision for the estimator

    # ---- Qubit counts to sweep ----
    qbits_values: Sequence[int] = field(default_factory=lambda: [2, 4, 6, 8, 10, 12, 14])

    # ---- Low-level gate set used by pennylane.estimator ----
    gate_set: Sequence[str] = field(
        default_factory=lambda: {"Toffoli", "T", "CNOT", "X", "Y", "Z", "S", "Hadamard"}
    )

    # ---- Derived quantities (computed once in __post_init__) ----
    alpha: float = field(init=False)
    constant_loss: float = field(init=False)
    B: float = field(init=False)
    max_fading: float = field(init=False)
    max_power: float = field(init=False)

    def __post_init__(self):
        self.alpha = -self.gamma
        self.constant_loss = 41.0 + 20.0 * np.log10(self.f / 5.0)
        self.B = np.sqrt(10 ** (self.constant_loss / 10))
        self.max_fading = 3 * self.sigma
        self.max_power = max(self.xmin ** self.alpha, self.xmax ** self.alpha)


# =====================================================================
# 2.  Helper functions (unchanged from the notebook)
# =====================================================================
def CpiNOT(target_wire: int, control_wires: list):
    qml.MultiControlledX(wires=control_wires + [target_wire])


def qsp_phase_layer(target_wire: int, control_wires: list,
                    phi: float, global_control_wire=None):
    for c in control_wires:
        qml.X(wires=c)
    CpiNOT(target_wire, control_wires)
    if isinstance(global_control_wire, int):
        qml.ctrl(qml.RZ, control=global_control_wire)(-2 * phi, target_wire)
    else:
        qml.RZ(-2 * phi, target_wire)
    CpiNOT(target_wire, control_wires)
    for c in control_wires:
        qml.X(wires=c)


def ramp_lcu_weights(n: int) -> np.ndarray:
    """beta_y = 2^(n-1-y)/(2^n - 1); sums to exactly 1."""
    beta = 2.0 ** (n - 1 - np.arange(n))
    return beta / (2 ** n - 1)


def flipancilla(ctrl_wires):
    for w in ctrl_wires:
        qml.X(wires=w)


# =====================================================================
# 3.  Phase (angle) generation
# =====================================================================
def getphases(chebpoly, err: float = 1e-4):
    phases, _, _ = QuantumSignalProcessingPhases(
        chebpoly,
        method="sym_qsp",
        chebyshev_basis=True,
        signal_operator="Wx",
        err=err,
    )
    return phases


def convert(angles, degree: int) -> np.ndarray:
    """Conversion to the R-x convention (identical to the notebook)."""
    out = np.zeros(degree + 1)
    if len(angles) != degree + 1:
        print("Degree mismatch")
        return np.flip(out[1:degree + 1])
    out[1] = angles[0] + angles[degree] + (degree - 1) * np.pi / 2
    out[2:degree + 1] = [angles[j - 1] - np.pi / 2 for j in range(2, degree + 1)]
    return np.flip(out[1:degree + 1])


def scale_s_to_x(y, cfg: FGConfig):
    """Map y ∈ [-1,1] → physical distance x ∈ [xmin, xmax]."""
    x_neg = -cfg.xmax + (y + 1) * (cfg.xmax - cfg.xmin)
    x_pos = cfg.xmin + y * (cfg.xmax - cfg.xmin)
    return np.where(y <= 0, np.abs(x_neg), x_pos)


def power_function(y, cfg: FGConfig):
    return scale_s_to_x(y, cfg) ** cfg.alpha


def rescaled_power(y, cfg: FGConfig):
    return power_function(y, cfg) / cfg.max_power


@dataclass
class PhaseSet:
    """Container for the QSP phase sequences of both polynomials."""
    phases_power: np.ndarray
    coeffs_power: np.ndarray      # R-x convention, used by the fg block
    phases_cos: np.ndarray
    batch_phases: np.ndarray      # R-x convention, the outer QSVT angles
    cheb_power: object
    cheb_cos: object


def compute_phases(cfg: FGConfig, plot: bool = False) -> PhaseSet:
    """Compute the power-law and cosine phase sequences for the given degrees."""

    # ----- power-law Chebyshev series (computed once) -----
    cheb_power = PolyTaylorSeries().taylor_series(
        func=lambda x: rescaled_power(x, cfg),
        degree=cfg.deg_power_law,
        max_scale=1,
        chebyshev_basis=True,
        cheb_samples=2 * cfg.deg_power_law,
    )
    phases_power = getphases(cheb_power, err=cfg.qsp_err)

    if plot and _HAS_PLOT:
        PlotQSPResponse(
            phases_power, sym_qsp=True,
            target=lambda x: rescaled_power(x, cfg),
        )

    coeffs_power = convert(-phases_power, cfg.deg_power_law)

    # ----- cosine Chebyshev series (outer QSVT) -----
    cheb_cos = PolyTaylorSeries().taylor_series(
        func=lambda x: np.cos(x),
        degree=int(cfg.deg_cos),
        max_scale=1,
        chebyshev_basis=True,
        cheb_samples=int(2 * cfg.deg_cos),
    )
    phases_cos = getphases(cheb_cos, err=cfg.qsp_err)

    if plot and _HAS_PLOT:
        PlotQSPResponse(phases_cos, sym_qsp=True, target=lambda x: np.cos(x))

    batch_phases = convert(-phases_cos, int(cfg.deg_cos))

    return PhaseSet(phases_power, coeffs_power, phases_cos, batch_phases,
                    cheb_power, cheb_cos)


# =====================================================================
# 4.  State-preparation amplitudes
# =====================================================================
def annulus_amplitudes(n: int, cfg: FGConfig, r) -> np.ndarray:
    """n amplitudes for r ∈ [r_min, r_max] with pdf 2r/(r_max² − r_min²)."""
    p = (2 * np.abs(r)) / (cfg.xmax ** 2 - cfg.xmin ** 2)
    a = np.sqrt(p)
    return a / np.linalg.norm(a)


def rayleigh_amplitudes(n: int, sigma: float, h) -> np.ndarray:
    """n amplitudes for a Rayleigh variable, truncated at max_fading by default."""
    p = rayleigh.pdf(h, scale=sigma)
    p /= p.sum()
    a = np.sqrt(p)
    return a / np.linalg.norm(a)


# =====================================================================
# 5.  Circuit family for a fixed number of qubits per register
# =====================================================================
class FGCircuits:
    """
    Builds all PennyLane qnodes for one value of n = qubits per register.

    Instantiating this class binds the wire layout, the LCU coefficients and
    the QSP phase sequences; the qnode attributes can then be passed directly
    to `pennylane.estimator.estimate`.
    """

    def __init__(self, cfg: FGConfig, ps: PhaseSet, nbits_x: int,
                 nbits_y: int, nbits_z: int):
        self.cfg = cfg
        self.ps = ps

        self.nbits_x = nbits_x
        self.nbits_y = nbits_y
        self.nbits_z = nbits_z

        # ---- wire layout (identical to the notebook) ----
        ancilla_g = (nbits_y - 1).bit_length()   # pure ramp: K = n Z-terms
        ancilla_h = nbits_z.bit_length()         # faded ramp: K = nbits_z + 1 terms

        self.af_wire = [4]
        base_g = 5
        self.ag_wire = list(range(base_g, base_g + ancilla_g))
        base_h = base_g + ancilla_g
        self.ah_wire = list(range(base_h, base_h + ancilla_h))

        self.c_wires = [1, 2, 3]
        self.a_wire = [0]

        x_start = max(self.ah_wire) + 1
        self.x_wires = list(range(x_start, x_start + nbits_x))
        self.y_wires = list(range(x_start + nbits_x,
                                  x_start + nbits_x + nbits_y))
        self.z_wires = list(range(x_start + nbits_x + nbits_y,
                                  x_start + nbits_x + nbits_y + nbits_z))

        self.all_wires = (self.a_wire + self.c_wires + self.af_wire +
                          self.ag_wire + self.ah_wire +
                          self.x_wires + self.y_wires + self.z_wires)

        # ---- discretised variables ----
        self.theta_ = np.linspace(0, 2 * np.pi, 2 ** nbits_x)
        self.distance_ = np.linspace(-1, 1, 2 ** nbits_y)
        self.fading_ = np.linspace(0, 1, 2 ** nbits_z)

        # ---- LCU coefficients (kept exactly as in the notebook) ----
        beta_g = ramp_lcu_weights(nbits_y)
        self.lcu_g = sum(-beta_g[y] * qml.PauliZ(self.y_wires[y])
                         for y in range(nbits_y))

        beta_h = ramp_lcu_weights(nbits_z)
        # NOTE: faithful to the notebook, which re-uses beta_g here.
        self.lcu_h = sum(-beta_g[y] * qml.PauliZ(self.z_wires[y])
                         for y in range(nbits_z))

        self.dev = qml.device("default.qubit", wires=len(self.all_wires))

        self._build_qnodes()

    # ------------------------------------------------------------------
    # State-preparation unitaries
    # ------------------------------------------------------------------
    def Uf(self):
        """Mottonen state preparation for the x-register."""
        from pennylane.templates.state_preparations.mottonen import (
            _apply_uniform_rotation_dagger as r_unitary)
        rot = 2 * self.theta_
        r_unitary(qml.RY, rot,
                  control_wires=self.x_wires[::-1],
                  target_wire=self.af_wire[0])

    def Ug(self):
        qml.PrepSelPrep(self.lcu_g, control=self.ag_wire)

    def Uh(self):
        qml.PrepSelPrep(self.lcu_h, control=self.ah_wire)

    # ------------------------------------------------------------------
    # QSVT sub-circuits
    # ------------------------------------------------------------------
    def qsvt_sequence_circuit_g(self, phi_list=None, control_wire=None):
        """QSVT block implementing the g(y) (power-law) part."""
        if phi_list is None:
            phi_list = self.ps.coeffs_power
        for k, phi in enumerate(phi_list):
            if k % 2 == 0:
                self.Ug()
                qsp_phase_layer(self.c_wires[1], self.ag_wire, phi, control_wire)
            else:
                qml.adjoint(self.Ug)()
                qsp_phase_layer(self.c_wires[1], self.ag_wire, phi, control_wire)

    def apply_block_imag(self, phis):
        """Imaginary-part block used inside fg."""
        anc = self.c_wires[0]

        qml.H(wires=anc)
        qml.Y(wires=anc)

        self.qsvt_sequence_circuit_g(phis, control_wire=anc)
        # control on zero value
        qml.X(anc)
        qml.adjoint(self.qsvt_sequence_circuit_g)(phis, control_wire=anc)
        qml.X(anc)

        qml.H(wires=anc)
        qml.adjoint(qml.S(wires=anc))

    def apply_block_imag_adjoint(self, phis):
        qml.adjoint(self.apply_block_imag)(phis)

    # ------------------------------------------------------------------
    # Full fg circuit
    # ------------------------------------------------------------------
    def qsvt_sequence_circuit_fg(self, phi_list, global_control_wire=None):
        """Full QSVT sequence for the (cos × power-law) block."""
        target = self.c_wires[2]
        control = [self.c_wires[0]] + self.af_wire + self.ah_wire + self.ag_wire

        for k, phi in enumerate(phi_list):
            forward = (k % 2 == 0)   # forward-first
            if forward:
                self.Uh(); self.Uf()
                self.apply_block_imag(self.ps.coeffs_power)
            else:
                qml.adjoint(self.Uh)(); qml.adjoint(self.Uf)()
                self.apply_block_imag_adjoint(self.ps.coeffs_power)

            flipancilla(control)
            qml.MultiControlledX(wires=control + [target])
            if isinstance(global_control_wire, int):
                qml.ctrl(qml.RZ, control=global_control_wire)(-2 * phi, target)
            else:
                qml.RZ(-2 * phi, target)
            qml.MultiControlledX(wires=control + [target])
            flipancilla(control)

    # ------------------------------------------------------------------
    # Hadamard-test batch circuit
    # ------------------------------------------------------------------
    def hadamard_test_fg_batch(self, phi_cos_batch):
        amps_y = annulus_amplitudes(
            2 ** len(self.y_wires), self.cfg,
            self.cfg.xmin + abs(self.distance_) * (self.cfg.xmax - self.cfg.xmin))
        amps_z = rayleigh_amplitudes(
            2 ** len(self.z_wires), self.cfg.sigma,
            self.fading_ * self.cfg.max_fading)

        qml.MottonenStatePreparation(amps_y, wires=self.y_wires)
        qml.MottonenStatePreparation(amps_z, wires=self.z_wires)

        for w in self.x_wires:
            qml.Hadamard(w)

        anc = self.a_wire[0]
        qml.Hadamard(anc)

        qml.ctrl(self.qsvt_sequence_circuit_fg, control=anc)(phi_cos_batch)

        qml.S(anc)
        qml.Hadamard(anc)

    # ------------------------------------------------------------------
    # Qnodes (one per sub-circuit, as in the notebook)
    # ------------------------------------------------------------------
    def _build_qnodes(self):
        bp = self.ps.batch_phases
        cp = self.ps.coeffs_power

        @qml.qnode(self.dev, interface=None)
        def qnode_Hadamard_layer():
            self.hadamard_test_fg_batch(bp)
            return qml.expval(qml.PauliZ(self.ag_wire[0]))

        @qml.qnode(self.dev, interface=None)
        def qnode_QSP_layer():
            self.qsvt_sequence_circuit_fg(bp)
            return qml.expval(qml.PauliZ(self.ag_wire[0]))

        @qml.qnode(self.dev, interface=None)
        def qnode_Uh():
            self.Uh()
            return qml.expval(qml.PauliZ(self.ah_wire[0]))

        @qml.qnode(self.dev, interface=None)
        def qnode_Uf():
            self.Uf()
            return qml.expval(qml.PauliZ(self.af_wire[0]))

        @qml.qnode(self.dev, interface=None)
        def qnode_Ug():
            self.Ug()
            return qml.expval(qml.PauliZ(self.af_wire[0]))

        @qml.qnode(self.dev, interface=None)
        def qnode_apply_block_imag():
            self.apply_block_imag(cp)
            return qml.expval(qml.PauliZ(self.ah_wire[0]))

        @qml.qnode(self.dev, interface=None)
        def qsvt_g_qnode():
            self.qsvt_sequence_circuit_g()
            return qml.expval(qml.PauliZ(self.a_wire[0]))

        self.qnodes = {
            "H-test": qnode_Hadamard_layer,
            "U_fg": qnode_QSP_layer,
            "U_h": qnode_Uh,
            "U_f": qnode_Uf,
            "U_g": qnode_Ug,
            "Im(U_pow)": qnode_apply_block_imag,
            "U_pow": qsvt_g_qnode,
        }


# =====================================================================
# 6.  Resource estimation
# =====================================================================
EST_NAMES = ["H-test", "U_fg", "U_h", "U_f", "U_g", "Im(U_pow)", "U_pow"]
TRACKED_GATES = ["T", "Toffoli", "CNOT", "S", "Hadamard"]


def _gate_counts_from_result(res) -> dict:
    """Return the gate-count dict from a qre.estimate result."""
    if hasattr(res, "gate_counts"):
        return res.gate_counts
    if hasattr(res, "resources"):
        return getattr(res.resources, "gate_counts", {})
    return {}


class FGResourceStudy:
    """End-to-end runner: phases → per-n circuits → gate-count estimates."""

    def __init__(self, cfg: FGConfig, plot_qsp: bool = False):
        self.cfg = cfg
        self.phases = compute_phases(cfg, plot=plot_qsp)

    def _estimate_one(self, circuits: FGCircuits, qnode) -> dict:
        custom_rc = qre.ResourceConfig()
        ry_precisions = custom_rc.resource_op_precisions[qre.RY]
        print(f"Default setting: {ry_precisions}\n")
        custom_rc.set_precision(qre.RY, self.cfg.ry_precision)

        res = qre.estimate(
            qnode,
            gate_set=set(self.cfg.gate_set),
            config=custom_rc,
        )()
        return _gate_counts_from_result(res)

    def run(self, save_prefix: Optional[str] = None):
        """
        Sweep over cfg.qbits_values and collect gate counts.

        Returns
        -------
        resources : dict[est_name][gate] -> list over n
        n_vals    : list[int]
        """
        resources = {name: {g: [] for g in TRACKED_GATES} for name in EST_NAMES}
        n_vals = []

        for n in self.cfg.qbits_values:
            circuits = FGCircuits(self.cfg, self.phases,
                                  nbits_x=n, nbits_y=n, nbits_z=n)

            print(f"\n=== n = {n} qubits per register ===")
            for est_name in EST_NAMES:
                gcounts = self._estimate_one(circuits, circuits.qnodes[est_name])
                print(f"{est_name:>10s}: {gcounts}")
                for g in TRACKED_GATES:
                    resources[est_name][g].append(gcounts.get(g, 0))

            n_vals.append(n)

        if save_prefix is not None:
            with open(f"{save_prefix}.pkl", "wb") as f:
                pickle.dump(resources, f)
            np.save(f"{save_prefix}_n_vals.npy", np.array(n_vals))
            print(f"\nSaved: {save_prefix}.pkl and {save_prefix}_n_vals.npy")

        return resources, n_vals

# =====================================================================
# 8.  Plotting utilities
# =====================================================================
import pickle
from pathlib import Path
import matplotlib.pyplot as plt


def fit_A_B_C(n_array, y_array):
    """
    Return the coefficients (A, B, C) that minimise
    || y - (A + B*2**n + C*n) ||_2 .
| --- | --- |
    """
    X = np.column_stack([np.ones_like(n_array), 2 ** np.asarray(n_array), n_array])
    coeffs, *_ = np.linalg.lstsq(X, y_array, rcond=None)
    return coeffs  # (A, B, C)


def load_results(prefix: str):
    """
    Load the output of FGResourceStudy.run(save_prefix=...).

    Returns
    -------
    resources : dict[est_name][gate] -> list over n
    n_vals    : np.ndarray
    """
    res_path = Path(f"{prefix}.pkl")
    n_path = Path(f"{prefix}_n_vals.npy")
    if not res_path.is_file() or not n_path.is_file():
        raise FileNotFoundError(
            "Gate-count data not found – run FGResourceStudy.run first and "
            f"store {res_path} / {n_path}."
        )
    with res_path.open("rb") as f:
        resources = pickle.load(f)
    n_vals = np.load(n_path)
    return resources, n_vals


def plot_gate_counts(
    resources: dict,
    n_vals,
    gates=("T", "CNOT", "Toffoli"),
    est_names=None,
    legend_names=None,
    fit: bool = True,
    save_dir: str = ".",
    fmt: str = "eps",
    dpi: int = 300,
    show: bool = True,
    print_fits: bool = True,
):
    """
    Plot raw gate counts (log scale) versus n, optionally with an
    A + B*2**n + C*n least-squares fit for each estimator.

    Parameters
    ----------
    resources : dict[est_name][gate] -> list over n
        As returned by FGResourceStudy.run() / load_results().
    n_vals : array-like of int
        Qubit counts per register.
    gates : tuple of str
        Gate types to plot (must be keys of the inner dicts).
    est_names : list of str, optional
        Estimators to plot; defaults to the insertion order of `resources`.
    legend_names : list of str, optional
        Display names; defaults to the estimator keys.
    fit : bool
        If True, overlay the A + B*2**n + C*n fit (dashed) and print the
        coefficients.
    save_dir : str
        Directory for the exported figures.
    fmt : str
        Figure format, e.g. 'eps', 'png', 'pdf'.
    show : bool
        Whether to call plt.show() for each figure.

    Returns
    -------
    fits : dict[gate][est_name] -> (A, B, C) or None
    """
    n_vals = np.asarray(n_vals)

    if est_names is None:
        est_names = list(resources.keys())
    if legend_names is None:
        legend_names = est_names
    if len(legend_names) != len(est_names):
        raise ValueError("legend_names must match est_names in length.")

    colour_map = plt.get_cmap("tab10").colors
    fits = {}

    for gate in gates:
        plt.figure(figsize=(9, 5))
        fits[gate] = {}

        for est_idx, est in enumerate(est_names):
            y_raw = np.asarray(resources[est][gate], dtype=float)
            colour = colour_map[est_idx % len(colour_map)]

            A = B = C = None
            if fit:
                A, B, C = fit_A_B_C(n_vals, y_raw)
                fits[gate][est] = (A, B, C)

                n_dense = np.linspace(n_vals.min(), n_vals.max(), 300)
                y_fit = A + B * (2 ** n_dense) + C * n_dense
                plt.semilogy(
                    n_dense, y_fit,
                    color=colour, linestyle="--", linewidth=1.2,
                )

                if print_fits:
                    print(f"{est:15} [{gate:4}] → "
                          f"A = {A:.6g}, B = {B:.6g}, C = {C:.6g}")

            plt.semilogy(
                n_vals, y_raw,
                marker="o", color=colour, linestyle="None",
                markersize=6, label=legend_names[est_idx],
            )

        plt.xlabel("Number of system qubits n")
        plt.ylabel(f"{gate} gate count")
        plt.title(f"{gate}-gate count versus n with A + B 2^n + Cn fit")
        plt.grid(True, which="both", ls="--", lw=0.5, alpha=0.6)
        plt.legend(fontsize="small", ncol=2, framealpha=0.9)
        plt.tight_layout()

        out_path = Path(save_dir) / f"gate_count_{gate}.{fmt}"
        plt.savefig(out_path, dpi=dpi, bbox_inches="tight", format=fmt)
        if show:
            plt.show()
        plt.close()

    return fits

# =====================================================================
# 7.  Command-line interface
# =====================================================================
def main(argv: Optional[List[str]] = None):
    p = argparse.ArgumentParser(
        description="Resource estimation for the QSVT fg block.")
    p.add_argument("--deg-power", type=int, default=2,
                   help="Chebyshev degree of the power-law polynomial (default 2).")
    p.add_argument("--deg-cos", type=int, default=2,
                   help="Chebyshev degree of the cosine polynomial (default 2).")
    p.add_argument("--qbits", type=int, nargs="+",
                   default=[2, 4, 6, 8, 10, 12, 14],
                   help="Qubits per register to sweep (default 2..14).")
    p.add_argument("--gamma", type=float, default=2.27, help="Path-loss exponent.")
    p.add_argument("--sigma", type=float, default=4.0, help="Rayleigh scale.")
    p.add_argument("--freq", type=float, default=5.3, help="Frequency in GHz.")
    p.add_argument("--xmin", type=float, default=600.0, help="Inner radius (m).")
    p.add_argument("--xmax", type=float, default=3000.0, help="Outer radius (m).")
    p.add_argument("--out", type=str, default="resources",
                   help="Output file prefix (default 'resources').")
    p.add_argument("--plot", action="store_true",
                   help="Show QSP response plots (requires matplotlib).")
    args = p.parse_args(argv)

    cfg = FGConfig(
        deg_power_law=args.deg_power,
        deg_cos=args.deg_cos,
        qbits_values=args.qbits,
        gamma=args.gamma,
        sigma=args.sigma,
        f=args.freq,
        xmin=args.xmin,
        xmax=args.xmax,
    )
    study = FGResourceStudy(cfg, plot_qsp=args.plot)
    study.run(save_prefix=args.out)


if __name__ == "__main__":
    main()