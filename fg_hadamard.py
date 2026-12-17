"""
fg_hadamard
===========

Self-contained implementation of the batched 2-D Hadamard test for the
(cosine x power-law) "fg" block, used to evaluate the characteristic
function of a power-law interferer.

This module is the publication-ready form of the notebook cells that
define ``run_fg_hadamard_batch_cos``.  It encapsulates every function
called (directly or transitively) by that routine:

* model constants / register layout / discretised grids  -> ``ModelConfig``
* power-law Chebyshev fit (even basis)                   -> ``cheb_fit_power_simple``,
  ``power_function``, ``rescaled_power``, ``scale_s_to_x``,
  ``build_power_law_chebyshev``, ``report_power_fit``
* Chebyshev least-squares fit                            -> ``ChebFit``, ``cheb_series``
* QSP phase generation / R(x) conversion                 -> ``getphases``, ``convert``
* state-preparation unitaries                            -> ``Uf``, ``Ug``, ``Uh``
* QSVT sub-circuits                                      -> ``qsvt_sequence_circuit_g``,
  ``apply_block_imag``, ``apply_block_imag_adjoint``,
  ``qsvt_sequence_circuit_fg``, ``qsp_phase_layer``,
  ``CpiNOT``, ``flipancilla``
* probability-amplitude preparation                      -> ``annulus_amplitudes``,
  ``rayleigh_amplitudes``
* batched phase generation and QNode                     -> ``phases_batch``,
  ``hadamard_test_fg_batch``
* public entry points                                    -> ``run_fg_hadamard_batch_cos``,
  ``run_fg_hadamard_batch_sin``, ``run_main_calculation``

Dependencies
------------
numpy, scipy, torch (CUDA), pennylane (with Lightning GPU), pyqsp.

The batched QNode requires ``pennylane-lightning-gpu`` and a CUDA device.
"""

from __future__ import annotations

import os

import numpy as np
import torch
import pennylane as qml
from scipy.stats import rayleigh
from pyqsp.angle_sequence import QuantumSignalProcessingPhases
from pyqsp.response import PlotQSPResponse

__all__ = [
    "ModelConfig",
    "scale_s_to_x", "power_function", "rescaled_power",
    "cheb_fit_power_simple", "build_power_law_chebyshev", "report_power_fit",
    "ChebFit", "cheb_series",
    "getphases", "convert",
    "FGHadamardBatch",
    "run_main_calculation",
]

# ======================================================================
# 1. Model configuration
# ======================================================================
class ModelConfig:
    """
    Physical and discretisation constants of the fg model.

    Mirrors the "Model constants" cell of the original notebook; every
    value can be overridden at construction time.
    """

    def __init__(
        self,
        xmin: float = 600.0,          # minimum distance [m]
        xmax: float = 3000.0,         # maximum distance [m]
        gamma: float = 2.27,          # power-law exponent
        sigma: float = 4.0,           # fading constant
        freq_ghz: float = 5.3,        # carrier frequency [GHz]
        deg_power_law: int = 40,      # degree of the power-law Chebyshev series
        deg_cos: int = 90,            # degree of the cosine Chebyshev series
        deg_sin: int = 50,            # degree of the sine Chebyshev series
        nbits_x: int = 4,             # angle register width
        nbits_y: int = 4,             # distance register width
        nbits_z: int = 4,             # fading register width
        qsp_err: float = 1e-12,       # sym_qsp stop criterion
    ):
        self.xmin = xmin
        self.xmax = xmax
        self.gamma = gamma
        self.sigma = sigma
        self.freq_ghz = freq_ghz
        self.deg_power_law = deg_power_law
        self.deg_cos = deg_cos
        self.deg_sin = deg_sin
        self.nbits_x = nbits_x
        self.nbits_y = nbits_y
        self.nbits_z = nbits_z
        self.qsp_err = qsp_err

    # ------------------------------------------------------------------
    @property
    def alpha(self) -> float:
        """Power-law exponent (alpha = -gamma)."""
        return -self.gamma

    @property
    def max_fading(self) -> float:
        """Fading truncation 3*sigma."""
        return 3.0 * self.sigma

    @property
    def constant_loss(self) -> float:
        return 41.0 + 20.0 * np.log10(self.freq_ghz / 5.0)

    @property
    def B(self) -> float:
        r"""Amplitude prefactor  B = sqrt(10**(L/10)) * 1e4."""
        return np.sqrt(10 ** (self.constant_loss / 10.0)) * 1e4

    @property
    def max_power(self) -> float:
        r"""max(xmin**alpha, xmax**alpha) -- normalisation constant."""
        return max(self.xmin ** self.alpha, self.xmax ** self.alpha)

    def __repr__(self) -> str:
        return (f"ModelConfig(xmin={self.xmin}, xmax={self.xmax}, "
                f"gamma={self.gamma}, sigma={self.sigma}, f={self.freq_ghz}, "
                f"deg_power_law={self.deg_power_law}, deg_cos={self.deg_cos}, "
                f"deg_sin={self.deg_sin}, nbits=({self.nbits_x}, {self.nbits_y}, "
                f"{self.nbits_z}), B={self.B:.4g})")


CFG = ModelConfig()          # convenient module-level default (as in the notebook)

# ======================================================================
# 2. Power-law model and even-basis Chebyshev fit
# ======================================================================
def scale_s_to_x(y, xmin: float, xmax: float):
    """Map y in [-1, 1] to a physical distance x in [xmin, xmax]."""
    y = np.asarray(y, dtype=float)
    x_neg = -xmax + (y + 1.0) * (xmax - xmin)
    x_pos = xmin + y * (xmax - xmin)
    return np.where(y <= 0.0, np.abs(x_neg), x_pos)


def power_function(y, alpha, xmin: float, xmax: float):
    return scale_s_to_x(y, xmin, xmax) ** alpha


def rescaled_power(y, alpha, max_val=None, xmin: float = 600.0, xmax: float = 3000.0):
    """Power law normalised to at most 1 on [xmin, xmax]."""
    if max_val is None:
        max_val = max(xmin ** alpha, xmax ** alpha)
    return power_function(y, alpha, xmin, xmax) / max_val


def cheb_fit_power_simple(degree, oversample=8,
                          alpha=-2.27, xmin=600.0, xmax=3000.0):
    """
    Plain even-basis Chebyshev fit of the rescaled power law on [-1, 1].

    Returns coefficients c_k in the variable u = 2*y**2 - 1
    (length degree//2 + 1), so that P(y) = chebval(2*y**2 - 1, c).
    """
    m = degree // 2

    # Chebyshev grid, oversampled for a stable least-squares fit
    k = np.arange(oversample * m + 1)
    y = np.cos(np.pi * k / (oversample * m))

    # design matrix: columns T_0(y), T_2(y), ..., T_{2m}(y)
    A = np.polynomial.chebyshev.chebvander(2.0 * y ** 2 - 1.0, m)

    # plain least squares
    fy = rescaled_power(y, alpha, xmin=xmin, xmax=xmax)
    coef, *_ = np.linalg.lstsq(A, fy, rcond=None)

    # standard guard: rescale so |P| <= 1 on the whole interval
    ys = np.linspace(-1.0, 1.0, 4001)
    vals = np.polynomial.chebyshev.chebval(2.0 * ys ** 2 - 1.0, coef)
    mx = np.max(np.abs(vals))
    if mx > 1.0:
        coef = 0.9995 * coef / mx

    return coef


def build_power_law_chebyshev(cfg: ModelConfig = CFG) -> np.ndarray:
    """
    Full Chebyshev coefficient vector of the rescaled power law
    (odd slots zero), in the pyqsp convention used by the QSVT blocks.
    """
    coef_even = cheb_fit_power_simple(
        cfg.deg_power_law,
        alpha=cfg.alpha, xmin=cfg.xmin, xmax=cfg.xmax,
    )
    cheb_power = np.zeros(cfg.deg_power_law + 1)
    cheb_power[0::2] = coef_even          # T_0, T_2, T_4, ... ; odd slots zero
    return cheb_power


def report_power_fit(cfg: ModelConfig = CFG) -> None:
    """Print the sup-norm error report of the power-law fit (notebook cell 2)."""
    cheb_power = build_power_law_chebyshev(cfg)
    coef_even = cheb_power[0::2]
    ys = np.linspace(-1.0, 1.0, 4001)
    err = (np.polynomial.chebyshev.chebval(2.0 * ys ** 2 - 1.0, coef_even)
           - rescaled_power(ys, cfg.alpha, xmin=cfg.xmin, xmax=cfg.xmax))
    print("max |err| :", np.max(np.abs(err)), "at y =", ys[np.argmax(np.abs(err))])
    print("sup-norm  :", np.max(np.abs(np.polynomial.chebyshev.chebval(
        2.0 * ys ** 2 - 1.0, coef_even))))


# ======================================================================
# 3. Chebyshev least-squares fit (pyqsp-compatible output)
# ======================================================================
class ChebFit:
    """Least-squares Chebyshev approximation with pyqsp-compatible output."""

    def __init__(self, coef):
        self.coef = np.asarray(coef, dtype=float)

    def __call__(self, x):
        return np.polynomial.chebyshev.chebval(x, self.coef)


def cheb_series(f, degree, oversample=4, rescale=True):
    """
    Approximate f on [-1, 1] by a degree-`degree` Chebyshev series.

    Returns a ChebFit whose .coef is the Chebyshev coefficient vector,
    in the same convention as pyqsp's PolyTaylorSeries with
    chebyshev_basis=True (usable directly as sym_qsp's poly input).
    """
    n = max(oversample * degree, degree + 1)
    # Chebyshev--Lobatto nodes: exact for the discrete orthogonality,
    # and clustered at the endpoints where the Taylor fit degrades most
    k = np.arange(n + 1)
    nodes = np.cos(np.pi * k / n)

    c, *_ = np.polynomial.chebyshev.chebfit(nodes, f(nodes), degree, full=True)

    if rescale:
        # same normalisation pyqsp applies: scale so max|p| = 1
        xs = np.linspace(-1.0, 1.0, 16)
        scale = np.max(np.abs(np.polynomial.chebyshev.chebval(xs, c)))
        if np.isfinite(scale) and scale > 0:
            c = c / scale

    return ChebFit(c)


# ======================================================================
# 4. QSP phase generation
# ======================================================================
def getphases(chebpoly, err: float = 1e-12):
    """
    QSP phase sequence for a Chebyshev-basis polynomial
    (sym_qsp, signal operator Wx).
    """
    phases, _, _ = QuantumSignalProcessingPhases(
        chebpoly,
        method="sym_qsp",
        chebyshev_basis=True,
        signal_operator="Wx",
        err=err,
    )
    return phases


def convert(angles, degree):
    """
    Convert raw sym_qsp angles to the R(x) convention of the thesis.
    Accepts either `degree` or `degree + 1` angles.
    """
    angles = np.asarray(angles, dtype=float)

    if angles.size == degree:                # outer phase missing -> pad with 0
        full_angles = np.append(angles, 0.0)   # now length = degree + 1
    elif angles.size == degree + 1:          # already complete
        full_angles = angles
    else:
        raise ValueError(
            f"Unexpected number of phases ({angles.size}) for degree {degree}. "
            "Expected either `degree` or `degree+1` entries."
        )

    # Apply the conversion formula.
    out = np.zeros(degree + 1)
    out[1] = full_angles[0] + full_angles[degree] + (degree - 1) * np.pi / 2
    out[2:degree + 1] = [
        full_angles[j - 1] - np.pi / 2 for j in range(2, degree + 1)
    ]

    # Drop the leading dummy entry and reverse the order.
    return np.flip(out[1:])


# ======================================================================
# 5. The batched fg Hadamard-test machine
# ======================================================================
class FGHadamardBatch:
    """
    Encapsulates every circuit routine called by
    ``run_fg_hadamard_batch_cos`` (and its sine sibling):

    register layout, discretised grids, power-law QSP coefficients,
    state-preparation unitaries (Uf/Ug/Uh), QSVT sub-circuits,
    batched phase generation (``phases_batch``) and the batched
    Hadamard-test QNode (``hadamard_test_fg_batch``).

    Parameters
    ----------
    cfg : ModelConfig
        Model constants and register widths.
    device : str
        PennyLane device name; the batched torch interface used here
        expects a Lightning (GPU) device.
    torch_device : str
        PyTorch device for the batched phase tensors ("cuda").
    plot : bool
        If True, ``phases_batch`` also plots the QSP response for every
        omega (debugging aid; keep off for sweeps).
    """

    def __init__(self, cfg: ModelConfig = CFG,
                 device: str = "lightning.gpu",
                 torch_device: str = "cuda",
                 plot: bool = False):
        self.cfg = cfg
        self.torch_device = torch_device
        self.plot = plot

        # ---------------- register layout (identical to the notebook) ----
        nbits_x, nbits_y, nbits_z = cfg.nbits_x, cfg.nbits_y, cfg.nbits_z
        self.x_wires = list(range(7, 7 + nbits_x))
        self.y_wires = list(range(7 + nbits_x, 7 + nbits_x + nbits_y))
        self.z_wires = list(range(7 + nbits_x + nbits_y,
                                  7 + nbits_x + nbits_y + nbits_z))
        assert len(self.x_wires) == nbits_x
        assert len(self.y_wires) == nbits_y
        assert len(self.z_wires) == nbits_z

        self.af_wire = [4]                      # ancilla for Uf
        self.ag_wire = [5]                      # ancilla for Ug
        self.ah_wire = [6]                      # ancilla for Uh
        self.c_wires = [1, 2, 3]                # control wires of the QSP blocks
        self.a_wire = [0]                       # Hadamard-test ancilla

        self.all_wires = (self.a_wire + self.c_wires + self.af_wire
                          + self.ag_wire + self.ah_wire
                          + self.x_wires + self.y_wires + self.z_wires)

        # ---------------- discretised variables --------------------------
        self.theta_ = np.linspace(-np.pi, np.pi, 2 ** nbits_x, endpoint=True)
        self.distance_ = np.linspace(-1.0, 1.0, 2 ** nbits_y)
        self.fading_ = np.linspace(0.0, 1.0, 2 ** nbits_z)

        # ---------------- power-law QSP coefficients (once) ---------------
        self.cheb_power = build_power_law_chebyshev(cfg)
        self.coeffs_power = convert(getphases(self.cheb_power, cfg.qsp_err),
                                    cfg.deg_power_law)
        assert len(self.coeffs_power) == cfg.deg_power_law, \
            "convert(raw, deg) output has unexpected length"

        # ---------------- device + batched QNode --------------------------
        # Lightning (GPU) automatically recognises the batch dimension.
        self.dev = qml.device(device, wires=len(self.all_wires), shots=None)
        self.hadamard_test_fg_batch = qml.qnode(
            self.dev, interface="torch", diff_method=None
        )(self._hadamard_circuit)

    # ------------------------------------------------------------------
    # 5.1 Helper layers (unchanged from the notebook)
    # ------------------------------------------------------------------
    def CpiNOT(self, target_wire, control_wires):
        qml.MultiControlledX(wires=list(control_wires) + [target_wire])

    def qsp_phase_layer(self, target_wire, control_wires, phi,
                        global_control_wire=None):
        for c in control_wires:
            qml.X(wires=c)
        self.CpiNOT(target_wire, control_wires)
        if isinstance(global_control_wire, int):
            qml.ctrl(qml.RZ, control=global_control_wire)(-2 * phi, target_wire)
        else:
            qml.RZ(-2 * phi, target_wire)
        self.CpiNOT(target_wire, control_wires)
        for c in control_wires:
            qml.X(wires=c)

    # ------------------------------------------------------------------
    # 5.2 State-preparation unitaries (BlockEncode, dressed with a Z)
    # ------------------------------------------------------------------
    def Uf(self):
        """Angle register: eigenvalues cos(theta_k)."""
        rot = np.cos(self.theta_)
        qml.Z(self.af_wire[0])                      # rightmost in the product: B.Z
        qml.BlockEncode(np.diag(rot),
                        wires=[self.af_wire[0]] + self.x_wires)

    def Ug(self):
        """Distance register: BlockEncode dressed to reproduce the
        Mottonen unitary exactly."""
        qml.Z(self.ag_wire[0])                      # rightmost in the product: B.Z
        qml.BlockEncode(np.diag(self.distance_),
                        wires=[self.ag_wire[0]] + self.y_wires)

    def Uh(self):
        """Fading register: eigenvalues h_k in [0, 1]."""
        qml.Z(self.ah_wire[0])                      # rightmost in the product: B.Z
        qml.BlockEncode(np.diag(self.fading_),
                        wires=[self.ah_wire[0]] + self.z_wires)

    # ------------------------------------------------------------------
    # 5.3 QSVT sub-circuits
    # ------------------------------------------------------------------
    def qsvt_sequence_circuit_g(self, phi_list=None, control_wire=None):
        """QSVT block implementing the power-law part (forward-first)."""
        if phi_list is None:
            phi_list = self.coeffs_power
        assert len(phi_list) == len(self.coeffs_power)
        for k, phi in enumerate(phi_list):
            forward = (k % 2 == 0)                  # forward-first, both parities
            if forward:
                self.Ug()
            else:
                qml.adjoint(self.Ug)()
            self.qsp_phase_layer(self.c_wires[1], self.ag_wire, phi, control_wire)

    def apply_block_imag(self, phis):
        """Imaginary-part block used inside fg."""
        anc = self.c_wires[0]

        qml.H(wires=anc)

        self.qsvt_sequence_circuit_g(phis, control_wire=anc)
        # controlled on the zero value
        qml.X(anc)
        qml.adjoint(self.qsvt_sequence_circuit_g)(phis, control_wire=anc)
        qml.X(anc)

        qml.H(wires=anc)
        qml.adjoint(qml.S(wires=anc))
        qml.X(anc)


    def apply_block_imag_adjoint(self, phis):
        qml.adjoint(self.apply_block_imag)(phis)

    def flipancilla(self, ctrl_wires):
        for w in ctrl_wires:
            qml.X(wires=w)

    # ------------------------------------------------------------------
    # 5.4 Full fg QSVT sequence (the one that is measured)
    # ------------------------------------------------------------------
    def qsvt_sequence_circuit_fg(self, phi_list, global_control_wire=None):
        """Full QSVT sequence for the (cosine x power-law) block."""
        target = self.c_wires[2]
        control = [self.c_wires[0]] + self.af_wire + self.ah_wire + self.ag_wire

        for k, phi in enumerate(phi_list):
            forward = (k % 2 == 0)                  # forward-first
            if forward:
                self.Uh(); self.Uf()
                self.apply_block_imag(self.coeffs_power)
            else:
                qml.adjoint(self.Uh)(); qml.adjoint(self.Uf)()
                self.apply_block_imag_adjoint(self.coeffs_power)

            self.flipancilla(control)
            qml.MultiControlledX(wires=control + [target])
            if isinstance(global_control_wire, int):
                qml.ctrl(qml.RZ, control=global_control_wire)(-2 * phi, target)
            else:
                qml.RZ(-2 * phi, target)
            qml.MultiControlledX(wires=control + [target])
            self.flipancilla(control)

    # ------------------------------------------------------------------
    # 5.5 Probability amplitudes (Mottonen state preparation)
    # ------------------------------------------------------------------
    def annulus_amplitudes(self, r):
        """
        Normalised amplitudes for distances r in [xmin, xmax] with the
        uniform-in-area annulus pdf  2 r / (xmax^2 - xmin^2).
        """
        p = (2.0 * np.abs(r)) / (self.cfg.xmax ** 2 - self.cfg.xmin ** 2)
        a = np.sqrt(p)
        return a / np.linalg.norm(a)

    def rayleigh_amplitudes(self, h):
        """Normalised amplitudes for a Rayleigh variable (sigma)."""
        p = rayleigh.pdf(h, scale=self.cfg.sigma)
        p /= p.sum()
        a = np.sqrt(p)
        return a / np.linalg.norm(a)

    # ------------------------------------------------------------------
    # 5.6 Batched phase generation
    # ------------------------------------------------------------------
    def phases_batch(self, omega_array, delta=0.0, plot=None):
        """
        Vectorised cosine (delta = 0) or sine (delta = -pi/2) QSP phase
        generation for every omega in ``omega_array``.

        Returns a torch tensor of shape (batch, n_params) on CPU.
        """
        if plot is None:
            plot = self.plot
        omegas = np.asarray(omega_array, dtype=np.float64)
        degree = self.cfg.deg_sin if delta == -np.pi / 2 else self.cfg.deg_cos

        batch_phases = []
        for w in omegas:
            # Cosine Chebyshev series -- no max_fading factor in the
            # variable, only in the argument of the trigonometric function.
            def _intfunc(x):
                _phase = np.real(x) * w * self.cfg.B * self.cfg.max_power \
                    * self.cfg.max_fading
                if delta == -np.pi / 2:
                    return -np.sin(_phase)
                return np.cos(_phase)

            cheb = cheb_series(_intfunc, degree=degree)

            xs = np.linspace(-1.0, 1.0, 1025)
            approx = np.polynomial.chebyshev.chebval(xs, cheb.coef)
            print("max |P| :", np.max(np.abs(approx)))
            print("sup-norm excess over 1:", np.max(np.abs(approx)) - 1)

            # pyqsp's sym_qsp requires |P| <= 1 on the whole interval
            if np.max(np.abs(approx)) > 1:
                phases = getphases(np.asarray(
                    0.99995 * cheb.coef / np.max(np.abs(approx)), dtype=float),
                    self.cfg.qsp_err)
            else:
                phases = getphases(np.asarray(cheb.coef, dtype=float),
                                   self.cfg.qsp_err)

            if plot:
                PlotQSPResponse(phases, sym_qsp=True, target=_intfunc)

            batch_phases.append(convert(-phases, degree))

        batch_np = np.stack(batch_phases)                     # (batch, n_params)
        return torch.tensor(batch_np, dtype=torch.float64)

    # ------------------------------------------------------------------
    # 5.7 Batched QNode (Lightning GPU)
    # ------------------------------------------------------------------
    def _hadamard_circuit(self, phi_cos_batch):
        """Body of the batched Hadamard-test QNode."""
        cfg = self.cfg

        amps_y = self.annulus_amplitudes(
            cfg.xmin + np.abs(self.distance_) * (cfg.xmax - cfg.xmin))
        amps_z = self.rayleigh_amplitudes(self.fading_ * cfg.max_fading)

        # Prepare the distance (y) and fading (z) registers
        qml.MottonenStatePreparation(amps_y, wires=self.y_wires)
        qml.MottonenStatePreparation(amps_z, wires=self.z_wires)

        # Angle (x) register: uniform superposition
        for w in self.x_wires:
            qml.Hadamard(w)

        # Ancilla preparation (identical for every batch entry)
        anc = self.a_wire[0]
        qml.Hadamard(anc)

        # fg QSVT block, controlled on the Hadamard-test ancilla
        qml.ctrl(self.qsvt_sequence_circuit_fg, control=anc)(phi_cos_batch)

        # Finish the Hadamard test
        qml.S(anc)
        qml.Hadamard(anc)

        # Observation: Z on the ancilla -- evaluated per batch entry
        return qml.expval(qml.Z(anc))

    # ------------------------------------------------------------------
    # 5.8 Public entry points
    # ------------------------------------------------------------------
    def run_fg_hadamard_batch_cos(self, omega_array):
        """
        Evaluate the fg Hadamard test (cosine branch) for every omega in
        ``omega_array`` using a single batched QNode execution.
        """
        phi_cos_batch = self.phases_batch(omega_array).to(self.torch_device)
        # The QNode expects (n_params, batch) and returns a tensor
        # of shape (batch,).
        batch_vals = self.hadamard_test_fg_batch(phi_cos_batch.T)
        return batch_vals.detach().cpu().numpy()

    def run_fg_hadamard_batch_sin(self, omega_array):
        """Same as above, with the pi/2 phase offset (sine branch)."""
        phi_sin_batch = self.phases_batch(omega_array,
                                          delta=-np.pi / 2).to(self.torch_device)
        batch_vals = self.hadamard_test_fg_batch(phi_sin_batch.T)
        return batch_vals.detach().cpu().numpy()


# ======================================================================
# 6. The main calculation (the notebook's "# Acutal calculation" block)
# ======================================================================
def run_main_calculation(
    omega_array=None,
    cfg: ModelConfig = CFG,
    device: str = "lightning.gpu",
    torch_device: str = "cuda",
    plot: bool = False,
    save: bool = True,
    output_dir: str = ".",
    nilt: int = 1,
    quiet: bool = False,
):
    """
    Execute the main calculation of the notebook.

    1.  Checks that a CUDA GPU is available;
    2.  builds the sweep omega = linspace(0, 10, 40) (zero removed);
    3.  runs the batched fg Hadamard test (cosine branch) in one GPU pass;
    4.  prepends the omega = 0 point (<Z> = -1) and a dummy sine result;
    5.  saves the sweep to the .npz file consumed by
        :func:`recalculate.recalculate`.

    Returns
    -------
    omegas : ndarray
        Frequency vector, including the prepended zero.
    results_cos : ndarray
        <Z> of the cosine branch (real part of the characteristic
        function, up to the -1 offset convention of the notebook).
    results_sin : ndarray
        Dummy zero array (sine branch not executed).
    path : str or None
        Path of the saved .npz file (None if ``save=False``).
    """
    # ------------------------------------------------------------------
    # Cuda check
    # ------------------------------------------------------------------
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU not detected - aborting.")
    if not quiet:
        print("Running on GPU:", torch.cuda.get_device_name(0))

    # ------------------------------------------------------------------
    # Example sweep of omega values
    # ------------------------------------------------------------------
    if omega_array is None:
        omegas = np.linspace(0, 10, 40)       # different frequencies
        omegas = omegas[1:]                    # remove zero frequency
    else:
        omegas = np.asarray(omega_array, dtype=float)

    fg = FGHadamardBatch(cfg=cfg, device=device,
                         torch_device=torch_device, plot=plot)

    # Execute the whole sweep in one GPU kernel
    results_cos = fg.run_fg_hadamard_batch_cos(omegas)

    # Append a zero-frequency point
    results_cos = np.insert(results_cos, 0, -1)
    omegas = np.insert(omegas, 0, 0)

    # Dummy results (sin) for symmetry considerations
    results_sin = np.zeros(len(results_cos))

    if not quiet:
        print("\nomega  ->  <Z>")
        for w, zR, zI in zip(omegas, results_cos, results_sin):
            print(f"{w:5.3f} -> {zR: .6f} {zI: .6f}")

    path = None
    if save:
        os.makedirs(output_dir, exist_ok=True)
        path = os.path.join(
            output_dir,
            f"data NILT_{nilt}_deg_cos_{cfg.deg_cos}_deg_sin_{cfg.deg_sin}"
            f"_deg_power_law_{cfg.deg_power_law}_ny_{cfg.nbits_y}.npz",
        )
        np.savez(path, omegas, results_cos, results_sin)
        if not quiet:
            print(f"Saved: {path}")

    return omegas, results_cos, results_sin, path


if __name__ == "__main__":
    run_main_calculation()