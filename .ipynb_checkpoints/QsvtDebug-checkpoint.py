"""Compact QSVT example – power‑law g(y) nested inside a cosine f(x).

The script contains:
* the full set of sub‑routines required for the QSVT,
* the bug‑fixed multi‑controlled X,
* the original PlotQSPResponse visualisation,
* a helper that prints the QSVT matrix for the distance variable only.
"""

# ----------------------------------------------------------------------
# Imports
# ----------------------------------------------------------------------
import numpy as np
import matplotlib.pyplot as plt
import pennylane as qml
from pennylane import numpy as pnp
from pyqsp.angle_sequence import QuantumSignalProcessingPhases
from pyqsp.poly import PolyTaylorSeries
from pyqsp.response import PlotQSPResponse        # <-- original response plot


# ----------------------------------------------------------------------
# Quantum register layout (11 qubits)
# ----------------------------------------------------------------------
class Regs:
    """Container for all wire groups."""
    def __init__(self, x, y, af, ag, c, a):
        self.x_wires = list(x)      # θ‑register (3 qubits)
        self.y_wires = list(y)      # distance register (2 qubits)
        self.af_wires = list(af)    # ancilla for f̂ (cosine)
        self.ag_wires = list(ag)    # ancilla for ĝ (power‑law)
        self.c = list(c)            # control ancillae for QSP (3 qubits)
        self.a = list(a)            # Hadamard‑test ancilla (1 qubit)

    @property
    def all_wires(self):
        return self.a + self.c + self.af_wires + self.ag_wires + \
               self.x_wires + self.y_wires

regs = Regs(
    x=range(6, 9),          # 3 qubits → θ
    y=range(9, 12),         # 2 qubits → distance
    af=[4],                 # ancilla for f̂
    ag=[5],                 # ancilla for ĝ
    c=range(1, 4),          # three control ancillae
    a=[0]                   # Hadamard‑test ancilla
)

# ----------------------------------------------------------------------
# Model parameters (debug values – feel free to change)
# ----------------------------------------------------------------------
xmin, xmax = 0, 1.0
alpha = 4                     # power‑law exponent
gamma = -alpha
sigma = 1
B = 1
omega_ = 1
deg_power_law = 4
deg_cos = 9

def extfun(x):
    return np.sin(2*np.pi*x)

# Discretised variable arrays (scaled later)
theta_ = np.linspace(-1, 1, 2 ** len(regs.x_wires))
distance_ = np.linspace(-1, 1, 2 ** len(regs.y_wires))
H_ = np.linspace(0, 3 * sigma, 2 ** len(regs.x_wires))

dev = qml.device("default.qubit", wires=regs.all_wires)

# ----------------------------------------------------------------------
# Block‑encodings (state‑preparations)
# ----------------------------------------------------------------------
def Uf():
    """Encode cos θ in the af‑ancilla."""
    from pennylane.templates.state_preparations.mottonen import \
        _apply_uniform_rotation_dagger as r_unitary
    rot = 2 * theta_               # θ‑array defined later
    r_unitary(qml.RY, rot,
              control_wires=regs.x_wires[::-1],
              target_wire=regs.af_wires[0])

def Ug():
    """Encode yᵅ (power‑law) in the ag‑ancilla."""
    from pennylane.templates.state_preparations.mottonen import \
        _apply_uniform_rotation_dagger as r_unitary
    rot = 2 * np.arccos(distance_)              # distance_ defined later
    r_unitary(qml.RY, rot,
              control_wires=regs.y_wires[::-1],
              target_wire=regs.ag_wires[0])

# ----------------------------------------------------------------------
# Low‑level QSP helpers (bug‑fixed CpiNOT)
# ----------------------------------------------------------------------
def CpiNOT(target, controls):
    """Multi‑controlled X – target is a single wire (int)."""
    qml.MultiControlledX(wires=controls + [target])

def qsp_phase_layer(target, controls, phi, isControlled = False, control_wires = None):
    """One QSP phase step."""
    for c in controls:
        qml.X(wires=c)
    CpiNOT(target, controls)
    if isControlled:
        qml.ctrl(qml.RZ, control=control_wires)(-2 * phi, target)
    else:
        qml.RZ(-2 * phi, target)
    CpiNOT(target, controls)
    for c in controls:
        qml.X(wires=c)

# ----------------------------------------------------------------------
# QSVT for the power‑law g(y)
# ----------------------------------------------------------------------
def qsvt_sequence_circuit_g(phi_list, degree = deg_power_law, control_wires = None, isControlled = False):
    """QSVT block that implements the *g(y)* (power‑law) part."""
    forward_on_odd = (degree % 2 == 1)

    for k, phi in enumerate(phi_list):
        forward = (k % 2 == 1) if forward_on_odd else (k % 2 == 0)

        if k % 2 ==1:
            Ug()
            qsp_phase_layer(regs.c[1], regs.ag_wires, phi, control_wires = control_wires, isControlled = isControlled)
        else:
            qml.adjoint(Ug)()
            qsp_phase_layer(regs.c[1], regs.ag_wires, phi, control_wires = control_wires, isControlled = isControlled)

def qsvt_sequence_g(phases):
    qsvt_sequence_circuit_g(phases, deg_power_law)
    return qml.state()

# ----------------------------------------------------------------------
# Low-level QSP helpers
# ----------------------------------------------------------------------
def CpiNOT(target, controls):
    """Multi-controlled X – target is a single wire (int)."""
    qml.MultiControlledX(wires=controls + [target])

def qsp_phase_layer(target, controls, phi, isControlled=False, control_wires=None):
    """One QSP phase step."""
    for c in controls:
        qml.X(wires=c)
    CpiNOT(target, controls)
    # CHANGE 1 (validated convention, rz_sign = +1):
    # the un-negated convert(raw, deg) pairs with RZ(+2 phi).
    # The old RZ(-2 phi) was only consistent with convert(-phases, ...).
    if isControlled:
        qml.ctrl(qml.RZ, control=control_wires)(2 * phi, target)
    else:
        qml.RZ(2 * phi, target)
    CpiNOT(target, controls)
    for c in controls:
        qml.X(wires=c)

# ----------------------------------------------------------------------
# QSVT for the power-law g(y)
# ----------------------------------------------------------------------
def qsvt_sequence_circuit_g(phi_list, degree=deg_power_law,
                            control_wires=None, isControlled=False):
    """QSVT block that implements the *g(y)* (power-law) part."""
    n = len(phi_list)                     # == degree, guaranteed by convert
    assert n == degree, (
        f"got {n} phases for degree {degree} — "
        "pass convert(raw, deg) output, not raw pyqsp angles")

    # CHANGE 2 (validated convention, forward_first = True):
    # the sequence starts with a FORWARD signal application for both
    # parities, so the forward/backward alternation is fixed, not
    # degree-dependent. The old (degree % 2 == 1) branch made k = 0 a
    # backward step for odd degree, contradicting Definition 2.3.5.
    forward_on_odd = (n % 2 == 1)         # unused placeholder, see below
    first_forward = True                  # True for odd n AND even n

    # CHANGE 3 (Lemma 2.3.9, odd-n clause): when the sequence runs
    # controlled, one signal application must be controlled as well,
    # otherwise the control-0 branch carries a stray Ug (the U/U* counts
    # are unbalanced for odd n).
    control_first_forward = isControlled and (n % 2 == 1)

    for k, phi in enumerate(phi_list):
        forward = (k % 2 == 0) if first_forward else (k % 2 == 1)

        if forward:
            if control_first_forward:
                qml.ctrl(Ug, control=control_wires)()
            else:
                Ug()
            qsp_phase_layer(regs.c[1], regs.ag_wires, phi,
                            control_wires=control_wires,
                            isControlled=isControlled)
        else:
            qml.adjoint(Ug)()
            qsp_phase_layer(regs.c[1], regs.ag_wires, phi,
                            control_wires=control_wires,
                            isControlled=isControlled)

# ----------------------------------------------------------------------
# Matrix helpers (used for both visualisations and printing)
# ----------------------------------------------------------------------
def matrix_of_callable(op, *args, wire_order):
    """Return the matrix of a PennyLane callable."""
    qs = qml.tape.make_qscript(lambda: op(*args))()
    return qml.matrix(qs, wire_order=wire_order)

def extract_ancilla_zero_block(U, n_anc, n_sys):
    """Return the top‑left 2ⁿˢ×2ⁿˢ block (ancilla = |0⟩)."""
    dim = 2 ** n_sys
    return U[:dim, :dim]



# ----------------------------------------------------------------------
# Utility functions for the power‑law
# ----------------------------------------------------------------------
def scale_s_to_x(y):
    """Map y∈[-1,1] → x∈[xmin,xmax] (odd symmetry)."""
    return np.where(y <= 0,
                    -xmax + (y + 1) * (xmax - xmin),   # negative side (abs)
                    xmin + y * (xmax - xmin))          # positive side

def power_function(y, a):
    return scale_s_to_x(y) ** a

max_val = 1 #power_function(0, alpha)          # normalisation ( = 1 for the debug case)
def rescaled_power(y, a, M=max_val):
    return power_function(y, a) / M

# ----------------------------------------------------------------------
# Phase generation (QSP)
# ----------------------------------------------------------------------
def get_phases(poly):
    phases, _, _ = QuantumSignalProcessingPhases(
        poly, method='sym_qsp', chebyshev_basis=True,
        signal_operator="Wx")
    return phases

def get_cheby_power_law(alpha, deg=deg_power_law):
    poly = PolyTaylorSeries().taylor_series(
        func=lambda x: rescaled_power(x, alpha),
        degree=deg, max_scale=1, chebyshev_basis=True,
        cheb_samples=2 * deg)
    return poly

def get_cheby_cos(omega, deg=deg_cos):
    poly = PolyTaylorSeries().taylor_series(
        func=lambda x: extfun(x),
        degree=deg, max_scale=1, chebyshev_basis=True,
        cheb_samples=2 * deg)
    return poly

#===============================================================
# Conversion to the R(x) convention of the Thesis (this is real stuff)
#===============================================================
def convert(angles, degree):
    angles = np.asarray(angles, dtype=float)

    if angles.size == degree:                # outer phase missing → pad with 0
        full_angles = np.append(angles, 0.0)   # now length = degree + 1
    elif angles.size == degree + 1:          # already complete
        full_angles = angles
    else:
        raise ValueError(
            f"Unexpected number of phases ({angles.size}) for degree {degree}. "
            "Expected either `degree` or `degree+1` entries."
        )

    # --------------------------------------------------------------
    # 2. Apply the original conversion formula (now safe).
    # --------------------------------------------------------------
    out = np.zeros(degree + 1)
    out[1] = full_angles[0] + full_angles[degree] + (degree - 1) * np.pi / 2
    out[2:degree + 1] = [
        full_angles[j - 1] - np.pi / 2 for j in range(2, degree + 1)
    ]

    # --------------------------------------------------------------
    # 3. Drop the leading dummy entry (index 0) and reverse the orderS
    #    to obtain the R‑convention angles.
    # ------------------------------------------------------------S-
    return np.flip(out[1:])


a_phases_power_law = get_phases(get_cheby_power_law(alpha))
a_phases_cos      = get_phases(get_cheby_cos(omega_))



# converts the coeffs

phases_power_law = convert(a_phases_power_law, deg_power_law)

phases_cos = convert(a_phases_cos, deg_cos)

U0 = matrix_of_callable(qsvt_sequence_circuit_g, phases_power_law,
                        deg_power_law,
                        wire_order=[regs.c[1]] + regs.ag_wires + regs.y_wires)

# ----------------------------------------------------------------------
# Plotting helpers
# ----------------------------------------------------------------------
def plot_powerlaw_qsvt():
    """Compare QSVT‑generated Im(g) with the analytical rescaled power‑law."""
    U = matrix_of_callable(
        qsvt_sequence_circuit_g,
        phases_power_law,
        deg_power_law,
        wire_order=[regs.c[1], regs.ag_wires[0]] + regs.y_wires)

    block = extract_ancilla_zero_block(U, n_anc=1,
                                       n_sys=len(regs.y_wires))
    imag_diag = np.round(np.imag(np.diagonal(block)), 5)

    plt.figure()
    plt.plot(distance_, imag_diag, 'x-', label='QSVT Im')
    plt.plot(distance_, rescaled_power(distance_, alpha),
             '-', label='Analytical $g(y)$')
    plt.xlabel(r'Rescaled distance')
    plt.title('Power‑law QSVT')
    plt.grid(True)
    plt.legend()
    plt.show()


def plot_blockimag_qsvt():
    
    def apply_block_imag(phis):
        anc = regs.c[0]
        qml.H(wires=anc)
        qml.Y(wires=anc)

        # controlled qsvt sequence
        # fist is control value = 1, hence flip the ancilla
        qml.X(anc)
        qml.ctrl(qsvt_sequence_circuit_g, anc) (phis, isControlled=False, control_wires=anc)
        qml.X(anc)
        # The adjoint needs a control value = 0, no ancilla flipping
        qml.adjoint( qml.ctrl(qsvt_sequence_circuit_g, anc) ) (phis, isControlled=False, control_wires=anc)
        qml.H(wires=anc)
        qml.adjoint(qml.S(wires=anc))
        
    """Compare QSVT‑generated Im(g) with the analytical rescaled power‑law."""
    U = matrix_of_callable(
        apply_block_imag,
        phases_power_law,
        wire_order=[regs.c[0], regs.c[1], regs.ag_wires[0]] + regs.y_wires)

    block = extract_ancilla_zero_block(U, n_anc=1,
                                       n_sys=len(regs.y_wires))
    real_diag = np.round(np.real(np.diagonal(block)), 5)

    plt.figure()
    plt.plot(distance_, real_diag, 'x-', label='QSVT block')
    plt.plot(distance_, rescaled_power(distance_, alpha),
             '-', label='Analytical $g(y)$')
    plt.xlabel(r'Rescaled distance')
    plt.title('Power‑law QSVT')
    plt.grid(True)
    plt.legend()
    plt.show()
    
    def gadget_matrix(phis):
        def circ():
            apply_block_imag(phis)
        return matrix_of_callable(circ,
            wire_order=[regs.c[0], regs.c[1], regs.ag_wires[0]] + regs.y_wires)

    Ug_mat = gadget_matrix(phases_power_law)
    dim = 2 ** len(regs.y_wires)
    blk = Ug_mat[:dim, :dim]                     # anc = c1 = ag = 0 sector ONLY
    vals = np.diagonal(blk)

    plt.plot(distance_, vals.imag, 'x-', label='Im[gadget output]')
    plt.plot(distance_, rescaled_power(distance_, alpha), '--', label='$y^3$')
    plt.legend(); plt.show()
    
def plot_nested_qsvt():
    """Show the result of the nested (cos ∘ g) circuit."""
    # ----- auxiliary block that extracts Im[g] -----
    def apply_block_imag(phis):
        anc = regs.c[0]
        qml.H(wires=anc)
        qml.Y(wires=anc)

        # controlled qsvt sequence
        # fist is control value = 1, hence flip the ancilla
        qml.X(anc)
        qsvt_sequence_circuit_g (phis, isControlled=True, control_wires=anc)
        qml.X(anc)
        # The adjoint needs a control value = 0, no ancilla flipping
        qml.adjoint( qsvt_sequence_circuit_g ) (phis, isControlled=True, control_wires=anc) 
        qml.H(wires=anc)
        qml.adjoint(qml.S(wires=anc))

    def apply_block_imag_adj(phis):
        qml.adjoint(apply_block_imag)(phis)

    def flip(wires):
        for w in (wires if isinstance(wires, (list, tuple)) else [wires]):
            qml.X(wires=w)

    # ----- nested circuit (cos ∘ g) -----
    def qsvt_sequence_circuit_nested(phases,
                                 deg_cos,
                                 isControlled=False,
                                 control_wires=None):
        """
        Nested QSVT that implements   f(x) = cos( g(y) )
        where   g(y)  – power‑law sub‑circuit,
                f(x)  – cosine sub‑circuit.

        Parameters
        ----------
        phases : array‑like
            Phase angles for the outer cosine polynomial (already converted
            to the R‑convention).
        deg_cos : int
            Degree of the cosine polynomial; required to decide the forward‑/
            backward parity.
        isControlled, control_wires : optional
            Same arguments as in the original routine – they allow the whole
            block to be used as a controlled operation.
        """
        target = regs.c[2]                     # ancilla that carries the final result
        ctrl   = [regs.c[0]] + regs.af_wires + regs.ag_wires   # multi‑controlled X wires

        first_forward = True

        for k, phi in enumerate(phases):
            # ``forward`` is True when the current iteration should apply Uf
            # (the cosine block‑encoding) rather than its adjoint.
            forward = (k % 2 == 0) if first_forward else (k % 2 == 1)

            if forward:                         # -------- forward step --------
                Uf()                             # apply the cosine block‑encoding
                apply_block_imag(phases_power_law)

            else:                               # -------- backward step -------
                qml.adjoint(Uf)()                # Uf†
                apply_block_imag_adj(phases_power_law)

            for w in ctrl:
                qml.X(wires=w)
            qml.MultiControlledX(wires=ctrl + [target])

            if isControlled:
                qml.ctrl(qml.RZ, control=control_wires)(-2 * phi, target)
            else:
                qml.RZ(-2 * phi, target)

            qml.MultiControlledX(wires=ctrl + [target])
            for w in ctrl:
                qml.X(wires=w)

   # Get the ordered list for our demo circuit

    wire_order = [regs.c[0], regs.c[1], regs.c[2],
                  regs.ag_wires[0], regs.af_wires[0]] + \
                 regs.y_wires + regs.x_wires


    U = matrix_of_callable(qsvt_sequence_circuit_nested,
                           phases_cos,
                           deg_cos,
                           wire_order=wire_order)

    block = extract_ancilla_zero_block(
        U, n_anc=2,
        n_sys=len(regs.y_wires) + len(regs.x_wires) )

    real = np.round(np.real(np.diagonal(block)), 5)
    imag = np.round(np.imag(np.diagonal(block)), 5)

    plotColorMap(block)
    plt.figure()
    dot = np.tensordot(distance_, theta_, axes=0).reshape(-1)
    
    plt.plot( imag, 'x-', label='QSVT Im')
    plt.plot( real, 'x-', label='QSVT Re')
    #plt.plot(distance_, np.cos(2 * np.pi * np.imag(first_ext_diag)),
    #         '-', label='Cosine of 1st QSVT')
    #plt.plot(dot, np.cos(2 * np.pi * rescaled_power(distance_, alpha)),
             #'-', label='Analytical cosine')
    plt.xlabel('Rescaled distance')
    plt.title('Nested QSVT')
    plt.grid(True)
    plt.legend()
    plt.show()


def plot_qsvt_response():
    """Original PlotQSPResponse visualisation (full response curve)."""
    # The PlotQSPResponse class expects the phase list and the polynomial
    # (or a callable) that was n.
    # Here we visualise the response for the *power‑law* sub‑routine.
    from pyqsp.response import PlotQSPResponse
    PlotQSPResponse(a_phases_power_law, sym_qsp=True, target= lambda x : rescaled_power(x,alpha, max_val) )    
    PlotQSPResponse(a_phases_cos, sym_qsp=True, target= lambda x : extfun(x) )  


def print_qsvt_single_variable():
    """Build the QSVT matrix for the distance register only and print it."""
    # The matrix acts on the ancilla (c[1]) + the distance qubits.
    wire_order = [regs.c[1], regs.ag_wires[0]] + regs.y_wires
    U = matrix_of_callable(apply_block_imag,
                           phases_power_law,
                           wire_order=wire_order)

    # Keep only the ancilla‑zero block (the effective processor on the distance qubits)
    block = extract_ancilla_zero_block(U,
                                       n_anc=1,
                                       n_sys=len(regs.y_wires))

    # Print a tidy representation (real and imaginary parts rounded to 4 d.p.)
    np.set_printoptions(precision=4, suppress=True)
    print("=== QSVT matrix for the distance variable (ancilla ‑> |0⟩) ===")
    print("Real part:\n", np.real(block))
    print("\nImaginary part:\n", np.imag(block))

def plotColorMap(b):
    diag_imag = np.imag(np.diagonal(b))

    Z = diag_imag.reshape(2**len(regs.x_wires), 2**len(regs.y_wires))          # rows → θ, columns → distance

    theta_min, theta_max = -1.0, 1.0                 # rescaled θ ∈ [−1, 1]
    dist_min ,  dist_max  = -1.0, 1.0                # rescaled distance ∈ [−1, 1]

    theta_vals = np.linspace(theta_min, theta_max, 2**len(regs.x_wires))
    dist_vals  = np.linspace(dist_min , dist_max , 2**len(regs.y_wires))

    plt.figure(figsize=(6, 5))
    # imshow expects the first axis = y‑direction, so we transpose to keep
    # θ on the horizontal axis and distance on the vertical axis.
    plt.imshow(
        Z.T,                                         # transpose for correct orientation
        extent=[theta_vals[0], theta_vals[-1],
                dist_vals[0] , dist_vals[-1]],
        origin='lower',                             # y‑axis grows upwards
        aspect='auto',
        cmap='viridis'                               # feel free to change
    )

    cbar = plt.colorbar(label="")
    plt.ylabel('Rescaled angle')
    plt.xlabel('Rescaled distance')
    plt.title('Two‑dimensional QSVT response (cos x power‑law)')
    plt.tight_layout()
    plt.show()


# ----------------------------------------------------------------------
# Example usage
# ----------------------------------------------------------------------
if __name__ == "__main__":
    
 
    
    # 1. Basic power‑law visualisation
    plot_powerlaw_qsvt()

    # 2. Original response‑curve visualisation
    plot_qsvt_response()

    # 3. Nested cosine‑of‑power‑law circuit
    plot_nested_qsvt()

    # 4. Print the QSVT matrix for the distance variable
    print_qsvt_single_variable()