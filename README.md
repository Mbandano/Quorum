# Quorum — Quantum computation of radio-interference statistics

Code accompanying the manuscript *"Radio interference probability
calculations using quantum computers"* (Badano, Baldini & Lewis,
European Commission — Joint Research Centre).

The repository implements the quantum workflow proposed in the paper:
the characteristic function of the aggregate interference of `N`
independent emitters is evaluated coherently on a GPU simulator, using
two nested quantum singular-value transformations (QSVT) read out by a
Hadamard test, and the aggregate-power distribution is recovered by
classical Hankel inversion.

## Physical model

Single-emitter baseband amplitude
`f = B · D^(−γ) · H · cos θ`, with

* distance `D ∈ [600, 3000] m`, distributed uniformly in area
  (annulus pdf `2r/(r_max² − r_min²)`),
* path-loss exponent `γ = 2.27`,
* fading amplitude `H` Rayleigh with scale `σ = 4`, truncated at
  `3σ = 12` and renormalised (retained mass `Z ≈ 0.989`),
* phases `θ` uniform on `[0, 2π)`,
* amplitude prefactor `B = 10^(c/20) · 10⁴` with
  `c = 41.0 + 20 log₁₀(f_carrier/5.0)` dB
  (`B ≈ 1.19 × 10⁶` at 5.3 GHz).

All quantities are **dimensionless model units**. The circuit phase is
`ω·f`, i.e. `ω` is conjugate to the *linear* amplitude; there is no dB
or dBm calibration anywhere in the pipeline.

## Repository layout

| File | Purpose |
| --- | --- |
| `fg_hadamard.py` | Self-contained batched Hadamard-test implementation of the (cosine × power-law) QSVT block: model configuration, Chebyshev fits, QSP phase generation (`pyqsp`), block encodings (`Uf`, `Ug`, `Uh`), QSVT sub-circuits, batched phase generation and the batched QNode, plus the `run_main_calculation` driver. |
| `recalculate.py` | Post-processing driver: loads the quantum sweep, evaluates a deterministic mid-point integral and a Monte-Carlo reference of the same characteristic function, folds both through the Gil-Pelaez/Hankel inversion, produces the figures and the MSD results file. |
| `MonteCarlo.py` | External dependency of `recalculate` (`MultiInt`, `ChFun`, plotting helpers). Importable from the project, or injectable via the `multiint=` / `chfun=` arguments. |

## Requirements

* Python ≥ 3.9
* `numpy`, `scipy`, `matplotlib`
* `torch` (CUDA build — a physical GPU is required, the driver aborts otherwise)
* `pennylane` with the `pennylane-lightning-gpu` device
* [`pyqsp`](https://github.com/quantumlib/pyqsp) (QSP phase generation, `sym_qsp`)

The reference hardware was a single Nvidia RTX 8000 GPU.

## Usage

```bash
# 1. Run the quantum sweep (default: omega = linspace(0, 10, 40))
python fg_hadamard.py

# 2. Post-process: references, Hankel inversion, figures, MSD
python recalculate.py
```

`run_main_calculation` executes the whole sweep as **one batched QNode
call** (the QSP phase sequences for all frequencies are computed
classically first, then stacked into a single GPU execution) and saves
the result as

```
data NILT_<N>_deg_cos_<dcos>_deg_sin_<dsin>_deg_power_law_<dpow>_ny_<nbits>.npz
```

`recalculate` consumes that file and writes

* `ABSVAL_<tag>.pdf` — modulus of the characteristic function:
  quantum vs deterministic integral vs Monte Carlo,
* `PROB <tag>.pdf` — aggregate-power exceedance from the Hankel
  inversion of the quantum characteristic function vs the empirical
  Monte Carlo exceedance,
* `approx_results.txt` — appended MSD lines for each configuration.

Typical configurations (mirroring the manuscript's Table 2):

```python
recalculate(deg_power_law=10, nbits=4)
recalculate(deg_power_law=20, nbits=4)
recalculate(deg_power_law=40, nbits=4)
recalculate(deg_power_law=40, nbits=5)
```

Resource estimation (PennyLane `estimator`, Clifford+T compilation)
follows the fit of Eq. (18) of the manuscript,
`C_H = B·2ⁿ + (C/4)·d_cos·d_pow·n + A`, where `B·2ⁿ` is the exact
Möttönen preparation of the probability amplitudes and the linear term
is the QSVT contribution; the ramp block encodings are LCU
(`qml.PrepSelPrep`) with `K = n+1` terms and are linear in `n`.

## Known limitations

* **Sine branch.** `run_main_calculation` returns a dummy zero array
  for the sine branch; the characteristic function of the model is
  real and even, so only the cosine branch is needed.
* The characteristic-function comparisons are normalised by their
  maximum value (`phi / max(phi)`), which absorbs the Rayleigh
  truncation mass; this normalisation is load-bearing.


