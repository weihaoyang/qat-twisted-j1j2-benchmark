# Twisted spin-½ J₁–J₂ Heisenberg cylinder

This reproducible baseline fixes a 20-spin frustrated cylinder with a nonzero spin twist and supplies a normalized trial state for a numerical energy upper bound. The sparse calculation yields a Rayleigh quotient of **−9.632786584685281 Eh** (reported upper bound −9.63278657 Eh). A separate evaluation of the local bond observables yields −9.632786584685222 Eh. The source and results were prepared with OpenAI Codex under the submitting GitHub account. No quantum device was used.

![Cylinder geometry and comparison between the best basis product state and the submitted trial state.](benchmark.png)

## Instance

Let $x=0,1,2,3$ be the open axis and $y=0,1,2,3,4$ the periodic axis. The computational basis indexes the sites by $5x+y$, with an up spin represented by a 1. Rows of `hamiltonian.json` give the site indices $i,j$, exchange energy $J$ in hartree, and periodic winding $w$ for each directed bond. The chosen overall unit is $J_1=1$ Eh. It specifies the energy scale of this model and is independent of a material. The pairs with offsets $(0,1),(1,0)$ have $J_1$; those with offsets $(1,1),(1,-1)$ have $J_2=0.5$ Eh. Edges that leave the open axis are omitted. The formula for the Hamiltonian is

```math
H=\sum_{(i,j,J,w)}J\left[S_i^zS_j^z+
\tfrac12\left(e^{iw\phi}S_i^+S_j^-+e^{-iw\phi}S_i^-S_j^+\right)\right],
\qquad \phi=\frac{\pi}{3}.
```

Here $w=1$ for $y=4\to0$, $w=-1$ for $y=0\to4$, and $w=0$ otherwise. This convention applies to diagonal bonds as well. Each physical pair occurs once. The full Hilbert space has dimension $2^{20}=1{,}048{,}576$. The submitted state uses the invariant $S^z_{\rm total}=0$ block, containing 184,756 basis states.

Frustrated square-lattice Heisenberg cylinders close to $J_2/J_1=0.5$ are studied in finite-size DMRG, for example in [Wang and Sandvik](https://arxiv.org/abs/1702.08197). The odd circumference and spin twist in this benchmark provide a small complex-Hermitian test case with both competing exchanges. Its purpose is to verify phase handling at a periodic seam and provide a variational reference for spin-conserving simulators, quantum algorithms, or tensor-network methods on the same input. A comparison should use the same geometry, sign convention, basis, and energy units. No thermodynamic or quantum-advantage conclusion is claimed.

## Numerical method and checks

For each basis state, the sparse matrix stores the diagonal Ising contributions plus transitions that flip antiparallel spins. The explicit matrix has 6,505,356 stored entries. ARPACK through SciPy's `eigsh` builds a Krylov subspace with a deterministic random start and seeks the smallest algebraic eigenvalue. The reported value comes from the normalized Rayleigh quotient evaluated directly on the candidate vector. Any normalized vector in the sector remains a valid trial vector in the full spin Hilbert space. The residual by itself does not prove that a smaller eigenvalue is absent in any sector.

The second evaluation avoids the sparse matrix and sums occupation probabilities and conjugate amplitude products over bonds with binary-search partner lookup. Both evaluations agree to 6×10⁻¹⁴ Eh. The residual norm is 4.92×10⁻¹² Eh and the stored matrix is Hermitian to the tested tolerance. Analytic two-spin controls reproduce the −0.75 and +0.25 Eh levels despite a nonzero exchange phase, and reversing the phase conjugates the matrix. The printed upper bound is rounded upward with a 10⁻⁸ Eh padding for floating-point reproduction. It comes with a numerical result and reproducible evidence, without an interval-arithmetic certificate.

Minimizing the diagonal across all basis states in the same sector gives −4.5 Eh. This is a second reference that checks the scale of the exchange-correlation energy captured by the trial state. The scatter plot shows both reference energies and the non-wrapping bonds. Red arrows indicate identification of the edges, and the CSV-like bond rows capture every omitted seam edge.

## Reproduction

Install Python 3.12 and NumPy ≥ 2.0 and SciPy ≥ 1.13. Matplotlib is only needed to regenerate the figure.

```sh
python -m pip install numpy scipy matplotlib
OPENBLAS_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 python solve.py --state
OPENBLAS_NUM_THREADS=2 MPLBACKEND=Agg python figure.py
```

`trial_state.npy` contains complex coefficient values in increasing bitmask order in the ten-up-spin basis. `result.json` and `runtime.log` record the measured values. An Apple M5 (16 GiB installed RAM, 2-thread limit) took 1.41 seconds in solver timing, including assembling the matrix and evaluating the checks, and 1.63 seconds process wall time. Maximum resident size was about 592 MiB.
