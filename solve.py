"""Sparse sector diagonalization for the published spin-cylinder Hamiltonian."""
import json
import math
import platform
from pathlib import Path
import sys
import time

import numpy as np
import scipy
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import eigsh


def build_operator(instance):
    """Assemble H from column-to-row transitions in the computational basis."""
    spins = instance["axial_sites"] * instance["ring_sites"]
    encodings = np.arange(1 << spins, dtype=np.uint32)
    basis = encodings[np.bitwise_count(encodings) == instance["up_spins"]]
    rank = np.full(encodings.size, -1, dtype=np.int32)
    rank[basis] = np.arange(basis.size, dtype=np.int32)
    coordinates = np.arange(basis.size, dtype=np.int32)
    rows, columns, elements = [], [], []
    diagonal = np.zeros(basis.size)
    for bond in instance["bonds"]:
        i, j, coupling, winding = bond
        spins_i = (basis >> i) & 1
        antiparallel = spins_i != ((basis >> j) & 1)
        diagonal += np.where(antiparallel, -coupling / 4, coupling / 4)
        flipped_encodings = basis[antiparallel] ^ ((1 << i) | (1 << j))
        phase = np.exp(1j * winding * instance["twist_radians"])
        elements.append(coupling / 2 * np.where(spins_i[antiparallel], phase.conjugate(), phase))
        columns.append(coordinates[antiparallel])
        rows.append(rank[flipped_encodings])
    elements.append(diagonal)
    columns.append(coordinates)
    rows.append(coordinates)
    matrix = coo_matrix(
        (np.concatenate(elements), (np.concatenate(rows), np.concatenate(columns))),
        shape=(basis.size, basis.size),
    ).tocsr()
    return matrix, basis


def independent_energy(instance, basis, state):
    """Evaluate local expectations through a sorted-basis lookup, bypassing CSR."""
    probability = abs(state) ** 2
    energy = 0.0
    for i, j, coupling, winding in instance["bonds"]:
        i_up = (basis & (1 << i)) != 0
        j_up = (basis & (1 << j)) != 0
        zz_expectation = probability[i_up == j_up].sum() - probability[i_up != j_up].sum()
        down_up = i_up == 0
        down_up &= j_up
        flipped = basis[down_up] ^ ((1 << i) | (1 << j))
        partners = np.searchsorted(basis, flipped)
        phase = np.exp(1j * winding * instance["twist_radians"])
        exchange = np.vdot(state[partners], state[down_up]) * phase
        energy += coupling * (zz_expectation / 4 + exchange.real)
    return float(energy / probability.sum())


def solve(instance, seed):
    start = time.perf_counter()
    matrix, basis = build_operator(instance)
    hermitian_error = matrix - matrix.getH()
    max_hermitian_error = float(abs(hermitian_error.data).max(initial=0.0))
    generator = np.random.default_rng(seed)
    initial = generator.standard_normal(basis.size) + 1j * generator.standard_normal(basis.size)
    _, states = eigsh(matrix, k=1, which="SA", tol=1e-10, ncv=32, v0=initial)
    state = states[:, 0]
    product = matrix @ state
    norm_squared = np.vdot(state, state).real
    energy = np.vdot(state, product) / norm_squared
    independent = independent_energy(instance, basis, state)
    residual = np.linalg.norm(product - energy.real * state)
    assert max_hermitian_error < 1e-13
    assert abs(energy.imag) < 1e-12 and abs(energy.real - independent) < 1e-11
    assert residual < 1e-7
    return {
        "matrix_dimension": basis.size,
        "matrix_nnz": matrix.nnz,
        "max_hermitian_error": max_hermitian_error,
        "rayleigh_hartree": float(energy.real),
        "independent_bond_energy_hartree": independent,
        "residual_hartree": float(residual),
        "squared_norm": float(norm_squared),
        "seconds": time.perf_counter() - start,
    }, state


def controls():
    two_spin = dict(axial_sites=1, ring_sites=2, up_spins=1,
                    twist_radians=0.37, bonds=[[0, 1, 1.0, 1]])
    matrix, basis = build_operator(two_spin)
    energies, states = np.linalg.eigh(matrix.toarray())
    np.testing.assert_allclose(energies, [-0.75, 0.25], atol=1e-14)
    np.testing.assert_allclose(independent_energy(two_spin, basis, states[:, 0]),
                               -0.75, atol=1e-14)
    reversed_matrix, _ = build_operator(dict(two_spin, twist_radians=-0.37))
    np.testing.assert_allclose(reversed_matrix.toarray(), matrix.toarray().conj(), atol=1e-14)


def main():
    folder = Path(__file__).resolve().parent
    instance = json.loads((folder / "hamiltonian.json").read_text())
    controls()
    outcome, state = solve(instance, 310177)
    if "--state" in sys.argv:
        np.save(folder / "trial_state.npy", state, allow_pickle=False)
    outcome["reported_upper_bound_hartree"] = math.ceil((outcome["rayleigh_hartree"] + 1e-8) * 1e8) / 1e8
    outcome["seed"] = 310177
    outcome["control"] = "twisted two-spin exact spectrum and reversed-flux conjugation agree"
    outcome["python"] = platform.python_version()
    outcome["numpy"] = np.__version__
    outcome["scipy"] = scipy.__version__
    outcome["platform"] = platform.platform()
    print(json.dumps(outcome, indent=2))


if __name__ == "__main__":
    main()
