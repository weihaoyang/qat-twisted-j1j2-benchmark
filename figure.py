"""Compare an optimized diagonal product state with the submitted variational state."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from solve import build_operator

folder = Path(__file__).resolve().parent
instance = json.loads((folder / "hamiltonian.json").read_text())
result = json.loads((folder / "result.json").read_text())
matrix, _ = build_operator(instance)
product_energy = float(matrix.diagonal().real.min())
upper_bound = result["reported_upper_bound_hartree"]
print(f"Best computational-basis product energy (Eh): {product_energy:.8f}")

figure, (diagram, comparison) = plt.subplots(1, 2, figsize=(9.0, 3.2),
                                             gridspec_kw={"width_ratios": [1.03, 1.1]})
for i, j, strength, winding in instance["bonds"]:
    if winding:
        continue
    x_i, y_i = divmod(i, instance["ring_sites"])
    x_j, y_j = divmod(j, instance["ring_sites"])
    diagram.plot([x_i, x_j], [y_i, y_j], color="#377193" if strength == 1 else "#a0adb4",
                 linewidth=1.35 if strength == 1 else 0.7, zorder=1)
for x in range(instance["axial_sites"]):
    for y in range(instance["ring_sites"]):
        diagram.scatter(x, y, s=21, color="#153c54", zorder=2)
    diagram.annotate("", (x, -0.63), (x, -0.12),
                     arrowprops={"arrowstyle": "<-", "color": "#a64537"})
    diagram.annotate("", (x, 4.63), (x, 4.12),
                     arrowprops={"arrowstyle": "->", "color": "#a64537"})
diagram.text(1.5, -0.96, r"join periodic edges with phase $\phi=\pi/3$", ha="center", fontsize=8)
diagram.set_title("4 × 5 frustrated spin cylinder", fontsize=11)
diagram.set_xlabel("open axis")
diagram.set_ylabel("periodic axis")
diagram.set_xticks(range(4))
diagram.set_yticks(range(5))
for spine in diagram.spines.values():
    spine.set_visible(False)
diagram.set_xlim(-0.45, 3.45)
diagram.set_ylim(-1.15, 4.8)

comparison.scatter([product_energy, upper_bound], [1, 0], s=52, color=["#a64537", "#153c54"])
comparison.text(product_energy - 0.14, 1.10, f"{product_energy:.3f}", ha="right", fontsize=10)
comparison.text(upper_bound + 0.14, 0.10, f"{upper_bound:.8f}", fontsize=10)
comparison.set_yticks([0, 1], ["Submitted trial state", "Best basis product state"])
comparison.set_xlabel("Total energy (Eh)")
comparison.set_title("Numerical variational references", fontsize=11)
comparison.set_ylim(-0.45, 1.42)
comparison.set_xlim(1.045 * upper_bound, 0.91 * product_energy)
comparison.grid(axis="x", alpha=0.23)
for name in ["top", "right", "left"]:
    comparison.spines[name].set_visible(False)
figure.tight_layout(w_pad=2.55)
figure.savefig(folder / "benchmark.png", dpi=180, bbox_inches="tight")
