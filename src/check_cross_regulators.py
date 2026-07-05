import numpy as np

from discr import (
    Abar1, Abar2, Abar3,
    bbar, cbar,
    p1_new, q1_new,
    p2_new, q2_new,
    p3_new, q3_new,
    build_closed_loop_system
)

systems = [Abar1, Abar2, Abar3]
regulators = [
    (p1_new, q1_new),
    (p2_new, q2_new),
    (p3_new, q3_new),
]

for i, Abar in enumerate(systems):
    for j, (p, q) in enumerate(regulators):
        Acl, *_ = build_closed_loop_system(
            Abar,
            bbar,
            cbar,
            p,
            q,
            feedback_sign=-1
        )

        eigvals = np.linalg.eigvals(Acl)
        rho = np.max(np.abs(eigvals))

        print(f"System {i+1} + Regulator {j+1}: max |lambda| = {rho:.6f}")