
import numpy as np
from sewing import DemoCell

c = DemoCell()

SIDE = "right"

# Estimated positions in world coordinates (m)
targets = {
    "Approach": np.array([0.090, 0.155, 0.135]),
    "Near lever": np.array([0.065, 0.200, 0.135]),
    "Lever target": np.array([0.040, 0.215, 0.135]),
}

q_seed = c.q(SIDE)

for name, target in targets.items():

    print(f"\nTesting: {name}")
    print("Target:", target)

    try:
        result = c.ik(
            SIDE,
            target,
            q_now=q_seed
        )

        print("IK successful:", result.ok)
        print("Joint angles (rad):", result.q)
        print("Joint angles (deg):",
              np.degrees(result.q))
        print("Position error (mm):",
              result.pos_err * 1000)

        q_seed = result.q.copy()

    except RuntimeError as error:
        print("IK failed:", error)
        break
