
import time
import numpy as np
import mujoco.viewer

from sewing import DemoCell, opening
from cell import CTRL_HZ, SIDES
from simple_pick import GRASP, UP_Z, OPEN
from ik import ARM_JOINTS, COMFORT


# ==========================================
# Configuration
# ==========================================

SIDE = "right"

MAX_JOINT_CHANGE = 0.12
MAX_TRACKING_ERROR = 0.015

MOVE_TIME = 30.0

# Estimated lever positions in world coordinates
# Units: meters

TARGETS = [
    ("Approach", np.array([0.090, 0.155, 0.135])),
    ("Near lever", np.array([0.065, 0.200, 0.135])),
    ("Lever target", np.array([0.040, 0.215, 0.135])),
]


# ==========================================
# Continuity-preserving inverse kinematics
# ==========================================

def continuous_ik(c, target, q_seed):

    arm_ik = c.arms[SIDE].ik

    # Prefer the previous joint configuration
    # to prevent unnecessary joint movement.
    arm_ik.posture.set_joints(
        dict(zip(ARM_JOINTS, q_seed))
    )

    try:

        result = c.ik(
            SIDE,
            target,
            opening=None,
            finger=None,
            prefer_finger=None,
            q_now=q_seed
        )

        return result

    finally:

        # Restore the original posture preference.
        arm_ik.posture.set_joints(
            dict(zip(ARM_JOINTS, COMFORT))
        )


# ==========================================
# Right-arm movement plan
# ==========================================

def plan(c):

    # --------------------------------------
    # 1. Initialize both arms
    # --------------------------------------

    c.set_pedal(False)

    for s in SIDES:

        p_start = np.array([
            *GRASP[s], UP_Z
        ])

        # Original fabric-hover orientation
        r = c.ik(
            s,
            p_start,
            opening=opening(c, s, p_start),
            prefer_finger=[0, 0, -1],
            q_now=np.array([
                0.0, -0.6, 0.6, 1.0, 1.6
            ])
        )

        c.place(s, r.q, OPEN)

    # Allow the arms to settle
    for _ in range(CTRL_HZ):

        c.tick()
        yield

    print(
        "Initial right arm position:",
        c.grasp_pose(SIDE)[0]
    )

    print(
        "Initial right arm joints:",
        c.q(SIDE)
    )

    # --------------------------------------
    # 2. Generate Cartesian trajectories
    # --------------------------------------

    for name, target in TARGETS:

        print(f"\nMoving to: {name}")

        p_start = c.grasp_pose(SIDE)[0].copy()
        q_seed = c.q(SIDE).copy()

        n = int(MOVE_TIME * CTRL_HZ)

        path = []
        max_change = 0.0

        # ----------------------------------
        # 3. IK preflight
        # ----------------------------------

        for i in range(1, n + 1):

            # Cosine interpolation
            a = 0.5 - 0.5 * np.cos(
                np.pi * i / n
            )

            # Desired Cartesian position
            p_d = p_start + a * (
                target - p_start
            )

            # Continuity-preserving IK
            r = continuous_ik(
                c,
                p_d,
                q_seed
            )

            # Check joint configuration
            if not r.ok or not np.all(
                np.isfinite(r.q)
            ):

                print("Failed waypoint:", i)
                print("Desired position:", p_d)

                raise RuntimeError(
                    "Invalid IK solution"
                )

            # Calculate individual joint changes
            delta_q = np.abs(r.q - q_seed)

            joint_change = np.max(delta_q)

            max_change = max(
                max_change,
                joint_change
            )

            # Prevent sudden joint changes
            if joint_change > MAX_JOINT_CHANGE:

                j = int(np.argmax(delta_q))

                print("\nIK joint jump detected")

                print(
                    "Waypoint:",
                    i, "/", n
                )

                print("Target:", p_d)

                print(
                    "Affected joint:",
                    ARM_JOINTS[j]
                )

                print(
                    "Previous joints:",
                    q_seed
                )

                print(
                    "New joints:",
                    r.q
                )

                print(
                    "Joint changes (rad):",
                    delta_q
                )

                print(
                    "Joint changes (deg):",
                    np.degrees(delta_q)
                )

                print(
                    "Position error (mm):",
                    r.pos_err * 1000
                )

                raise RuntimeError(
                    "Excessive IK joint change"
                )

            # Save the planned waypoint
            path.append((
                p_d.copy(),
                r.q.copy()
            ))

            # Use this solution as the next IK seed
            q_seed = r.q.copy()

        print("IK preflight passed")

        print(
            "Maximum joint change (rad):",
            max_change
        )

        
        # ----------------------------------
        # 4. Execute the planned trajectory
        # ----------------------------------

        for p_d, q_d in path:

            c.set_arm(SIDE, q_d)

            c.tick()

            actual = c.grasp_pose(SIDE)[0]

            error = np.linalg.norm(
                p_d - actual
            )

            if error > MAX_TRACKING_ERROR:

                print("\nTracking error detected")

                print("Desired position:", p_d)
                print("Actual position:", actual)

                print("Desired joints:", q_d)
                print("Actual joints:", c.q(SIDE))

                print(
                    "Tracking error (mm):",
                    error * 1000
                )

                # Actuator force diagnostics
                arm = c.arms[SIDE]

                print("\n--- Actuator diagnostics ---")

                for j, actuator_id in enumerate(arm.act):

                    force = c.d.actuator_force[
                        actuator_id
                    ]

                    limits = c.m.actuator_forcerange[
                        actuator_id
                    ]

                    print(
                        ARM_JOINTS[j],
                        "Force:", force,
                        "Limits:", limits
                    )

                # Collision/contact diagnostics
                print("\n--- Contact diagnostics ---")

                for k in range(c.d.ncon):

                    contact = c.d.contact[k]

                    g1, g2 = contact.geom

                    bodies = []

                    for g in (g1, g2):

                        if g >= 0:

                            body_id = c.m.geom_bodyid[g]

                            bodies.append(
                                c.m.body(body_id).name
                            )

                        else:

                            bodies.append("flex/fabric")

                    if any(
                        b.startswith("right_")
                        for b in bodies
                    ):

                        print(
                            bodies,
                            "Contact distance:",
                            contact.dist
                        )

                raise RuntimeError(
                    "Excessive tracking error"
                )

            yield
  

        # ----------------------------------
        # 5. Allow the arm to settle
        # ----------------------------------

        for _ in range(CTRL_HZ):

            c.tick()
            yield

        # Final position verification
        actual = c.grasp_pose(SIDE)[0]

        error = np.linalg.norm(
            target - actual
        )

        print("Desired position:", target)
        print("Actual position:", actual)

        print(
            "Tracking error (mm):",
            error * 1000
        )

        if error > MAX_TRACKING_ERROR:

            raise RuntimeError(
                "Excessive final tracking error"
            )

        print(f"{name}: completed")

    print("\nRight-arm approach completed.")


# ==========================================
# MuJoCo graphical viewer
# ==========================================

def main():

    c = DemoCell()

    seq = plan(c)

    try:

        with mujoco.viewer.launch_passive(
            c.m, c.d
        ) as v:

            # Camera settings
            v.cam.lookat[:] = [0, 0.15, 0.12]

            v.cam.distance = 0.70
            v.cam.azimuth = 65
            v.cam.elevation = -30

            # Main simulation loop
            while v.is_running():

                start = time.monotonic()

                with v.lock():

                    try:

                        next(seq)

                    except StopIteration:

                        c.tick()

                v.sync()

                time.sleep(max(
                    0.0,
                    1 / CTRL_HZ -
                    (time.monotonic() - start)
                ))

    finally:

        seq.close()

        # Keep the sewing machine switched off
        c.set_pedal(False)


if __name__ == "__main__":
    main()
