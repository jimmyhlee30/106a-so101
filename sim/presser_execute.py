
import time
from pathlib import Path

import numpy as np
import mujoco
import mujoco.viewer

from sewing import DemoCell
from cell import CTRL_HZ
from presser_clearance import initialize
from presser_rrt import Planner
from ik import ARM_JOINTS


# ==========================================
# Configuration
# ==========================================

SIDE = "right"

MAX_TRACKING_ERROR = 0.015
MAX_JOINT_SPEED = 0.12

PATH_FILE = (
    Path(__file__).resolve().parent
    / "presser_path.npz"
)


# ==========================================
# Check actual simulation contacts
# ==========================================

def live_collision(c, planner):

    for k in range(c.d.ncon):

        contact = c.d.contact[k]

        g1, g2 = map(int, contact.geom)

        b1 = (
            int(c.m.geom_bodyid[g1])
            if g1 >= 0 else -1
        )

        b2 = (
            int(c.m.geom_bodyid[g2])
            if g2 >= 0 else -1
        )

        if b1 in planner.right or b2 in planner.right:

            names = [
                (
                    c.m.geom(g).name or f"geom_{g}"
                )
                if g >= 0 else "flex/fabric"
                for g in (g1, g2)
            ]

            return names, contact.dist

    return None


# ==========================================
# Print actuator diagnostics
# ==========================================

def diagnostics(c):

    arm = c.arms[SIDE]

    print("\n--- Actuator diagnostics ---")

    for j, actuator_id in enumerate(arm.act):

        print(
            ARM_JOINTS[j],
            "Force:",
            c.d.actuator_force[actuator_id],
            "Limits:",
            c.m.actuator_forcerange[actuator_id]
        )


# ==========================================
# Calculate expected gripper position
# ==========================================

def expected_position(c, planner, q):

    planner.d.qpos[
        planner.arm.qadr
    ] = q

    mujoco.mj_kinematics(
        c.m,
        planner.d
    )

    return planner.d.site_xpos[
        planner.arm.site
    ].copy()


# ==========================================
# Generate smooth joint trajectory
# ==========================================

def smooth_trajectory(path):

    # Calculate cumulative joint-space distance
    lengths = np.max(
        np.abs(np.diff(path, axis=0)),
        axis=1
    )

    distance = np.concatenate(
        ([0.0], np.cumsum(lengths))
    )

    # Remove duplicate waypoints
    keep = np.concatenate(
        ([True], lengths > 1e-10)
    )

    path = path[keep]
    distance = distance[keep]

    total = distance[-1]

    if total < 1e-10:
        return path.copy()

    # Limit peak joint reference speed
    duration = max(
        5.0,
        np.pi * total /
        (2 * MAX_JOINT_SPEED)
    )

    n = int(np.ceil(duration * CTRL_HZ))

    print("Movement duration (s):", duration)
    print("Execution waypoints:", n + 1)

    # Smooth acceleration and deceleration
    t = np.linspace(0.0, 1.0, n + 1)

    a = 0.5 - 0.5 * np.cos(np.pi * t)

    progress = a * total

    trajectory = np.column_stack([
        np.interp(
            progress,
            distance,
            path[:, j]
        )
        for j in range(path.shape[1])
    ])

    return trajectory


# ==========================================
# Execute the saved motion plan
# ==========================================

def plan(c):

    c.set_pedal(False)

    # 1. Load saved trajectory
    if not PATH_FILE.exists():

        raise RuntimeError(
            "Run presser_rrt.py first."
        )

    with np.load(PATH_FILE) as data:

        path = data["q"].copy()
        target = data["target"].copy()
        saved_start = data["start"].copy()

    if (
        path.ndim != 2
        or path.shape[1] != len(ARM_JOINTS)
        or len(path) == 0
        or not np.all(np.isfinite(path))
    ):

        raise RuntimeError(
            "Invalid saved trajectory"
        )

    print("Loaded waypoints:", len(path))
    print("Lever target:", target)

    # 2. Initialize both arms
    initialize(c)

    print(
        "Initial right arm position:",
        c.grasp_pose(SIDE)[0]
    )

    q_now = c.q(SIDE)

    # Verify that the saved plan starts
    # from the current arm configuration
    start_error = np.max(
        np.abs(q_now - saved_start)
    )

    print(
        "Starting joint error (rad):",
        start_error
    )

    if start_error > 0.01:

        raise RuntimeError(
            "Starting configuration changed. "
            "Run presser_rrt.py again."
        )

    planner = Planner(c)

    # Include the actual starting configuration
    path = np.vstack([q_now, path])

    # 3. Revalidate the saved path
    print("\nChecking saved trajectory...")

    if not planner.free(path[0]):

        raise RuntimeError(
            "Starting configuration has contact."
        )

    for a, b in zip(path[:-1], path[1:]):

        if not planner.edge(a, b):

            raise RuntimeError(
                "Saved path failed collision check."
            )

    print("Saved path validation passed.")

    # 4. Generate smooth joint commands
    trajectory = smooth_trajectory(path)

    max_error = 0.0

    print("\nExecuting right-arm movement...")

    # 5. Execute trajectory
    for i, q_d in enumerate(trajectory):

        p_d = expected_position(
            c, planner, q_d
        )

        c.set_arm(SIDE, q_d)

        c.tick()

        actual = c.grasp_pose(SIDE)[0]

        error = np.linalg.norm(
            p_d - actual
        )

        max_error = max(max_error, error)

        # Check actual physics contacts
        collision = live_collision(
            c, planner
        )

        if collision is not None:

            names, distance = collision

            print("\nCollision detected")
            print("Geometries:", names)
            print("Contact distance:", distance)
            print("Desired position:", p_d)
            print("Actual position:", actual)

            diagnostics(c)

            raise RuntimeError(
                "Execution stopped due to contact"
            )

        # Check tracking error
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

            diagnostics(c)

            raise RuntimeError(
                "Excessive tracking error"
            )

        # Print progress once per simulated second
        if i % CTRL_HZ == 0:

            progress = (
                100 * i /
                max(1, len(trajectory) - 1)
            )

            print(
                f"Progress: {progress:.1f}% | "
                f"Tracking error: "
                f"{error * 1000:.3f} mm"
            )

        yield

    # 6. Allow the arm to settle
    print("\nSettling at lever target...")

    for _ in range(3 * CTRL_HZ):

        c.tick()

        if live_collision(c, planner) is not None:

            raise RuntimeError(
                "Contact detected while settling"
            )

        yield

    # 7. Verify final position
    actual, rotation = c.grasp_pose(SIDE)

    final_error = np.linalg.norm(
        target - actual
    )

    print("\n" + "=" * 45)
    print("FINAL EXECUTION RESULTS")
    print("=" * 45)

    print("Desired position:", target)
    print("Actual position:", actual)

    print(
        "Maximum tracking error (mm):",
        max_error * 1000
    )

    print(
        "Final position error (mm):",
        final_error * 1000
    )

    print("Final joint angles:", c.q(SIDE))
    print("Finger direction:", rotation[:, 0])
    print("Jaw opening direction:", rotation[:, 1])

    if final_error > MAX_TRACKING_ERROR:

        raise RuntimeError(
            "Excessive final tracking error"
        )

    print("\nEXECUTION PASSED")
    print("Right arm reached estimated lever target.")
    print("Pedal remains OFF.")
    print("Close viewer when finished.")


# ==========================================
# MuJoCo viewer
# ==========================================

def main():

    c = DemoCell()
    seq = plan(c)

    finished = False

    try:

        with mujoco.viewer.launch_passive(
            c.m, c.d
        ) as v:

            v.cam.lookat[:] = [0, 0.15, 0.12]
            v.cam.distance = 0.70
            v.cam.azimuth = 65
            v.cam.elevation = -30

            while v.is_running():

                start = time.monotonic()

                with v.lock():

                    if not finished:

                        try:
                            next(seq)

                        except StopIteration:
                            finished = True

                v.sync()

                time.sleep(max(
                    0.0,
                    1 / CTRL_HZ -
                    (time.monotonic() - start)
                ))

    finally:

        seq.close()
        c.set_pedal(False)


if __name__ == "__main__":
    main()
