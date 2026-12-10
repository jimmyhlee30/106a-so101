
import numpy as np
import mujoco

from sewing import DemoCell, opening
from cell import CTRL_HZ, SIDES
from simple_pick import GRASP, UP_Z, OPEN
from presser import continuous_ik


SIDE = "right"

MAX_JOINT_CHANGE = 0.12
STEP_SIZE = 0.001

# Candidate trajectories in world coordinates
ROUTES = {
    "Original path": [
        [0.090, 0.155, 0.135],
        [0.065, 0.200, 0.135],
        [0.040, 0.215, 0.135],
    ],

    "Lower approach": [
        [0.090, 0.110, 0.105],
        [0.090, 0.155, 0.105],
        [0.065, 0.200, 0.105],
        [0.040, 0.215, 0.135],
    ],

    "Approach from right": [
        [0.120, 0.100, 0.115],
        [0.120, 0.155, 0.115],
        [0.080, 0.195, 0.115],
        [0.040, 0.215, 0.135],
    ],
}


def initialize(c):

    c.set_pedal(False)

    for s in SIDES:

        p = np.array([*GRASP[s], UP_Z])

        r = c.ik(
            s,
            p,
            opening=opening(c, s, p),
            prefer_finger=[0, 0, -1],
            q_now=np.array([
                0.0, -0.6, 0.6, 1.0, 1.6
            ])
        )

        c.place(s, r.q, OPEN)

    for _ in range(CTRL_HZ):
        c.tick()


def check_collision(c, test_data, q):

    arm = c.arms[SIDE]

    # Change only the diagnostic copy.
    # The actual simulation remains unchanged.
    test_data.qpos[arm.qadr] = q

    mujoco.mj_forward(c.m, test_data)

    for k in range(test_data.ncon):

        contact = test_data.contact[k]

        g1, g2 = contact.geom

        if g1 < 0 or g2 < 0:
            continue

        b1 = c.m.body(
            c.m.geom_bodyid[g1]
        ).name

        b2 = c.m.body(
            c.m.geom_bodyid[g2]
        ).name

        right_machine = (
            (
                b1.startswith("right_")
                and b2 == "sewing_machine"
            )
            or
            (
                b2.startswith("right_")
                and b1 == "sewing_machine"
            )
        )

        if right_machine:

            name1 = c.m.geom(g1).name
            name2 = c.m.geom(g2).name

            print("Collision detected")
            print("Bodies:", b1, b2)
            print("Geometries:", name1, name2)
            print("Geometry IDs:", g1, g2)

            print(
                "Contact distance (mm):",
                contact.dist * 1000
            )

            return True

    return False


def test_route(c, name, targets):

    print("\n" + "=" * 45)
    print("Testing:", name)
    print("=" * 45)

    # Independent diagnostic simulation data
    test_data = mujoco.MjData(c.m)

    test_data.qpos[:] = c.d.qpos
    test_data.ctrl[:] = c.d.ctrl
    test_data.qvel[:] = 0

    p_start = c.grasp_pose(SIDE)[0].copy()

    q_seed = c.q(SIDE).copy()

    for target in targets:

        target = np.array(target, dtype=float)

        distance = np.linalg.norm(
            target - p_start
        )

        n = max(
            1,
            int(np.ceil(distance / STEP_SIZE))
        )

        print("\nChecking target:", target)

        for i in range(1, n + 1):

            a = i / n

            p_d = p_start + a * (
                target - p_start
            )

            try:

                r = continuous_ik(
                    c, p_d, q_seed
                )

            except RuntimeError as error:

                print("IK failed:", error)
                return False

            joint_change = np.max(
                np.abs(r.q - q_seed)
            )

            if joint_change > MAX_JOINT_CHANGE:

                print("IK joint jump:", joint_change)
                print("Failed position:", p_d)

                return False

            if check_collision(
                c, test_data, r.q
            ):

                print("Failed position:", p_d)
                print("Failed waypoint:", i, "/", n)

                return False

            q_seed = r.q.copy()

        print("Target passed collision check")

        p_start = target.copy()

    print("\nROUTE PASSED:", name)

    return True


def main():

    c = DemoCell()

    initialize(c)

    print(
        "Initial right arm position:",
        c.grasp_pose(SIDE)[0]
    )

    successful = []

    for name, targets in ROUTES.items():

        if test_route(c, name, targets):

            successful.append(name)

    print("\n" + "=" * 45)
    print("FINAL RESULTS")
    print("=" * 45)

    if successful:

        for name in successful:

            print("Passed:", name)
            print("Waypoints:", ROUTES[name])

    else:

        print("No candidate route passed.")
        print("Change waypoints or gripper orientation.")

    c.set_pedal(False)


if __name__ == "__main__":
    main()
