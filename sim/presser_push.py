
"""Simulation-only lever contact experiment; keeps pedal off."""

import argparse
import time
from pathlib import Path
from collections import Counter

import numpy as np
import mujoco
import mujoco.viewer

from cell import SewingCell, CTRL_HZ
from presser_model import (
    build_scene,
    initialize,
    read_state,
    OUTPUT
)

from presser import continuous_ik

from presser_rrt import Planner

from presser_execute import smooth_trajectory


# ==========================================
# Configuration
# ==========================================

SIDE = "right"

STEP = 0.0005
MAX_ERROR = 0.015
MAX_PENETRATION = 0.0025
MAX_PUSH = 0.042

# V4 collision planning parameters
CLEARANCE = 0.001
EDGE_STEP = 0.005
MAX_ITER = 4000

# Bidirectional RRT-Connect parameters
RRT_STEP = 0.15
RRT_RESTARTS = 3
RRT_SEED = 0


# ==========================================
# 1. Improved collision-aware planner
# ==========================================

class SafePlanner(Planner):

    def __init__(self, c):

        super().__init__(c)

        m = c.m

        obstacles = [
            m.geom(name).id
            for name in (
                "lever_tip",
                "lever_handle",
                "arm_top",
                "head",
                "pillar",
                "bed"
            )
        ]

        self.pairs = []

        # Identify collision-compatible pairs
        for g in range(m.ngeom):

            if int(m.geom_bodyid[g]) not in self.right:
                continue

            for h in obstacles:

                compatible = (
                    (
                        m.geom_contype[g]
                        & m.geom_conaffinity[h]
                    )
                    or
                    (
                        m.geom_contype[h]
                        & m.geom_conaffinity[g]
                    )
                )

                if compatible:
                    self.pairs.append((g, h))

        self.fromto = np.zeros(6)

        print("\n--- Improved collision planner ---")

        print(
            "Planning clearance (mm):",
            CLEARANCE * 1000
        )

        print("Edge step (rad):", EDGE_STEP)

        print("Clearance pairs:", len(self.pairs))


    # --------------------------------------
    # Collision and clearance checking
    # --------------------------------------

    def collision(self, q):

        # Preserve original collision checks
        result = super().collision(q)

        if result is not None:
            return result

        m = self.c.m

        for g, h in self.pairs:

            separation = np.linalg.norm(
                self.d.geom_xpos[g]
                - self.d.geom_xpos[h]
            )

            radius_sum = (
                m.geom_rbound[g]
                + m.geom_rbound[h]
            )

            # Skip clearly separated geometries
            if separation > radius_sum + CLEARANCE:
                continue

            distance = mujoco.mj_geomDistance(
                m,
                self.d,
                g,
                h,
                CLEARANCE,
                self.fromto
            )

            if (
                not np.isfinite(distance)
                or distance < CLEARANCE
            ):

                return (
                    "Insufficient clearance",
                    m.geom(g).name or f"geom_{g}",
                    m.geom(h).name or f"geom_{h}",
                    float(distance)
                )

        return None


    # --------------------------------------
    # Finer collision sampling
    # --------------------------------------

    def edge(self, a, b):

        n = max(
            1,
            int(np.ceil(
                np.max(np.abs(b - a))
                / EDGE_STEP
            ))
        )

        # Same samples as a linear sweep, but
        # checked coarse-to-fine so a blocked
        # edge is rejected after a few checks
        order = []
        seen = set()

        k = 1

        while True:

            for i in range(0, n + 1, max(1, n // k)):

                if i not in seen:

                    seen.add(i)
                    order.append(i)

            if k >= n:
                break

            k *= 2

        order.extend(
            i for i in range(n + 1)
            if i not in seen
        )

        return all(
            self.free(
                a + (b - a) * i / n
            )
            for i in order
        )


    # --------------------------------------
    # Bidirectional RRT-Connect
    # --------------------------------------

    def rrt_connect(self, goals, rng):

        # Tree A grows from the start;
        # tree B grows from every goal at once
        start_tree = {
            "nodes": [self.start.copy()],
            "parents": [-1]
        }

        goal_tree = {
            "nodes": [g.copy() for g in goals],
            "parents": [-1] * len(goals)
        }

        def nearest(tree, q):

            return int(np.argmin(
                np.linalg.norm(
                    np.asarray(tree["nodes"]) - q,
                    axis=1
                )
            ))

        def extend(tree, q):

            idx = nearest(tree, q)

            near = tree["nodes"][idx]

            delta = q - near
            length = np.linalg.norm(delta)

            if length < 1e-9:
                return "reached", idx

            new = (
                q if length <= RRT_STEP
                else near + delta * RRT_STEP / length
            )

            if not self.edge(near, new):
                return "trapped", None

            tree["nodes"].append(new)
            tree["parents"].append(idx)

            status = (
                "reached" if length <= RRT_STEP
                else "advanced"
            )

            return status, len(tree["nodes"]) - 1

        def connect(tree, q):

            while True:

                status, idx = extend(tree, q)

                if status != "advanced":
                    return status, idx

        def trace(tree, idx):

            out = []

            while idx >= 0:

                out.append(tree["nodes"][idx])
                idx = tree["parents"][idx]

            return out

        a, b = start_tree, goal_tree

        for i in range(MAX_ITER):

            sample = rng.uniform(self.lo, self.hi)

            status, ia = extend(a, sample)

            if status != "trapped":

                # Greedily pull the other tree
                # toward the new node
                status, ib = connect(
                    b, a["nodes"][ia]
                )

                if status == "reached":

                    path_a = trace(a, ia)[::-1]
                    path_b = trace(b, ib)

                    if a is goal_tree:

                        path_a, path_b = (
                            path_b[::-1],
                            path_a[::-1]
                        )

                    print(
                        f"RRT-Connect passed after "
                        f"{i + 1} samples, "
                        f"{len(a['nodes']) + len(b['nodes'])} "
                        f"nodes."
                    )

                    return path_a + path_b[1:]

            a, b = b, a

            if (i + 1) % 200 == 0:

                print(
                    f"RRT-Connect: {i + 1} samples, "
                    f"{len(a['nodes']) + len(b['nodes'])} "
                    f"nodes",
                    flush=True
                )

        return None


    # --------------------------------------
    # RRT planning and path shortcutting
    # --------------------------------------

    def search(self, goals):

        path = None

        # Direct joint-space path first
        for goal in goals:

            if self.edge(self.start, goal):

                print(
                    "Direct joint-space path passed."
                )

                path = [self.start.copy(), goal]

                break

        # Otherwise bidirectional search,
        # with a few seeded restarts
        attempt = 0

        while path is None and attempt < RRT_RESTARTS:

            rng = np.random.default_rng(
                RRT_SEED + attempt
            )

            path = self.rrt_connect(goals, rng)

            attempt += 1

        if path is None:
            return None

        print(
            "Original path vertices:",
            len(path)
        )

        shortened = [path[0]]

        i = 0

        while i < len(path) - 1:

            j = len(path) - 1

            # Find the farthest reachable vertex
            while (
                j > i + 1
                and not self.edge(path[i], path[j])
            ):

                j -= 1

            # Validate the shortcut
            if not self.edge(path[i], path[j]):

                raise RuntimeError(
                    "Shortcut validation failed"
                )

            shortened.append(path[j])

            i = j

        print(
            "Shortened path vertices:",
            len(shortened)
        )

        return shortened


# ==========================================
# 2. Right-arm pushing operation
# ==========================================

def run(c, plan_only=False, init=True):
    """Plan and push the lever. With init=False the arms are used where
    they are (for demo.py)."""

    # Initialize both SO-101 arms
    if init:

        initialize(c)

        for _ in range(CTRL_HZ):

            c.step()

            yield

    # Remove external forces
    c.d.qfrc_applied[:] = 0

    # Use the improved planner
    p = SafePlanner(c)

    arm = c.arms[SIDE]

    tip = c.m.site("lever_tip_site").id

    lever = {
        c.m.geom(n).id
        for n in ("lever_tip", "lever_handle")
    }

    jaws = {
        arm.gripper_body,
        arm.jaw_body
    }

    saved = (
        Path(__file__).resolve().parent
        / "presser_path.npz"
    )

    with np.load(saved) as data:

        seed = data["q"][-1].copy()

    tip0 = c.d.site_xpos[tip].copy()

    initial_angle, initial_slide = read_state(c)

    print(
        "Raised lever tip:",
        tip0,
        flush=True
    )

    print(
        "Initial lever angle (deg):",
        np.degrees(initial_angle)
    )

    if (
        initial_angle > 0.08
        or initial_slide < -0.002
    ):

        raise RuntimeError(
            "Lever is not sufficiently raised at startup"
        )


    # ======================================
    # 3. Contact checking
    # ======================================

    def contacts(d):

        allowed = []
        blocked = []

        for k in range(d.ncon):

            con = d.contact[k]

            g, h = map(int, con.geom)

            b = (
                int(c.m.geom_bodyid[g])
                if g >= 0 else -1
            )

            a = (
                int(c.m.geom_bodyid[h])
                if h >= 0 else -1
            )

            if b not in p.right and a not in p.right:

                continue

            # Identify intended jaw-lever contact
            if (
                (g in lever and a in jaws)
                or
                (h in lever and b in jaws)
            ):

                # Contact normal toward the lever
                nz = float(con.frame[2]) * (
                    1 if h in lever else -1
                )

                allowed.append(
                    (float(con.dist), nz)
                )

            else:

                names = [
                    (
                        c.m.geom(j).name
                        or f"geom_{j}"
                    )
                    if j >= 0 else "flex"
                    for j in (g, h)
                ]

                blocked.append(names)

        return allowed, blocked


    # ======================================
    # 4. Independent diagnostic simulation
    # ======================================

    def snapshot():

        p.d.qpos[:] = c.d.qpos

        p.d.qvel[:] = 0

        p.d.ctrl[:] = c.d.ctrl

        p.d.eq_active[:] = c.d.eq_active


    def inspect(q):

        p.d.qpos[arm.qadr] = q

        mujoco.mj_forward(
            c.m,
            p.d
        )

        return contacts(p.d)


    # ======================================
    # 5. Inverse kinematics
    # ======================================

    def solve(target, prev):

        r = continuous_ik(
            c,
            target,
            prev
        )

        if (
            not r.ok
            or not np.all(np.isfinite(r.q))
        ):

            raise RuntimeError("IK failed")

        if (
            np.any(r.q < p.lo - 1e-4)
            or np.any(r.q > p.hi + 1e-4)
        ):

            raise RuntimeError("Joint limit")

        return r.q.copy()


    # ======================================
    # 6. Search for lever approach
    # ======================================

    rejected = Counter()

    chosen = None

    candidates = []

    approach_path = None

    snapshot()

    # Previously successful IK posture
    seeds = [seed.copy()]

    # Additional wrist configurations
    for flex in (-1.2, -0.4, 0.4, 1.2):

        for roll in (seed[4], 0.0, -1.6):

            trial = seed.copy()

            trial[3:] = [flex, roll]

            seeds.append(
                np.clip(trial, p.lo, p.hi)
            )

    offsets = (
        0.0,
        -0.008,
        0.008,
        -0.016,
        0.016
    )

    heights = (
        0.008,
        0.012,
        0.016,
        0.020,
        0.030
    )

    # Verify starting configuration
    if not p.free(p.start):

        raise RuntimeError(
            f"Initial pose blocked: "
            f"{p.collision(p.start)}"
        )

    # Search through candidate postures
    for k, trial in enumerate(seeds, 1):

        print(
            f"Searching posture {k}/{len(seeds)}",
            flush=True
        )

        for height in heights:

            for dx in offsets:

                for dy in offsets:

                    above = tip0 + [
                        dx,
                        dy,
                        height
                    ]

                    try:

                        q = solve(above, trial)

                    except RuntimeError:

                        rejected["approach IK"] += 1

                        continue

                    allowed, blocked = inspect(q)

                    if blocked:

                        rejected[
                            "approach collision: "
                            + str(blocked[0])
                        ] += 1

                        continue

                    if allowed:

                        rejected[
                            "already touching lever"
                        ] += 1

                        continue

                    # V4: require positive clearance
                    # at the pre-contact position
                    if not p.free(q):

                        rejected[
                            "insufficient approach clearance"
                        ] += 1

                        continue

                    q_pre = q.copy()

                    # Probe downward movement
                    # in the diagnostic scene
                    for i in range(1, 37):

                        try:

                            q_next = solve(
                                above - [
                                    0,
                                    0,
                                    i * 0.001
                                ],
                                q
                            )

                        except RuntimeError:

                            rejected[
                                "descent IK"
                            ] += 1

                            break

                        if np.max(
                            np.abs(q_next - q)
                        ) > 0.12:

                            rejected[
                                "descent joint jump"
                            ] += 1

                            break

                        allowed, blocked = inspect(
                            q_next
                        )

                        if blocked:

                            rejected[
                                "descent collision: "
                                + str(blocked[0])
                            ] += 1

                            break

                        if allowed:

                            if (
                                i < 2

                                or not any(
                                    nz < -0.25
                                    for _, nz in allowed
                                )

                                or any(
                                    dist < -MAX_PENETRATION
                                    for dist, _ in allowed
                                )
                            ):

                                rejected[
                                    "unsuitable first contact"
                                ] += 1

                            else:

                                candidate = (
                                    above.copy(),
                                    q_pre.copy(),
                                    i
                                )

                                # Test direct approach
                                if p.edge(
                                    p.start,
                                    q_pre
                                ):

                                    chosen = candidate

                                    approach_path = [
                                        p.start.copy(),
                                        q_pre.copy()
                                    ]

                                else:

                                    rejected[
                                        "direct approach path blocked"
                                    ] += 1

                                    candidates.append(
                                        candidate
                                    )

                            break

                        q = q_next

                    else:

                        rejected[
                            "no lever contact"
                        ] += 1

                    if chosen is not None:
                        break

                if chosen is not None:
                    break

            if chosen is not None:
                break

        if chosen is not None:
            break

    print("\n--- Contact search diagnostics ---")

    for reason, count in rejected.most_common():

        print(f"{count:5d} | {reason}")


    # ======================================
    # 7. RRT approach planning
    # ======================================

    if chosen is None:

        print(
            f"\nRetained {len(candidates)} "
            "contact approach candidates.",
            flush=True
        )

        if not candidates:

            raise RuntimeError(
                "No sampled top-down contact "
                "approach found; "
                "no arm movement executed"
            )

        # Remove duplicate configurations
        unique = []

        for candidate in candidates:

            if not any(
                np.max(
                    np.abs(
                        candidate[1]
                        - other[1]
                    )
                ) < 0.001
                for other in unique
            ):

                unique.append(candidate)

        snapshot()

        goals = [
            item[1]
            for item in unique
            if p.free(item[1])
        ]

        if not goals:

            raise RuntimeError(
                "No contact-free pre-contact goal remains"
            )

        print(
            f"Searching RRT to {len(goals)} "
            "distinct pre-contact goals...",
            flush=True
        )

        # Improved RRT planning
        approach_path = p.search(goals)

        if approach_path is None:

            raise RuntimeError(
                "No RRT path found within sample budget; "
                "no arm movement executed"
            )

        # Identify selected contact candidate
        chosen = min(
            unique,
            key=lambda item: np.linalg.norm(
                item[1] - approach_path[-1]
            )
        )

        if not np.allclose(
            chosen[1],
            approach_path[-1],
            atol=1e-8,
            rtol=0
        ):

            raise RuntimeError(
                "RRT endpoint does not match "
                "a contact candidate"
            )

    above, q_pre, contact_mm = chosen

    approach_path = np.asarray(
        approach_path,
        dtype=float
    )

    # Revalidate complete planned path
    snapshot()

    if (
        not p.free(approach_path[0])

        or not all(
            p.edge(a, b)
            for a, b in zip(
                approach_path[:-1],
                approach_path[1:]
            )
        )
    ):

        raise RuntimeError(
            "Approach path failed revalidation"
        )

    print(
        f"Approach path vertices: "
        f"{len(approach_path)}",
        flush=True
    )

    # Smooth each segment independently
    parts = [
        smooth_trajectory(
            np.asarray([a, b])
        )
        for a, b in zip(
            approach_path[:-1],
            approach_path[1:]
        )
    ]

    trajectory = np.vstack(
        [parts[0]]
        + [
            part[1:]
            for part in parts[1:]
        ]
    )

    print(
        "APPROACH PLAN PASSED "
        "(sampled contacts + clearance)",
        flush=True
    )

    print("Selected approach:", above)

    print(
        "Predicted contact after (mm):",
        contact_mm,
        flush=True
    )

    if plan_only:

        print(
            "Planning only; no approach "
            "or push executed. "
            "Pedal remains OFF."
        )

        return

    touched = False


    # ======================================
    # 8. Execute individual movements
    # ======================================

    def move(q0, q1, ticks, allow_lever):

        nonlocal touched

        # Use current simulated lever position
        snapshot()

        n = max(
            1,
            int(np.ceil(
                np.max(np.abs(q1 - q0))
                / EDGE_STEP
            ))
        )

        # Check predicted contact
        for j in range(1, n + 1):

            a, b = inspect(
                q0 + (q1 - q0) * j / n
            )

            if (
                b

                or (a and not allow_lever)

                or any(
                    dist < -MAX_PENETRATION
                    for dist, _ in a
                )
            ):

                raise RuntimeError(
                    f"Predicted obstructed movement "
                    f"(allow_lever={allow_lever}): "
                    f"{b or a}"
                )

        # Execute movement
        for i in range(1, ticks + 1):

            qd = q0 + (
                q1 - q0
            ) * i / ticks

            p.d.qpos[arm.qadr] = qd

            mujoco.mj_kinematics(
                c.m,
                p.d
            )

            pd = p.d.site_xpos[
                arm.site
            ].copy()

            c.set_arm(SIDE, qd)

            c.step()

            # Check actual physical contacts
            a, b = contacts(c.d)

            if (
                b

                or (a and not allow_lever)

                or any(
                    dist < -MAX_PENETRATION
                    for dist, _ in a
                )
            ):

                raise RuntimeError(
                    f"Unexpected live contact "
                    f"(allow_lever={allow_lever}): "
                    f"{b or a}"
                )

            touched |= bool(a)

            # Check Cartesian tracking
            error = np.linalg.norm(
                pd - c.grasp_pose(SIDE)[0]
            )

            if error > MAX_ERROR:

                raise RuntimeError(
                    "Excessive tracking error"
                )

            yield


    # ======================================
    # 9. Approach presser foot lever
    # ======================================

    print(
        "Executing approach...",
        flush=True
    )

    for index, (q0, q1) in enumerate(
        zip(
            trajectory[:-1],
            trajectory[1:]
        ),
        1
    ):

        # Display approach progress
        if index % (5 * CTRL_HZ) == 0:

            progress = (
                100 * index
                / (len(trajectory) - 1)
            )

            print(
                f"Approach {progress:.1f}%",
                flush=True
            )

        # No lever contact during approach
        yield from move(
            q0,
            q1,
            1,
            False
        )

    # Verify lever has remained raised
    if np.linalg.norm(
        c.d.site_xpos[tip] - tip0
    ) > 0.002:

        raise RuntimeError(
            "Lever moved before pushing; "
            "inspect raised-state retention"
        )

    q = q_pre.copy()

    history = [q.copy()]


    # ======================================
    # 10. Physically push the lever down
    # ======================================

    print(
        "Pushing with the gripper only...",
        flush=True
    )

    for i in range(
        1,
        int(MAX_PUSH / STEP) + 1
    ):

        # Follow horizontal lever displacement
        dx = (
            c.d.site_xpos[tip][0]
            - tip0[0]
        )

        target = above + [
            dx,
            0,
            -i * STEP
        ]

        q_next = solve(
            target,
            q
        )

        change = np.max(
            np.abs(q_next - q)
        )

        if change > 0.12:

            raise RuntimeError(
                "IK jump during push"
            )

        ticks = max(
            25,
            int(np.ceil(
                change * CTRL_HZ / 0.12
            ))
        )

        # Permit intended gripper-lever contact
        yield from move(
            q,
            q_next,
            ticks,
            True
        )

        q = q_next

        history.append(q.copy())

        angle, slide = read_state(c)

        print(
            f"Push {i * STEP * 1000:.1f} mm | "
            f"lever {np.degrees(angle):.2f} deg | "
            f"foot {slide * 1000:.3f} mm | "
            f"contact={touched}",
            flush=True
        )

        # Stop when presser foot is lowered
        if (
            touched

            and angle >= 0.345

            and slide <= -0.0058
        ):

            break

    else:

        raise RuntimeError(
            "Push limit reached without lowering the foot"
        )


    # ======================================
    # 11. Retreat from lever
    # ======================================

    print(
        "Retreating...",
        flush=True
    )

    for q0, q1 in zip(
        history[:0:-1],
        history[-2::-1]
    ):

        ticks = max(
            25,
            int(np.ceil(
                np.max(np.abs(q1 - q0))
                * CTRL_HZ / 0.12
            ))
        )

        yield from move(
            q0,
            q1,
            ticks,
            True
        )

    # Allow mechanism to settle
    for _ in range(2 * CTRL_HZ):

        c.step()

        a, b = contacts(c.d)

        if a or b:

            raise RuntimeError(
                "Contact remains after retreat"
            )

        yield


    # ======================================
    # 12. Verify presser foot position
    # ======================================

    angle, slide = read_state(c)

    print("\n" + "=" * 45)

    print("FINAL ROBOT PUSH RESULTS")

    print("=" * 45)

    print(
        "Final lever angle (deg):",
        np.degrees(angle)
    )

    print(
        "Final foot displacement (mm):",
        slide * 1000
    )

    coupling_error = abs(
        slide + 0.006 / 0.35 * angle
    )

    print(
        "Coupling error (mm):",
        coupling_error * 1000
    )

    if (
        touched

        and angle - initial_angle > 0.25

        and abs(angle - 0.35) < 0.03

        and abs(slide + 0.006) < 0.001

        and coupling_error < 0.0005
    ):

        print("\nROBOT PUSH TEST PASSED")

    else:

        raise RuntimeError(
            "Lever did not stay lowered after retreat"
        )


# ==========================================
# 13. Main simulation program
# ==========================================

def main():

    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--headless",
        action="store_true"
    )

    ap.add_argument(
        "--plan-only",
        action="store_true"
    )

    args = ap.parse_args()

    # Generate experimental scene
    build_scene()

    c = SewingCell(
        spec=mujoco.MjSpec.from_file(
            str(OUTPUT)
        )
    )

    seq = run(
        c,
        plan_only=args.plan_only
    )

    try:

        # Numerical simulation
        if args.headless or args.plan_only:

            for _ in seq:
                pass

        # Graphical simulation
        else:

            with mujoco.viewer.launch_passive(
                c.m,
                c.d
            ) as v:

                v.cam.lookat[:] = [
                    0.03,
                    0.19,
                    0.13
                ]

                v.cam.distance = 0.50

                v.cam.azimuth = 65

                v.cam.elevation = -15

                finished = False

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
                        0,
                        1 / CTRL_HZ
                        - (time.monotonic() - start)
                    ))

    finally:

        seq.close()

        # Remove externally applied forces
        c.d.qfrc_applied[:] = 0

        # Keep pedal switched off
        c.d.ctrl[
            c.m.actuator("pedal_servo_cmd").id
        ] = 0

        # Keep needle switched off
        c.d.ctrl[
            c.m.actuator("needle_cmd").id
        ] = 0


if __name__ == "__main__":

    main()
