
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


# ==========================================
# Right-arm pushing operation
# ==========================================

def run(c, plan_only=False):

    # --------------------------------------
    # 1. Initialize simulation
    # --------------------------------------

    initialize(c)

    for _ in range(CTRL_HZ):
        c.step()
        yield

    c.d.qfrc_applied[:] = 0

    p = Planner(c)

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

    print("Raised lever tip:", tip0, flush=True)

    print(
        "Initial lever angle (deg):",
        np.degrees(initial_angle)
    )

    if initial_angle > 0.08 or initial_slide < -0.002:

        raise RuntimeError(
            "Lever is not sufficiently raised at startup"
        )

    # --------------------------------------
    # 2. Contact checking
    # --------------------------------------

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

            # Allow intended gripper-lever contact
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

    # --------------------------------------
    # 3. Independent diagnostic simulation
    # --------------------------------------

    def snapshot():

        p.d.qpos[:] = c.d.qpos
        p.d.qvel[:] = 0
        p.d.ctrl[:] = c.d.ctrl
        p.d.eq_active[:] = c.d.eq_active

    def inspect(q):

        p.d.qpos[arm.qadr] = q

        mujoco.mj_forward(c.m, p.d)

        return contacts(p.d)

    # --------------------------------------
    # 4. Inverse kinematics
    # --------------------------------------

    def solve(target, prev):

        r = continuous_ik(
            c, target, prev
        )

        if not r.ok or not np.all(
            np.isfinite(r.q)
        ):

            raise RuntimeError("IK failed")

        if (
            np.any(r.q < p.lo - 1e-4)
            or
            np.any(r.q > p.hi + 1e-4)
        ):

            raise RuntimeError("Joint limit")

        return r.q.copy()

    # --------------------------------------
    # 5. Expanded lever approach search
    # --------------------------------------

    rejected = Counter()

    chosen = None
    candidates = []
    approach_path = None

    snapshot()

    # Previously successful posture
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
                        dx, dy, height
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

                    q_pre = q.copy()

                    # Probe vertical motion in the
                    # frozen diagnostic scene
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

                                # Test direct path
                                if p.edge(
                                    p.start, q_pre
                                ):

                                    chosen = candidate

                                    approach_path = [
                                        p.start.copy(),
                                        q_pre.copy()
                                    ]

                                else:

                                    # V3: retain candidates
                                    # for RRT instead of
                                    # discarding them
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

    # Print search diagnostics
    print("\n--- Contact search diagnostics ---")

    for reason, count in rejected.most_common():

        print(f"{count:5d} | {reason}")

    # --------------------------------------
    # 6. NEW: RRT approach planning
    # --------------------------------------

    if chosen is None:

        print(
            f"\nRetained {len(candidates)} "
            "contact approach candidates.",
            flush=True
        )

        if not candidates:

            raise RuntimeError(
                "No sampled top-down contact approach found; "
                "no arm movement executed"
            )

        # Remove nearly identical candidates
        unique = []

        for candidate in candidates:

            if not any(
                np.max(
                    np.abs(
                        candidate[1] - other[1]
                    )
                ) < 0.001
                for other in unique
            ):

                unique.append(candidate)

        # Plan in the new lever scene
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

        # Run RRT planner
        approach_path = p.search(goals)

        if approach_path is None:

            raise RuntimeError(
                "No RRT path found within sample budget; "
                "no arm movement executed"
            )

        # Identify the selected contact candidate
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

    # Revalidate the complete planned path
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

    # Smooth every RRT segment independently
    # to avoid cutting across obstacles
    print(
        f"Approach path vertices: "
        f"{len(approach_path)}",
        flush=True
    )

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
        "(sampled enabled contacts only)",
        flush=True
    )

    print("Selected approach:", above)

    print(
        "Predicted contact after (mm):",
        contact_mm,
        flush=True
    )

    # Planning-only mode
    if plan_only:

        print(
            "Planning only; no approach "
            "or push executed. Pedal remains OFF."
        )

        return

    touched = False

    # --------------------------------------
    # 7. Execute individual movements
    # --------------------------------------

    def move(q0, q1, ticks, allow_lever):

        nonlocal touched

        snapshot()

        n = max(
            1,
            int(np.ceil(
                np.max(np.abs(q1 - q0))
                / 0.01
            ))
        )

        # Preflight collision checking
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
                    f"Predicted obstructed movement: "
                    f"{b or a}"
                )

        # Execute movement
        for i in range(1, ticks + 1):

            qd = q0 + (
                q1 - q0
            ) * i / ticks

            p.d.qpos[arm.qadr] = qd

            mujoco.mj_kinematics(
                c.m, p.d
            )

            pd = p.d.site_xpos[
                arm.site
            ].copy()

            c.set_arm(SIDE, qd)

            c.step()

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
                    f"Unexpected live contact: "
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

    # --------------------------------------
    # 8. Approach the presser foot lever
    # --------------------------------------

    print(
        "Executing approach...",
        flush=True
    )

    for q0, q1 in zip(
        trajectory[:-1],
        trajectory[1:]
    ):

        yield from move(
            q0,
            q1,
            1,
            False
        )

    # Check lever retention before contact
    if np.linalg.norm(
        c.d.site_xpos[tip] - tip0
    ) > 0.002:

        raise RuntimeError(
            "Lever moved before pushing; "
            "inspect raised-state retention"
        )

    q = q_pre.copy()

    history = [q.copy()]

    # --------------------------------------
    # 9. Physically push the lever down
    # --------------------------------------

    print(
        "Pushing with the gripper only...",
        flush=True
    )

    for i in range(
        1,
        int(MAX_PUSH / STEP) + 1
    ):

        # Follow actual horizontal displacement
        # of the lever during rotation
        dx = (
            c.d.site_xpos[tip][0]
            - tip0[0]
        )

        target = above + [
            dx,
            0,
            -i * STEP
        ]

        q_next = solve(target, q)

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

        # Stop pushing when the foot is lowered
        if (
            touched
            and angle >= 0.32
            and slide <= -0.005
        ):

            break

    else:

        raise RuntimeError(
            "Push limit reached without lowering the foot"
        )

    # --------------------------------------
    # 10. Retreat from the lever
    # --------------------------------------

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

    # --------------------------------------
    # 11. Verify presser foot position
    # --------------------------------------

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
# Main simulation program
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

    # Generate experimental presser scene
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

        # Headless or planning-only mode
        if args.headless or args.plan_only:

            for _ in seq:
                pass

        # Graphical simulation
        else:

            with mujoco.viewer.launch_passive(
                c.m, c.d
            ) as v:

                v.cam.lookat[:] = [
                    0.03, 0.19, 0.13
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
