
import argparse
import time
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import mujoco
import mujoco.viewer

from cell import SewingCell, SIDES, CTRL_HZ
from sewing import opening
from simple_pick import GRASP, UP_Z, OPEN


# ==========================================
# Configuration
# ==========================================

HERE = Path(__file__).resolve().parent

SOURCE = HERE / "sewing_scene.xml"
OUTPUT = HERE / "presser_scene.xml"

LEVER_ANGLE = 0.35
FOOT_TRAVEL = 0.006

TEST_TORQUE = 0.06


# ==========================================
# 1. Generate new MuJoCo scene
# ==========================================

def build_scene():

    tree = ET.parse(SOURCE)
    root = tree.getroot()

    machine = root.find(
        "./worldbody/body[@name='sewing_machine']"
    )

    if machine is None:
        raise RuntimeError(
            "Sewing machine body not found"
        )

    # Remove original stationary presser foot
    for geom in list(machine.findall("geom")):

        if geom.get("name") in (
            "presser_bar",
            "presser_foot"
        ):

            machine.remove(geom)

    # --------------------------------------
    # Sliding presser foot
    # --------------------------------------

    foot_xml = """
    <body name="presser_slider"
          pos="0 0.215 0.126">

        <joint name="presser_slide"
               type="slide"
               axis="0 0 1"
               range="-0.006 0"
               damping="0.5"/>

        <geom name="presser_bar"
              class="deco"
              type="cylinder"
              size="0.003 0.03"
              mass="0.015"
              material="steel"/>

        <geom name="presser_foot"
              class="deco"
              type="box"
              pos="0 -0.010 -0.0415"
              size="0.010 0.018 0.0015"
              mass="0.010"
              material="steel"/>

    </body>
    """

    machine.append(
        ET.fromstring(foot_xml)
    )

    # --------------------------------------
    # Movable presser foot lever
    # --------------------------------------

    lever_xml = """
    <body name="presser_lever"
          pos="0.005 0.215 0.145">

        <joint name="presser_hinge"
               type="hinge"
               axis="0 1 0"
               range="0 0.35"
               damping="0.03"
               frictionloss="0.025"
               solreffriction="0.004 1"
               solimpfriction="0.999 0.9999 0.001 0.5 2"
               armature="0.0005"/>

        <geom name="lever_handle"
              class="env"
              type="capsule"
              fromto="0 0 0 0.035 0 0"
              size="0.004"
              mass="0.010"
              rgba="0.12 0.12 0.12 1"/>

        <geom name="lever_tip"
              class="env"
              type="sphere"
              pos="0.035 0 0"
              size="0.005"
              mass="0.005"
              rgba="0.15 0.15 0.15 1"/>

        <site name="lever_tip_site"
              pos="0.035 0 0"
              size="0.002"
              rgba="1 0.5 0 1"/>

    </body>
    """

    machine.append(
        ET.fromstring(lever_xml)
    )

    # --------------------------------------
    # Couple lever angle to foot displacement
    # --------------------------------------

    equality = root.find("equality")

    if equality is None:

        equality = ET.SubElement(
            root, "equality"
        )

    ratio = -FOOT_TRAVEL / LEVER_ANGLE

    ET.SubElement(
        equality,
        "joint",
        {
            "name": "presser_coupling",
            "joint1": "presser_slide",
            "joint2": "presser_hinge",
            "polycoef": f"0 {ratio} 0 0 0",
            "solref": "0.005 1"
        }
    )

    ET.indent(tree, space="  ")

    tree.write(
        OUTPUT,
        encoding="utf-8"
    )

    print("Created:", OUTPUT)


# ==========================================
# 2. Initialize both robot arms
# ==========================================

def initialize(c):

    for side in SIDES:

        target = np.array([
            *GRASP[side],
            UP_Z
        ])

        r = c.ik(
            side,
            target,
            opening=opening(
                c, side, target
            ),
            prefer_finger=[0, 0, -1],
            q_now=np.array([
                0.0, -0.6, 0.6, 1.0, 1.6
            ])
        )

        if not r.ok:

            raise RuntimeError(
                f"{side} initialization failed"
            )

        c.place(
            side,
            r.q,
            OPEN
        )

    # Keep sewing machine switched off
    servo = c.m.actuator(
        "pedal_servo_cmd"
    ).id

    needle = c.m.actuator(
        "needle_cmd"
    ).id

    c.d.ctrl[servo] = 0.0
    c.d.ctrl[needle] = 0.0


# ==========================================
# 3. Read lever and foot positions
# ==========================================

def read_state(c):

    hinge_id = c.m.joint(
        "presser_hinge"
    ).id

    slide_id = c.m.joint(
        "presser_slide"
    ).id

    angle = c.d.qpos[
        c.m.jnt_qposadr[hinge_id]
    ]

    displacement = c.d.qpos[
        c.m.jnt_qposadr[slide_id]
    ]

    return angle, displacement


# ==========================================
# 4. Test the mechanical mechanism
# ==========================================

def test_plan(c):

    initialize(c)

    hinge_id = c.m.joint(
        "presser_hinge"
    ).id

    hinge_dof = c.m.jnt_dofadr[
        hinge_id
    ]

    angle, displacement = read_state(c)

    print("\nInitial lever angle (deg):",
          np.degrees(angle))

    print("Initial foot displacement (mm):",
          displacement * 1000)

    try:

        for i in range(5 * CTRL_HZ):

            t = i / CTRL_HZ

            # First second: no applied force
            if t < 1.0:

                torque = 0.0

            # Next two seconds: lower lever
            elif t < 3.0:

                torque = TEST_TORQUE

            # Final two seconds: release lever
            else:

                torque = 0.0

            c.d.qfrc_applied[
                hinge_dof
            ] = torque

            c.step()

            if (i + 1) % CTRL_HZ == 0:

                angle, displacement = read_state(c)

                print(
                    f"Time: {(i + 1) / CTRL_HZ:.1f} s | "
                    f"Lever: {np.degrees(angle):.2f} deg | "
                    f"Foot: {displacement * 1000:.3f} mm"
                )

            yield

    finally:

        # Remove external test torque
        c.d.qfrc_applied[
            hinge_dof
        ] = 0.0

    angle, displacement = read_state(c)

    print("\n" + "=" * 40)
    print("PRESSER FOOT TEST RESULTS")
    print("=" * 40)

    print("Final lever angle (deg):",
          np.degrees(angle))

    print("Final foot displacement (mm):",
          displacement * 1000)

    expected = (
        -FOOT_TRAVEL / LEVER_ANGLE
    ) * angle

    coupling_error = abs(
        displacement - expected
    )

    print("Coupling error (mm):",
          coupling_error * 1000)

    if (
        abs(angle - LEVER_ANGLE) < 0.03
        and abs(displacement + FOOT_TRAVEL) < 0.001
        and coupling_error < 0.0005
    ):

        print("MECHANISM TEST PASSED")
        print("Lever lowered the presser foot.")
        print("Foot remained lowered after release.")

    else:

        print("MECHANISM TEST FAILED")
        print("Check lever angle and foot travel.")

    print("Pedal remains OFF.")


# ==========================================
# 5. Run simulation
# ==========================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--headless",
        action="store_true"
    )

    args = parser.parse_args()

    build_scene()

    spec = mujoco.MjSpec.from_file(
        str(OUTPUT)
    )

    c = SewingCell(spec=spec)

    seq = test_plan(c)

    if args.headless:

        for _ in seq:
            pass

        return

    finished = False

    try:

        with mujoco.viewer.launch_passive(
            c.m, c.d
        ) as v:

            v.cam.lookat[:] = [
                0.015, 0.215, 0.135
            ]

            v.cam.distance = 0.40
            v.cam.azimuth = 65
            v.cam.elevation = -15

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


if __name__ == "__main__":
    main()
