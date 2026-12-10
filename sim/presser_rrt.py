
from pathlib import Path
import numpy as np
import mujoco

from sewing import DemoCell
from presser_clearance import initialize
from ik import ARM_JOINTS, COMFORT


# ==========================================
# Configuration
# ==========================================

SIDE = "right"

TARGET = np.array([0.040, 0.215, 0.135])
APPROACH = np.array([0.090, 0.155, 0.135])

EDGE_STEP = 0.025
RRT_STEP = 0.22
MAX_ITER = 1800

RNG = np.random.default_rng(42)

OUTPUT = (
    Path(__file__).resolve().parent
    / "presser_path.npz"
)


# ==========================================
# RRT motion planner
# ==========================================

class Planner:

    def __init__(self, c):

        self.c = c
        self.arm = c.arms[SIDE]
        self.ik = self.arm.ik

        # Independent simulation data
        self.d = mujoco.MjData(c.m)

        self.d.qpos[:] = c.d.qpos
        self.d.ctrl[:] = c.d.ctrl
        self.d.eq_active[:] = c.d.eq_active

        self.start = c.q(SIDE)

        # Obtain joint limits
        ids = [
            c.m.joint(f"{SIDE}_{j}").id
            for j in ARM_JOINTS
        ]

        limits = c.m.jnt_range[ids]

        self.lo = np.maximum(
            limits[:, 0], self.ik.lo
        )

        self.hi = np.minimum(
            limits[:, 1], self.ik.hi
        )

        # Identify all right-arm bodies
        self.right = set()

        root = c.m.body("right_base").id

        for b in range(c.m.nbody):

            ancestor = b

            while ancestor:

                if ancestor == root:

                    self.right.add(b)
                    break

                ancestor = int(
                    c.m.body_parentid[ancestor]
                )

    # ======================================
    # Collision checking
    # ======================================

    def collision(self, q):

        self.d.qpos[self.arm.qadr] = q

        mujoco.mj_forward(
            self.c.m, self.d
        )

        m = self.c.m

        for k in range(self.d.ncon):

            contact = self.d.contact[k]

            g1, g2 = map(int, contact.geom)

            b1 = (
                int(m.geom_bodyid[g1])
                if g1 >= 0 else -1
            )

            b2 = (
                int(m.geom_bodyid[g2])
                if g2 >= 0 else -1
            )

            if b1 in self.right or b2 in self.right:

                names = [
                    (
                        m.geom(g).name or f"geom_{g}"
                    )
                    if g >= 0 else "flex"
                    for g in (g1, g2)
                ]

                return tuple(names)

        return None

    # ======================================
    # Check joint limits and collisions
    # ======================================

    def free(self, q):

        if np.any(q < self.lo - 1e-4):
            return False

        if np.any(q > self.hi + 1e-4):
            return False

        return self.collision(q) is None

    # ======================================
    # Check path between configurations
    # ======================================

    def edge(self, a, b):

        n = max(
            1,
            int(np.ceil(
                np.max(np.abs(b - a))
                / EDGE_STEP
            ))
        )

        return all(
            self.free(a + (b - a) * i / n)
            for i in range(1, n + 1)
        )

    # ======================================
    # Search for different IK configurations
    # ======================================

    def goals(self, target):

        seeds = [self.start.copy()]

        # Test different wrist orientations
        for flex in [-1.0, 0.0, 0.7, 1.4]:

            for roll in [-1.6, 0.0, 1.6]:

                q = self.start.copy()

                q[3:] = [flex, roll]

                seeds.append(q)

        # Additional random configurations
        seeds.extend(
            RNG.uniform(self.lo, self.hi)
            for _ in range(20)
        )

        result = []
        ik_count = 0

        for seed in seeds:

            seed = np.clip(
                seed, self.lo, self.hi
            )

            self.ik.posture.set_joints(
                dict(zip(ARM_JOINTS, seed))
            )

            try:

                r = self.ik.solve(
                    self.arm.to_base(p=target),
                    seed,
                    iters=80
                )

            finally:

                self.ik.posture.set_joints(
                    dict(zip(
                        ARM_JOINTS, COMFORT
                    ))
                )

            if not r.ok:
                continue

            if not np.all(np.isfinite(r.q)):
                continue

            ik_count += 1

            # Reject colliding or duplicate solutions
            if self.free(r.q) and not any(
                np.linalg.norm(r.q - q) < 0.05
                for q in result
            ):

                result.append(r.q.copy())

        # Prefer configurations closer to start
        result.sort(
            key=lambda q: np.linalg.norm(
                q - self.start
            )
        )

        print(
            f"Target {target}: "
            f"{ik_count}/{len(seeds)} IK passes; "
            f"{len(result)} distinct "
            "contact-free configurations"
        )

        return result

    # ======================================
    # RRT path planning
    # ======================================

    def search(self, goals):

        # First test direct joint-space paths
        for goal in goals:

            if self.edge(self.start, goal):

                print(
                    "Direct joint-space path passed."
                )

                return [self.start, goal]

        # Initialize RRT tree
        nodes = [self.start.copy()]
        parents = [-1]

        for i in range(MAX_ITER):

            # Goal-biased random sampling
            if RNG.random() < 0.25:

                sample = goals[
                    int(RNG.integers(len(goals)))
                ]

            else:

                sample = RNG.uniform(
                    self.lo, self.hi
                )

            # Find nearest node
            idx = int(np.argmin(
                np.linalg.norm(
                    np.asarray(nodes) - sample,
                    axis=1
                )
            ))

            near = nodes[idx]

            delta = sample - near
            length = np.linalg.norm(delta)

            if length < 1e-9:
                continue

            # Extend tree toward sample
            q = near + delta * min(
                1.0, RRT_STEP / length
            )

            # Reject colliding edges
            if not self.edge(near, q):
                continue

            nodes.append(q)
            parents.append(idx)

            # Check whether a goal can be reached
            for goal in goals:

                if (
                    np.linalg.norm(goal - q) < 0.65
                    and self.edge(q, goal)
                ):

                    path = [goal, q]

                    j = idx

                    # Reconstruct path
                    while j >= 0:

                        path.append(nodes[j])
                        j = parents[j]

                    print(
                        f"RRT passed after "
                        f"{i + 1} samples."
                    )

                    return path[::-1]

            if (i + 1) % 200 == 0:

                print(
                    f"RRT: {i + 1} samples, "
                    f"{len(nodes)} nodes",
                    flush=True
                )

        return None

    # ======================================
    # Generate intermediate waypoints
    # ======================================

    def dense_path(self, path):

        dense = [path[0]]

        for a, b in zip(
            path[:-1], path[1:]
        ):

            n = max(
                1,
                int(np.ceil(
                    np.max(np.abs(b - a))
                    / EDGE_STEP
                ))
            )

            dense.extend(
                a + (b - a) * i / n
                for i in range(1, n + 1)
            )

        return np.asarray(dense)


# ==========================================
# Main program
# ==========================================

def main():

    # Remove an outdated saved trajectory
    OUTPUT.unlink(missing_ok=True)

    c = DemoCell()

    # Initialize both SO-101 arms
    initialize(c)

    p = Planner(c)

    print(
        "Initial right position:",
        c.grasp_pose(SIDE)[0]
    )

    # Verify starting configuration
    if not p.free(p.start):

        print(
            "Initial pose rejected; enabled contact:",
            p.collision(p.start)
        )

        return

    # Search for contact-free IK goals
    print(
        "Checking estimated lever target...",
        flush=True
    )

    goals = p.goals(TARGET)

    if not goals:

        print(
            "No sampled contact-free IK goal "
            "at the estimated lever target."
        )

        print(
            "Checking earlier approach target "
            "for comparison...",
            flush=True
        )

        p.goals(APPROACH)

        print(
            "No plan saved. Measure lever location / "
            "reconsider orientation or arm placement."
        )

        return

    # Search for collision-free path
    print(
        "Searching joint-space path...",
        flush=True
    )

    path = p.search(goals)

    if path is None:

        print(
            "No path found within sample budget; "
            "this does not prove impossibility."
        )

        return

    # Generate complete joint trajectory
    q = p.dense_path(path)

    # Verify final gripper position
    p.d.qpos[p.arm.qadr] = q[-1]

    mujoco.mj_forward(c.m, p.d)

    final = p.d.site_xpos[p.arm.site].copy()

    error = np.linalg.norm(final - TARGET)

    print("Final grasp center:", final)

    print(
        "Position error (mm):",
        error * 1000
    )

    # Final trajectory validation
    if error > 0.001 or not all(
        p.free(row) for row in q
    ):

        print(
            "Final validation failed; "
            "no plan saved."
        )

        return

    # Save successful trajectory
    np.savez(
        OUTPUT,
        q=q,
        target=TARGET,
        start=p.start
    )

    print(
        "PLAN PASSED "
        "(sampled enabled contacts only)"
    )

    print("Saved:", OUTPUT)
    print("Waypoints:", len(q))

    print(
        "No physics trajectory executed; "
        "pedal remains off."
    )


if __name__ == "__main__":
    main()
