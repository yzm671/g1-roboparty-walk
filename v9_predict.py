"""Simulation-only feedback, one-step prediction of contact under alternative commands.

All candidates branch from the same live state in separate MuJoCo scratch space.
The policy is called only once. No force, joint or contact is overwritten.
"""

import mujoco as mj
import numpy as np
import torch

from audit_contact_substeps import Substeps
from v7_event import actual_spacing
from v9_support import Assist, assistance, can_guide


def rank(xy, velocity, target, v_target, loaded, slip, swing, delta):
    # Compare a 100 ms position-error projection, with a 0.2 m/s allowance
    # for a loaded foot in the next 20 ms. All slips include short contacts.
    error = target - xy
    velocity_error = v_target - velocity
    projected = error + 0.10 * velocity_error
    tracking = float(projected @ projected / 0.10**2)
    contact = float((slip.sum() / 0.004) ** 2 + (slip[1 - swing] / 0.002) ** 2)
    early = float(loaded[:, swing].mean())
    return tracking + contact + early + 0.02 * float(delta @ delta)


class Predict(Assist):
    def __init__(self, actor, data, first, tasks, it):
        super().__init__(actor, data, first, tasks, it, "base")
        self.context = None
        self.expected = None
        self.predictions = []
        self.qerr = 0.0
        self.trace = None

    def init(self, m):
        assert self.it["clip_actions"] is None and abs(m.opt.timestep - 0.002) < 1.0e-10
        names = self.it["act_joint_names"]
        ids = [m.joint(n).id for n in names]
        self.motors = [m.actuator(n).id for n in names]
        self.q = m.jnt_qposadr[ids]
        self.v = m.jnt_dofadr[ids]
        self.kp, self.kd, tau = [
            np.array([self.it["motors"][n][key] for n in names]) for key in ("kp", "kd", "max_torque")
        ]
        self.limit = np.minimum(tau, m.jnt_actfrcrange[ids, 1])
        self.scratch = mj.MjData(m)
        self.trace = Substeps()

    def predict(self, act, m, d, floor, feet):
        scratch = self.scratch
        mj.mj_copyData(scratch, m, d)
        target = self.it["action_offset"] + act * np.asarray(self.it["action_scale"])
        for _ in range(10):
            tau = self.kp * (target - scratch.qpos[self.q]) - self.kd * scratch.qvel[self.v]
            scratch.ctrl[self.motors] = np.clip(tau, -self.limit, self.limit)
            mj.mj_step(m, scratch)
            self.trace(m, scratch, floor, feet)
        f, v = np.asarray(self.trace.rows[-10:]).transpose(1, 0, 2)
        xy = actual_spacing(m, self.trace.copy, feet)
        return xy, f >= 20, 0.002 * v.sum(axis=0), np.r_[scratch.qpos, scratch.qvel]

    def __call__(self, x):
        if self.context is None or self.t >= 200:
            return super().__call__(x)
        tasks = [e for e in self.tasks if e["begin"] <= self.t < e["stop"]]
        if len(tasks) != 1:
            return super().__call__(x)
        e = tasks[0]
        m, d, floor, feet, loads = self.context
        if self.trace is None:
            self.init(m)
        raw = self.actor(x)
        s = e["swing"]
        t = self.t
        # Target velocity at the end of the 20 ms prediction. The final
        # reference frame is replicated, never the next clip.
        goal = self.ref[t + 1, :2]
        speed = (self.ref[min(200, t + 2), :2] - self.ref[t, :2]) * 25
        responses = {}
        for mode in ("base", "lift", "guide", "both"):
            u = assistance(m, d, feet, self.ref, t, e, mode, self.it, loads)
            if mode != "base" and not u.any():
                continue
            action = raw + torch.as_tensor(u, dtype=raw.dtype)
            xy, loaded, slip, state = self.predict(action[0].numpy(), m, d, floor, feet)
            velocity = (xy - self.actual[-1]) * 50
            score = rank(xy, velocity, goal, speed, loaded, slip, s, u)
            responses[mode] = dict(
                score=score,
                action=action,
                loaded=loaded[:, s],
                state=state,
                slip=slip,
                change=float(np.linalg.norm(u)),
            )
        pick = min(responses, key=lambda a: responses[a]["score"])
        best = responses[pick]
        self.expected = best["state"]
        self.changes.append(best["change"])
        self.predictions.append(
            dict(
                t=t,
                entry=e["start"],
                choice=pick,
                free=bool(can_guide(loads, s)),
                swing_loaded={k: int(row["loaded"].sum()) for k, row in responses.items()},
                all_mm={k: float(1000 * row["slip"].sum()) for k, row in responses.items()},
            )
        )
        return best["action"]

    def observe(self, m, d, floor, feet, forces, speed):
        if self.expected is not None:
            diff = float(abs(self.expected - np.r_[d.qpos, d.qvel]).max())
            assert diff < 1.0e-8, (self.t, diff)
            self.qerr = max(self.qerr, diff)
            self.expected = None
        super().observe(m, d, floor, feet, forces, speed)
        self.context = (m, d, floor, feet, forces)

    def report(self, tap, first):
        assert self.expected is None
        # Verify the selected contact predictions against the independent
        # 500 Hz instrumentation attached to the actual simulation.
        for r in self.predictions:
            a = (r["t"] - first) * 10
            f, v = np.asarray(tap.rows[a : a + 10]).transpose(1, 0, 2)
            e = next(x for x in self.tasks if x["start"] == r["entry"])
            assert int((f[:, e["swing"]] >= 20).sum()) == r["swing_loaded"][r["choice"]]
            assert abs(2 * v.sum() - r["all_mm"][r["choice"]]) < 1.0e-6
        return dict(state_max_error=self.qerr, decisions=self.predictions)
