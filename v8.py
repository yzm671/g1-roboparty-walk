"""Train-only crossover events, stratified starts and signed inter-ankle tracking."""

import numpy as np
import torch

from contact_metrics import segments
from v5 import FRAMES, clip_index

LEADS = (5, 10, 20)
STEPS = 24


def spacing(left, right, quat):
    """Left minus right in the pelvis yaw frame, xyzw."""
    x, y, z, w = quat.unbind(-1)
    yaw = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    dx, dy = (left[..., :2] - right[..., :2]).unbind(-1)
    c, s = yaw.cos(), yaw.sin()
    return torch.stack((c * dx + s * dy, c * dy - s * dx), -1)


def events(xy):
    assert xy.shape[1:] == (FRAMES, 2) and np.isfinite(xy).all()
    table = []
    for i, ref in enumerate(xy):
        for a, b in segments(ref[:, 1] < 0):
            if a < max(LEADS) or (ref[a - np.array(LEADS), 1] < 0).any():
                continue
            k = int(a + ref[a:b, 1].argmin())
            if ref[k, 1] <= -0.10 and abs(ref[k, 0]) > 1.0e-5:
                table.append([i, int(a), int(b - 1), k, 1 if ref[k, 0] > 0 else -1])
    return table


def targets(ref, table):
    # Pre-roll follows instantaneous spacing only. Order and crossing margins
    # become active inside the reference crossing. Clip endpoints are inclusive.
    signal = torch.zeros_like(ref)
    for i, a, b, k, sign in table:
        start = i * FRAMES + a
        stop = i * FRAMES + b + 1
        signal[start - max(LEADS) : stop, 0] = 1
        signal[start:stop, 1] = sign
    return torch.cat((ref, signal), -1)


def objective(actual, target):
    ref = target[:, :2]
    active, sign = target[:, 2:].unbind(-1)
    d2 = (actual - ref).square().sum(-1)
    # A wide component still gives credit when the legs are on the wrong sides.
    match = 0.5 / (1 + d2 / 0.35**2) + 0.5 / (1 + d2 / 0.10**2)
    # Penalize only missing signed clearance. No extra gain beyond the target.
    fore = (sign * (ref[:, 0] - actual[:, 0])).clamp_min(0)
    lateral = (actual[:, 1] - ref[:, 1]).clamp_min(0)
    order = 1 / (1 + (fore.square() + lateral.square()) / 0.18**2)
    score = active * torch.where(sign != 0, 0.7 * match + 0.3 * order, match)
    return score, d2


class Curriculum:
    def __init__(self, ref, updates):
        assert ref.shape == (65 * FRAMES, 2) and updates >= 3
        self.table = events(ref.detach().cpu().numpy().reshape(-1, FRAMES, 2))
        self.signal = targets(ref, self.table)
        self.device = ref.device
        # Sample the two orders equally, then uniformly over that order's events.
        self.pools = [
            torch.tensor(
                [i * FRAMES + a for i, a, b, k, s in self.table if s == sign],
                dtype=torch.long,
                device=self.device,
            )
            for sign in (1, -1)
        ]
        assert [len(p) for p in self.pools] == [3, 10]
        self.draws = torch.zeros((3, 2), dtype=torch.long, device=self.device)
        self.stats = torch.zeros(6, device=self.device, dtype=torch.float64)
        self.steps = 0
        self.total = updates * STEPS

    def sample(self, clips, phase, initial):
        n = len(clips)
        stage = min(2, (self.steps * 3) // self.total)
        # Keep one guaranteed example of each clip in the stratified reset.
        if initial:
            count = min(n // 4, n - 65)
            assert count >= 0
            mask = torch.arange(n, device=self.device) >= n - count
        else:
            mask = torch.rand(n, device=self.device) < 0.25
        left = torch.rand(n, device=self.device) < 0.5
        starts = [p[torch.randint(len(p), (n,), device=self.device)] for p in self.pools]
        start = torch.where(left, *starts) - LEADS[stage]
        self.draws[stage] += torch.stack(((mask & left).sum(), (mask & ~left).sum()))
        return torch.where(mask, start // FRAMES, clips), torch.where(mask, start % FRAMES, phase)

    def reward(self, actual, index):
        k = clip_index(index, 1)
        target = self.signal[k]
        score, d2 = objective(actual, target)
        active = target[:, 2] > 0
        core = target[:, 3] != 0
        ordered = core & (actual[:, 0] * target[:, 3] > 0) & (actual[:, 1] < 0)
        self.stats.add_(
            torch.stack(
                (
                    active.sum(),
                    core.sum(),
                    ordered.sum(),
                    (active * d2).sum(),
                    score.sum(),
                    (~torch.isfinite(score)).sum(),
                )
            )
        )
        self.steps += 1
        return score

    def report(self):
        active, core, ordered, error, reward, invalid = self.stats.tolist()
        counts = self.draws.tolist()
        assert self.steps == self.total and all(sum(row) > 0 for row in counts), (
            self.steps,
            self.total,
            counts,
        )
        assert active >= core > 0 and invalid == 0 and 0 < reward <= active and np.isfinite(error)
        return dict(
            events=self.table,
            leads_ms=[100, 200, 400],
            draws_left_right=counts,
            steps=self.steps,
            active=int(active),
            core=int(core),
            ordered=int(ordered),
            rms_m=(error / active) ** 0.5,
            mean_score=reward / active,
            invalid=int(invalid),
        )


def crossover(env, updates):
    m = env.command_manager.get_term("motion")
    data = m.robot.data
    feet = data.body_pos_w.torch[:, m.feet]
    actual = spacing(feet[:, 0], feet[:, 1], data.body_quat_w.torch[:, 0])
    return m.crossing.reward(actual, m.time_steps)
