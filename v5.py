"""V5 training signals. No simulator import required for these contracts."""

import numpy as np
import torch
import torch.nn.functional as F


HORIZONS = (10, 30)  # 0.20 and 0.60 seconds at 50 Hz
FRAMES = 201


def clip_index(index, ahead):
    remaining = (FRAMES - 1) - index.remainder(FRAMES)
    return index + remaining.clamp_max(ahead)


def velocity_preview(velocity, index, yaw):
    """Reference delta-v expressed in the measured pelvis frame, near then far."""
    c, s = yaw.cos(), yaw.sin()
    fields = []
    v = velocity[index, :2]
    for n in HORIZONS:
        x, y = (velocity[clip_index(index, n), :2] - v).unbind(-1)
        fields.extend((c * x + s * y, c * y - s * x))
    return torch.stack(fields, dim=1).clamp(-3, 3)


def playback_preview(velocity, k, yaw):
    """MuJoCo uses a single finite clip."""
    assert len(velocity) == FRAMES
    future = velocity[[min(k + n, FRAMES - 1) for n in HORIZONS], :2]
    c, s = np.cos(yaw), np.sin(yaw)
    return np.clip((future - velocity[k, :2]) @ np.array([[c, -s], [s, c]]), -3, 3).ravel()


def tracking(dp, dv, dyaw, velocity, k):
    """A bounded dense objective, evaluated after physics at target frame k."""
    d2 = dp.square().sum(-1)
    v2 = dv.square().sum(-1)
    # Sustained direction changes: weight velocity alignment before the reversal.
    now = velocity[k, :2]
    future = velocity[clip_index(k, 20), :2]
    # Half the triangle inequality gap vanishes for straight, positive rescaling.
    change = (now.norm(dim=-1) + future.norm(dim=-1) - (now + future).norm(dim=-1)) * 0.5
    turn = (change / 0.35).clamp(0, 1)
    finish = ((k.remainder(FRAMES) - (FRAMES - 21)) / 20).clamp(0, 1)
    precise = 1 / (1 + d2 / 0.065**2)
    recovery = 1 / (1 + d2 / 0.35**2)
    match = 1 / (1 + v2 / 0.35**2)
    reward = (
        (0.50 + 0.45 * finish) * precise
        + 0.30 * recovery
        + (0.24 + 0.40 * turn) * match
        + 0.15 * torch.exp(-8 * (1 - dyaw.cos()))
    )
    return reward, turn, finish


def support_cost(distance, path):
    """Keep the pressure cost and charge only newly traversed excess above 15 mm."""
    excess = torch.minimum(distance, (path - 0.015).clamp_min(0))
    cost = distance.clamp_max(0.020) + 0.75 * excess.clamp_max(0.010)
    return cost.sum(1) / 0.002, excess


def widen_from_1300(source):
    """Append zero columns to model and Adam slots in memory only."""
    assert source["iter"] == 1300
    states = source["optimizer_state_dict"]["state"]
    assert len(states) == 17
    for name, width, slot in (("actor", 167, 1), ("critic", 305, 9)):
        module = source[name + "_state_dict"]
        group = states[slot]
        assert set(group) == {"exp_avg", "exp_avg_sq", "step"} and int(group["step"]) == 26020
        for owner, key in ((module, "mlp.0.weight"), (group, "exp_avg"), (group, "exp_avg_sq")):
            old = owner[key]
            assert old.shape == (512, width)
            new = F.pad(old, (0, 4))
            assert torch.equal(new[:, :width], old) and not new[:, width:].any()
            owner[key] = new
