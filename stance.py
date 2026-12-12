"""Pressure weighting and stance distance for G1 walking at 50 Hz."""

import torch


def loaded_velocity(normal_load, velocity_xy):
    """Combine four sole spheres on each side before taking the norm."""
    total = normal_load.sum(-1)
    vector = (normal_load[..., None] * velocity_xy).sum(-2)
    speed = torch.linalg.vector_norm(vector, dim=-1) / total.clamp_min(1e-8)
    return total, speed


class StanceDistance:
    """Defer the first four samples until the contact qualifies as a stance."""

    def __init__(self, size, device):
        self.count = torch.zeros(size, 2, dtype=torch.long, device=device)
        self.last = torch.zeros(size, 2, device=device)
        self.path = torch.zeros_like(self.last)

    def reset(self, ids):
        self.count[ids] = 0
        self.last[ids] = 0
        self.path[ids] = 0

    def step(self, force, speed):
        loaded = force >= 20.0
        ds = torch.where(loaded & (self.count > 0), (self.last + speed) * 0.01, 0.0)
        self.count = torch.where(loaded, self.count + 1, 0)
        self.last = torch.where(loaded, speed, 0.0)
        self.path = torch.where(loaded, self.path + ds, 0.0)
        return torch.where(self.count == 5, self.path, torch.where(self.count > 5, ds, 0.0))
