"""V6-B. Measure both arms identically. Only B adds a bounded first-40-ms cost."""

import torch

# One unit of the inherited V5 cost equals 2 mm per 20 ms control interval.
UNIT_M = 0.002
HALF_LOAD_N = 100.0
ANKLES = [side + "_ankle_" + axis + "_joint" for side in ("left", "right") for axis in ("pitch", "roll")]


def entry_increment(previous_force, force, previous_speed, speed, previous_count):
    """At samples 2 and 3 only. Both endpoints must be loaded, with no cross-reset history."""
    shared = torch.minimum(previous_force, force)
    valid = (shared >= 20.0) & ((previous_count == 1) | (previous_count == 2))
    distance = (previous_speed + speed) * 0.01
    weight = shared / (shared + HALF_LOAD_N)
    smooth = distance / (UNIT_M + distance)
    return torch.where(valid, smooth * weight, 0.0)


def paired(base, extra, arm):
    if arm == "entry_A":
        return base
    assert arm == "entry_B"
    return base + extra.sum(dim=1)


class EntryStats:
    fields = (
        "foot_samples",
        "loaded",
        "starts",
        "qualified",
        "long_samples",
        "impulse_Ns",
        "charged_intervals",
        "total",
        "qualified_total",
        "ankle_outside",
        "invalid",
    )

    def __init__(self, size, device, joint_names):
        self.prev = torch.zeros(size, 2, device=device)
        self.pending = torch.zeros_like(self.prev)
        self.sums = torch.zeros(len(self.fields), device=device, dtype=torch.float64)
        self.indices = [list(joint_names).index(n) for n in ANKLES]
        self.low = torch.tensor([-0.87267, -0.2618], device=device)
        self.high = torch.tensor([0.5236, 0.2618], device=device)

    def reset(self, ids):
        self.prev[ids] = 0
        self.pending[ids] = 0

    def step(self, history, force, speed, q):
        # Called before the inherited StanceDistance.step, which owns the shared count.
        n = history.count
        loaded = force >= 20.0
        extra = entry_increment(self.prev, force, history.last, speed, n)
        self.prev = force.clone()
        self.pending = torch.where(loaded, self.pending + extra, 0.0)
        confirms = loaded & (n == 4)
        qualified_charge = torch.where(confirms, self.pending, 0.0)
        ankle = q[:, self.indices].reshape(-1, 2, 2)
        outside = ((ankle < self.low) | (ankle > self.high)).any(-1)
        invalid = (
            ~torch.isfinite(speed)
            | ~torch.isfinite(force)
            | ~torch.isfinite(extra)
            | ~torch.isfinite(ankle).all(-1)
        )
        # long_samples includes the four earlier samples the moment a stance qualifies.
        self.sums.add_(
            torch.stack(
                (
                    torch.ones_like(force).sum(),
                    loaded.sum(),
                    (loaded & (n == 0)).sum(),
                    confirms.sum(),
                    (loaded & (n >= 4)).sum() + 4 * confirms.sum(),
                    force.sum() * 0.02,
                    (extra > 0).sum(),
                    extra.sum(),
                    qualified_charge.sum(),
                    outside.sum(),
                    invalid.sum(),
                )
            )
        )
        return extra

    def summary(self):
        fields = dict(zip(self.fields, self.sums.tolist(), strict=True))
        fields["short_or_pending_fraction"] = 1.0 - fields["qualified_total"] / max(1e-12, fields["total"])
        fields["mean_support_ms"] = 20 * fields["long_samples"] / max(1, fields["qualified"])
        return fields
