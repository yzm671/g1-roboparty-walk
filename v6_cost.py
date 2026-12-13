"""V6-A only changes the incremental cost of slipping during qualified support."""

import torch


def ramp_increment(distance, path):
    """Integrate a marginal cost rising linearly from 0 at 10 mm to 1 at 20 mm.

    The fifth loaded sample carries the full qualifying distance, including the
    first four intervals. Later samples carry only the last interval. Limit the
    added cost of one impact to 10 mm per foot before normalizing.
    """

    def integral(x):
        band = (x - 0.010).clamp(0.0, 0.010)
        return 0.5 * band.square() / 0.010 + torch.relu(x - 0.020)

    return (integral(path) - integral(path - distance)).clamp(0.0, 0.010)


def paired_cost(base, distance, path, arm):
    """Measure the same increment in both arms. Only B applies it."""
    assert arm in ("A", "B")
    extra = ramp_increment(distance, path)
    return (base if arm == "A" else base + extra.sum(1) / 0.002), extra
