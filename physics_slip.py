"""Integrate pressure-centre slip at Newton's native rate, in metres."""

import torch
from stance import loaded_velocity

# Training-only, same 584 physics samples from the 80-env CPU smoke.
# This factor is frozen before any GPU run. No online batch coupling.
BASE_SCALE = 12.545002549886703 / 22.587674014270306


class StepIntegral:
    def __init__(self, size, device, dt, repeat, scale=1.0):
        self.scale = scale
        assert abs(dt * repeat - 0.02) < 1.0e-8 and repeat > 1
        self.dt = dt
        self.repeat = repeat
        self.ds = torch.zeros(size, 2, device=device)
        self.last = torch.zeros_like(self.ds)
        self.stats = torch.zeros(6, device=device, dtype=torch.float64)
        self.active = False
        self.calls = self.ticks = 0

    def begin(self):
        assert not self.active
        self.active = True
        self.ds.zero_()
        self.n = 0

    def sample(self, force, speed):
        assert self.active and self.n < self.repeat
        # One right-end rectangle per physics interval. Include intermittent contacts.
        self.last.copy_(torch.where(force >= 20, speed, 0.0))
        self.ds.add_(self.last, alpha=self.dt)
        self.stats[:2].add_(
            torch.stack(((~torch.isfinite(force) | ~torch.isfinite(speed)).sum(), (force >= 20).sum()))
        )
        self.n += 1
        self.ticks += 1

    def finish(self, force, speed, distance, excess):
        assert self.active and self.n == self.repeat
        self.active = False
        self.calls += 1
        end = torch.where(force >= 20, speed, 0.0)
        # Check that the last sample actually belongs to the current transition.
        self.stats[2:].add_(
            torch.stack(
                (
                    ((end - self.last).abs() > 1e-5).sum(),
                    self.ds.sum(),
                    (self.ds - 0.02 * end).abs().sum(),
                    distance.clamp_max(0.020).sum(),
                )
            )
        )
        # Keep the qualified 50 Hz excess term, its scale and the 2 mm unit.
        # Do not discard the first 80 ms, cap the integrated distance or charge it twice.
        return (self.ds * self.scale + 0.75 * excess.clamp_max(0.010)).sum(1) / 0.002

    def report(self):
        invalid, loaded, mismatch, measured, delta, previous = self.stats.tolist()
        assert invalid == mismatch == 0 and loaded > 0 and measured > 0 and delta > 0
        assert self.ticks == self.repeat * self.calls and not self.active
        return dict(
            physics_hz=round(1 / self.dt),
            repeats=self.repeat,
            steps=self.calls,
            ticks=self.ticks,
            loaded=loaded,
            invalid=invalid,
            endpoint_mismatch=mismatch,
            integrated_m=measured,
            scale=self.scale,
            charged_base_m=measured * self.scale,
            endpoint_delta_m=delta,
            legacy_capped_m=previous,
        )


def install(world, motion):
    from motion import sole_measurement

    dt, repeat = world.physics_dt, world.cfg.decimation
    assert abs(dt - 0.005) < 1.0e-8 and repeat == 4, (dt, repeat)
    assert world.scene["contact_forces"].cfg.update_period <= dt
    meter = StepIntegral(motion.num_envs, motion.device, dt, repeat, BASE_SCALE)
    motion.integral = meter
    # Use the environment's standard explicit decimation loop. Newton otherwise
    # folds the four solver calls and exposes contacts only at the end.
    if world._physics_handles_decimation:
        world.sim.physics_manager.set_decimation(1)
        world._physics_handles_decimation = False
    advance, update = world.step, world.scene.update

    def step(*args, **kwargs):
        meter.begin()
        result = advance(*args, **kwargs)
        assert not meter.active
        return result

    def after_physics(*args, **kwargs):
        result = update(*args, **kwargs)
        if meter.active:
            assert abs(kwargs.get("dt", args[0] if args else 0) - dt) < 1.0e-8
            _, _, vel, load, _ = sole_measurement(world)
            meter.sample(*loaded_velocity(load, vel[..., :2]))
        return result

    world.scene.update = after_physics
    world.step = step
