"""Independent finite clips in one vectorized BeyondMimic environment."""

import torch
from isaaclab.managers import ObservationTermCfg, RewardTermCfg, TerminationTermCfg
from robolab.tasks.manager_based.beyondmimic.mdp.commands import MotionCommand

FRAMES = 201


class ClipCommand(MotionCommand):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        assert self.motion.time_step_total % FRAMES == 0
        self.clips = self.motion.time_step_total // FRAMES
        self.fresh = torch.zeros_like(self.time_steps, dtype=torch.bool)
        self.sample_counts = torch.zeros(self.clips, device=self.device, dtype=torch.long)
        self.ended_count = torch.zeros((), device=self.device, dtype=torch.long)
        # Only gather the tracked links once. Link zero stays the pelvis.
        assert self.cfg.body_names[0] == self.robot.body_names[0] == "pelvis"
        for field in ("_body_pos_w", "_body_quat_w", "_body_lin_vel_w", "_body_ang_vel_w"):
            tensor = getattr(self.motion, field)
            setattr(self.motion, field, tensor[:, self.body_indexes].contiguous())
        self.motion._body_indexes = slice(None)

    def _adaptive_sampling(self, env_ids):
        # Equal clip weights, independent phase. At least 26 steps remain.
        n = len(env_ids)
        clips = torch.randint(self.clips, (n,), device=self.device)
        phase = torch.randint(FRAMES - 25, (n,), device=self.device)
        phase[torch.rand(n, device=self.device) < 0.25] = 0
        self.time_steps[env_ids] = clips * FRAMES + phase
        self.fresh[env_ids] = True
        self.sample_counts.scatter_add_(0, clips, torch.ones_like(clips))
        self.metrics["sampling_entropy"].fill_(1.0)
        self.metrics["sampling_top1_prob"].fill_(1.0 / self.clips)

    def _update_command(self):
        # IsaacLab computes terminations, resets, then advances commands.
        # The terminal frame cannot advance to frame 0 of an unrelated clip.
        advance = ~self.fresh & (self.time_steps.remainder(FRAMES) < FRAMES - 1)
        self.time_steps += advance.long()
        self.fresh.zero_()
        self.refresh_body_reference()


def clip_end(env):
    motion = env.command_manager.get_term("motion")
    motion.fresh.zero_()
    ended = motion.time_steps.remainder(FRAMES) == FRAMES - 1
    motion.ended_count += ended.sum()
    return ended


def yaw_xyzw(quat):
    x, y, z, w = quat.unbind(-1)
    return torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def local_track(env):
    """Signed errors and reference velocity in the current pelvis yaw frame."""
    motion = env.command_manager.get_term("motion")
    idx = motion.time_steps
    data = motion.robot.data
    yaw = yaw_xyzw(data.body_quat_w.torch[:, 0])
    dyaw = yaw_xyzw(motion.motion.root_body_quat_w[idx]) - yaw
    c, s = yaw.cos(), yaw.sin()
    delta = (
        motion.motion.root_body_pos_w[idx, :2]
        + env.scene.env_origins[:, :2]
        - data.body_pos_w.torch[:, 0, :2]
    )
    dx, dy = delta.unbind(-1)
    vx, vy = motion.motion.root_body_lin_vel_w[idx, :2].unbind(-1)
    return torch.stack(
        (
            (c * dx + s * dy) / 0.3,
            (c * dy - s * dx) / 0.3,
            dyaw.sin(),
            1 - dyaw.cos(),
            c * vx + s * vy,
            c * vy - s * vx,
        ),
        dim=1,
    ).clamp(-3, 3)


def track_reward(env):
    x, y, _, one_minus_cos, _, _ = local_track(env).unbind(-1)
    return torch.exp(-4 * (x.square() + y.square()) - 8 * one_minus_cos)


def configure(cfg):
    cfg.commands.motion.class_type = ClipCommand
    cfg.commands.motion.reset_on_motion_end = False
    cfg.terminations.clip_end = TerminationTermCfg(func=clip_end, time_out=False)
    cfg.observations.policy.local_track = ObservationTermCfg(func=local_track)
    cfg.observations.critic.local_track = ObservationTermCfg(func=local_track)
    cfg.rewards.pelvis_trajectory = RewardTermCfg(func=track_reward, weight=0.5)
