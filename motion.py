"""Independent finite clips in one vectorized BeyondMimic environment."""

import math
import torch
from stance import StanceDistance, loaded_velocity
from isaaclab.utils.math import quat_apply
from isaaclab.managers import ObservationTermCfg, RewardTermCfg, TerminationTermCfg
from robolab.tasks.manager_based.beyondmimic.mdp.commands import MotionCommand

from v5 import FRAMES, clip_index, support_cost, tracking, velocity_preview


class ClipCommand(MotionCommand):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        assert self.motion.time_step_total % FRAMES == 0
        self.clips = self.motion.time_step_total // FRAMES
        self.fresh = torch.zeros_like(self.time_steps, dtype=torch.bool)
        self.first_batch = True
        self.feet = [self.robot.body_names.index(side + "_ankle_roll_link") for side in ("left", "right")]
        self.points = torch.tensor(
            [[-0.05, 0.025, -0.03], [-0.05, -0.025, -0.03], [0.12, 0.03, -0.03], [0.12, -0.03, -0.03]],
            device=self.device,
        )
        self.stance = StanceDistance(self.num_envs, self.device)
        self.entry = None
        if env.cfg.rewards.foot_slide.params["mode"] in ("entry_A", "entry_B"):
            from touchdown import EntryStats

            self.entry = EntryStats(self.num_envs, self.device, self.robot.joint_names)
        self.ramp_stats = torch.zeros(2, device=self.device)
        self.v5_stats = torch.zeros(3, device=self.device, dtype=torch.long)
        self.load_stats = torch.zeros(4, device=self.device, dtype=torch.long)
        self.sample_counts = torch.zeros(self.clips, device=self.device, dtype=torch.long)
        self.ended_count = torch.zeros((), device=self.device, dtype=torch.long)
        # Only gather the tracked links once. Link zero stays the pelvis.
        assert self.cfg.body_names[0] == self.robot.body_names[0] == "pelvis"
        for field in ("_body_pos_w", "_body_quat_w", "_body_lin_vel_w", "_body_ang_vel_w"):
            tensor = getattr(self.motion, field)
            setattr(self.motion, field, tensor[:, self.body_indexes].contiguous())
        self.motion._body_indexes = slice(None)
        self.crossing = None
        term = getattr(env.cfg.rewards, "crossing", None)
        if term is not None:
            from v8 import Curriculum, spacing

            left, right = [cfg.body_names.index(s + "_ankle_roll_link") for s in ("left", "right")]
            pos = self.motion._body_pos_w
            xy = spacing(pos[:, left], pos[:, right], self.motion.root_body_quat_w)
            self.crossing = Curriculum(xy, term.params["updates"])

    def _adaptive_sampling(self, env_ids):
        # Stratify the initial reset, then replay the original gait in an extra 5% of draws.
        self.stance.reset(env_ids)
        if self.entry is not None:
            self.entry.reset(env_ids)
        n = len(env_ids)
        clips = torch.randint(self.clips, (n,), device=self.device)
        initial = self.first_batch and n == self.num_envs
        if initial:
            clips = torch.randperm(n, device=self.device) % self.clips
            self.first_batch = False
        else:
            clips[torch.rand(n, device=self.device) < 0.05] = 0
        phase = torch.randint(FRAMES - 25, (n,), device=self.device)
        phase[torch.rand(n, device=self.device) < 0.4] = 0
        if self.crossing is not None:
            clips, phase = self.crossing.sample(clips, phase, initial)
        self.time_steps[env_ids] = clips * FRAMES + phase
        self.fresh[env_ids] = True
        self.sample_counts.scatter_add_(0, clips, torch.ones_like(clips))
        prob = self.sample_counts.float() / self.sample_counts.sum().clamp_min(1)
        self.metrics["sampling_entropy"][:] = -(prob * prob.clamp_min(1e-9).log()).sum() / math.log(
            self.clips
        )
        self.metrics["sampling_top1_prob"][:] = prob.max()
        self.metrics["sampling_top1_bin"][:] = prob.argmax() / self.clips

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


def lookahead(env):
    """Local velocity error, plus reference motion over 0.2 and 0.4 seconds."""
    m = env.command_manager.get_term("motion")
    idx = m.time_steps
    last = (idx // FRAMES + 1) * FRAMES - 1
    data = m.robot.data
    yaw = yaw_xyzw(data.body_quat_w.torch[:, 0])
    ryaw = yaw_xyzw(m.motion.root_body_quat_w[idx])
    c, s = yaw.cos(), yaw.sin()

    def rotate(xy):
        x, y = xy.unbind(-1)
        return [c * x + s * y, c * y - s * x]

    # The reference converter uses COM velocities.
    fields = rotate(m.motion.root_body_lin_vel_w[idx, :2] - data.body_com_lin_vel_w.torch[:, 0, :2])
    for horizon in (10, 20):
        k = torch.minimum(idx + horizon, last)
        fields.extend(rotate((m.motion.root_body_pos_w[k, :2] - m.motion.root_body_pos_w[idx, :2]) / 0.4))
        dyaw = yaw_xyzw(m.motion.root_body_quat_w[k]) - ryaw
        fields.extend([dyaw.sin(), 1 - dyaw.cos()])
    return torch.stack(fields, dim=1).clamp(-3, 3)


def turn_preview(env):
    m = env.command_manager.get_term("motion")
    yaw = yaw_xyzw(m.robot.data.body_quat_w.torch[:, 0])
    return velocity_preview(m.motion.root_body_lin_vel_w, m.time_steps, yaw)


def tracking_v5(env):
    m = env.command_manager.get_term("motion")
    ref, data = m.motion, m.robot.data
    k = clip_index(m.time_steps, 1)
    dp = ref.root_body_pos_w[k, :2] + env.scene.env_origins[:, :2] - data.body_pos_w.torch[:, 0, :2]
    dv = ref.root_body_lin_vel_w[k, :2] - data.body_com_lin_vel_w.torch[:, 0, :2]
    dyaw = yaw_xyzw(ref.root_body_quat_w[k]) - yaw_xyzw(data.body_quat_w.torch[:, 0])
    reward, turn, finish = tracking(dp, dv, dyaw, ref.root_body_lin_vel_w, k)
    m.v5_stats[:2].add_(torch.stack(((turn > 0.25).sum(), (finish > 0).sum())))
    return reward


def track_reward(env):
    """Longer-range recovery alongside the precise near-target reward."""
    m = env.command_manager.get_term("motion")
    data = m.robot.data
    ref = m.motion
    idx = m.time_steps
    dp = ref.root_body_pos_w[idx, :2] + env.scene.env_origins[:, :2] - data.body_pos_w.torch[:, 0, :2]
    dv = ref.root_body_lin_vel_w[idx, :2] - data.body_com_lin_vel_w.torch[:, 0, :2]
    d2 = dp.square().sum(-1)
    dyaw = yaw_xyzw(ref.root_body_quat_w[idx]) - yaw_xyzw(data.body_quat_w.torch[:, 0])
    return (
        0.40 / (1 + d2 / 0.12**2)
        + 0.30 / (1 + d2 / 0.60**2)
        + 0.15 / (1 + dv.square().sum(-1) / 0.5**2)
        + 0.15 * torch.exp(-8 * (1 - dyaw.cos()))
    )


def sole_measurement(env):
    """The same eight sensor rows and sphere-bottom velocities for training and replay."""
    m = env.command_manager.get_term("motion")
    data = m.robot.data
    pos = data.body_link_pos_w.torch[:, m.feet, None, :]
    quat = data.body_quat_w.torch[:, m.feet, None, :].expand(-1, -1, 4, -1)
    points = pos + quat_apply(quat, m.points.expand(m.num_envs, 2, 4, 3))
    points[..., 2] -= 0.005
    near = points[..., 2] - env.scene.env_origins[:, None, None, 2] < 0.006
    offset = points - data.body_com_pos_w.torch[:, m.feet, None, :]
    vel = data.body_com_lin_vel_w.torch[:, m.feet, None, :] + torch.linalg.cross(
        data.body_com_ang_vel_w.torch[:, m.feet, None, :], offset, dim=-1
    )
    sensor = env.scene["contact_forces"]
    normal = sensor.data.normal_force_matrix_w.torch
    # Collision-only sphere rows, one counterpart (the flat floor).
    assert normal.shape == (m.num_envs, 8, 1, 3)
    load = normal[:, :, 0, 2].abs().reshape(m.num_envs, 2, 4)
    return m, near, vel, load, points


def foot_slide(env, mode):
    """Compare both costs on the same 50 Hz post-physics states."""
    m, near, vel, load, _ = sole_measurement(env)
    total, speed = loaded_velocity(load, vel[..., :2])
    if m.entry is not None:
        extra = m.entry.step(m.stance, total, speed, m.robot.data.joint_pos.torch)
    distance = m.stance.step(total, speed)
    m.load_stats.add_(
        torch.stack(
            (
                (total >= 20).sum(),
                (m.stance.count == 5).sum(),
                (distance > 0).sum(),
                (~torch.isfinite(load)).sum(),
            )
        )
    )
    if mode in ("v5", "A", "B", "entry_A", "entry_B"):
        cost, excess = support_cost(distance, m.stance.path)
        m.v5_stats[2].add_((excess > 0).sum())
        if getattr(m, "integral", None) is not None:
            assert mode == "entry_A"
            return m.integral.finish(total, speed, distance, excess)
        if mode in ("entry_A", "entry_B"):
            from touchdown import paired

            return paired(cost, extra, mode)
        if mode in ("A", "B"):
            from v6_cost import paired_cost

            cost, extra = paired_cost(cost, distance, m.stance.path, mode)
            m.ramp_stats.add_(torch.stack(((extra > 0).sum().float(), extra.sum())))
        return cost
    if mode == "pressure":
        # 2 mm in one 20 ms frame equals 0.1 m/s. Limit isolated impacts.
        return distance.clamp_max(0.02).sum(1) / 0.002
    assert mode == "geometry"
    speed2 = vel[..., :2].square().sum(-1)
    penalty = speed2 / (speed2 + 0.16**2)
    return (near * penalty).sum((1, 2)) / near.sum((1, 2)).clamp_min(1)


def verify_soles(env, motion):
    from isaaclab_newton.physics import NewtonManager

    sensor = env.scene["contact_forces"]
    model = NewtonManager.backend.model
    assert sensor.num_sensors == 8 and sensor.num_filter_objects == 1
    indices = list(sensor.contact_view.sensing_indices)
    assert len(indices) == 8 * env.num_envs
    # Check both side, sphere ordering and robot ownership in every world.
    for j, sid in enumerate(indices):
        side = "left" if j % 8 < 4 else "right"
        suffix = "" if j % 4 == 0 else f"_{j % 4}"
        name = model.shape_label[int(sid)]
        assert f"/env_{j // 8}/" in name and name.endswith(f"/{side}_ankle_roll_link/sphere{suffix}"), name
    xyz = model.shape_transform.numpy()[indices[:8], :3]
    torch.testing.assert_close(torch.tensor(xyz), motion.points.cpu().repeat(2, 1), atol=1e-6, rtol=0.0)
    assert sensor.filter_object_names == ["Collision"]
    return [model.shape_label[int(i)].split("/")[-1] for i in indices[:8]]


def configure(cfg, slip, v5=False, v6_arm=None, crossing_updates=None):
    cfg.scene.contact_forces.sensor_shape_prim_expr = [
        r"/World/envs/env_[0-9]+/Robot/Geometry/.*/(left|right)_ankle_roll_link/sphere(_[123])?"
    ]
    cfg.scene.contact_forces.filter_shape_prim_expr = ["/World/ground/terrain/Collision"]
    cfg.scene.contact_forces.filter_prim_paths_expr = []
    cfg.commands.motion.class_type = ClipCommand
    cfg.commands.motion.reset_on_motion_end = False
    cfg.terminations.clip_end = TerminationTermCfg(func=clip_end, time_out=False)
    cfg.observations.policy.local_track = ObservationTermCfg(func=local_track)
    cfg.observations.critic.local_track = ObservationTermCfg(func=local_track)
    cfg.observations.policy.lookahead = ObservationTermCfg(func=lookahead)
    cfg.observations.critic.lookahead = ObservationTermCfg(func=lookahead)
    if v5:
        assert slip == "pressure"
        cfg.observations.policy.turn_preview = ObservationTermCfg(func=turn_preview)
        cfg.observations.critic.turn_preview = ObservationTermCfg(func=turn_preview)
        slip = v6_arm or "v5"
    cfg.rewards.pelvis_trajectory = RewardTermCfg(func=tracking_v5 if v5 else track_reward, weight=1.0)
    cfg.rewards.foot_slide = RewardTermCfg(func=foot_slide, weight=-0.15, params={"mode": slip})
    if crossing_updates is not None:
        from v8 import crossover

        cfg.rewards.crossing = RewardTermCfg(func=crossover, weight=1.0, params={"updates": crossing_updates})
