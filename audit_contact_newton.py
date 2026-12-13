"""Isolated Newton CPU probe. Called by train.py before runner creation, with no PPO updates."""


import numpy as np
import torch

from audit_contact_mj import POLICIES, SCENES, SOURCE
from evaluate import INTERFACE, read, sha, write
from motion import sole_measurement
from stance import loaded_velocity

KEYS = [f"{arm}_{clip}" for arm in POLICIES for clip in SCENES]


def prepare_replay(cfg, opt, root, out, events):
    assert not torch.cuda.is_available()
    assert sha(opt.source) == SOURCE and sha(opt.teacher) == POLICIES["A"]
    assert opt.slip == "pressure"
    for event in events:
        setattr(cfg.events, event, None)
    cfg.observations.policy.enable_corruption = False
    cfg.observations.critic.enable_corruption = False
    bank = root / "data/g1_multi_v2"
    manifest = read(bank / "manifest.json")
    refs = []
    for scene in SCENES:
        file = bank / "refs" / (scene + ".npz")
        expected = next(x["ref_sha256"] for x in manifest["scenes"] if x["name"] == scene)
        assert sha(file) == expected
        with np.load(file, allow_pickle=False) as ref:
            refs.append({k: ref[k] for k in ref.files})
    pack = {}
    for k in ("fps", "quaternion_order", "joint_names", "body_names"):
        assert all(np.array_equal(r[k], refs[0][k]) for r in refs)
        pack[k] = refs[0][k]
    for k in ("joint_pos", "joint_vel", "body_pos_w", "body_quat_w", "body_lin_vel_w", "body_ang_vel_w"):
        pack[k] = np.concatenate([r[k] for r in refs], axis=0)
        assert len(pack[k]) == 603
    path = out / "probe_only.npz"
    np.savez(path, **pack)
    cfg.commands.motion.motion_file = str(path)
    print("Nominal CPU probe: three frozen references, two policies, no domain perturbations", flush=True)


def as_tensor(x):
    return torch.as_tensor(x, dtype=torch.float32).contiguous()


def snapshot(path, rows, keys=KEYS):
    arrays = {k: np.stack([x[k].detach().cpu().numpy() for x in rows]) for k in rows[0]}
    for k, array in arrays.items():
        assert np.isfinite(array).all(), k
    np.savez_compressed(path, keys=np.array(keys), **arrays)


@torch.inference_mode()
def run_replay(world, motion, opt, out, report):
    from isaaclab_newton.physics import NewtonManager

    it = read(INTERFACE)
    robot = motion.robot
    data = robot.data
    assert world.num_envs == 6 and motion.clips == 3
    assert abs(world.step_dt - 0.02) < 1e-7 and abs(world.physics_dt - 0.005) < 1e-7
    assert list(robot.joint_names) == it["act_joint_names"]
    ids = torch.arange(6, dtype=torch.int32)
    origins = world.scene.env_origins
    first = torch.tensor([0, 201, 402, 0, 201, 402], dtype=torch.long)
    actors = []
    for arm, expected in POLICIES.items():
        path = opt.contact_replay / arm / "reviews/1550/policy.pt"
        assert sha(path) == expected
        actors.append(torch.jit.load(str(path), map_location="cpu").eval())
    files = read(opt.mj_states / "verified.json")
    arrays = []
    for key in KEYS:
        assert files["rows"][key]["matched"] and files["rows"][key]["policy_sha"] == POLICIES[key[0]]
        with np.load(opt.mj_states / (key + ".npz"), allow_pickle=False) as r:
            arrays.append({k: r[k] for k in r.files})

    def stack(k):
        return as_tensor(np.stack([a[k] for a in arrays], axis=1))

    def reset_at(q, dq, root, velocity):
        pose = root[:, :7].contiguous().clone()
        pose[:, :3] += origins
        robot.write_joint_state_to_sim_index(position=q.contiguous(), velocity=dq.contiguous(), env_ids=ids)
        robot.write_root_pose_to_sim_index(root_pose=pose, env_ids=ids)
        robot.write_root_link_velocity_to_sim_index(root_velocity=velocity.contiguous(), env_ids=ids)
        world.sim.forward()

    def measure():
        _, _, velocity, loads, points = sole_measurement(world)
        total, speed = loaded_velocity(loads, velocity[..., :2])
        return dict(
            loads=loads.clone(),
            force=total.clone(),
            speed=speed.clone(),
            points=points - origins[:, None, None, :],
            velocity=velocity[..., :2].clone(),
        )

    def advance(act, n):
        world.action_manager.process_action(act.contiguous())
        for _ in range(n):
            world._sim_step_counter += 1
            world.action_manager.apply_action()
            world.scene.write_data_to_sim()
            world.sim.step(render=False)
            world.scene.update(dt=world.physics_dt)

    # One explicit physics step per call so that the probe can expose sensor timing.
    report["decimation_before"] = int(NewtonManager._decimation)
    report["step_dt"] = float(world.step_dt)
    report["physics_dt"] = float(world.physics_dt)
    report["solver"] = type(NewtonManager._solver).__name__
    report["robot_joint_order"] = list(robot.joint_names)
    report["termination_terms"] = list(world.termination_manager.active_terms)
    report["events_active"] = {str(k): list(v) for k, v in world.event_manager.active_terms.items()}
    print("Newton configuration", report, flush=True)
    solver = NewtonManager._solver
    compiled = solver.mj_model
    runtime = solver.mjw_model
    limit_settings = dict(
        names=[compiled.joint(j).name for j in range(compiled.njnt)],
        labels=[solver.model.joint_label[int(j)] for j in solver.mjc_jnt_to_newton_jnt.numpy()[0]],
        jnt_solref=runtime.jnt_solref.numpy()[0].tolist(),
        jnt_solimp=runtime.jnt_solimp.numpy()[0].tolist(),
        jnt_range=compiled.jnt_range.tolist(),
        dt=float(compiled.opt.timestep),
    )
    write(out / "constraint_settings.json", limit_settings)
    print("Captured nominal joint limit settings", flush=True)
    NewtonManager.set_decimation(1)
    assert int(NewtonManager._decimation) == 1 and int(world.cfg.decimation) == 4
    ref = motion.motion
    initial = torch.cat([ref.root_body_pos_w[first], ref.root_body_quat_w[first]], 1)
    vel0 = torch.cat([ref.root_body_lin_vel_w[first], ref.root_body_ang_vel_w[first]], 1)
    reset_at(ref.joint_pos[first], ref.joint_vel[first], initial, vel0)
    world.action_manager.reset()
    target = stack("obs")
    # Nominal closed loop. Sample immediately after each 20 ms and never auto-reset.
    # Keep the first terminal sample; ignore the rest of that environment.
    free = []
    fail = np.full(6, 201)
    held = torch.zeros(6, dtype=torch.bool)
    for k in range(201):
        motion.time_steps[:] = first + k
        motion.refresh_body_reference()
        obs = world.observation_manager.compute()["policy"]
        assert obs.shape == (6, 171)
        torch.testing.assert_close(obs[:, :58], target[k, :, :58], rtol=0, atol=0)
        if not k:
            delta = (obs - target[0]).abs()
            report["first_obs_block_errors"] = [
                float(delta[:, a:b].max()) for a, b in [(0, 58), (58, 64), (64, 122), (122, 151), (151, 171)]
            ]
            print("First observation error by block", report["first_obs_block_errors"], flush=True)
        act = torch.cat([actor(obs[i * 3 : (i + 1) * 3]) for i, actor in enumerate(actors)])
        if not k:
            report["first_action_max_error"] = float((act - stack("actions")[0]).abs().max())
        act[held] = 0
        advance(act, 4)
        sample = measure()
        sample["xy"] = data.body_link_pos_w.torch[:, 0, :2] - origins[:, :2]
        sample["ref_xy"] = ref.root_body_pos_w[first + min(k + 1, 200), :2].clone()
        sample["action"] = act.clone()
        done = world.termination_manager.compute().bool().clone()
        sample["stop_terms"] = world.termination_manager._term_dones.clone()
        fail[(done & ~held).cpu().numpy()] = k + 1
        held |= done
        sample["done"] = held.clone()
        free.append(sample)
        if k in (0, 49, 99, 149, 200):
            print("Newton closed loop", k + 1, "first stop or full length", fail, flush=True)
    snapshot(out / "native.npz", free)
    report["native_steps"] = fail.tolist()

    # Reinstall each post-physics MuJoCo state independently. Match the last
    # applied torque using the nominal PD inverse, then query one 5 ms substep.
    # The pre-step velocity is used for cross-engine load comparisons.
    q, dq, root, link_v, tau = [stack(k) for k in ("q", "dq", "root", "root_link_velocity", "tau")]
    expected_points = stack("points")
    expected_vel = stack("velocity")
    kp, kd = [as_tensor([it["motors"][n][field] for n in it["act_joint_names"]]) for field in ("kp", "kd")]
    offset, scale = as_tensor(it["action_offset"]), as_tensor(it["action_scale"])
    probes = []
    for k in range(201):
        vel = torch.cat([link_v[k], root[k, :, 10:13]], dim=1)
        reset_at(q[k], dq[k], root[k], vel)
        pre = measure()
        target_q = q[k] + (tau[k] + kd * dq[k]) / kp
        action = (target_q - offset) / scale
        pre_errors = torch.stack(
            [
                (q[k] - data.joint_pos.torch).abs().amax(dim=1),
                (dq[k] - data.joint_vel.torch).abs().amax(dim=1),
                (pre["points"] - expected_points[k]).abs().flatten(1).amax(1),
                (pre["velocity"] - expected_vel[k]).abs().flatten(1).amax(1),
            ],
            dim=1,
        )
        advance(action, 1)
        after = measure()
        if hasattr(data, "_applied_torque_ta"):
            after["applied"] = data._applied_torque_ta.torch.clone()
        _, v = loaded_velocity(after["loads"], pre["velocity"])
        probes.append(
            dict(
                force=after["force"],
                loads=after["loads"],
                speed=v,
                post_speed=after["speed"],
                state_errors=pre_errors,
                **({"applied": after["applied"]} if "applied" in after else {}),
            )
        )
        if k in (0, 49, 99, 149, 200):
            print("Newton matched inputs", k + 1, "peak pre-step differences", pre_errors.amax(0), flush=True)
    snapshot(out / "matched.npz", probes)
    report["max_state_error"] = (
        torch.stack([p["state_errors"] for p in probes]).flatten(0, 1).amax(0).tolist()
    )
    report["keys"] = KEYS
    report["cpu_contact_diagnostic"] = True
    print("Restored state errors", report["max_state_error"], flush=True)
