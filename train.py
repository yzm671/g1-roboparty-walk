"""G1 multi-clip PPO. Run from an isolated RoboParty environment."""

import argparse
import contextlib
import hashlib
import importlib.util
import json
import re
from pathlib import Path

import numpy as np
import torch

cli = argparse.ArgumentParser()
cli.add_argument("root", type=Path)
cli.add_argument("out", type=Path)
cli.add_argument("--source", type=Path, required=True, help="Trusted PPO checkpoint")
cli.add_argument("--teacher", type=Path, required=True, help="JIT export of the same policy")
cli.add_argument("--num-envs", type=int, default=8)
cli.add_argument("--iterations", type=int, default=4)
cli.add_argument("--seed", type=int, default=43)
cli.add_argument("--device", choices=["cpu", "cuda:0"], default="cpu")
cli.add_argument("--slip", choices=["geometry", "pressure"], default="pressure")
cli.add_argument("--sensor-layout", action="store_true")
cli.add_argument("--contact-replay", type=Path, help="Frozen V6-A run for CPU-only contact diagnosis")
cli.add_argument("--mj-states", type=Path, help="Verified output of audit_contact_mj.py")
cli.add_argument(
    "--resume-after", type=int, help="Restore optimizer and continue after this completed iteration"
)
cli.add_argument("--v5", action="store_true")
cli.add_argument("--v6-arm", choices=["A", "B"], help="Resume native V5 weights with paired stance costs")
cli.add_argument("--v6b-arm", choices=["A", "B"], help="Resume A1550 to test the first two loaded intervals")
cli.add_argument("--physics-slip", action="store_true", help="V7 integral on the A1550 configuration")
cli.add_argument("--crossing", action="store_true", help="V8 crossover curriculum from A1550")
cli.add_argument("--v14", action="store_true", help="Frozen repaired bank, A1550 reward and sampler")
cli.add_argument("--native-probe", action="store_true", help="CPU transition parity check, no PPO")
cli.add_argument("--review", action="store_true")
cli.add_argument("--bank", type=Path, help="Independent motion bank with its own manifest")
cli.add_argument("--turn-dev", type=Path, help="Frozen development references for the paired turn experiment")
cli.add_argument("--interval", type=int, default=250)
opt = cli.parse_args()
assert opt.interval >= 1
assert opt.iterations > 0 and opt.num_envs >= 4
root, out = opt.root.resolve(), opt.out.resolve()
out.mkdir(parents=True, exist_ok=False)
sha = lambda file: hashlib.sha256(file.read_bytes()).hexdigest()
bank = opt.bank.resolve() if opt.bank else root / "data/g1_multi_v2"
manifest = json.loads((bank / "manifest.json").read_text())
assert sha(Path(__file__).with_name("scenes.json")) == manifest["plan_sha256"]
motion_file = bank / "train.npz"
assert sha(motion_file) == manifest["train_sha256"]
spec = importlib.util.spec_from_file_location(
    "robolab_official_play", root / "repo/robolab/scripts/rsl_rl/play.py"
)
play = importlib.util.module_from_spec(spec)
spec.loader.exec_module(play)

from isaaclab.actuators import IdealPDActuatorCfg
from isaaclab.assets import ArticulationCfg
from isaaclab.sim import GroundPlaneCfg
from isaaclab.terrains import TerrainImporter
from robolab.assets.robots import RPO_CFG
from isaaclab_newton.sim.schemas import NewtonArticulationCfg
from motion import verify_soles, configure, local_track, lookahead, FRAMES


with np.load(motion_file, allow_pickle=False) as data:
    joints = data["joint_names"].astype(str).tolist()
    bodies = data["body_names"].astype(str).tolist()

# Unitree's G1 mimic actuator classes, identified by joint groups.
freq = 2.0 * np.pi * 10.0
motor_groups = [
    ([".*_hip_(pitch|yaw)_joint", "waist_yaw_joint"], 88.0, 32.0, 0.010177520),
    ([".*_(hip_roll|knee)_joint"], 139.0, 20.0, 0.025101925),
    ([".*_ankle_(pitch|roll)_joint", "waist_(roll|pitch)_joint"], 50.0, 37.0, 2.0 * 0.003609725),
    ([".*_(shoulder_(pitch|roll|yaw)|elbow|wrist_roll)_joint"], 25.0, 37.0, 0.003609725),
    ([".*_wrist_(pitch|yaw)_joint"], 5.0, 22.0, 0.00425),
]
actuators = {}
scales = {}
for idx, (patterns, effort, speed, armature) in enumerate(motor_groups):
    matching = [name for name in joints if any(re.fullmatch(pattern, name) for pattern in patterns)]
    assert matching and not set(scales).intersection(matching)
    stiffness = armature * freq**2
    limits = {
        "joint_effort_limit": effort,
        "joint_velocity_limit": speed,
    }
    actuator = IdealPDActuatorCfg
    limits["actuator_effort_limit"] = effort
    actuators[f"g1_motor_group_{idx}"] = actuator(
        joint_names_expr=matching,
        **limits,
        stiffness=stiffness,
        damping=4.0 * armature * freq,
        armature=armature,
    )
    scales.update({name: 0.25 * effort / stiffness for name in matching})
assert set(scales) == set(joints)

args = play._parse_args(
    [
        "--task=RPO-BeyondMimic",
        f"--num_envs={opt.num_envs}",
        f"--device={opt.device}",
        "--viz=none",
        f"--seed={opt.seed}",
        "--train_env_cfg",
        "physics=newton_mjwarp",
        f"agent.device={opt.device}",
    ]
)
cfg, agent = play.resolve_task_config(args.task, args.agent, play_mode=False)
agent.device = opt.device
agent.seed = opt.seed
agent.logger = "tensorboard"
agent.experiment_name = "g1_multi_walk"
agent.max_iterations = opt.iterations
agent.save_interval = opt.interval
agent.algorithm.learning_rate = 1.0e-4
agent.algorithm.desired_kl = 0.006
cfg.seed = agent.seed
cfg.scene.num_envs = opt.num_envs
cfg.sim.device = opt.device


class LocalFlatTerrain(TerrainImporter):
    def import_ground_plane(self, name, size=None):
        prim = f"{self.cfg.prim_path}/{name}"
        if prim in self.terrain_prim_paths:
            raise ValueError(f"Terrain already imported at {prim}")
        ground = GroundPlaneCfg(
            usd_path=str(root / "data/g1_walk_pilot/ground.usda"),
            physics_material=self.cfg.physics_material,
            size=size or self._compute_ground_plane_size(),
            color=None,
        )
        ground.func(prim, ground)
        self.terrain_prim_paths.append(prim)


cfg.scene.terrain.class_type = LocalFlatTerrain
cfg.scene.terrain.visual_material = None
cfg.scene.contact_forces.debug_vis = False
cfg.log_dir = str(out / "ppo")

asset_path = root / "data/g1_walk_pilot/unitree_ros/robots/g1_description/g1_29dof.urdf"
spawn = RPO_CFG.spawn.replace(
    asset_path=str(asset_path),
    usd_dir=str(root / "runtime/g1_contact_unitree_import_1"),
    merge_fixed_joints=False,
    articulation_props=[NewtonArticulationCfg(self_collision_enabled=True)],
)

cfg.scene.robot = ArticulationCfg(
    prim_path="{ENV_REGEX_NS}/Robot",
    spawn=spawn,
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.76),
        joint_pos={
            ".*_hip_pitch_joint": -0.312,
            ".*_knee_joint": 0.669,
            ".*_ankle_pitch_joint": -0.363,
            ".*_elbow_joint": 0.6,
            "left_shoulder_roll_joint": 0.2,
            "right_shoulder_roll_joint": -0.2,
            ".*_shoulder_pitch_joint": 0.2,
        },
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.90,
    joint_ordering=joints,
    actuators=actuators,
)
cfg.actions.joint_pos.joint_names = joints
cfg.actions.joint_pos.preserve_order = True
cfg.actions.joint_pos.scale = scales
cfg.commands.motion.motion_file = str(motion_file)
cfg.commands.motion.anchor_body_name = "torso_link"
cfg.commands.motion.body_names = [
    "pelvis",
    "torso_link",
    "left_hip_roll_link",
    "right_hip_roll_link",
    "left_knee_link",
    "right_knee_link",
    "left_ankle_roll_link",
    "right_ankle_roll_link",
    "left_shoulder_roll_link",
    "right_shoulder_roll_link",
    "left_elbow_link",
    "right_elbow_link",
    "left_wrist_yaw_link",
    "right_wrist_yaw_link",
]
assert set(cfg.commands.motion.body_names).issubset(bodies)
cfg.commands.motion.quaternion_order = "xyzw"
cfg.commands.motion.debug_vis = False
cfg.events.base_com.params["asset_cfg"].body_names = ["torso_link", "pelvis"]

event_order = (
    "randomize_rigid_body_material",
    "foot_torsional_friction",
    "randomize_joint_default_pos",
    "add_base_mass",
    "base_com",
    "scale_link_mass",
    "scale_actuator_gains",
    "scale_joint_parameters",
    "randomize_push_robot",
)

assert sha(asset_path) == manifest["urdf_sha256"]
assert not (opt.v6_arm and opt.v6b_arm)
if opt.crossing:
    assert opt.v6b_arm == "A" and not opt.physics_slip and not opt.native_probe
    assert opt.iterations >= 3 and opt.num_envs >= 65
if opt.physics_slip or opt.native_probe:
    assert opt.v6b_arm == "A"
    assert not opt.native_probe or (not opt.physics_slip and opt.device == "cpu")
native = opt.v6b_arm or opt.v6_arm
assert not native or opt.v5
if opt.v14:
    assert opt.v6b_arm == "A" and not (opt.crossing or opt.physics_slip or opt.native_probe)
    pin = json.loads(Path(__file__).with_name("v14.json").read_text())
    assert sha(bank / "manifest.json") == pin["manifest_sha256"]
    assert manifest["version"] == "v14" and manifest["train_count"] == pin["clips"]
if opt.v6b_arm:
    assert not opt.contact_replay
    profile = json.loads(Path(__file__).with_name("v6b.json").read_text())
    assert sha(opt.source) == profile["source_sha256"] and sha(opt.teacher) == profile["teacher_sha256"]
    if opt.v14:
        assert manifest["parent_train_sha256"] == profile["train_sha256"]
    assert sha(motion_file) == (pin if opt.v14 else profile)["train_sha256"] and opt.seed == profile["seed"]
assert opt.contact_replay or not opt.v5 or (
    opt.resume_after == (1550 if opt.v6b_arm else 1500 if opt.v6_arm else 1300)
    and opt.slip == "pressure"
    and (not opt.review or opt.turn_dev)
)
configure(cfg, opt.slip, v5=opt.v5, v6_arm=("entry_" + opt.v6b_arm if opt.v6b_arm else opt.v6_arm),
          crossing_updates=opt.iterations if opt.crossing else None)
cfg.observations.policy.enable_corruption = True
if opt.contact_replay:
    assert opt.v5 and opt.device == "cpu" and not opt.v6_arm and not opt.review
    assert opt.num_envs == 6 and opt.mj_states and opt.resume_after == 1550
    from audit_contact_newton import prepare_replay

    prepare_replay(cfg, opt, root, out, event_order)

import gymnasium as gym

task = "G1-Multi-Walk"
gym.register(id=task, entry_point="isaaclab.envs:ManagerBasedRLEnv", disable_env_checker=True)
args.task = task
report = dict(
    v5=opt.v5,
    v6_arm=opt.v6_arm,
    v6b_arm=opt.v6b_arm,
    teacher_sha256=sha(opt.teacher),
    slip_mode=opt.slip,
    seed=opt.seed,
    device=opt.device,
    environments=opt.num_envs,
    passed=False,
    motion_sha256=sha(motion_file),
    source_sha256=sha(opt.source),
    manifest_sha256=sha(bank / "manifest.json"),
    iterations_requested=opt.iterations,
)


def warm_start(runner, obs):
    source = torch.load(opt.source, map_location="cpu", weights_only=True)
    expected_iteration = opt.resume_after if opt.resume_after is not None else 1000
    assert source["iter"] == expected_iteration
    dims = (171, 309) if native else (167, 305)
    for name, old_dim in zip(("actor", "critic"), dims, strict=True):
        weights = source[name + "_state_dict"]
        assert weights["mlp.0.weight"].shape[1] == old_dim
        if opt.resume_after is None:
            getattr(runner.alg, name).load_state_dict(weights, strict=True)
    if opt.v5 and not native:
        from v5 import widen_from_1300

        widen_from_1300(source)
        report["zero_padded_policy_value_adam"] = True
    if opt.resume_after is not None:
        # RSL-RL saves the index of the update that just finished.
        loaded_iteration = runner.alg.load(source, load_cfg=None, strict=True)
        assert loaded_iteration
        runner.current_learning_iteration = source["iter"] + 1
        saved = source["optimizer_state_dict"]
        restored = runner.alg.optimizer.state_dict()
        assert restored["param_groups"] == saved["param_groups"]
        assert restored["state"].keys() == saved["state"].keys() and saved["state"]
        for i, group in saved["state"].items():
            assert {"step", "exp_avg", "exp_avg_sq"} <= group.keys()
            for k, v in group.items():
                torch.testing.assert_close(restored["state"][i][k].cpu(), v, atol=0, rtol=0)
                assert torch.isfinite(v).all()
        assert runner.alg.learning_rate == saved["param_groups"][0]["lr"]
        steps = {int(x["step"]) for x in restored["state"].values()}
        assert len(steps) == 1 and min(steps) > 0
        if native:
            assert steps == {31020 if opt.v6b_arm else 30020} and len(restored["state"]) == 17
            for name in ("actor", "critic"):
                params = getattr(runner.alg, name).state_dict()
                saved_model = source[name + "_state_dict"]
                assert params.keys() == saved_model.keys()
                for key, value in params.items():
                    torch.testing.assert_close(value.detach().cpu(), saved_model[key], rtol=0, atol=0)
            report.update(native_restore_checked=True, zero_padded_policy_value_adam=False)
        report.update(
            first_iteration=runner.current_learning_iteration,
            resume_learning_rate=runner.alg.learning_rate,
            optimizer_steps_before=min(steps),
            optimizer_states=len(restored["state"]),
            optimizer_restore_checked=True,
        )
    with torch.inference_mode():
        actor = runner.alg.get_policy()
        teacher = torch.jit.load(str(opt.teacher), map_location=opt.device).eval()
        expected = teacher(obs["policy"][:, : dims[0]]).cpu()
        actual = actor(obs).cpu()
        torch.testing.assert_close(actual, expected, rtol=2e-4, atol=2e-4)
        report["warm_start_max_action_error"] = float((actual - expected).abs().max())
        report["initial_action_std_mean"] = float(source["actor_state_dict"]["distribution.std_param"].mean())


def interface_check(world, obs, motion):
    assert motion.robot.body_names[0] == "pelvis" and motion.robot.joint_names == joints
    assert motion.clips == manifest["train_count"] >= 24
    assert abs(float(motion.motion.fps.item()) * world.step_dt - 1.0) < 1e-6
    assert world.action_manager.total_action_dim == 29
    policy_dim, critic_dim = (171, 309) if opt.v5 else (167, 305)
    assert obs["policy"].shape == (opt.num_envs, policy_dim) and obs["critic"].shape == (
        opt.num_envs,
        critic_dim,
    )
    if opt.v5:
        from motion import turn_preview

        preview = turn_preview(world)
        torch.testing.assert_close(obs["policy"][:, 167:], preview)
        torch.testing.assert_close(obs["critic"][:, 305:], preview)
        assert preview.abs().max() > 0
    torch.testing.assert_close(obs["policy"][:, :58], motion.command, rtol=0, atol=0)
    torch.testing.assert_close(obs["policy"][:, 151:157], local_track(world))
    torch.testing.assert_close(obs["critic"][:, 289:295], local_track(world))
    torch.testing.assert_close(obs["policy"][:, 157:167], lookahead(world))
    torch.testing.assert_close(obs["critic"][:, 295:305], lookahead(world))
    active = world.event_manager.active_terms
    assert set(event_order) == {term for phase in ("startup", "interval") for term in active.get(phase, [])}
    report.update(
        observations=policy_dim,
        critic=critic_dim,
        actions=29,
        clips=motion.clips,
        events=list(event_order),
        initial_frames=motion.time_steps[:32].tolist(),
        self_collision=True,
    )
    if opt.device == "cpu":
        # Exercise the final frame of the last clip and one ordinary transition.
        motion.time_steps[0] = FRAMES - 1
        torch.testing.assert_close(lookahead(world)[0, 2:], torch.zeros(8), atol=1e-6, rtol=0)
        if opt.v5:
            torch.testing.assert_close(turn_preview(world)[0], torch.zeros(4), atol=1e-6, rtol=0)
        report["no_preview_leak"] = True
        motion.time_steps[0] = motion.clips * FRAMES - 1
        motion.time_steps[1] = 0
        motion.refresh_body_reference()
        with torch.inference_mode():
            _, reward, done, _ = env.step(torch.zeros(opt.num_envs, 29))
            if opt.physics_slip or opt.native_probe:
                data = motion.robot.data
                np.savez(out / "transition.npz", q=data.joint_pos.torch.cpu().numpy(),
                         dq=data.joint_vel.torch.cpu().numpy(), pos=data.body_pos_w.torch.cpu().numpy(),
                         done=done.cpu().numpy(), phase=motion.time_steps.cpu().numpy())
            assert done[0] and motion.ended_count.item() >= 1
            assert not motion.stance.count[0].any() and not motion.stance.path[0].any()
            if opt.v6b_arm:
                assert not motion.entry.prev[0].any() and not motion.entry.pending[0].any()
                report["entry_reset_checked"] = True
            report["stance_reset_checked"] = True
            assert motion.time_steps[0].item() % FRAMES <= FRAMES - (6 if opt.crossing else 26)
            assert torch.isfinite(reward).all()
            report["clip_terminal_checked"] = True
            env.reset()


try:
    with play.launch_simulation(cfg, args), contextlib.ExitStack() as cleanup:
        agent = play.handle_deprecated_rsl_rl_cfg(agent, play.check_rsl_rl_version())
        raw = play.create_isaaclab_env(task, cfg, args, convert_marl_to_single_agent=False)
        cleanup.callback(lambda: play.close_env(raw))
        env = play.RslRlVecEnvWrapper(raw, clip_actions=agent.clip_actions)
        world = env.unwrapped
        motion = world.command_manager.get_term("motion")
        report["sole_sensor_names"] = verify_soles(world, motion)
        if opt.physics_slip or opt.native_probe:
            report["folded_before"] = bool(world._physics_handles_decimation)
        if opt.physics_slip:
            from physics_slip import install
            install(world, motion)
        if opt.contact_replay:
            from audit_contact_newton import run_replay

            run_replay(world, motion, opt, out, report)
            report["passed"] = True
            print("Contact replay complete", flush=True)
            raise SystemExit(0)
        interface_check(world, env.get_observations(), motion)
        if opt.native_probe:
            report["native_probe"] = True
            raise SystemExit(0)
        if opt.sensor_layout:
            assert opt.device == "cpu"
            from isaaclab_newton.physics import NewtonManager

            m = NewtonManager.backend.model
            sensor = world.scene["contact_forces"]
            snap = dict(
                names=list(sensor.sensor_names),
                shapes=[
                    [i, n, int(m.shape_body.numpy()[i]), m.shape_transform.numpy()[i].tolist()]
                    for i, n in enumerate(m.shape_label)
                    if "ground" in n.lower() or "env_0/" in n
                ],
            )
            (out / "layout.json").write_text(json.dumps(snap, indent=2))
            print("Saved contact sensor layout", flush=True)
            raise SystemExit(0)
        folder = out / "ppo"
        runner = play.create_rsl_rl_runner(env, agent, log_dir=str(folder))
        (out / "agent.json").write_text(json.dumps(runner.cfg, indent=2, default=str) + "\n")
        warm_start(runner, env.get_observations())
        if opt.crossing:
            from v8 import STEPS

            assert runner.cfg["num_steps_per_env"] == STEPS
            assert "crossing" in world.reward_manager.active_terms
            motion.crossing.steps = 0
            motion.crossing.stats.zero_()
        print("Initial checks", json.dumps(report), flush=True)
        if opt.review:
            from monitor import train_with_reviews

            review = train_with_reviews(
                runner, root, out, opt.iterations, turn_dev=opt.turn_dev, v5=opt.v5,
                entry_stats=motion.entry,
                guard_arm=("V7" if opt.physics_slip else opt.v6b_arm) if opt.device.startswith("cuda") else None,
            )
            report.update(stop_reason=review["stop"], best=review["best"])
        else:
            runner.learn(num_learning_iterations=opt.iterations, init_at_random_ep_len=False)
        checkpoint = max(folder.glob("model_*.pt"), key=lambda x: int(x.stem.split("_")[-1]))
        report["last_checkpoint"] = checkpoint.name
        if opt.resume_after is not None:
            end = int(checkpoint.stem.split("_")[-1])
            count = end - opt.resume_after
            assert 0 < count <= opt.iterations
            alg = runner.cfg["algorithm"]
            expected_steps = (
                report["optimizer_steps_before"]
                + count * alg["num_learning_epochs"] * alg["num_mini_batches"]
            )
            progress = {int(state["step"]) for state in runner.alg.optimizer.state.values()}
            assert progress == {expected_steps}, (progress, expected_steps)
            report.update(updates_completed=count, optimizer_steps_after=expected_steps)
            if opt.crossing:
                report["crossing"] = motion.crossing.report()
        if opt.review:
            checkpoint = folder / review["best"]["checkpoint"]
        runner.load(str(checkpoint), map_location=opt.device)
        inference = runner.get_inference_policy(device=opt.device)
        runner.export_policy_to_jit(path=str(folder / "exported"), filename="policy.pt")
        runner.export_policy_to_onnx(path=str(folder / "exported"), filename="policy.onnx")
        with torch.inference_mode():
            obs = env.get_observations()
            action = inference(obs)
            jit = torch.jit.load(str(folder / "exported/policy.pt"), map_location=opt.device).eval()
            torch.testing.assert_close(jit(obs["policy"][:8]), action[:8], atol=2e-4, rtol=2e-4)
            if opt.v5:
                sample = obs["policy"][:64]
                ablated = sample.clone()
                ablated[:, 167:] = 0
                delta = (jit(sample) - jit(ablated)).abs().max()
                assert torch.isfinite(delta) and delta > 1e-7
                report["preview_action_delta"] = float(delta)
                report["learned_preview_norm"] = float(
                    runner.alg.actor.state_dict()["mlp.0.weight"][:, 167:].norm()
                )
                assert report["learned_preview_norm"] > 0
            obs, reward, done, _ = env.step(action)
            for tensor in (action, obs["policy"], obs["critic"], reward):
                assert torch.isfinite(tensor).all()
        report["updated_track_weight_norm"] = float(
            runner.alg.actor.state_dict()["mlp.0.weight"][:, 157:].norm()
        )
        assert report["updated_track_weight_norm"] > 0
        if opt.device == "cpu" and opt.num_envs >= manifest["train_count"]:
            assert int(motion.sample_counts.min()) > 0
        report.update(
            checkpoint=checkpoint.name,
            reload_and_step=True,
            jit_checked=True,
            samples_per_clip=motion.sample_counts.tolist(),
            clip_end_count=int(motion.ended_count.item()),
        )
        if opt.device == "cpu":
            import onnx
            from onnx.reference import ReferenceEvaluator

            onnx_model = onnx.load(str(folder / "exported/policy.onnx"))
            onnx.checker.check_model(onnx_model)
            evaluator = ReferenceEvaluator(onnx_model)
            one = env.get_observations()["policy"][:1].cpu()
            with torch.inference_mode():
                expected = jit(one).numpy()
            actual = evaluator.run(None, {onnx_model.graph.input[0].name: one.numpy()})[0]
            np.testing.assert_allclose(actual, expected, atol=1.0e-4, rtol=1.0e-4)
            report["max_abs_onnx"] = float(np.max(np.abs(actual - expected)))
        if opt.device.startswith("cuda"):
            report["peak_torch_reserved_mib"] = torch.cuda.max_memory_reserved() / 2**20
        loads, stances, nonzero, invalid = motion.load_stats.tolist()
        report.update(
            loaded_foot_samples=loads,
            qualified_stances=stances,
            sliding_samples=nonzero,
            invalid_force_samples=invalid,
        )
        assert min(loads, stances, nonzero) > 0 and invalid == 0, report
        if opt.v5:
            turns, ends, excess = motion.v5_stats.tolist()
            report.update(turn_weight_samples=turns, finish_weight_samples=ends, excess_slip_samples=excess)
            assert min(turns, ends, excess) > 0
        if opt.v6_arm:
            samples, total = motion.ramp_stats.tolist()
            assert samples > 0 and 0 < total <= 0.01001 * samples
            report.update(ramp_samples=int(samples), ramp_total=total, ramp_applied=opt.v6_arm == "B")
        if opt.v6b_arm:
            entry = motion.entry.summary()
            assert entry["invalid"] == 0 and 0 < entry["qualified_total"] <= entry["total"] + 1e-4
            assert 0 < entry["total"] <= entry["charged_intervals"] <= 2 * entry["starts"]
            assert entry["qualified"] == stances and entry["loaded"] == loads
            report.update(entry=entry, entry_applied=opt.v6b_arm == "B")
        if opt.physics_slip:
            report["physics_slip"] = motion.integral.report()
        report["passed"] = True
        print(json.dumps(report), flush=True)
except Exception as exc:
    report["error"] = str(exc)
    raise
finally:
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
