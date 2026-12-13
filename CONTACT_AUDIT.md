# G1 contact replay at iteration 1550

This diagnostic uses the two frozen V6-A policies, the published G1 29 DoF model files already installed in the experiment, and three existing reference clips. It performs no optimization. The bank used for training is checked for provenance. The probe reads a separate set of clips and never inserts them in that bank. Keep the old holdout for regression only after inspecting it.

## Reproduction

Start in this checkout with the original isolated simulator environment active. Set `ROOT` to the project directory, `PAIR` to the completed two-arm experiment, `BANK` to the V5/V6-A training bank, and `OUT` to an empty diagnostic directory. Preserve `PAIR/A/ppo/model_1550.pt` together with its optimizer slots and the matching export. All simulation runs require CPU. Each capture creates its own new data directory.

```bash
set -eu
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 LP_NUM_THREADS=1
mkdir -p "$OUT"/{mj,hi,nw}
python -B audit_contact_mj.py "$ROOT" "$PAIR" "$OUT/mj/data"
python -B audit_contact_substeps.py "$ROOT" "$PAIR" "$OUT/mj/data" "$OUT/hi/data"
python -B train.py "$ROOT" "$OUT/nw/data" \
  --bank "$BANK" --contact-replay "$PAIR" --mj-states "$OUT/mj/data" \
  --source "$PAIR/A/ppo/model_1550.pt" --teacher "$PAIR/A/reviews/1550/policy.pt" \
  --device cpu --num-envs 6 --v5 --resume-after 1550
python -B audit_contact_limits.py "$ROOT" "$OUT/mj/data" "$OUT/nw/data" "$OUT/limits"
python -B audit_contact_dynamics.py "$ROOT" "$PAIR" "$OUT/mj/data" "$OUT/limits" "$OUT/closed"
python -B contact_metrics.py "$OUT"
python -B -m unittest test_contact_metrics
```

The replay branch in `train.py` exits before construction of the PPO runner. The 1550 flag on this path identifies the input checkpoint. An actual continuation needs a separate validated training entry point for that iteration.

## Reading the measurements

* The original evaluator requires a minimum of five consecutive 20 ms samples with summed foot-ground normal force at least 20 N per foot. Each stance integrates horizontal speed by the trapezoidal rule across loaded sample pairs. This is path length, so reversals add distance. The 2 cm limit applies to the largest single stance over both feet. Only spans that qualify count in the total.
* The MuJoCo capture checks the reference and policy digests, full 201-step results against the archived review, and four sphere loads per foot against the evaluator. It evaluates the training proxy on the identical inputs and verifies that deferred increments reconstruct its support integral. Proxy and additional cost fields are offline computations on those states.
* The 500 Hz capture uses a scratch data instance for an endpoint forward calculation. It checks all coincident samples and the unchanged original rollout. `dense_cm` keeps the original bounds and zeroes speed below 20 N. The separate high-rate segmentation requires 41 samples for the same minimum elapsed 80 ms. The phase sweep samples each fixed trajectory at 10 possible offsets, without updating the actor or changing its action timing. These diagnostics leave the acceptance rule unchanged.
* Newton uses the original environment's nominal URDF, self-collisions and contact sensor. Observation corruption and the nine random events are disabled. The two policies each run on all three clips with an explicit reference index and no automatic reset. Ignore samples beyond the first termination. Check the first observation and action errors, the sensor layout, and the termination terms in `nw/data/report.json`.
* The second Newton pass initializes each MuJoCo endpoint independently and requests the last recorded PD torque for one 5 ms physics step. Check pre-step joint positions, joint velocities, sphere positions and tangential velocities before interpreting matches. The resulting forces and a MuJoCo endpoint forward solve have different solver timing. Use the binary agreement and intersection over union to assess sensitivity. The reconstructed sequence is not a free-running Newton trial.
* The constraint diagnostic reads the actual MJWarp limit response parameters. It independently reconstructs the MuJoCo endpoint forces with a cold solver state, then repeats with only the four ankle joint limit `jnt_solref` entries copied from the runtime model. Joint angles, ranges, velocities, torques and time steps remain fixed. Compare both reconstructions against the same Newton loads. The reset error compares cold reconstruction against the archived MuJoCo forces. This test does not estimate the gait that would result from training with another solver setting.

## Files

For earlier Newton traces without a constraint dump, append `--builder-defaults` to the limit audit command to estimate the response using Newton 1.6.1 defaults and the XML model's inverse weight. This mode explicitly records `builder_defaults_xml_inertia` in the output. It is a sensitivity test and cannot confirm the effective gains of an already completed training job.

The optional paired closed-loop audit creates two disposable XML copies under `closed`, resolves the mesh directory and checks that the control reproduces each archived result exactly. The second copy changes only the four ankle limit response pairs from the fixed-state study. The policies, time steps and references stay frozen. Keep these results separate from acceptance scores.

`results/metrics.json` holds each case and its matched-contact counts where available. `results/stances.csv` and `results/dense_stances.csv` use inclusive 1-based indices at 50 and 500 Hz, respectively. `results/foot_frames.csv` contains per-foot samples at 50 Hz. Force is in newtons, speed in m/s, path in cm, and heel is the summed normal force of both rear spheres. An empty native field means the trial had ended. The initial capture can be analyzed alone. For the complete review check for all six cases with `high`, `native` and `matched` present.
