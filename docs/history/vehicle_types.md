# Vehicle types and articulated rigs

The port of OpenGigaflow's branch `articulated-vehicle` (8 commits on its `main`, merge base 2e24c86, newest 9a85196,
2026-12-10) into this simulator. What is true now is in `sim/README.md`, "Vehicle types and articulated rigs".

## The branch (read 2026-12-14)

Read in a worktree of the reference's repository, `~/phd-code/OpenGigaflow-articulated` (branch `articulated-vehicle`,
9a85196). It adds three things to the Python/C reference:
- Vehicle types (`env.vehicle_types`, `vehicle_randomization`): six types by weight (generic, car, van, truck, bus,
  tractor_trailer), each with size ranges including a height.
- Control limits per agent (`ControlLimits`, eight: accel, brake, lateral, steering angle, steering rate, the three
  jerks), each the type's nominal value times X(a), a = `control_limit_scale_spread`, capped at the reference's 5 / 4 /
  0.667. `move_dynamics` applies them and the jerk action scales to the agent's jerks.
- Tractor-trailer rigs: the trailer in a static slot of its own following the hitch with no slip, substeps and an
  articulation limit; trailer collisions and offroad against the tractor, fault by closing speed; the ego does not see its
  own trailer; `obs_ego_inputs: extended` adds 8 limit and 6 trailer columns; logs per type and per trailer. The
  benchmarks pin `vehicle_randomization: false`.

## The user's decisions on the plan (2026-12-14)

This repository already drew and told the braking limit, C_acc's range, the steering limit and the lateral limit
(training defaults since `k_0169_2000`'s settings). The plan asked two questions:
- Limits: merge (one set of eight per agent; the existing draws scaled by the type factor, the spread only for steering
  rate and jerks) or keep the branch's eight on top. The user: "Merge (Recommended)".
- Type table: fixed in code with weight keys, or the branch's YAML list (which the config's one-level scalar reader cannot
  hold). The user: "Fixed table, weight keys (Recommended)".
The user then asked what "f x (drawn steer_limit_rad, or 0.55)" means and how the limits differ from this repository's;
the plan gained a table of factors and a comparison with today's limits (`sim/README.md` keeps both in short). Approved,
then: "go".

## What differs from the branch

- The branch's Group A limits (brake, steering angle, lateral, accel) are not drawn by the spread here; the existing draws
  are scaled by the type factor. At first nothing was capped; asked whether the result is realistic, the assessment was
  that sizes, cornering, steering and jerks are, but heavy types' accel cap (truck up to 3.6 m/s² at C_acc 3) and
  braking (truck and bus up to 8.8, tractor 7.7) are not. The user: "please add caps" (2026-12-14): accel cap ≤ 1.5 ×
  nominal for all but generic, braking ≤ 7 (truck, bus) and 6.5 (tractor-trailer). The bus's steering factor of 1.09
  stays uncapped.
- `extended` adds 11 columns (5 limits: accel cap, steering rate, the three jerks; 6 trailer), not 14: brake, steering and
  lateral are already told behind the reward coefficients.
- Evaluations and co-simulations are not refused for a run with type weights: the types simply do not act there
  (`init_vehicle_types`), so a run's own `config_full.yaml` drives its evaluations unchanged.
- The branch's fault-scene SVG drawing is left out of the C test (it wrote into the source tree).
- Interactions only this repository has: a cleared wreck tractor (`wreck_clear_share`) takes its trailer along; the
  static list is partners, then pedestrians, then the attached trailers.

## Development (2026-12-14)

- The C simulator and the two new C tests were built with the system's gcc 13 while `tools/setup_toolchain.sh all`
  rebuilt GCC 16: the 20 earlier C tests and the 2 new ones pass. Placing the other car in the trailer-collision test
  needed two tries: on the trailer's centre it also touched the rig's tractor, across the trailer it was offroad; in line
  over the trailer's rear end both sides of the collision are checked.
- Still to do when this was written: the C++ build and the whole suite, the goldens (config, env defaults, the replay
  headers with the 11th `agent_i32` field and `ego_blocks`), the bit-identity check of a short `spc_train` with
  everything off, the speed with rigs, a short training with types on.

## The suite on soro-casko (2026-12-14)

- That PC is not the documented dev PC: Ubuntu 24.04 with g++-11 and g++-13 only, an i7-8700K (AVX2, no AVX-512), a GTX
  1080 Ti (sm_61: no gpu test runs). `build/release` was configured with `-DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-13
  -DSPC_HOST_MARCH=x86-64-v3 -DSPC_SIM_ARCH_FLAGS=-march=x86-64-v3` (cache only); `src/env/float16.cpp` gained an F16C
  fallback so it compiles without AVX-512 (the AVX-512 code is unchanged under `__AVX512F__`).
- HEAD (51eb7c3) built the same way in `experiments/scratch/baseline_head` fails 12 CPU tests on that PC (AVX-512 float16
  rows, trace CRCs, nuPlan/AlpaSim). With this change the same 12 fail (plus `test_env_trace_parity_maps128`, label slow,
  which fails at HEAD too) and nothing else, after:
  - fixes in the new tests (`test_checkpoint`'s layout also needs `row_float_count` + 11) and in two older tests that
    took the log's end to be its capacity (`test_replay_tape`, `test_eval_runner`, gpu: not run there);
  - goldens written there that do not depend on the machine: `config/*`, `sim/env_yaml_defaults.txt`, `wandb/*`
    (`tools/make_wandb_golden.py` with the system's PyYAML 6.0.1, `--check` passes), the page lists of alpasim, cosim and
    nuplan and `eval/replay_page_tiny.html` (only the viewer's template changed).
- Types off give HEAD's bits there: `test_env_trace_parity`, `_maps128`, `test_eval_trace_parity`, `test_drive_worker`,
  `test_tape_worker` and `test_env_pool` print the same failures with the same CRCs on both trees.
- `tests/golden/eval/replay_rerun.txt` is left as it was: its `agent_i32` chunk grows from 80,000 to 88,000 bytes per
  episode and the header gains `ego_blocks`, but its CRCs hold the trajectory, which differs on a CPU without AVX-512.
  It is to be written on the dev PC: `tools/regenerate_goldens.sh '^test_eval_replay$'`; the diff then should be the
  header, `replay_data` (+8,000) and `agent_i32`, nothing else.

## Renders with the released model on the CPU (2026-12-14)

The user asked for rollouts of an existing checkpoint with the new options, without `extended`, to look at the
randomization and the dynamics, on the local PC and on the CPU only ("only use the local machine for now, cpu unly
preferably"), with a model from the OpenGigaflow checkout's `weights/` folder. New for it: `src/policy/policy_host.*`
(the actor on the CPU, `tests/policy/test_policy_host.cpp`) and `spc_render_cpu` (`src/app/README.md`).
- The model: `weights/opengigaflow_v_1_0_0_seed_1000/final_model.pt` converted byte for byte
  (`experiments/scratch/vehicle_types_render/run_v1_seed1000/`, with `SOURCE.txt`; `config.yaml` without
  `env.eval_mode` and `env.max_scenarios_per_batch`).
- The CPU pass against the reference's own `Drive` module on that model and 256 rows of the env with every type on
  (`tools/compare_with_reference.py` there): largest logit difference 1.0 % of the peak, the same most probable class
  in 98.8 % of the rows, mean total variation of the class probabilities 0.3 %; PyTorch's float32 and bf16 differ as
  much (99.6 %).
- Three rollouts, 512 agents, 300 steps, seed 11, `maps/carla_128_affine_aug`, pages in
  `experiments/scratch/vehicle_types_render/{baseline_types_off,all_types,rigs_heavy}/` (logs beside them):

| | types off | all six types, spread 1.5 | generic 1, car 1, tractor 2, spread 1.5 |
|---|---|---|---|
| collision rate | 0.024 | 0.110 | 0.125 |
| offroad rate | 0.004 | 0.146 | 0.239 |
| goals reached | 0.80 | 0.36 | 0.21 |
| trailer collision / offroad rate | | 0.021 / 0.060 | 0.067 / 0.181 |
| offroad rate truck / bus / tractor | | 0.17 / 0.13 / 0.50 | tractor 0.47 |

  The type shares follow the weights (0.13 to 0.19 each; tractors 0.50 at weight 2 of 4). A policy that never saw
  trucks, buses or trailers drives them like cars: the heavy types and the trailers (off-tracking in turns) leave the
  road most, and the generic cars collide more among them (0.14 against 0.024).
