# The vehicle model: ours, nuPlan's, AlpaSim's, and a proposal

A log (`docs/history/README.md`). Written on 2026-12-13 for the user's question: "I want to look at the dynamics model
being used in OpenGigaflow. I think it is a very naive one and we could use one that has more accuracy and domain
randomization. I think some prior attempt has been done that tries to use a dynamic bicycle model in PufferDrive. [...]
Also I want to understand what dynamics models nuPlan and Alpasim use and how they differ from ours. Also I want to
understand what we currently domain randomize in the bicycle model and what not." The report is the user's Claude doc
"Vehicle dynamics: our model, nuPlan and AlpaSim" (https://claude.ai/artifact/K2wLFdk9iiKPpM1JCYsTM6). This file keeps
its measurements and where they came from, then what was built from its plan and the runs ("The five runs", below).

Scripts on `jaeger-home`: `experiments/scratch/vehicle_dynamics/` (its `README.md` has the commands; 10 s on one core).

- **The models compared are the originals' arithmetic.** Numpy copies against the code itself: AlpaSim's `VehicleModel`
  (b52dbf2) equal to 1.4e-14 in every state over 800 random steps, nuPlan's `KinematicBicycleModel` (devkit e924167) to
  2.1e-14, our `move_dynamics` (a0e8d4b) to 0.1 mm forwards. AlpaSim's class, fed the commands of the four traces in
  `tests/golden/alpasim_route`, ends 0.01 to 0.46 m from the recorded drives after 53 to 391 m.
- **What differs.** Ours turns about the box centre, has no lag and no understeer. nuPlan turns about the rear axle
  (1.461 m behind the centre) with low passes of 0.2 s (acceleration) and 0.05 s (steering), stepped by Euler, so a
  command moves the car one step of 0.1 s later. AlpaSim has linear tyres and lags of 0.1 s; its understeer is K =
  0.00348 rad per m/s² (1.96 degrees per g), so it turns 0.891, 0.672 and 0.476 of ours at 10, 20 and 30 m/s. CARLA's
  steering gains in `src/cosim/cosim_pedals.cpp` are worth 1.04, 0.56 and 0.40 degrees per g at these speeds
  (`mkz_2020`).
- **The same commands into our car and AlpaSim's**, distance of the box centres after 3 s, 95th percentile, the parts
  added one after the other (the recorded commands from 540 starting points; human turns: 6,073 windows of nuPlan mini):

  | | ours | + rear axle | + understeer | + both lags |
  |---|---|---|---|---|
  | recorded, 1 to 7 m/s | 1.18 m | 0.45 | 0.42 | 0.25 |
  | recorded, 18 to 38 m/s | 1.31 m | 1.41 | 0.40 | 0.10 |
  | human turns, 1 to 5 m/s | 1.26 m | 0.61 | 0.62 | 0.30 |
  | human turns, 5 to 10 m/s | 0.85 m | 0.95 | 0.65 | 0.21 |
  | human turns, 10 to 16 m/s | 0.39 m | 0.61 | 0.55 | 0.14 |

  The rear axle alone makes it worse above 5 m/s: there the two errors partly cancel. With commands held for 0.3 s and
  one 0.3 s step of the extended model (lags solved exactly): 0.26 m in town and 0.10 m on the highway, ours 1.10 and
  1.20 m. Open loop: a policy corrects what it sees.
- **nuPlan's plant, the same human turns,** with our planner's inverted filters: 1.19 m, with the rear axle 0.50 m.
- **A tight turn by geometry.** Box centre on a 6 m radius, nuPlan's car (5.18 x 2.30 m): the rear-axle car points 14
  degrees further out, passes 0.18 m further inside and reaches 0.46 m further outside: 3.39 m of road against 2.75 m.
- **The real car.** nuPlan mini's 64 logs (7.2 h at 100 Hz, smoothed over 0.5 s): the point without sideways speed is
  -0.07 to +0.10 m from the rear axle below 10 m/s; above, too few turns to tell. Sideways acceleration while moving:
  99.9 % below 2.8 m/s², none above 4. Tyre slip at the rear axle cannot be separated from the noise at these speeds.
- **Cost per car and step of 0.3 s** (one idle core, 9950X): `move_dynamics` 35 ns, the three additions 24 ns more,
  AlpaSim's dynamic bicycle at its 10 ms steps 430 ns. A whole agent step is 2.2 µs (`docs/speed.md` section 6.1).
- **What PufferDrive has.** On the training car: PR 478 (Victor Bares, branch `vb/slip_angle`, opened 2026-06-04, merged
  06-17 as e7c228f1) put the slip angle into `move_dynamics`, so that the car turned about its rear axle (0.5 x wheelbase
  behind the centre), and narrowed the widest training car from 3.0 to 2.7 m to keep the off-road rates of models without
  it. PR 499 (c00b4c8c, 06-29) took it out, no reason given. The model stayed kinematic. Branch `SHIFT` has the same as
  `env.jerk_rear_axle_slip` (aa21a3b4): tracking of 303 nuPlan logs 12.3 to 5.1 cm (95th percentile), one self-play run
  of 100 B with it and none without. PR 419 (2026-05, never merged, branch `gsp_v0`, e0ace3f7) caps acceleration,
  steering and yaw acceleration of the delta action model; PR 561 (e724ca62, 2026-08-07, never merged) adds noise to
  jerk, speed and heading. With tyres: only the skid mode of the steering-wheel demo (branch `aditya/wheel_demo`,
  c78c1b57, `GRIP_MODE_SKID`), for the human's car alone.
  The fork casko97/PufferDrive (branch `domain-randomization`, 2026-11-09, `domain_randomization.md`) draws one of five
  vehicle classes per episode, each with its wheelbase and rear overhang, and integrates the jerk model at the rear axle:
  that lies 0.30 to 0.34 of the length behind the centre (small car 0.318, large car 0.308, van 0.318, truck 0.339, bus
  0.30), where nuPlan's and NuRec's egos have 0.28 and CARLA's `mkz_2020` 0.26.
  *How it was searched* (the first answer named only the wheel demo; user: "I meant an ealier attempts from maybe 6 months
  ago. There might be an unmerged pull request or so"): the whole local history without regard to case (cornering,
  stiffness, inertia, friction, understeer, ...), and on GitHub all 172 pull requests of Emerge-Lab/PufferDrive that were
  never merged (August 2025 to November 2026): the code of 167, the titles and commits of the five that are too large to
  download. No other tyre model, and PR 478 is the one change of the bicycle from June 2026. Of 23 forks the names of
  the first 20 branches each: only casko97's has its own work on the vehicle.
- **Randomized today:** C_throttle, C_steer, C_acc, C_vel, the box and, as an option, the braking limit, all shown to the
  policy; hidden only the pose noise. Never varied: turning point, understeer, lag, delay, grip, engine power, the
  lateral limit and the steering limits. Every co-simulation shows the policy its own commanded steering and
  acceleration, not the plant's.
- **Follow-up questions** (user, 2026-12-13, after reading the report: is 0.6 x length realistic, which evaluations have
  lag, what does the car turn around, should the steering and lateral limits be drawn and told, what does a tyre model
  really cost, and "CARLA leaderboard has a control loss scenario and sometimes requires evasive maneuvers no?").
  - *Wheelbase over length:* nuPlan 0.597, AlpaSim 0.547 to 0.608 (2.85 m for every ego), a real Lincoln MKZ 0.58. In
    `move_dynamics` the wheelbase only sets the tightest turn: the action is a lateral acceleration.
  - *CARLA's steering lag,* not known before: commanded steer against the real yaw rate in job 15125 (`k_0162_1000`,
    Town13, 12.3 h; `carla_steering_lag.py`): 0.05 s at 3 to 6 m/s, 0.1 s at 6 to 10, 0.15 to 0.25 s above. The fit is
    shallow (residual 0.029 against 0.032 rad/s without a lag). The pedal map's gain is right (0.96 to 1.02).
  - *The steering limit binds on Town13* (`limits_used.py`, `limit_at_end.py`, the same job): 10.2 % of the ticks in turns
    tighter than 12.5 m, 46 of 60 runs touch it, 8 of 42 failed runs were at it in their last 10 s, none of the 18
    completed ones, 1.8 % of any other 10 s. Our limit is a 4.8 m radius for CARLA's car, which can do 2.7 m; AlpaSim
    allows 3.6 m, nuPlan 1.8 m, a real Pacifica does about 4.3 m. Not shown: that a tighter limit would save those runs.
  - *The lateral cap does not bind:* 0.014 % of the moving ticks ask for more than 3.9 m/s², 99.9 % for at most 3.0.
    A dodge of 2 m takes 1.32 s with today's jerk of 4 m/s³, 1.30 s with a cap of 8 alone, 1.00 s with a jerk of 15
    alone, 0.82 s with both.
  - *ControlLoss* (CaRL's scenario_runner, `control_loss.py` and `AddNoiseToRouteEgo`): within 2 m of each of three dirt
    patches it adds +-0.055 (deviation 0.015) to our steer and +-0.03 to our throttle, every tick. That is 0.021 1/m or 3.4
    degrees of steering and up to 4.4 degrees of heading a patch. The friction is not touched.
  - *Tyre models* (`tyre_need.py`, `cost2.c`): against a car with Pacejka tyres and load transfer, a turn at 12 m/s and 4
    m/s² is off after 3 s by 0.21 m with AlpaSim's linear tyres, 0.51 m with the three additions and 0.40 m with a grip
    limit on them; at half the grip 1.06, 1.36 and 0.13 m. Written for 16 cars at a time (30 steps of 10 ms) linear tyres
    cost 17 ns and full tyres 51 ns per car and step, not the 430 ns of AlpaSim's integration written car by car: the
    report's argument from cost was wrong. A rollout is about half of an epoch (2.4 of 4.6 to 4.8 s in these runs).
  - *Test-time signals:* real yaw rate and acceleration come with every tick from nuPlan and CARLA; AlpaSim sends both
    (`submit_trajectory`'s dynamic states), our driver reads the yaw rate only.
- **The proposal, which the user took** (changed after those questions; "The five runs" below has what became of it): how a car answers is drawn and hidden, what it can do is drawn
  and told. (1) A training car that turns about its rear axle, 0.25 to 0.34 of the length behind the centre, evaluated with
  AlpaSim's correction as today. PR 478 was the same change: ask its authors why it went. (2) The largest steering angle,
  0.5 to 0.85 rad, told like the braking limit. (3) Understeer (0 to 0.006 rad per m/s²), lags (0 to 0.3 s each) and a rare
  steering offset (up to 4 degrees for half a second), hidden, with the real yaw rate and acceleration as two new inputs:
  it works if AlpaSim's score without the correction reaches the score with it. (4) Later a faster lateral jerk together
  with a higher lateral limit, then a grip limit. Against (3): arXiv 2504.02420 (a racing policy without memory turns
  cautious when every parameter is drawn widely) and arXiv 1911.12905 (randomized steering response and latency drove
  worse on a real car).

## The five runs

User, 2026-12-13, to the report's plan: "Ok implement it and execute the plan doing the 4 ablations individually and a 5th one
combining all. There is a lot of free GPUs right now you can queue many runs in parallel. Also I do not see any plan to use a tyre
model in your plan even though it is so cheap. Why?"

- **What was built:** ten keys, all off by default (`sim/README.md`, "The car's options"; `docs/decisions.md` has the readings of
  the plan that are the agent's). Three things came up on the way:
  - *The faster sideways jerk could not be a fifth lateral action:* 4 x 5 = 20 classes, and the bf16 heads' backward kernel and
    the evaluation's action kernel take 16. A wider C_steer (as C_acc's) would have given a car of 15 m/s³ no small steps: one
    action would move it by 4.5 m/s². So four swerves stand behind the reference's 12 classes, which gives 16 logits.
  - *The grip has no hidden draw:* the braking limit (5 to 11 m/s²) is drawn and told already, and is what the tyres give. A
    second, hidden grip below it would have made the told limit wrong.
  - *An understeering car hit the lateral limit too early:* the limit of 4 m/s² was the command's, so at 30 m/s and k = 0.002 the
    car could turn by 1.4 m/s² at most, less than a motorway's curve takes, and the comfort term punished the command. Both are
    the road's now (`lateral_command_limit_mps2`). Found when the finished change was read again, before any run.
  - *The grip circle would have made the evaluations' car worse than the baseline's:* nuPlan, AlpaSim and self-play tell the
    reference's 5 m/s² of braking, and a circle of 5 does not hold the reference's 5 and 4 m/s² at once. In the evaluations its
    radius is 8 m/s² at least (`GRIP_EVAL_MPS2`). A training computes the same with and without it.
- **Not built: a tyre model.** At a step of 0.3 s linear tyres are the understeer, tyres that let go are the grip circle. What is
  left is the build-up of the side force (0.05 to 0.1 s, a third of a step) and the spin, which stability control prevents.
  Written for 16 cars at a time it would cost 17 ns (linear) or 51 ns (full) per car and step of 2.2 µs.
- **The runs:** `k_0162_1000`'s settings and one group each: `k_0164_1000` the rear axle, `k_0165_1000` the steering limit,
  `k_0166_1000` understeer, lags, steering offset and the measured motion, `k_0167_1000` the lateral limit, the swerves and the
  grip circle, `k_0168_1000` all (`docs/training.md` section 4.2 has the values). 7 ranks each as the baseline, also on nodes of 8
  GPUs: another number of ranks is another batch. Scripts, patches and checks on the cluster: `experiments/scratch/car_options/`;
  tree `experiments/scratch/trees/car_options` (the clone's `e83e7bc` with `car_options.patch` and then `car_options_eval.patch`).
- **The checks:** job 15171 on `rtx-01` built the first patch without a warning, trained three epochs of every run's settings and
  of the baseline's side by side (2.8 to 3.0 M steps per second on one GPU for all six), played a short self-play evaluation and
  loaded the CARLA server with every model. Then 107 of the suite's 112 tests passed, one was skipped (`eval_python_tests`: the
  cluster's toolchain has no Python) and four failed, so nothing started behind it: the three recorded replay pages of
  `tests/cosim`, whose template had grown by 800 bytes, and two tolerances of the new test of 16 classes (a mean of 4e-9 in place
  of 0 where jerks to both sides cancel, and an entropy at logits of 512). The second patch renews the records (47 sizes, each 800
  larger), sets the tolerances to float32's and holds the circle of the item above. Job 15194, the runs' gate with it, built
  it and passed the suite (107 tests and the skipped one) without the four slow trainer tests, which had passed in 15171; job
  15195 then passed the whole suite (111 and the skipped one).
- **The jobs.** All five trainings started at 15:56 on 2026-12-13, on `rtx-00` to `rtx-04`, and ran at the baseline's speed (20 to
  23 M steps per second after eight epochs, the baseline's 21.4 M). `k_0165_1000`'s first job, 15176, died on `rtx-03` after 10
  epochs: one of the node's GPUs failed (CUDA error 999 in `cudaStreamSynchronize`), and the node's health check took it out of
  service four minutes later ("gpus=7/8", every GPU to be rebooted). It started again from scratch as job 15200 on `rtx-07`
  (`resubmit.sh`; what the dead start had written is in the run's `dead_start_15176/`). The evaluations wait behind their run:

  | Run | Training, nuPlan, self-play | longest6 v2 | Town13 | AlpaSim | AlpaSim, commands as they are |
  |---|---|---|---|---|---|
  | `k_0164_1000` | 15172 (`dev`) | 15173 | 15174 | 15175 | |
  | `k_0165_1000` | 15200 (`low`) | 15177 | 15178 | 15179 | |
  | `k_0166_1000` | 15180 (`dev`) | 15181 | 15182 | 15183 | 15184 |
  | `k_0167_1000` | 15185 (`low`) | 15186 | 15187 | 15188 | |
  | `k_0168_1000` | 15189 (`dev`) | 15190 | 15191 | 15192 | 15193 |

  CARLA tells every run 7 m/s² of braking, and those that know the limit 0.83 rad of steering and 7 m/s² of cornering.
- **What the baseline has** (`k_0162_1000`): nuPlan 0.9300 reactive and 0.9180 non-reactive, self-play 60 infractions (71,492 km
  each), AlpaSim 0.9629 with the corrected commands, longest6 v2 85.8 % and DS 67.43 (job 15126), Town13 44.0 % and NDS 10.05
  (job 15125). What to look for: the five tight right turns on AlpaSim (`k_0164_1000`), Town13 runs that end in tight turns
  (`k_0165_1000`), AlpaSim without the correction against with it, nuPlan progress and self-play kilometres per infraction as signs
  of a timid policy (`k_0166_1000`).
