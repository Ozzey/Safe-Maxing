# HACS: Horizon Consistent Obstacle Avoidance for Pretrained Robot Policies

Salamah Almazrouei, Ali Abouzeid, Aditya Narendra, Quang Pham

**Paper:** [docs/HACS_paper.pdf](docs/HACS_paper.pdf) ·
**Code:** [github.com/Ozzey/Safe-Maxing](https://github.com/Ozzey/Safe-Maxing) ·
**Models:** [huggingface.co/Ali4r3y/hacs-checkpoints](https://huggingface.co/Ali4r3y/hacs-checkpoints) ·
**Project page:** [ozzey.github.io/projects/Safe-Maxxing](https://ozzey.github.io/projects/Safe-Maxxing) ·
**Real-robot videos:** [videos/real/README.md](videos/real/README.md)

Policies trained on obstacle-free demonstrations, such as diffusion policies and vision-language-action models, follow their
demonstrated motion straight into an obstacle that appears at test time. HACS is a safety layer between an
**unchanged** pretrained policy and the robot's controller. It uses the policy's own predicted action chunk twice:

1. to decide **when** to intervene: the whole arm is checked against the predicted obstacle at every step of the plan;
2. to decide **where to give control back**: the arm detours to the first collision-free step of the same plan, and the
   policy then continues from there.

There are two ways to plan the detour: a **motion planner** (cuRobo) or a **symbolic reach–avoid controller** (HERMES).
Neither needs the policy's weights or any retraining.

![Policy alone, PACS and HACS on the same static obstacle](docs/images/fig1_three_settings.png)

*Fig. 1 of the paper. With a static obstacle, (a) the policy alone collides, (b) PACS (a path-consistent safety filter)
brakes and cannot get past, (c) HACS detours and hands control back to the policy.*

## How it works

![HACS architecture](docs/images/fig2_hacs_architecture.png)

*Fig. 2 of the paper. Every 0.2 s the policy predicts a plan of 15–16 steps of 0.1 s. HACS checks the whole arm at
every step against the predicted obstacle with 1 cm clearance. If the first conflict lies within T<sub>trig</sub> = 0.75 s,
cuRobo or the symbolic controller detours to the first clear step j of the same plan; otherwise the next two actions
run. A guard checks both kinds of command every 20 ms (50 ms in Isaac Lab).*

- **Nominal trajectory prediction.** The robot's controller model is rolled out over the action chunk, which gives the
  arm configuration at each plan step.
- **Predictive collision check.** The arm and gripper are modelled as spheres. The obstacle is moved along its
  estimated velocity (an IMM filter on noisy position measurements) and grown by its position-error bound.
- **Decision.** If the plan is clear, or its first conflict is later than T<sub>trig</sub>, the policy acts. If the
  conflict comes sooner, HACS plans a detour to the earliest clear plan step that comes before the plan's first
  gripper change. If no detour exists, the arm holds for 100 ms and the next plan decides again.
- **Detour planners.** Both sit behind one interface:
  - **cuRobo** ([hacs/core/curobo_arm.py](code/hacs/core/curobo_arm.py)): GPU trajectory optimisation in joint space.
  - **HERMES** ([hacs/core/hermes_arm.py](code/hacs/core/hermes_arm.py), [hermes/](code/hermes)): certified reach–avoid
    control for products of per-joint double integrators (Fig. 3 of the paper). With a moving obstacle it runs as a
    certified closed-loop controller. With a static obstacle it is a path search without a certificate.
- **Guard.** At each obstacle update, a short look-ahead brakes the running motion along its path when it predicts a
  hit.

![HERMES decomposition](docs/images/fig3_hermes_decomposition.png)

*Fig. 3 of the paper. (a) HERMES solves one two-dimensional (position, velocity) problem per joint and composes the
seven exactly into the winning set W. (b) Joint boxes avoid the obstacle region and are chained by ports from the
braked start q<sub>s</sub> to the target block G.*

## Results

### Simulation

Diffusion policy on CALVIN (9 tasks) and Isaac Lab (8 tasks), 50 episodes per task and scene set. Every method runs on
the same scenes with the same seeds.

![Success and contact rates in simulation](docs/images/fig5_results.png)

*Fig. 5 of the paper. Success rate (top) and contact rate (static obstacle) or hit rate (moving obstacle) (bottom).*

| Scene set | Episodes | Policy alone | PACS | HACS + cuRobo | HACS + HERMES | p (HERMES vs cuRobo) |
|---|---|---|---|---|---|---|
| CALVIN, static | 450 | 44.7 / 99.3 | 2.9 / 4.2 | 70.0 / 0.7 | 68.2 / 0.4 | 0.505 |
| CALVIN, moving | 450 | 91.1 / 46.7 | 42.2 / 0.2 | 88.7 / 0.2 | 91.1 / 0.0 | 0.027 |
| Isaac Lab, static | 400 | 40.2 / 92.8 | 0.0 / 0.0 | 70.5 / 0.0 | 61.5 / 0.2 | <0.001 |
| Isaac Lab, moving | 400 | 83.5 / 72.2 | 73.8 / 0.2 | 78.8 / 0.0 | 83.5 / 0.0 | 0.011 |
| All | 1700 | 65.1 / 77.5 | 29.3 / 1.2 | 77.1 / 0.2 | 76.3 / 0.2 | 0.439 |

Each cell gives success % / contact or robot hits %.

- **Contact (static sets):** the robot touches the obstacle while the hand moves faster than 1 cm/s.
- **Robot hits (moving sets):** the touching arm part moves toward the ball faster than 1 cm/s.
- **p:** exact two-sided McNemar test of HERMES against cuRobo success, paired by scene.
- **Time caps:** 15 s on CALVIN and 20 s on Isaac Lab. PACS gets 30 s, or 45 s on CALVIN static, as its logs record.

HERMES beats cuRobo on the moving ball on both benchmarks, ties it on CALVIN static and loses on Isaac Lab static. The
shared pipeline (target selection, guard, thresholds) was tuned with cuRobo, which favours the cuRobo variant (paper,
Sec. V-B). Per-task tables are in
[docs/11_results_and_logs.md](docs/11_results_and_logs.md). Every number here can be recomputed from the logs with
`python3 docs/tools/summarize_logs.py`.

### Real Franka FR3

![Franka FR3 experiments](docs/images/fig4_fr3_experiments.png)

*Fig. 4 of the paper. The four FR3 tasks, and (e) stacking with an operator moving a bar through the arm's path.*

Table V of the paper (success rate SR and hit rate HR, %):

| Variant | Base, no obstacle: SR | Base + obstacle: SR | Base + obstacle: HR | + HACS: SR | + HACS: HR |
|---|---|---|---|---|---|
| Planner (cuRobo) | 100.0 (16/16) | 66.7 (16/24) | 100.0 (24/24) | 95.5 (21/22) | 0.0 (0/22) |
| Symbolic (HERMES) | – | 100.0 (32/32) | 100.0 (32/32) | 94.9 (37/39) | 2.6 (1/39) |

On the robot, success and hits are labelled by the operator, by hand, at the end of each episode. The HERMES row can be recomputed from
`logs/real/policy_only/` and `logs/real/hacs_hermes/` with `docs/tools/summarize_logs.py`.

## Repository layout

```
Submission/
├── README.md            this page
├── docs/                how to install and run everything, the paper, figures, a log-summary tool
├── code/                the code: the `hacs` command, HACS, HERMES, the FR3 torque server and camera bridge
│   ├── hacs/            core/ (HACS, PACS, policies, planners), sim/ (CALVIN, Isaac Lab), real/ (FR3)
│   ├── hermes/          HERMES symbolic reach–avoid control
│   ├── server/          the 1 kHz FR3 torque server (C++)
│   ├── bridge/          cameras, EdgeTAM obstacle tracking, ROS 2 bridge
│   ├── configs/         machine settings (config.env.example) and the robot cell's calibration
│   ├── data/            scene sets, policy registries and training configs (no weights)
│   ├── vendor/BAKU/     the BAKU fork used for the real policies
│   ├── scripts/         the paper's smoke.sh, reproduce.sh and fetch_models.sh (wrappers around `hacs`)
│   └── tools/           results_xlsx.py: the result tables as a spreadsheet, from the logs
├── logs/                one JSON row per episode: sim/<method>/{calvin,isaac}/ and real/<method>/ (real/hacs_hermes/offline_trials/: Table V's trial runs)
└── videos/              sim/ clips (51, static obstacle) and real/README.md (FR3 videos link)
```

## Documentation

| Document | What it covers |
|---|---|
| [01 Installation](docs/01_installation.md) | the `hacs` command, machine settings, simulation environment, robot PC |
| [02 Checkpoints](docs/02_checkpoints.md) | downloading and checking the simulation and real-robot weights |
| [03 Simulation overview](docs/03_simulation.md) | benchmarks, scene sets, `hacs sim eval` / `reproduce`, outputs, checks, smoke test |
| [04 Simulation: policy alone](docs/04_sim_policy_alone.md) | the unprotected policy |
| [05 Simulation: PACS](docs/05_sim_pacs.md) | the PACS baseline (SaRA shield build and runs) |
| [06 Simulation: HACS](docs/06_sim_hacs.md) | HACS with cuRobo and with HERMES |
| [07 Real FR3: setup](docs/07_real_setup.md) | hardware, robot PC, torque server, cameras, tracker, the deployment page |
| [08 Real FR3: policy alone](docs/08_real_policy_alone.md) | running the BAKU or diffusion policy without HACS |
| [09 Real FR3: HACS](docs/09_real_hacs.md) | HACS with HERMES (torque server) and with cuRobo (teleoperation) |
| [10 Training](docs/10_training.md) | datasets and training of the simulation and real policies |
| [11 Results and logs](docs/11_results_and_logs.md) | per-task tables, log formats, recomputing the numbers |

Quick start (simulation, after [installation](docs/01_installation.md) and [checkpoints](docs/02_checkpoints.md)):

```bash
cd Submission/code
python3 -m hacs sim smoke                                    # about 15 minutes: both benchmarks, three methods
python3 -m hacs sim reproduce calvin --planner curobo        # full CALVIN evaluation (policy alone, PACS, HACS)
python3 -m hacs sim reproduce isaac --planner hermes --method hacs --sets static moving
python3 tools/results_xlsx.py                                # the result tables from the logs (reports/results.xlsx)
```

The paper's scripts (`scripts/smoke.sh`, `scripts/reproduce.sh`, `scripts/fetch_models.sh`, `tools/results_xlsx.py`)
are in `code/` and wrap the same commands ([paper paths in this submission](docs/README.md#paper-paths-in-this-submission)).

## Videos

- `videos/sim/{calvin,isaac}/{pacs,hacs_curobo,hacs_hermes}/`: one static-obstacle clip per task and method (51 clips).
  The file name gives the task and scene index (`..._static_scene<k>_...`), the same scene for every method. One
  exception: Isaac Lab can → tray uses scene 46 for HACS + HERMES and scene 25 for the others.
- `videos/real/README.md`: a link to the 12 FR3 videos (4 tasks × policy only / HACS + cuRobo / HACS + HERMES).

## Licences and third-party code

- PACS's shield (sara-shield-pacs, GPL-3) is not included. `hacs sim build-shield` fetches it and applies the patches
  in `code/hacs/sim/assets/`.
- cuRobo, CALVIN, Isaac Lab and robomimic (PACS fork) are installed separately ([installation](docs/01_installation.md)).
- `code/vendor/BAKU` is the BAKU fork used for the real policies, with its own licence file.
