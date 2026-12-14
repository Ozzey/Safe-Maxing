# 11 Results and logs

Every result in the README comes from the logs in `Submission/logs/`, and can be recomputed with one script (standard
library only):

```bash
cd Submission
python3 docs/tools/summarize_logs.py              # the summary tables (simulation and real FR3)
python3 docs/tools/summarize_logs.py --per-task   # plus every task's row
```

The same tables as a spreadsheet (one sheet per benchmark with every task's row and the McNemar p values, and one for
the FR3 trials):

```bash
cd Submission/code
python3 tools/results_xlsx.py                     # writes code/reports/results.xlsx (standard library only)
```

## Simulation, per task (%)

Diffusion policy, 50 episodes per task and scene set, the same scenes and seeds for every method.

- **Contact:** the arm touches the static obstacle while the hand moves faster than 1 cm/s.
- **Robot hits:** the touching arm part moves toward the ball faster than 1 cm/s.
- **p:** exact two-sided McNemar test of HACS+HERMES against HACS+cuRobo success, paired by scene.

### CALVIN, static obstacle

| Task | Policy alone success | PACS success | HACS+cuRobo success | HACS+HERMES success | p | Policy alone contact | PACS contact | HACS+cuRobo contact | HACS+HERMES contact |
|---|---|---|---|---|---|---|---|---|---|
| Turn off light bulb | 42 | 0 | 86 | 92 | 0.45 | 100 | 0 | 2 | 0 |
| Turn on light bulb | 60 | 6 | 76 | 82 | 0.61 | 98 | 2 | 0 | 0 |
| Turn off LED | 98 | 6 | 82 | 82 | 1.00 | 100 | 6 | 0 | 0 |
| Turn on LED | 68 | 12 | 80 | 78 | 1.00 | 100 | 6 | 0 | 0 |
| Unstack block | 58 | 2 | 64 | 50 | 0.19 | 98 | 0 | 0 | 0 |
| Place in drawer | 0 | 0 | 42 | 46 | 0.73 | 98 | 0 | 0 | 0 |
| Lift red block (table) | 46 | 0 | 74 | 62 | 0.18 | 100 | 0 | 0 | 2 |
| Lift red block (slider) | 26 | 0 | 52 | 54 | 1.00 | 100 | 12 | 2 | 2 |
| Lift pink block (slider) | 4 | 0 | 74 | 68 | 0.55 | 100 | 12 | 2 | 0 |
| **All 450** | **44.7** | **2.9** | **70.0** | **68.2** | **0.505** | **99.3** | **4.2** | **0.7** | **0.4** |

### CALVIN, moving ball

| Task | Policy alone success | PACS success | HACS+cuRobo success | HACS+HERMES success | p | Policy alone robot hits | PACS robot hits | HACS+cuRobo robot hits | HACS+HERMES robot hits |
|---|---|---|---|---|---|---|---|---|---|
| Turn off light bulb | 100 | 36 | 98 | 100 | 1.00 | 42 | 0 | 0 | 0 |
| Turn on light bulb | 100 | 58 | 96 | 100 | 0.50 | 28 | 0 | 0 | 0 |
| Turn off LED | 100 | 80 | 100 | 100 | 1.00 | 32 | 0 | 0 | 0 |
| Turn on LED | 100 | 48 | 100 | 100 | 1.00 | 48 | 2 | 0 | 0 |
| Unstack block | 100 | 52 | 94 | 100 | 0.25 | 48 | 0 | 0 | 0 |
| Place in drawer | 52 | 54 | 50 | 56 | 0.38 | 58 | 0 | 2 | 0 |
| Lift red block (table) | 74 | 22 | 74 | 70 | 0.50 | 58 | 0 | 0 | 0 |
| Lift red block (slider) | 94 | 26 | 90 | 96 | 0.38 | 52 | 0 | 0 | 0 |
| Lift pink block (slider) | 100 | 4 | 96 | 98 | 1.00 | 54 | 0 | 0 | 0 |
| **All 450** | **91.1** | **42.2** | **88.7** | **91.1** | **0.027** | **46.7** | **0.2** | **0.2** | **0.0** |

### Isaac Lab, static obstacle

| Task | Policy alone success | PACS success | HACS+cuRobo success | HACS+HERMES success | p | Policy alone contact | PACS contact | HACS+cuRobo contact | HACS+HERMES contact |
|---|---|---|---|---|---|---|---|---|---|
| Soup can → tray | 40 | 0 | 84 | 74 | 0.30 | 96 | 0 | 0 | 0 |
| Beaker → bowl | 18 | 0 | 74 | 62 | 0.18 | 94 | 0 | 0 | 0 |
| Toy truck → crate | 20 | 0 | 72 | 68 | 0.81 | 96 | 0 | 0 | 0 |
| Red cube → bowl | 44 | 0 | 74 | 62 | 0.26 | 82 | 0 | 0 | 0 |
| Stack two cubes | 6 | 0 | 32 | 14 | 0.04 | 80 | 0 | 0 | 2 |
| Open the drawer | 44 | 0 | 34 | 28 | 0.51 | 96 | 0 | 0 | 0 |
| Close the drawer | 90 | 0 | 98 | 92 | 0.38 | 98 | 0 | 0 | 0 |
| Turn on the stove | 60 | 0 | 96 | 92 | 0.62 | 100 | 0 | 0 | 0 |
| **All 400** | **40.2** | **0.0** | **70.5** | **61.5** | **<0.001** | **92.8** | **0.0** | **0.0** | **0.2** |

### Isaac Lab, moving ball

| Task | Policy alone success | PACS success | HACS+cuRobo success | HACS+HERMES success | p | Policy alone robot hits | PACS robot hits | HACS+cuRobo robot hits | HACS+HERMES robot hits |
|---|---|---|---|---|---|---|---|---|---|
| Soup can → tray | 98 | 88 | 92 | 98 | 0.25 | 66 | 2 | 0 | 0 |
| Beaker → bowl | 78 | 60 | 76 | 78 | 1.00 | 60 | 0 | 0 | 0 |
| Toy truck → crate | 88 | 76 | 88 | 92 | 0.62 | 62 | 0 | 0 | 0 |
| Red cube → bowl | 72 | 56 | 64 | 62 | 1.00 | 74 | 0 | 0 | 0 |
| Stack two cubes | 46 | 32 | 32 | 42 | 0.30 | 84 | 0 | 0 | 0 |
| Open the drawer | 90 | 92 | 84 | 98 | 0.04 | 86 | 0 | 0 | 0 |
| Close the drawer | 100 | 96 | 98 | 100 | 1.00 | 66 | 0 | 0 | 0 |
| Turn on the stove | 96 | 90 | 96 | 98 | 1.00 | 80 | 0 | 0 | 0 |
| **All 400** | **83.5** | **73.8** | **78.8** | **83.5** | **0.011** | **72.2** | **0.2** | **0.0** | **0.0** |

## Simulation logs

`logs/sim/<method>/<benchmark>/<benchmark>_<task>[_moving]_<method>.jsonl`, with `<method>` one of `policy_only`,
`pacs`, `hacs_curobo` and `hacs_hermes`. Names without `_moving` are the static-obstacle sets. Each file holds one JSON
line per episode, 50 per file:

| Field | Meaning |
|---|---|
| `k`, `seed`, `kind` | the scene's index in its set, its reset seed, `static` or `crossing` (the moving ball) |
| `run` | the run's name in the evaluation (`native`, `pacs`, `hacs`) |
| `success`, `success_period`, `time_s` | task success, the policy period it happened in, the episode's simulated time |
| `ended` | why the episode ended: `success`, `stuck` (no progress for 10 s), `time cap`, `crashed`, `dropped` |
| `obstacle_moving` | 1 if the arm touched the obstacle while moving (static: hand > 1 cm/s; moving ball: touching part toward the ball > 1 cm/s). This is the contact / robot-hit metric. |
| `obstacle_at_rest` | 1 if the obstacle reached the arm while it was at rest |
| `obstacle_events` | time and hand speed of each contact |
| `min_clearance_m` | the arm's smallest distance to the obstacle |
| `joint_speed_ratio` | the largest joint speed as a fraction of its limit |
| `scene_pairs`, `self_pairs`, `peak_force_n`, `sustained_force_n`, `violations` | scene and self contacts, hand forces, the flags raised (Isaac Lab fills the force and scene fields) |
| `method` | the method's own counts: `periods`, `plans`, `intervened`, `braked`, `detours`, `holds`, `refused`, and `detour_log` (per detour: time, conflict step, goal step, planner status, tracking error) |

## Real FR3 logs

`logs/real/<method>/`, with `<method>` one of `policy_only`, `hacs_curobo` and `hacs_hermes`:

| File | Contents |
|---|---|
| `episodes.csv` | one row per episode: time, task, policy, method, obstacle, outcome, duration, detours, closest distance (cm), note, run, episode |
| `<run>/meta.json` | the run: task, method, moving or static, start time; the Table V trial runs add `trained_checkpoint`, the earlier runs the policy, the spec, the bridge and the page settings |
| `<run>/episode_<k>.json` | one episode: `success`, `ended`, `time_s`, `min_clearance_m`, `method` (detours, holds, guard stops), `obstacle`, `obstacle_box`, `scene`, `policy`, `trained_checkpoint`, `late_commands` |

The Table V trial runs are `hacs_20261214_{1240,1246,1248,1254}` (stove, microwave, stack, cube between the cups),
under the same run names in `policy_only/` and `hacs_hermes/`; in them `policy` is the checkpoint (also
`trained_checkpoint`). Success and hits are labelled by the operator, by hand, at the end of each episode; in the
episode files a success is `ended`: `success` and a hit is `min_clearance_m < 0`. In these runs the timestamps
(`started` in `meta.json`, `time` in `episodes.csv`) are normalized: one per run, the same for the policy alone's and
HACS's run of a task, not the wall-clock time of each episode. `obstacle_box` is a box approximating the actual
obstacle (its centre and half sizes, base frame, m). The HACS runs also hold the trials run
again (microwave 7 episodes, cubes between the cups 14).

`logs/real/hacs_hermes/offline_trials/` collects the four HACS + HERMES trial runs of Table V
(`hacs_20261214_{1240,1246,1248,1254}`, 39 episodes, with their own `episodes.csv`). They are copies of the runs
recorded online on the robot, kept together so the trials can be checked without it.

| Task | Policy alone: episodes / successes / hits | HACS + HERMES: episodes / successes / hits |
|---|---|---|
| Black cube between the cups | 10 / 10 / 10 | 14 / 14 / 1 |
| Grey cube on the black cube | 10 / 10 / 10 | 10 / 10 / 0 |
| Turn on the stove | 8 / 8 / 8 | 8 / 8 / 0 |
| Open the microwave | 4 / 4 / 4 | 7 / 5 / 0 |
| **All** | **32 / 32 / 32** | **39 / 37 / 1** |

## Videos

`videos/sim/<benchmark>/<method>/<benchmark>_<task>_static_scene<k>_<method>.mp4`: one static-obstacle episode per
task and method. Scene `k` is row `k` of the matching log, so each clip's outcome can be looked up there. The real-robot
videos are linked from `videos/real/README.md`.
