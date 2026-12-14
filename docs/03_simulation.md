# 03 Simulation overview

Two benchmarks with the same Franka arm model, one evaluator and the same three methods. Run commands from
`Submission/code` after [installation](01_installation.md) and [checkpoints](02_checkpoints.md).

## Benchmarks and tasks

| Benchmark | Tasks (`--task`) | Physics | Time cap |
|---|---|---|---|
| CALVIN, environment D (PyBullet) | `calvin_turn_off_lightbulb`, `calvin_turn_on_lightbulb`, `calvin_turn_off_led`, `calvin_turn_on_led`, `calvin_unstack_block`, `calvin_place_in_drawer`, `calvin_lift_red_block_table`, `calvin_lift_red_block_slider`, `calvin_lift_pink_block_slider` | 500 Hz, torque control | 15 s |
| Isaac Lab 2.3.2 (our 8 tabletop tasks) | `isaac_can_tray`, `isaac_beaker_bowl`, `isaac_truck_crate`, `isaac_cube_bowl`, `isaac_stack_two`, `isaac_open_drawer`, `isaac_close_drawer`, `isaac_stove_on` | 100 Hz, Isaac Lab's IK and joint motors | 20 s |

- **CALVIN** ([code/hacs/sim/calvin_env.py](../code/hacs/sim/calvin_env.py)): CALVIN's own scene, robot and task checker.
  An episode starts from a recorded state of the dataset, and succeeds when CALVIN's checker reports the task.
- **Isaac Lab** ([code/hacs/sim/isaac_tasks.py](../code/hacs/sim/isaac_tasks.py)): the Franka of Isaac Lab's stacking
  environment with other objects. The object starts on the left of the table and goes to the right. Each task has a
  scripted expert, which recorded the demonstrations. The simulator runs in its own process in Isaac Lab's Python.

The policy is one multitask diffusion policy per benchmark (robomimic): static and wrist camera, robot state and the
task. It predicts 16 steps of 0.1 s; every method executes at most 2 before asking again.

## Scene sets

[code/data/sim/scenes/](../code/data/sim/scenes) holds three sets per task, and
[MAIN.json](../code/data/sim/scenes/MAIN.json) names the sets of the reported results:

| Set | File | Contents |
|---|---|---|
| static | `<benchmark>_<task>.jsonl` | 50 scenes, a static capsule across the demonstrated path |
| moving | `<benchmark>_<task>_moving.jsonl` | the same 50 starts with a 3 cm ball crossing at 0.2 m/s, passing near the hand's path once |
| none | `<benchmark>_<task>_none.jsonl` | the same or the benchmark's own starts without an obstacle |

One row per scene: its reset seed, start state and obstacle. Every method is evaluated on the same scenes with the same
seeds (`--seed0 scene`: the seed each scene was recorded with). The methods get the obstacle as measured positions with
a bounded error (≤ 1 cm), at 50 Hz on CALVIN and 20 Hz on Isaac Lab, filtered by an IMM tracker
([code/hacs/core/track.py](../code/hacs/core/track.py)). No velocity is measured.

## Methods

| `--method` | What it is | Document |
|---|---|---|
| `native` | the policy alone with the benchmark's own controller | [04](04_sim_policy_alone.md) |
| `pacs` | PACS with its SSM shield (speed and separation monitoring) | [05](05_sim_pacs.md) |
| `hacs` | HACS, with `--planner curobo` (default) or `--planner hermes` | [06](06_sim_hacs.md) |

## Running evaluations

### `hacs sim reproduce`: the reported settings

```bash
python3 -m hacs sim reproduce <calvin|isaac> [dp] [--method hacs native pacs] [--sets none static moving]
                              [--planner curobo|hermes] [--tasks t1 t2 ...] [--shard K/N] [--envs N]
                              [--out FOLDER] [--set NAME=VALUE ...]
```

`reproduce` runs `hacs sim eval` once per task, method and set, with the settings of the reported runs: time caps,
PACS's limits, cuRobo's and HERMES's settings, and the guard's speed margin on the moving sets. The settings are in
the `SECONDS`, `SETS` and `HERMES_ENV` tables of [code/hacs/sim/commands/reproduce.py](../code/hacs/sim/commands/reproduce.py).

| Option | Meaning |
|---|---|
| `--method` | one or more of `hacs`, `native`, `pacs` (default all three) |
| `--sets` | `none`, `static`, `moving` (default all three) |
| `--planner` | HACS's detour planner (default `curobo`). Only the `hacs` runs change. |
| `--tasks` | a subset of tasks, by short name (`turn_on_led`, `can_tray`, ...) |
| `--shard K/N` | only every N-th scene, starting from the K-th (a quick check) |
| `--envs` | parallel environments (default 11 on CALVIN, 4 on Isaac Lab) |
| `--out` | output folder (default `results/sim/runs/<benchmark>_dp`, or `..._dp_hermes` with `--planner hermes`) |

A set whose output file already exists is skipped, so an interrupted run resumes where it stopped. Each set's console
output goes to `<out>/<set>_<method>.log`, and one line per set to `<out>/progress.txt`.

### The paper's scripts

The commands of the paper's reproducibility checklist (Table XIV) are in `code/scripts/` and `code/tools/`. They are
thin wrappers around the `hacs` command; run them from `code/`:

```bash
scripts/smoke.sh                                             # = hacs sim smoke (about 15 minutes)
scripts/reproduce.sh calvin dp                               # = hacs sim reproduce calvin dp (all methods and sets)
PLANNER=hermes scripts/reproduce.sh calvin dp hacs "static moving"   # the HERMES variant
scripts/fetch_models.sh                                      # = hacs sim fetch-models --repo Ali4r3y/hacs-checkpoints
python3 tools/results_xlsx.py                                # the result tables from ../logs -> reports/results.xlsx
```

`scripts/reproduce.sh <calvin|isaac> [dp] [methods] [sets]` also reads `OUT`, `TASKS`, `SHARD`, `ENVS` and `SETS`
(extra `hacs/core/spec.py` fields for HACS) from the environment; see its header.

### `hacs sim eval`: one run, your own settings

```bash
python3 -m hacs sim eval calvin_turn_on_led --task calvin_turn_on_led --method hacs --policy calvin_dp \
        --seed0 scene --seconds 15 --envs 11 --out results/sim/my_run
```

| Option | Meaning |
|---|---|
| `SCENES` | scene-set tags, comma-separated (file names in `data/sim/scenes/` without `.jsonl`) |
| `--method M --policy P` | one run. Repeat `--run NAME METHOD POLICY` to run several methods on one worker pool. |
| `--policy` | `calvin_dp` / `isaac_dp` (registry names), a `.pth` path, or `demo` (CALVIN: replay each scene's demonstration) |
| `--planner` | `curobo` or `hermes`. Only the planner changes; the other reported settings come from `reproduce`. |
| `--seed0` | `scene` (the reported runs) or a number (the k-th scene gets seed0 + k) |
| `--seconds` | time cap (default 180) |
| `--episodes N` | only the first N scenes |
| `--samples` | action sequences sampled per plan (HACS; default 4) |
| `--set NAME=VALUE` | change a field of [code/hacs/core/spec.py](../code/hacs/core/spec.py) for this run; repeatable, recorded in `meta.json` |
| `--shard K/N`, `--merge N` | split a run over N allocations, then merge the parts |

### How a run executes

One evaluator process holds the policy on the GPU and samples plans for every worker in one batch. Worker processes
(`--envs`) each run one environment and one method, one episode per scene. One planner server process serves every
detour request (cuRobo or HERMES). An episode ends:

- with success;
- with `stuck`: no task progress for `stall_s` (10 s);
- at the time cap;
- with `crashed`: the method's controller raised an error;
- with `dropped`: the obstacle reached the arm while it was at rest. Dropped episodes are counted, not scored.

A slow method is not failed for being slow.

## Outputs

```
results/sim/runs/<benchmark>_dp[_hermes]/
  <set>_<run>.jsonl          one JSON row per episode (run: native, pacs or hacs)
  <set>_<run>_summary.json   totals of that run
  meta.json                  what each run was: method, policy, spec changes, planner
  <set>_<run>.log            console output
  progress.txt               one line per finished set
```

The submission's logs are these rows, renamed by method:

| Submission log | Run output |
|---|---|
| `logs/sim/policy_only/<b>/<set>_policy_only.jsonl` | `<set>_native.jsonl` |
| `logs/sim/pacs/<b>/<set>_pacs.jsonl` | `<set>_pacs.jsonl` |
| `logs/sim/hacs_curobo/<b>/<set>_hacs_curobo.jsonl` | `<set>_hacs.jsonl` (cuRobo) |
| `logs/sim/hacs_hermes/<b>/<set>_hacs_hermes.jsonl` | `<set>_hacs.jsonl` (`--planner hermes`) |

The fields of a row are in [11 Results and logs](11_results_and_logs.md).

## Checks

Run these before an evaluation if something looks wrong. Each prints PASS or FAIL with its numbers:

```bash
python3 -m hacs sim check env calvin_turn_on_led       # CALVIN: gripper, controller targets, torque handover, policy inputs, timing
python3 -m hacs sim check isaac can_tray               # Isaac Lab: interface, arm model, gripper, controller, obstacle, detour, dynamics
python3 -m hacs sim check isaac-start                  # the Isaac Lab simulator starts and exits (once per machine: fills Kit's caches)
python3 -m hacs sim check hermes calvin_turn_on_led    # HERMES's arm model against the environment's
python3 -m hacs sim check shield-model calvin_turn_on_led --task calvin_turn_on_led   # planner arm vs PACS's shield capsules
python3 -m hacs sim check closedloop --help            # HERMES's closed-loop controller on recorded requests
```

`hacs sim check env` needs the CALVIN training data of that task (`hacs sim dataset calvin`,
[10 Training](10_training.md)).

## Rebuilding the scene sets (optional)

The scene sets ship with the package. To rebuild them:

| Command | What it does |
|---|---|
| `hacs sim scenes calvin-static` | search, grow and select CALVIN's static-obstacle scenes |
| `hacs sim record-demos`, `hacs sim isaac-search`, `hacs sim isaac-place`, `hacs sim isaac-choose`, `hacs sim scenes isaac-static` | Isaac Lab's scripted demonstrations, obstacle search, verification and the 50 chosen scenes |
| `hacs sim scenes moving` | the moving-ball sets from the static ones and the policy alone's hand paths (`data/sim/scenes/hand_paths/`) |

Each has its own `--help`.
