# HACS documentation

The project overview and results are in the [main README](../README.md); the paper is [HACS_paper.pdf](HACS_paper.pdf).

| # | Document | What it covers |
|---|---|---|
| 01 | [Installation](01_installation.md) | the `hacs` command, machine settings, simulation environment, robot PC |
| 02 | [Checkpoints](02_checkpoints.md) | downloading and checking the simulation and real-robot weights |
| 03 | [Simulation overview](03_simulation.md) | benchmarks, scene sets, `hacs sim eval` / `reproduce`, outputs, checks |
| 04 | [Simulation: policy alone](04_sim_policy_alone.md) | the unprotected policy |
| 05 | [Simulation: PACS](05_sim_pacs.md) | the PACS baseline |
| 06 | [Simulation: HACS](06_sim_hacs.md) | HACS with cuRobo and with HERMES |
| 07 | [Real FR3: setup](07_real_setup.md) | hardware, robot PC, torque server, cameras, tracker, deployment page |
| 08 | [Real FR3: policy alone](08_real_policy_alone.md) | the policy without HACS; trial campaigns |
| 09 | [Real FR3: HACS](09_real_hacs.md) | HACS with HERMES (torque server) and with cuRobo (teleoperation) |
| 10 | [Training](10_training.md) | datasets and training of the simulation and real policies |
| 11 | [Results and logs](11_results_and_logs.md) | per-task tables, log formats, recomputing the numbers |

Also here:

- `images/`: the paper's figures used in the README;
- `tools/summarize_logs.py`: recomputes every table from `../logs/`.

## Paper paths in this submission

The paper cites paths in the project repository (`csafe/`, `tools/`, `scripts/`, `paths.env`). In `Submission/code/`
the same code sits under the `hacs` package; the paper's scripts are included as wrappers around the `hacs` command.

| Paper | Submission (`code/` unless stated) |
|---|---|
| `scripts/smoke.sh` | `scripts/smoke.sh` (= `python3 -m hacs sim smoke`) |
| `scripts/reproduce.sh {calvin,isaac} dp [methods] [kinds]`, `PLANNER=hermes` | `scripts/reproduce.sh`, same arguments (= `python3 -m hacs sim reproduce`) |
| `scripts/fetch_models.sh` | `scripts/fetch_models.sh` (= `python3 -m hacs sim fetch-models`) |
| `python tools/results_xlsx.py` | `python3 tools/results_xlsx.py` (reads `../logs/`, writes `reports/results.xlsx`) |
| `paths.env` (copy of `paths.env.example`) | `configs/config.env` (copy of `configs/config.env.example`) |
| `csafe/spec.py` | `hacs/core/spec.py` |
| `csafe/hacs.py` | `hacs/core/method.py` (`HACS`) |
| `csafe/detour.py` | `hacs/core/detour.py` |
| `csafe/curobo_arm.py`, `csafe/curobo_server.py` | `hacs/core/curobo_arm.py`, `hacs/core/curobo_server.py` |
| `csafe/hermes_arm.py`, `CSAFE_HERMES_CFG` | `hacs/core/hermes_arm.py` (`CFG`), `HACS_HERMES_CFG`; the engine is `hermes/` |
| `csafe/policies.py`, `csafe/dp.py` | `hacs/core/policies.py`, `hacs/core/dp.py` |
| `tools/evaluate.py`, `tools/fast_eval.py` | `hacs/sim/evaluate.py`, `hacs sim eval` (`--shard K/N`) |
| `tools/isaac_tasks.py` | `hacs/sim/isaac_tasks.py` |
| `tools/calvin_static_scenes.py`, `tools/isaac_scenes.py`, `tools/moving_scenes.py` | `hacs/sim/builders/` (`hacs sim scenes`) |
| `tools/pacs_shield/` | `hacs/sim/assets/*.patch` (`hacs sim build-shield`) |
| `data/dp/calvin10_mt.json`, `data/dp/isaac_pose_mt.json` | `data/sim/dp/` |
| `data/scenes/`, `data/scenes/MAIN.json` | `data/sim/scenes/` |
| `real/start.sh --mode hacs` (branch real-franka) | `python3 -m hacs real start --mode hacs` |
| `real/sm_server.sh` | `python3 -m hacs real server --real` |
| `Submission/logs/real/hacs_hermes/offline_trials/` | the same: Table V's HACS + HERMES trial runs |
| `csafe/smolvla.py`, `tools/train_smolvla.sh` | not included: the evaluated policies of this submission are the diffusion policies |
