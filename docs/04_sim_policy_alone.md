# 04 Simulation: the policy alone

The unprotected baseline (`--method native`): the diffusion policy drives the arm through the benchmark's own
controller, with no safety layer. It shows how often a policy trained without obstacles runs into one.

## What runs

[code/hacs/core/method.py](../code/hacs/core/method.py) `PolicyAlone`:

- The policy observes every 100 ms (its training spacing): static and wrist camera, robot state and the task.
- Every 200 ms it samples a plan, and the first 2 actions (0.1 s each) are executed.
- Each action goes to the benchmark's own controller at every native step of its 100 ms:
  - CALVIN: CALVIN's inverse kinematics and position control, 3 × 1/30 s;
  - Isaac Lab: Isaac Lab's relative inverse kinematics and joint motors.
- The policy is not told about the obstacle. The obstacle is in the scene, and every contact is scored.

## Run it

All tasks and sets of one benchmark, with the reported settings:

```bash
cd Submission/code
python3 -m hacs sim reproduce calvin --method native
python3 -m hacs sim reproduce isaac  --method native
```

One task and one set:

```bash
python3 -m hacs sim reproduce calvin --method native --tasks turn_on_led --sets static
# or directly:
python3 -m hacs sim eval calvin_turn_on_led --task calvin_turn_on_led --method native --policy calvin_dp \
        --seed0 scene --seconds 15 --envs 11 --out results/sim/native_test
```

A quick look (2 of the 50 scenes):

```bash
python3 -m hacs sim reproduce isaac --method native --tasks can_tray --sets static --shard 0/25 --out results/sim/quick
```

| Setting | CALVIN | Isaac Lab |
|---|---|---|
| time cap (`--seconds`) | 15 s | 20 s |
| parallel environments | 11 | 4 |
| policy | `calvin_dp` | `isaac_dp` |

## Expected results

Means over the tasks, 50 episodes per task, from `logs/sim/policy_only/`:

| Scene set | Success % | Contact or robot hits % |
|---|---|---|
| CALVIN, static | 44.7 | 99.3 |
| CALVIN, moving | 91.1 | 46.7 |
| Isaac Lab, static | 40.2 | 92.8 |
| Isaac Lab, moving | 83.5 | 72.2 |

With a static obstacle the policy follows its demonstrated motion into the obstacle in 93–99 % of episodes. Success is
counted independently of contact, so some of those episodes still finish the task by pushing past the obstacle.
Per-task numbers: `python3 docs/tools/summarize_logs.py --per-task` (from `Submission/`).
