# 08 Real FR3: the policy alone

The unprotected policy on the robot (`--method native`): the baseline the HACS trials are compared with. Set up the cell
first ([07 Real setup](07_real_setup.md)).

## Tasks and policies

| Task (`--task`) | Policy used in the trials (`POLICIES.json` name) |
|---|---|
| `real_pick_up_the_black_cube_and_place_it_in_between_the_cups` | `real_baku_cube_cups_40k` |
| `real_stack_the_grey_cube_on_top_of_the_black_one` | `real_baku_stack_40k` |
| `real_turn_on_the_stove` | `real_baku_stove_40k` |
| `real_open_the_microwave` | `real_baku_microwave_40k` |

These are BAKU (VQ-BeT head, 16-step chunks, static and wrist camera at 10 Hz). Each was fine-tuned for 40k steps on one
task's teleoperated demonstrations, starting from a BAKU trained on six tasks. BAKU averages overlapping chunks, as in
its own deployment, and one action goes to the arm per 100 ms step.

Two other tasks are also defined, `real_slide_the_red_cup_into_the_roll` and `real_unstack_the_grey_cube`. The
diffusion policies in the registry (`real_dp_scratch`, `real_dp_isaac_ft`) can be selected the same way.

The policy's actions are executed by the cell's teleoperation motion model: target = the hand + the action, within the
teleoperation's speed caps and workspace box. That is how the demonstrations were recorded.

## On the page

Policy alone **without** an obstacle:

```bash
cd Submission/code
python3 -m hacs real start --mode alone
```

Policy alone **with** an obstacle. The obstacle is tracked, and clearance is measured and logged, but nothing
intervenes:

```bash
python3 -m hacs real start --mode hacs --method native
```

On the page:

1. In Setup, choose the task, the policy, and method `native`, then press **Load**.
2. Place the obstacle, click it in the static view, and check the Checklist.
3. **Start** sends the arm home and runs the episode. It ends at success, the time cap (60 s), 20 s without hand
   progress, or **End**.
4. Set the outcome in the Results sheet.

## From the terminal

```bash
python3 -m hacs real eval --task real_turn_on_the_stove --policy real_baku_stove_40k --method native \
        --episodes 10 --name stove_alone
```

The robot side (`hacs real server` and `hacs real side`) must already be running. While an episode runs, type a key
and Enter:

| Key | Effect |
|---|---|
| `s` | success (ends the episode) |
| `f` | failure (ends the episode) |
| `c` | the arm touched the obstacle while moving (recorded; the episode goes on) |
| `q` | abort (unscored; ends the episode and the run) |

`--preview` runs everything with the arm held still, to check inputs and timing.

## Trial campaigns

The trials of the paper (Table V, symbolic row) are a campaign on the page (**Setup → Campaign**). For each task
the policy alone runs first. HACS with HERMES then runs trial n with the real obstacle and the objects placed as in the policy alone's
trial n (the page shows that trial's start image). Place the obstacle and click it in the static view before each trial.
How a trial ends decides whether it counts:

- Success / Failure: the operator's verdict;
- the time cap, no progress, or a robot error: counted as failed;
- Not countable: not counted, and the trial is run again.

The tables are rewritten after every episode, in `results/real/<campaign>/`: `trials.csv`, `summary.csv`,
`summary.json`, `summary.md`. To rebuild them from the episode files:

```bash
python3 -m hacs real trials-summary <campaign>
```

## Recorded results

`logs/real/policy_only/`: in the Table V trials, the policy alone succeeded in 32/32 and hit the obstacle in 32/32
(cube between cups 10, stack 10, stove 8, microwave 4). Success and hits are labelled by the operator, by hand, at the end of each episode. Recompute this with `python3 docs/tools/summarize_logs.py` from
`Submission/`.
