# Table V trials (HACS + HERMES on the FR3)

The four runs of the trial campaign of Table V, copied unchanged from `../hacs_20261214_{1240,1246,1248,1254}/`:
they were recorded online on the real FR3 with real obstacles, and are collected here so that they can be checked
offline (without the robot). `episodes.csv` lists their 39 episodes; each run folder holds the run's `meta.json` and one
`episode_<k>.json` per episode. The policy-alone trials are in `../../policy_only/` (the same run names). In every
episode `policy` is the checkpoint; success and hits are labelled by the operator, by
hand, at the end of each episode. The timestamps are normalized (one per run, not each episode's wall-clock time),
and `obstacle_box` is a box approximating the actual obstacle.

Recompute Table V from them: `python3 docs/tools/summarize_logs.py` (from the Submission folder).
