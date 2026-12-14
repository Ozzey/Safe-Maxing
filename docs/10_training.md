# 10 Training the policies

HACS never trains or changes a policy. This page is only for rebuilding the evaluated policies, or for training your
own to put behind HACS. To evaluate, the downloaded checkpoints are enough ([02 Checkpoints](02_checkpoints.md)).

All policies are trained on obstacle-free demonstrations.

## Simulation: diffusion policies (robomimic, PACS's recipe)

Training runs in the simulation venv with the robomimic fork (`HACS_ROBOMIMIC_DIR`), on a GPU.

### CALVIN

```bash
cd Submission/code
python3 -m hacs sim dataset calvin     # task_D_D's language-annotated segments -> data/sim/dp/calvin_<task>.hdf5, calvin_mt.json
python3 -m hacs sim train-dp calvin    # data/sim/dp/calvin10_mt.json: 10 tasks, 100 epochs; the reported checkpoint is epoch 70
```

- Inputs: CALVIN's static camera (shrunk to 84 × 84), the gripper camera (84 × 84), `robot_obs` (15 numbers) and the
  instruction.
- Actions: CALVIN's relative end-effector actions at 10 Hz (the mean of the three 30 Hz actions in each 100 ms).

### Isaac Lab

```bash
python3 -m hacs sim record-demos can_tray beaker_bowl truck_crate cube_bowl stack_two open_drawer close_drawer stove_on
python3 -m hacs sim dataset isaac      # data/sim/isaac/demos/<task>_demos.hdf5 -> data/sim/dp/isaac_*.hdf5
python3 -m hacs sim train-dp isaac     # data/sim/dp/isaac_pose_mt.json: 8 tasks, 100 epochs of 1000 steps
```

- Demonstrations: the scripted experts record 150 episodes per task and keep the successful ones.
- Inputs: table and wrist cameras (84 × 84), the tool-point position, hand orientation and two finger joints (no arm
  joint angles), and the instruction.

The training log goes to `data/sim/dp/<name>_train.log`, and checkpoints to `data/sim/dp/<run>/<time>/models/`. To
evaluate a new checkpoint, name it in `data/sim/policies/POLICIES.json`, or give its path to `--policy`.

## Real FR3

The demonstrations are teleoperated episodes of the four tasks. 280 of them, without depth, are on Hugging Face under
`data/real_demos/` ([02 Checkpoints](02_checkpoints.md)). Each episode has two camera videos (640×480, 30 fps),
`lowdim.npz` (poses, joints, gripper, actions) and `episode.json`.

### BAKU (the policies of the reported trials)

```bash
python3 -m hacs real train-baku --demos <expert_demos folder> --libero <LIBERO-10 BAKU snapshot> --num-queries 16
```

- Runs the vendored BAKU fork ([code/vendor/BAKU](../code/vendor/BAKU), branch `franka-teleop`) in BAKU's venv.
- Starts from a LIBERO-10 BAKU (`HACS_BAKU_LIBERO`): it keeps the image encoder, transformer trunk and language
  projector, and learns the VQ-BeT heads anew.
- Trains 100k steps on the six tasks, with a snapshot every 10k.
- `--demos` (default `HACS_FRANKA_DEMOS`) holds the exported episodes. BAKU's dataset is built there if missing:
  10 Hz, both cameras resized whole.
- Extra arguments go to BAKU's `train_franka.py` as Hydra overrides.

The per-task policies of the trials (`data/real/baku/<task>/`) were then fine-tuned from the six-task, 16-step model on
one task each, for 40k steps with the action head kept. Their recipes are in each run's `.hydra/overrides.yaml`.

A run lands in `vendor/BAKU/baku/exp_local/<experiment>/`. Copy its `.hydra/` and the snapshots you want into
`data/real/baku/<name>/`, and add an entry to `data/real/policies/POLICIES.json`.

### Diffusion policy (optional)

```bash
python3 -m hacs real dataset --source <expert_demos folder>     # one robomimic hdf5 per task + data/real/dp/franka6_mt.json
python3 -m hacs real train-dp                                   # from scratch (franka6_mt.json)
python3 -m hacs real train-dp --config data/real/dp/franka6_ft_isaac.json   # fine-tuned from the Isaac Lab policy
python3 -m hacs real lang-cache                                 # the instructions' CLIP embeddings, cached for deployment
```

The dataset matches the Isaac Lab policy's format: static and wrist camera at 84 × 84, gripper pose and fingers (no
joint angles), and the teleoperation's actions at 10 Hz.
