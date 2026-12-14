# 02 Checkpoints

The weights are not in this package. They are on Hugging Face:
[huggingface.co/Ali4r3y/hacs-checkpoints](https://huggingface.co/Ali4r3y/hacs-checkpoints).

| Weights | Repository path | Lands in (code folder) | Used for |
|---|---|---|---|
| CALVIN diffusion policy (10 tasks, epoch 70) | `data/dp/calvin10_mt/20261120150944/models/model_epoch_70.pth` | `data/sim/dp/...` | all CALVIN results |
| Isaac Lab diffusion policy (8 tasks, epoch 100) | `data/dp/isaac_pose_mt/20261125005623/models/model_epoch_100.pth` | `data/sim/dp/...` | all Isaac Lab results |
| BAKU, one per real task (40k steps) | `data/baku/{cube_cups,stack,stove,microwave}/` | `data/real/baku/...` | the real FR3 trials |

The repository also holds the 280 teleoperated FR3 demonstrations of the four tasks (`data/real_demos/<task>/`), which
the real policies were trained on ([10 Training](10_training.md)).

## Simulation weights

```bash
cd Submission/code
python3 -m hacs sim fetch-models --repo Ali4r3y/hacs-checkpoints
# or, the paper's script (same command; the repo by default): scripts/fetch_models.sh
```

To make `--repo` unnecessary, set `HACS_MODELS_REPO=Ali4r3y/hacs-checkpoints` in `configs/config.env`. The command:

- downloads `data/dp/*` with the `hf` command (`pip install "huggingface_hub>=0.34"`);
- moves the files into `data/sim/dp/`;
- checks them against [code/data/sim/policies/SHA256SUMS](../code/data/sim/policies/SHA256SUMS) (about 2.3 GB).

Interrupted downloads are retried and resume where they stopped.

The evaluations find the checkpoints by name through
[code/data/sim/policies/POLICIES.json](../code/data/sim/policies/POLICIES.json): `calvin_dp` and `isaac_dp`.

## Real-robot weights

`hacs real fetch-models` copies weights with `rsync` from `HACS_MODELS_SOURCE`, any folder (or `host:/path`) laid out
like `data/real`, and checks the sha256 where the registry has one. To use the Hugging Face copy, download it first:

```bash
hf download Ali4r3y/hacs-checkpoints --include "data/baku/*" --local-dir ~/hacs-weights
```

Then, in `configs/config.env`: `HACS_MODELS_SOURCE=~/hacs-weights/data`. On the robot PC:

```bash
python3 -m hacs real fetch-models real_baku_cube_cups_40k real_baku_stack_40k real_baku_stove_40k real_baku_microwave_40k
```

A BAKU snapshot also needs its run's `.hydra/` folder two levels above it. These folders ship in this package, under
`code/data/real/baku/<run>/.hydra/`, for every BAKU run in the registry.

[code/data/real/policies/POLICIES.json](../code/data/real/policies/POLICIES.json) lists every real policy that was
tried:

- BAKU trained on all six tasks (10- or 16-step chunks, from LIBERO or from scratch);
- the per-task BAKU policies above;
- two diffusion policies (from scratch, and fine-tuned from the Isaac Lab policy).

Only the four per-task BAKU policies, the ones the reported trials used, are on Hugging Face.

## Your own weights

To evaluate a checkpoint you trained ([10 Training](10_training.md)):

- simulation: give its `.pth` path to `--policy`, or add an entry to `data/sim/policies/POLICIES.json`;
- real robot: give `baku:<path to snapshot.pt>` or `dp:<path to .pth>`, or a `POLICIES.json` name.
