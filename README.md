# Does Observation History Help Diffusion Policies Recover from Unexpected Disturbances?

Code for a Stanford CS230 project (Kianoush Hosseini, 2026). We train Diffusion Policies on the PushT task with different observation horizons ($T_o \in \{1,2,4,8\}$, four training seeds each), evaluate them at different action horizons ($T_a \in \{1,2,4,8\}$), and displace the T-block once in the middle of an episode (15, 30, or 60 px, right before or right after a replanning step). Each displaced rollout is paired with a clean rollout that is identical up to the push.

This code builds on the original Diffusion Policy repository by Chi et al.:
https://github.com/real-stanford/diffusion_policy (MIT license). Our files are meant to be placed inside a clone of that repository.

## Contents

```
perturb_eval/
  push_wrapper.py     # gym wrapper that displaces the block (overlap check, resampling, zeroed velocity, logging)
  push_runner.py      # PushT keypoint runner with displacements, per-chunk torch reseeding, per-rollout records
  run_eval.py         # evaluation sweep: best checkpoint per policy, all Ta / push sizes / timings, 100 starts
  analyze.py          # metrics, statistics, figure, and LaTeX tables
  test_push.py        # sanity check of the displacement wrapper
  test_runner.py      # sanity check: clean and displaced rollouts are identical before the push
configs/
  To{N}_seed{S}/overrides.yaml   # exact Hydra overrides used to train each of the 16 policies
results/
  rollouts.jsonl.gz         # 30,000 rollouts (training seeds 42, 43, 44)
  rollouts_seed45.jsonl.gz  # 10,000 rollouts (training seed 45)
  fig_comparison.pdf/.png   # main figure of the report
  tables.tex, table_clean.tex
cs230_displacement_collab.ipynb    # Colab notebook: displacement demo with the authors' pretrained checkpoint
```

## Setup

1. Clone https://github.com/real-stanford/diffusion_policy and install its environment (`robodiff`) following its README.
2. Copy the `perturb_eval/` folder into the root of that repository.
3. Download the PushT dataset as described in the Diffusion Policy README.

## Training

Each policy was trained with the low-dimensional U-Net configuration and the overrides in `configs/`. Example for $T_o = 2$, seed 42:

```bash
python train.py --config-name=train_diffusion_unet_lowdim_workspace \
  task=pusht_lowdim n_obs_steps=2 training.seed=42 training.device=cuda:0 \
  training.num_epochs=1000 training.rollout_every=100 training.checkpoint_every=100 \
  task.env_runner.n_envs=4 task.env_runner.n_test=30 \
  task.env_runner.n_train=2 task.env_runner.n_train_vis=1 \
  logging.project=cs230-dp logging.name=To2_seed42 \
  hydra.run.dir=data/outputs/To2_seed42
```

Repeat for `n_obs_steps` in {1, 2, 4, 8} and `training.seed` in {42, 43, 44, 45}.

## Evaluation

From the repository root:

```bash
python -m perturb_eval.run_eval
```

`run_eval.py` selects the best checkpoint of each run (by `test_mean_score` on seeds 100000–100029), switches to 10-step DDIM, and evaluates every $T_a$, push size, and timing on 100 initial states (seeds 200000–200099). The sweep was run in two parts: seeds 42–44 (written to `results/rollouts.jsonl`) and seed 45 (written to `results/rollouts_seed45.jsonl`, with the `seed45` filter line enabled). Adjust the `Results` path and the filter line in `run_eval.py` accordingly.

## Analysis

```bash
gunzip -k results/rollouts.jsonl.gz results/rollouts_seed45.jsonl.gz
python -m perturb_eval.analyze
```

This prints all metrics and tests and writes the figure and LaTeX tables to `results/`.

## Sanity checks

```bash
python -m perturb_eval.test_push
python -m perturb_eval.test_runner
```

## Notes

- About 80% of displaced/clean pairs are identical before the push because of run-to-run numerical nondeterminism; `analyze.py` uses only those pairs for paired metrics.
- Policies were trained for 1000 epochs (vs. 4500 in the original paper) on 90 demonstrations.
