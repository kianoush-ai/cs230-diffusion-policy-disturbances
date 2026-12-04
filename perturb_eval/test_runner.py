import numpy as np
import torch
import dill
import hydra
from omegaconf import OmegaConf

OmegaConf.register_new_resolver("eval", eval, replace=True)   # config uses ${eval:...}

torch.backends.cudnn.deterministic = True    # avoid tiny GPU run-to-run differences
torch.backends.cudnn.benchmark = False

ckpt = "data/outputs/To2_seed42/checkpoints/epoch=0100-test_mean_score=0.911.ckpt"
out_dir = "data/perturb_test"

# 1. load policy (same as eval.py)
payload = torch.load(open(ckpt, 'rb'), pickle_module=dill)
cfg = payload['cfg']
cls = hydra.utils.get_class(cfg._target_)
workspace = cls(cfg, output_dir=out_dir)
workspace.load_payload(payload, exclude_keys=None, include_keys=None)
policy = workspace.ema_model if cfg.training.use_ema else workspace.model
policy.to(torch.device('cuda:0'))
policy.eval()


# 2. build a runner with the training settings, your class, and a given push
def make_runner(push_mag):
    runner_cfg = OmegaConf.to_container(cfg.task.env_runner, resolve=True)
    runner_cfg['_target_'] = 'perturb_eval.push_runner.PushTDisplacementRunner'
    runner_cfg.update(n_train=0, n_train_vis=0, n_test=4, n_test_vis=0, n_envs=2,
                      test_start_seed=200000, push_mag=push_mag, push_step=100, torch_seed=0)
    return hydra.utils.instantiate(runner_cfg, output_dir=out_dir)


# 3. run clean, then displaced, with the same diffusion noise
results = {}
for push_mag in [0, 30]:
    runner = make_runner(push_mag)
    log_data, records = runner.run(policy)
    results[push_mag] = {r['start_seed']: r for r in records}
    print(f"push_mag={push_mag}  mean score: {log_data['test/mean_score']:.3f}")


# 4. compare each start's clean and displaced rollouts
for seed in sorted(results[0]):
    clean, disp = results[0][seed], results[30][seed]
    same_before_push = np.allclose(clean['rewards'][:100], disp['rewards'][:100])
    print(seed,
          "| clean success:", clean['success_step'],
          "| displaced success:", disp['success_step'],
          "| identical before push:", same_before_push)