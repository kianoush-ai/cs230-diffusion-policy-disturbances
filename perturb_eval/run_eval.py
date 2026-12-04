import torch
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

# for extracting the best checkpoint for each To value and seed combination
import os 
import glob
import re
import json
Results = "results/rollouts_seed45.jsonl"
os.makedirs("results", exist_ok=True)

# for switching from DDPM to DDIM
import dill
import hydra
from omegaconf import OmegaConf
from diffusers.schedulers.scheduling_ddim import DDIMScheduler

OmegaConf.register_new_resolver("eval", eval, replace=True)

# setting 
To_values = [1,2,4,8] #T_o
Ta_values = [1,2,4,8] #T_a  
seeds = [42, 43, 44] # 3 seeds per policy, for a total of 12 policies to evaluate

conditions = [(0, "clean"), (15, "after"), (15, "before"), (30, "after"), 
              (30, "before"), (60, "after"), (60, "before")] # (push_mag,whether push is right before replan or right after replan) 

Push_step = {"clean": -1, "after": 104, "before": 103} # step at which the push is applied, -1 means no push

N_TEST = 100
N_ENVS = 25


outputs = "data/outputs"
best_combo = []
for i in range(len(To_values)):
    folders = glob.glob(os.path.join(outputs, f"To{To_values[i]}_seed*"))
    folders = sorted(folders)
    #print(folders)
    for j in range(len(folders)):
        best_score = -1
        best_ckpt = None
        ckpt_pattern = os.path.join(folders[j], "checkpoints", "epoch=*-test_mean_score=*.ckpt")
        #print(ckpt_pattern)
        ckpt = sorted(glob.glob(ckpt_pattern))
        #print(ckpt)
        for k in range(len(ckpt)):
            search = re.search(r"test_mean_score=([0-9.]+)\.ckpt", ckpt[k])
            score = float(search.group(1))
            if score > best_score:
                best_score = score
                best_ckpt = ckpt[k]
            #print(folders[j], best_score, best_ckpt)
        best_combo.append((To_values[i], folders[j], best_ckpt, best_score))

best_combo = [entry for entry in best_combo if "seed45" in entry[1]]
print(best_combo) 


# loading the model from each of the best checkpoints and switching from DDPM to DDIM
def load_policy(ckpt_path, out_dir, device = "cuda:0", ddim_steps = 10):
    payload = torch.load(ckpt_path, pickle_module=dill)
    cfg = payload['cfg']
    cls = hydra.utils.get_class(cfg._target_) #model structure (workspace class)
    workspace = cls(cfg, output_dir=out_dir) #model with random weights (object)
    workspace.load_payload(payload, exclude_keys=None, include_keys=None) #loading weights for the selected ckpt
    policy = workspace.ema_model if cfg.training.use_ema else workspace.model
    policy.to(torch.device(device))
    policy.noise_scheduler = DDIMScheduler.from_config(policy.noise_scheduler.config)
    policy.num_inference_steps = ddim_steps
    policy.eval()
    return policy, cfg


def make_runner(cfg, Ta, push_mag, push_step, out_dir):
    runner_cfg = OmegaConf.to_container(cfg.task.env_runner, resolve=True)
    runner_cfg['_target_'] = 'perturb_eval.push_runner.PushTDisplacementRunner'
    runner_cfg.update(n_train=0, n_train_vis=0, n_test=N_TEST, n_test_vis=0, n_envs=N_ENVS,
                      test_start_seed=200000, n_action_steps = Ta, push_mag=push_mag, push_step=push_step, torch_seed=0)
    runner = hydra.utils.instantiate(runner_cfg, output_dir=out_dir)
    return runner

for To, run_dir, ckpt_path, score in best_combo:
    policy, cfg = load_policy(ckpt_path, "data/perturb_eval_temp")
    for Ta in Ta_values: #loop over action horizons 
        policy.n_action_steps = Ta
        for push_mag, timing in conditions:
            if Ta == 1 and timing == "before": continue 
            push_step = Push_step[timing]
            runner = make_runner(cfg, Ta, push_mag, push_step, "data/perturb_eval_temp")
            log_data, records = runner.run(policy)
            n_success = sum(r["success_step"] is not None for r in records)
            print("mean score:", log_data["test/mean_score"], "| clean success:", n_success, "/", len(records))
            for record in records:
                record.update({"To": To, "Ta": Ta, "push_mag": push_mag, "push_step": push_step, "timing": timing, "ckpt_path": ckpt_path})

            with open(Results, "a") as f:
                for record in records:
                    f.write(json.dumps(record) + "\n")
            runner.env.close()