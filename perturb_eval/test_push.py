import numpy as np
from diffusion_policy.env.pusht.pusht_keypoints_env import PushTKeypointsEnv
from perturb_eval.push_wrapper import get_coverage, is_move_valid, block_displacement

kp_kwargs = PushTKeypointsEnv.genenerate_keypoint_manager_params()

def make_env(state):
    env = PushTKeypointsEnv(reset_to_state=state, **kp_kwargs)
    env.reset()                      # repo env: reset() returns obs only
    return env

# is_move_valid: same 4 cases as in Colab (expected: True, False, False, True)
cases = [([100, 100, 256, 200, 0], (271, 200)),
         ([256, 160, 256, 200, 0], (256, 170)),
         ([400, 400, 80, 200, 0],  (20, 200)),
         ([400, 400, 80, 200, 0],  (140, 200))]
for state, cand in cases:
    env = make_env(state)
    before = env.block.position
    print(is_move_valid(env, cand), "| position unchanged:", env.block.position == before)

# block_displacement near the wall at 60 px (expected: moved 60 every time)
for s in range(3):
    env = make_env([400, 400, 80, 200, 0])
    before = env.block.position
    after = block_displacement(env, 60, np.random.default_rng(s))
    print("seed", s, "moved:", round(np.hypot(after.x - before.x, after.y - before.y), 3))

# impossible push (expected: None, position unchanged)
env = make_env([400, 400, 256, 200, 0])
before = env.block.position
print(block_displacement(env, 400, np.random.default_rng(0)), env.block.position == before)


from perturb_eval.push_wrapper import Displacement

w = Displacement(PushTKeypointsEnv(**kp_kwargs), push_mag=30, push_step=5)
w.seed(200007)
obs = w.reset()
for t in range(10):
    obs, reward, done, info = w.step(np.array([256.0, 256.0]))   # fixed action
    if t in (4, 5):
        print("after step", t + 1, "block at", w.env.block.position)
print(w.push_log)