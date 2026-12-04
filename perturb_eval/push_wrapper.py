import math
import numpy as np
import gym 
from diffusion_policy.env.pusht.pusht_env import pymunk_to_shapely 

#  Calculating coverage:
def get_coverage(env):
  goal_body = env._get_goal_pose_body(env.goal_pose)
  goal_geom = pymunk_to_shapely(goal_body, env.block.shapes)
  block_geom = pymunk_to_shapely(env.block, env.block.shapes)

  intersection_area = goal_geom.intersection(block_geom).area
  goal_area = goal_geom.area
  coverage = intersection_area / goal_area
  return coverage

# Checking if T hits/overlaps other objects or move outside of the box when moved to new candidate position
# If not, the candidate position becomes the new position as part of the block_displacement function
def is_move_valid(env,new_position):
  valid_move = True
  old_position = env.block.position
  env.block.position = new_position
  env.space.reindex_shapes_for_body(env.block)
  for shape in env.block.shapes:
      is_overlap = env.space.shape_query(shape)
      for overlapped_shape in is_overlap:
          if overlapped_shape.shape.body is env.block:
             continue
          else:
             valid_move = False
      if not valid_move:
        break
  if valid_move:
    for shape in env.block.shapes:
      coordinates = shape.get_vertices()
      for c in coordinates:
        c = env.block.local_to_world(c)
        x = c.x
        y = c.y
        if (x < 7 or x > 504) or (y < 7 or y > 504):
          valid_move = False
      if not valid_move:
        break

  env.block.position = old_position
  env.space.reindex_shapes_for_body(env.block)
  return valid_move


#new position based on displacement with random angle
def block_displacement(env,push_mag,rng,max_try = 20):
  x,y = env.block.position
  valid_move = False
  for i in range(max_try):
      angle = rng.uniform(0,2*math.pi)
      x_new = x + push_mag * np.cos(angle)
      y_new = y + push_mag * np.sin(angle)
      new_position = x_new, y_new
      valid_move = is_move_valid(env,new_position)
      if valid_move:
         env.block.position = x_new, y_new
         env.block.velocity = (0, 0)
         env.block.angular_velocity = 0
         env.space.reindex_shapes_for_body(env.block)
         return env.block.position
      if valid_move:
        break
  if not valid_move:
     return None


class Displacement(gym.Wrapper):
   def __init__(self,env,push_mag = 0, push_step = -1):
      super().__init__(env)
      self.push_mag = push_mag
      self.push_step = push_step  
      self.start_seed = None
      self.step_count = 0
      self.rng = None
      self.push_log = None

   def seed(self,seed=None):
      self.start_seed = seed #storing the seed for later use in block_displacement
      return self.env.seed(seed) #passing the seed to the original env for starting state generation

   def reset(self, **kwargs):
      # reseting the displacement wrapper to initial state, including the rng and push_log for each new rollout
      self.step_count = 0
      self.rng = np.random.default_rng(self.start_seed) #creating a new rng for block_displacement
      # pushed and unperturbable are flags to indicate if the block has been pushed or if it is impossible to push the block
      # covering the cases that pushed applied but valid direction was not found vs. cases where rollout succeeded before the push step
      self.push_log = dict(start_seed = self.start_seed,pushed = False,unperturbable = False,
                        coverage_before = None, coverage_after = None, success_step= None)
      # passing the reset indication to the original env to generate a new starting state for the rollout
      return self.env.reset(**kwargs)

   def step(self,action):
      if self.push_mag > 0 and self.step_count == self.push_step:
         self.push_log["coverage_before"] = get_coverage(self.env)
         new_position = block_displacement(self.env,self.push_mag,self.rng)
         if new_position is not None:
            self.push_log["coverage_after"] = get_coverage(self.env)
            self.push_log["pushed"] = True
         else:
            self.push_log["unperturbable"] = True

      obs, reward, done, info = self.env.step(action)
      self.step_count += 1
      if done and self.push_log["success_step"] is None: 
         success_step = self.step_count
         self.push_log["success_step"] = success_step
      return obs,reward,done,info
       
