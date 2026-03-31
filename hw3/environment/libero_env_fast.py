"""
Fast LIBERO environment - bypasses Robosuite wrapper for ~6000 SPS
"""
import hydra
import numpy as np
import gymnasium as gym
import os
import sys
from typing import Any, Mapping, cast
import PIL.Image
# Add LIBERO path
# sys.path.insert(0, '/teamspace/studios/this_studio/LIBERO')

from libero.libero import benchmark, get_libero_path
from libero.libero.envs import DenseRewardEnv, OffScreenRenderEnv


class FastLIBEROEnv:
    """
    Fast LIBERO using raw MuJoCo for stepping.
    Observation: robot proprio + simple object positions.
    Reward: dense distance-based reward.
    """
    
    def __init__(self, benchmark_name='libero_spatial', task_id=0, max_episode_steps=300,
                 num_sim_steps=1, action_repeat=1, render_mode=None, cfg=None,
                 output_image_obs=False, image_size=64, image_camera='agentview'):
        self.benchmark_name = benchmark_name
        self.task_id = task_id
        self.max_episode_steps = max_episode_steps
        self.current_step = 0
        self.prev_bowl_pos = None
        self.prev_bowl_rel = None
        self.pickCompleted = False
        self.init_bowl_z = 0.0
        self.init_tcp = None
        self.render_mode = render_mode
        self._num_settle_steps = 10

        sim_cfg = getattr(cfg, "sim", None)
        cfg_output_image = bool(getattr(sim_cfg, "fast_env_output_image", False)) if sim_cfg is not None else False
        cfg_image_size = int(getattr(sim_cfg, "fast_env_image_size", image_size)) if sim_cfg is not None else image_size
        cfg_image_camera = str(getattr(sim_cfg, "fast_env_image_camera", image_camera)) if sim_cfg is not None else image_camera
        self.output_image_obs = bool(output_image_obs or cfg_output_image)
        self.image_size = int(cfg_image_size)
        self.image_camera = cfg_image_camera
        
        # Get task
        benchmark_dict = benchmark.get_benchmark_dict()
        task_suite_name = cfg.sim.task_set if cfg is not None else benchmark_name
        self.benchmark_name = task_suite_name
        task_suite = benchmark_dict[task_suite_name]()
        task = task_suite.get_task(task_id)
        task_bddl_file = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
        
        # Create base env
        enable_offscreen = (render_mode == 'rgb_array') or self.output_image_obs
        camera_size = self.image_size if self.output_image_obs else 256
        self.env = DenseRewardEnv(
            bddl_file_name=task_bddl_file,
            use_camera_obs=enable_offscreen,
            has_offscreen_renderer=enable_offscreen,
            has_renderer=False,
            camera_heights=camera_size,
            camera_widths=camera_size
            # control_freq=5,  # Control frequency (Hz)
            # controller="OSC_POSE",
        )
        
        # Action space: 7DOF arm
        self._action_dim = 7
        self._num_sim_steps = num_sim_steps
        self._action_repeat = action_repeat
        
        # Get robot and object info
        self._setup()
        
        # Observation space: either proprio/object state vector or RGB image.
        self.obs_dim = 7 + 3 * len(self.target_objects)  # 7 + 3*2 = 13
        if self.output_image_obs:
            self.observation_space = gym.spaces.Box(
                low=0, high=255, shape=(self.image_size, self.image_size, 3), dtype=np.uint8
            )
        else:
            self.observation_space = gym.spaces.Box(
                low=-10, high=10, shape=(self.obs_dim,), dtype=np.float32
            )
        
        # Action space: 7DOF arm + 1 gripper (use 7 for now)
        self._action_dim = 7
        self.action_space = gym.spaces.Box(
            low=-1, high=1, shape=(self._action_dim,), dtype=np.float32
        )
        
    def set_init_state(self, num_states):
        self.env.set_init_state(num_states)
        
    def _setup(self):
        """Extract object names and control range"""
        # Get inner env
        inner = self.env.env if hasattr(self.env, 'env') else self.env
        
        # Get robot
        self.robot = inner.robots[0]
        
        # Get target objects (first 2)
        self.target_objects = []
        # for name in inner.objects_dict.keys():
        #     if len(self.target_objects) >= 2:
        #         break
        self.target_objects.append("akita_black_bowl_1_main")
        self.target_objects.append("plate_1_main")
        
        # Get goal position (from task)
        benchmark_dict = benchmark.get_benchmark_dict()
        task_suite = benchmark_dict[self.benchmark_name]()
        task = task_suite.get_task(self.task_id)
        self.goal_description = task.language
        
        # Control range
        self.ctrlrange = self.env.sim.model.actuator_ctrlrange[:self._action_dim]
    
    def get_sim_state(self):
        """Captures the current underlying MuJoCo simulator state."""
        return self.env.sim.get_state()
    
    def set_sim_state(self, state):
        """Restores a captured MuJoCo simulator state and resets internal trackers."""
        self.env.sim.set_state(state)
        self.env.sim.forward()
        
        # Reset FastLIBEROEnv's internal variables
        self.current_step = 0
        self.pickCompleted = False
        if hasattr(self, '_compute_init_distance'):
            self._compute_init_distance()
        
        # --- ROBUST FLAG RESET ---
        # Dig through EVERY wrapper and forcefully reset their termination flags 
        # and step counters, otherwise Robosuite will block us from stepping.
        curr_env = self.env
        while curr_env is not None:
            # Reset termination and success flags
            if hasattr(curr_env, 'done'):
                curr_env.done = False
            if hasattr(curr_env, '_done'):
                curr_env._done = False
            if hasattr(curr_env, 'success'):
                curr_env.success = False
                
            # Reset Robosuite's internal step counters
            if hasattr(curr_env, 'timestep'):
                curr_env.timestep = 0
            if hasattr(curr_env, 'cur_time'):
                curr_env.cur_time = 0.0
                
            # Move down to the next inner environment layer
            if hasattr(curr_env, 'env') and curr_env.env is not None:
                curr_env = curr_env.env
            elif hasattr(curr_env, 'wrapped_env') and curr_env.wrapped_env is not None:
                curr_env = curr_env.wrapped_env
            else:
                break
        # -------------------------------------------------------
        
        # Extract the observation dictionary using the correct underlying method
        curr_env = self.env
        obs_dict = None
        while curr_env is not None:
            if hasattr(curr_env, '_get_observations'):
                obs_dict = curr_env._get_observations()
                break
            # Traverse down
            curr_env = getattr(curr_env, 'env', getattr(curr_env, 'wrapped_env', None))
            
        if obs_dict is None:
            raise RuntimeError("Could not find '_get_observations' in the environment wrapper chain.")
            
        state_obs = self._get_state_obs(obs_dict)
        
        self.prev_bowl_rel = state_obs[7:10].copy()
        self.init_tcp = state_obs[:3].copy()
        self.init_bowl_z = state_obs[2] + state_obs[9]
        
        # Return the clean observation for this state
        obs = self._get_image_obs() if self.output_image_obs else state_obs
        return obs
        
    def _get_state_obs(self, obs_dict=None):
        """State observation: [eef_pos(3), eef_quat_xyz(3), gripper_qpos(1), rel_obj_offsets(6)]."""
        if obs_dict is None:
            obs_getter = getattr(self.env, "_get_observations", None)
            if callable(obs_getter):
                obs_dict = obs_getter()
            else:
                raise RuntimeError("FastLIBEROEnv requires an observation dict from env.reset/env.step")

        obs_dict = cast(Mapping[str, Any], obs_dict)

        eef_pos = np.asarray(obs_dict["robot0_eef_pos"], dtype=np.float32)
        eef_quat_xyz = np.asarray(obs_dict["robot0_eef_quat"], dtype=np.float32)[:3]
        gripper_qpos = np.asarray([obs_dict["robot0_gripper_qpos"][0]], dtype=np.float32)

        sim = self.env.sim
        rel_obj_pos = []
        for name in self.target_objects:
            body_id = sim.model.body_name2id(name)
            obj_pos = sim.data.body_xpos[body_id]
            rel_obj_pos.append((obj_pos - eef_pos).astype(np.float32))

        state = np.concatenate([eef_pos, eef_quat_xyz, gripper_qpos] + rel_obj_pos).astype(np.float32)
        return state

    def _get_image_obs(self):
        """RGB image observation from simulator camera."""
        frame = self.render(camera_name=self.image_camera, width=self.image_size, height=self.image_size)
        if frame is None:
            return np.zeros((self.image_size, self.image_size, 3), dtype=np.uint8)
        frame = np.asarray(frame)
        if frame.ndim == 2:
            frame = np.repeat(frame[:, :, None], 3, axis=2)
        if frame.shape[-1] > 3:
            frame = frame[:, :, :3]
        if frame.dtype != np.uint8:
            frame = np.clip(frame, 0, 255).astype(np.uint8)
        return frame

    def _get_obs(self, obs_dict=None):
        if self.output_image_obs:
            return self._get_image_obs()
        return self._get_state_obs(obs_dict)
    
    def _reward_stuck_local_mimima2(self, state, action):
        """Reusable reward function from action + observation vector.

        action: 7d array with XYZ RPY Grip 
        
        Expects the same layout as _get_obs:
            [qpos(7), bowl_rel_to_gripper(3), plate_rel_to_gripper(3), ...padding]
        """
        # get relative positions
        bowl_relative_to_gripper = state[7:10]
        plate_relative_to_gripper = state[10:13]
        
        # 2. Define our targets (Negative Z means the gripper is ABOVE the bowl)
        hover_offset = np.array([0.0, -0.02, -0.10]) # 10cm directly above center
        grasp_offset = np.array([0.0, -0.02, -0.01]) 
        
        # 3. Calculate error vectors
        hover_error_vector = bowl_relative_to_gripper - hover_offset
        grasp_error_vector = bowl_relative_to_gripper - grasp_offset
        
        # Calculate distances
        dist_to_hover_xy = float(np.linalg.norm(hover_error_vector[:2]))
        dist_to_hover_3d = float(np.linalg.norm(hover_error_vector))
        dist_to_grasp_3d = float(np.linalg.norm(grasp_error_vector))
        
        # distance from bowl to plate in xy (for later use)
        bowl_relative_to_plate = (state[7:10] - state[10:13])
        dist_bowl_plate_xy = float(np.linalg.norm(bowl_relative_to_gripper[:2] - plate_relative_to_gripper[:2]))
        dist_bowl_plate_z = float(abs(bowl_relative_to_gripper[2] - plate_relative_to_gripper[2]))
        
        # 4. Phase 1 vs Phase 2 Reaching Logic
        is_high_enough = bowl_relative_to_gripper[2] < -0.08
        gripper_is_over_bowl = dist_to_hover_xy < 0.05 and is_high_enough
        bonus_for_being_over = 1
        
        if not gripper_is_over_bowl:
            # This naturally forces the robot to stay high and align XY first
            reach_reward = - dist_to_hover_3d
        else:
            # Once aligned, the robot is allowed/encouraged to go down
            reach_reward = - dist_to_grasp_3d + bonus_for_being_over
            
        # incentive to close fingers
        if dist_to_grasp_3d < 0.03:
            bonus_for_ready_to_graps = 1
            reach_reward = - dist_to_grasp_3d + bonus_for_being_over + bonus_for_ready_to_graps + max(action[-1], 0) / 50
         
        # check the picking condition
        tolerance = 0.01
        current_bowl_z = state[2] + state[9]
        target_lift_height = self.init_bowl_z + 0.05
        if current_bowl_z >= (target_lift_height - tolerance):
            self.pickCompleted = True
        else:
            self.pickCompleted = False

        # incentive to pick and lift
        pickRew = 0
        gripper_closed = action[-1] > 0.0
        is_grasping_bowl = (dist_to_grasp_3d < 0.05) and gripper_closed 
        if is_grasping_bowl and self.pickCompleted:
            # Le robot tient le bol, maintenant on veut réduire la différence de hauteur
            target_lift_z = self.init_bowl_z + 0.25
            lift_error = target_lift_z - current_bowl_z
            pickRew = 1.0 - max(lift_error, 0.0) 

        # placing reward
        bowl_to_plate_vector = state[7:10] - state[10:13]
        target_place_offset = np.array([0.0, 0.0, 0.02]) 
        placing_error_vector = bowl_to_plate_vector - target_place_offset
        placingDist = float(np.linalg.norm(placing_error_vector))
        objDropped = not is_grasping_bowl and placingDist > 0.05
        placeRew = 0.0
        if self.pickCompleted and is_grasping_bowl and not objDropped:
            c1 = 2.0  
            c2 = 0.01
            c3 = 0.001
            maxPlacingDist = 0.6 
            linear_place_rew = 2.0 * max(maxPlacingDist - placingDist, 0.0)
            exp_place_rew = c1 * (np.exp(-(placingDist**2) / c2) + np.exp(-(placingDist**2) / c3))            
            placeRew = linear_place_rew + exp_place_rew
        
        # success
        reward = reach_reward + pickRew + placeRew
        is_success = (placingDist < 0.05) and not is_grasping_bowl
        if is_success:
            reward += 10.0
        
        # TODO to update
        reward_info = {
            'reward': float(reward),
            'is_grasping': gripper_is_over_bowl,
            'success_placed': is_success
        }

        return reward, reward_info
    
    def _reward(self, state, action):
        """Reusable reward function from action + observation vector.

        action: 7d array with XYZ RPY Grip 
        
        Expects the same layout as _get_obs:
            [qpos(7), bowl_rel_to_gripper(3), plate_rel_to_gripper(3), ...padding]
        """
        # get relative positions
        bowl_relative_to_gripper = state[7:10]
        plate_relative_to_gripper = state[10:13]
        
        # distance from gripper to bowl
        dist_gripper_to_bowl = np.linalg.norm(bowl_relative_to_gripper)
        dist_gripper_to_bowl_xy = float(np.linalg.norm(bowl_relative_to_gripper[:2]))
        dist_gripper_to_bowl_z = float(abs(bowl_relative_to_gripper[2]))
        
        # distance from bowl to plate in xy
        bowl_relative_to_plate = (state[7:10] - state[10:13])
        dist_bowl_plate_xy = float(np.linalg.norm(bowl_relative_to_gripper[:2] - plate_relative_to_gripper[:2]))
        dist_bowl_plate_z = float(abs(bowl_relative_to_gripper[2] - plate_relative_to_gripper[2]))
        
        # encourage moving gripper to bowl
        reward = 0.0
        reward -= dist_gripper_to_bowl
        
        gripper_is_over_bowl = dist_gripper_to_bowl_xy < 0.07
        if gripper_is_over_bowl:
            reward += 1.0
            reward += -2 * dist_gripper_to_bowl_z
            
        # penalize current rotations
        eef_quat_xyz = state[3:6]
        target_quat = np.array([1.0, 0.0, 0.0])
        orientation_error = np.sum(np.square(eef_quat_xyz - target_quat))
        state_orientation_penalty = 10.0 * orientation_error 
        reward -= state_orientation_penalty
        
        # penalize gripper rotations
        rotation_penalty = 0.5 * np.sum(np.square(action[3:6]))
        reward -= rotation_penalty
        
        # if touching, encourage moving bowl to plate       
        is_gripper_touching_bowl = dist_gripper_to_bowl < 0.07
        if is_gripper_touching_bowl:
            reward += 1.0
            reward += -2 * dist_bowl_plate_xy
            
        # if touching, encourage closing the gripper
        gripper_is_closed = state[6] > 0.02
        if is_gripper_touching_bowl and gripper_is_closed:
            reward += 1.0
        
        # if grasping and bowl over the plate, encourage lowering bowl into plate in z axis
        is_bowl_over_plate = dist_bowl_plate_xy < 0.05
        if is_gripper_touching_bowl and is_bowl_over_plate:
            reward += 2.0
            reward += -4*dist_bowl_plate_z
        
        # reward for success
        bowl_touching_plate = abs(bowl_relative_to_plate[2]) < 0.05
        is_success = (is_bowl_over_plate and bowl_touching_plate and bowl_relative_to_gripper[2] > plate_relative_to_gripper[2])
        if is_success:
            reward += 40.0 

        reward_scale = 0.1
        reward *= reward_scale
        
        reward_info = {
            'reward': float(reward),
            'is_grasping': is_gripper_touching_bowl,
            'success_placed': is_success
        }

        return reward, reward_info

    def _reward_not_working(self, state, action):
        """Reusable reward function from action + observation vector.

        Expects the same layout as _get_obs:
            [qpos(7), bowl_rel_to_gripper(3), plate_rel_to_gripper(3), ...padding]
        """
        eef_pos = state[:3]
        gripper_qpos = state[6]
        bowl_rel_to_gripper = state[7:10]
        plate_rel_to_gripper = state[10:13]
        
        # compute absolute positions
        bowl_pos = eef_pos + bowl_rel_to_gripper
        plate_pos = eef_pos + plate_rel_to_gripper
        
        # reaching reward
        dist_gripper_to_bowl = np.linalg.norm(bowl_rel_to_gripper)
        reward_reach = np.exp(-5.0 * dist_gripper_to_bowl)

        # moving reward
        dist_bowl_plate = np.linalg.norm(bowl_pos - plate_pos)
        reward_move = np.exp(-5.0 * dist_bowl_plate)

        # reward for success
        dist_bowl_plate_xy = np.linalg.norm(bowl_pos[:2] - plate_pos[:2])
        height_close = abs(bowl_pos[2] - plate_pos[2]) < 0.05
        is_success = (dist_bowl_plate_xy < 0.05 and height_close and bowl_pos[2] > plate_pos[2])
        reward_success = 10.0 if is_success else 0.0
        
        # total reward based distance from gripper to bowl
        if dist_gripper_to_bowl < 0.1:
            final_reward = reward_reach + reward_move + reward_success
        else:
            final_reward = reward_reach

        reward_info = {
            'reward_reach': float(reward_reach),
            'reward_move': float(reward_move),
            'reward_total': float(final_reward),
            'success_placed': 1.0 if is_success else 0.0
        }

        return final_reward, reward_info

    def _compute_reward(self, action, state=None):
        """Dense reward computed from the same vector returned by _get_obs."""
        if state is None:
            raise RuntimeError("_compute_reward requires an explicit state when using FastLIBEROEnv")
        reward, reward_info = self._reward(state, action)

        return reward, reward_info

    def _compute_init_distance(self):
        """Compute initial distance between bowl and plate"""
        sim = self.env.sim
        try:
            init_bowl = sim.data.body_xpos[sim.model.body_name2id(self.target_objects[0])]
            init_plate = sim.data.body_xpos[sim.model.body_name2id(self.target_objects[1])]
            self.init_bowl_plate_dist = np.linalg.norm(init_bowl - init_plate)
        except:
            self.init_bowl_plate_dist = 0.1  # default
    
    def reset(self, seed=None, options=None):
        self.current_step = 0
        obs_dict = self.env.reset()

        init_state = None
        if options is not None:
            init_state = options.get("init_state", None)
        if init_state is not None:
            obs_dict = self.env.set_init_state(init_state)

        # Compute initial distance
        self._compute_init_distance()

        # Warmup: apply no-op actions to let objects settle
        for _ in range(self._num_settle_steps):
            obs_dict, _, done, _ = self.env.step([0, 0, 0, 0, 0, 0, -1])
            if done:
                break

        state = self._get_state_obs(obs_dict)
        # Update previous bowl-relative position for next step
        self.prev_bowl_rel = state[7:10].copy()
        
        # save gripper initial position to compute rewards using the inti position
        self.init_tcp = state[:3].copy()
        
        # save bowl z at init
        self.init_bowl_z = state[2] + state[9]
        self.pickCompleted = False

        obs = self._get_image_obs() if self.output_image_obs else state
        info = {"state_obs": state.copy()}
        return obs, info
    
    def step(self, action):
        # execute action and get obs dict
        action = np.clip(action, -1, 1)
        action[3] = 0.0 # cancel any rotations
        action[4] = 0.0
        action[5] = 0.0
        obs_dict = None
        done = False
        info_env = {}
        for _ in range(max(1, self._num_sim_steps)):
            obs_dict, _, done, info_env = self.env.step(action.tolist())
            if done:
                break
        
        # check current state for debugging
        debugging = False  # True False
        if debugging:
            debug_img = self.render(camera_name=self.image_camera, width=256, height=256)
            if debug_img is not None:
                PIL.Image.fromarray(debug_img).save("debug_avant_reward.png")
        
        # Compute reward
        state = self._get_state_obs(obs_dict)
        reward, reward_info = self._reward(state, action)
        
        # Check success metrics (regardless of reward function)
        sim = self.env.sim
        gripper_pos = state[:3]
        
        try:
            bowl_pos = sim.data.body_xpos[sim.model.body_name2id(self.target_objects[0])]
        except:
            bowl_pos = np.zeros(3)
        
        try:
            plate_pos = sim.data.body_xpos[sim.model.body_name2id(self.target_objects[1])]
        except:
            plate_pos = np.zeros(3)
        
        # Success 1: Gripper close to bowl (grasping) - threshold 4cm
        dist_gripper_bowl = np.linalg.norm(gripper_pos - bowl_pos)
        success_grasping = 1.0 if dist_gripper_bowl < 0.04 else 0.0
        
        # Success 2: Bowl on plate - threshold 5cm horizontal, similar height
        dist_bowl_plate = np.linalg.norm(bowl_pos[:2] - plate_pos[:2])  # x,y only
        height_close = abs(bowl_pos[2] - plate_pos[2]) < 0.05
        success_placed = 1.0 if (dist_bowl_plate < 0.05 and height_close and bowl_pos[2] > plate_pos[2]) else 0.0
        
        # Add to info
        reward_info['success_grasping'] = float(success_grasping)
        reward_info['success_placed'] = float(success_placed)
        
        # Check termination
        self.current_step += 1
        
        done = False
        truncated = self.current_step >= self.max_episode_steps
        if truncated:
            done = True
            
        info = dict(info_env)
        info.update(reward_info)
        info['state_obs'] = state.copy()

        # self.output_image_obs = True  # for debugging
        obs = self._get_image_obs() if self.output_image_obs else state
        return obs, reward, done, truncated, info
    
    def close(self):
        self.env.close()

    def render(self, camera_name='agentview', width=256, height=256):
        if not (self.render_mode == 'rgb_array' or self.output_image_obs):
            return None

        try:
            frame = self.env.sim.render(camera_name=camera_name, width=width, height=height)
            if frame is None:
                return None
            frame = np.asarray(frame)
            if frame.dtype != np.uint8:
                frame = np.clip(frame, 0, 255).astype(np.uint8)
            return frame[::-1, :, :]
        except Exception:
            return None
    
    @property
    def unwrapped(self):
        return self


if __name__ == '__main__':
    import time
    
    env = FastLIBEROEnv()
    obs, _ = env.reset()
    print(f"Obs shape: {obs.shape}")
    print(f"Action shape: {env.action_space.shape}")
    
    # Test speed
    start = time.time()
    episodes = 0
    steps = 0
    for i in range(500):
        action = env.action_space.sample()
        obs, reward, done, truncated, _ = env.step(action)
        steps += 1
        if done:
            env.reset()
            episodes += 1
    elapsed = time.time() - start
    
    print(f"FastLIBERO: {steps/elapsed:.0f} SPS, {episodes} episodes")
    env.close()
