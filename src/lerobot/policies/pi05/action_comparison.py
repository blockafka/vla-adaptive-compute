"""Compare shallow LoRA actions while executing the full Pi05 policy."""

import json

import torch


class ActionComparison:
    def __init__(self, policy, path, task, episode):
        self.adapter = policy
        self.policy = policy.get_base_model()
        self.path = path
        self.task = task
        self.episode = episode
        self.chunk_id = 0
        self.executed = 0
        self.full_actions = None
        self.shallow_actions = None

    def select_action(self, observation):
        policy = self.policy
        if not policy._action_queue:
            config = policy.config
            device = torch.device(config.device)
            noise = policy.model.sample_noise((1, config.chunk_size, config.max_action_dim), device)
            with self.adapter.disable_adapter():
                full = policy.predict_action_chunk(observation, noise=noise.clone())[:, :10]
            shallow = policy.predict_action_chunk(observation, noise=noise.clone())[:, :10]
            self.full_actions = full[0].float().cpu()
            self.shallow_actions = shallow[0].float().cpu()
            self.executed = 0
            policy._action_queue.extend(full.transpose(0, 1))
        return policy._action_queue.popleft()

    def finish_step(self, episode_done):
        self.executed += 1
        if self.policy._action_queue and not episode_done:
            return
        full = self.full_actions[:self.executed]
        shallow = self.shallow_actions[:self.executed]
        record = {
            "task": self.task,
            "episode": self.episode,
            "chunk_id": self.chunk_id,
            "executed_steps": self.executed,
            "shallow_inference_steps": self.policy.config.shallow_lora_num_inference_steps,
            "full_actions": full.tolist(),
            "shallow_actions": shallow.tolist(),
            "mse": (full - shallow).square().mean().item(),
        }
        with self.path.open("a") as output:
            output.write(json.dumps(record, allow_nan=False) + "\n")
        self.chunk_id += 1
