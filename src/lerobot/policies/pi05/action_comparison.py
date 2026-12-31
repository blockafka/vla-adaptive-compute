"""Compare shallow LoRA actions while executing the full Pi05 policy."""

import json
import time

import torch

from .configuration_pi05 import shallow_layer_indices

THREE_LAYER_ADAPTER = "shallow_3"
SIX_LAYER_ADAPTER = "shallow_6"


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


class ActionOracle:
    """Choose a path using its measured error against the full-path action."""

    def __init__(self, policy, path, task, episode, threshold):
        self.adapter = policy
        self.policy = policy.get_base_model()
        self.path = path
        self.task = task
        self.episode = episode
        self.threshold = float(threshold)
        self.chunk_id = 0
        self.executed = 0
        self.record = None

    def timed(self, operation):
        device = torch.device(self.policy.config.device)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        start = time.perf_counter()
        result = operation()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        return result, (time.perf_counter() - start) * 1000

    def select_action(self, observation):
        policy = self.policy
        if not policy._action_queue:
            _, self.internal_ms = self.timed(lambda: self.prepare_chunk(observation))
        return policy._action_queue.popleft()

    def predict_shallow(
        self, observation: dict[str, torch.Tensor], noise: torch.Tensor, depth: int, adapter_name: str
    ) -> tuple[torch.Tensor, float]:
        """Run the specified shallow path."""
        model = self.policy.model
        try:
            self.adapter.set_adapter(adapter_name, inference_mode=True)
            model.shallow_layers = shallow_layer_indices(depth)
            return self.timed(lambda: self.policy.predict_action_chunk(observation, noise=noise.clone())[:, :10])
        except Exception as error:
            raise RuntimeError(f"Failed to run the {depth}-layer LoRA path") from error

    def prepare_chunk(self, observation):
        policy = self.policy
        config = policy.config
        device = torch.device(config.device)
        shape = (1, config.chunk_size, config.max_action_dim)
        noise, noise_ms = self.timed(lambda: policy.model.sample_noise(shape, device))

        def full_forward():
            with self.adapter.disable_adapter():
                return policy.predict_action_chunk(observation, noise=noise.clone())[:, :10]

        full, full_ms = self.timed(full_forward)
        actions_6, shallow_ms = self.predict_shallow(observation, noise, 6, SIX_LAYER_ADAPTER)
        actions_3, three_ms = self.predict_shallow(observation, noise, 3, THREE_LAYER_ADAPTER)

        mse = (full.float() - actions_6.float()).square().mean().item()
        mse_3 = (full.float() - actions_3.float()).square().mean().item()

        if mse_3 <= self.threshold:
            chosen, actions = THREE_LAYER_ADAPTER, actions_3
        elif mse <= self.threshold:
            chosen, actions = SIX_LAYER_ADAPTER, actions_6
        else:
            chosen, actions = "full", full

        self.executed = 0
        self.record = {
            "task": self.task, "episode": self.episode, "chunk_id": self.chunk_id,
            "threshold": self.threshold, "mse": mse, "path": chosen,
            "noise_ms": noise_ms, "full_ms": full_ms, "shallow_ms": shallow_ms,
            "mse_3": mse_3, "three_ms": three_ms, "warmup": not self.path.exists(),
        }
        policy._action_queue.extend(actions.transpose(0, 1))

    def record_latency(self, actual_ms):
        path = self.record["path"]
        if path == THREE_LAYER_ADAPTER:
            chosen_ms = self.record["three_ms"]
        elif path == SIX_LAYER_ADAPTER:
            chosen_ms = self.record["shallow_ms"]
        else:
            chosen_ms = self.record["full_ms"]
        self.record["actual_ms"] = actual_ms
        self.record["common_ms"] = actual_ms - self.internal_ms
        self.record["estimated_ms"] = self.record["common_ms"] + self.record["noise_ms"] + chosen_ms

    def finish_step(self, episode_done, success):
        self.executed += 1
        if self.policy._action_queue and not episode_done:
            return
        self.record["executed_steps"] = self.executed
        self.record["episode_success"] = success if episode_done else None
        with self.path.open("a") as output:
            output.write(json.dumps(self.record, allow_nan=False) + "\n")
        self.chunk_id += 1
