"""Compare shallow LoRA actions while executing the full Pi05 policy."""

import json
import time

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


class ActionOracle:
    """Run both paths for selection, or only the full path for the timing baseline."""

    def __init__(self, policy, path, task, episode, mode):
        self.adapter = policy
        self.policy = policy.get_base_model()
        self.path = path
        self.task = task
        self.episode = episode
        self.threshold = None if mode == "baseline" else float(mode)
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
        shallow_ms = None
        mse = None
        chosen = "full"
        actions = full
        if self.threshold is not None:
            shallow, shallow_ms = self.timed(
                lambda: policy.predict_action_chunk(observation, noise=noise.clone())[:, :10]
            )
            mse = (full.float() - shallow.float()).square().mean().item()
            if mse <= self.threshold:
                chosen = "shallow"
                actions = shallow

        self.executed = 0
        self.record = {
            "task": self.task, "episode": self.episode, "chunk_id": self.chunk_id,
            "threshold": self.threshold, "mse": mse, "path": chosen,
            "noise_ms": noise_ms, "full_ms": full_ms, "shallow_ms": shallow_ms,
            "warmup": not self.path.exists(),
        }
        policy._action_queue.extend(actions.transpose(0, 1))

    def record_latency(self, actual_ms):
        chosen_ms = self.record["shallow_ms"] if self.record["path"] == "shallow" else self.record["full_ms"]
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
