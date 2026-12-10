"""Exercise joint-oracle selection and cache isolation without loading model weights."""

from types import SimpleNamespace

import torch

from lerobot.policies.pi05.modeling_pi05 import PI05Policy


class FakeModel:
    def __init__(self, cache):
        self.visual_cache = cache
        self.calls = []

    def sample_actions(self, images, masks, tokens, text_mask, noise, visual_refresh_ratio, return_prefix, **kwargs):
        assert return_prefix
        if self.visual_cache is None:
            self.visual_cache = {"history": []}
        assert self.visual_cache["history"] == []
        self.visual_cache["history"].append(visual_refresh_ratio)
        return visual_refresh_ratio, noise

    def actions_from_prefix(self, ratio, prefix_noise, noise, count):
        assert prefix_noise is noise
        self.calls.append((ratio, count))
        delta = {2: 0.5, 4: 0.1, 8: 0.3, 10: 0.0}[count]
        return noise + (1 - ratio) + delta


def run_oracle(cache, visual_threshold, action_threshold):
    model = FakeModel(cache)
    config = SimpleNamespace(
        chunk_size=2, max_action_dim=2, n_action_steps=2,
        visual_cache_oracle_threshold=visual_threshold, action_oracle_threshold=action_threshold,
    )
    policy = SimpleNamespace(model=model, config=config)
    noise = torch.zeros(1, 2, 2)
    actions = PI05Policy.oracle_joint_actions(policy, None, None, torch.ones(1, 1), None, noise, 2, {})
    return model, actions


def test_joint_oracle_selects_smallest_valid_and_isolates_cache():
    original = {"history": []}
    model, actions = run_oracle(original, visual_threshold=0.25, action_threshold=0.02)
    # The 50% error equals the threshold; the action errors are not monotonic.
    assert model.visual_oracle["ratio"] == 0.75
    assert model.visual_oracle["action_steps"] == 4
    assert original == {"history": []}
    assert model.visual_cache == {"history": [0.75]}
    assert torch.allclose(actions, torch.full((1, 2, 2), 0.35))
    assert len(model.calls) == 7
    assert model.calls.count((0.75, 10)) == 1


def test_joint_oracle_fallback_and_first_chunk():
    model, _ = run_oracle({"history": []}, visual_threshold=0, action_threshold=0)
    assert model.visual_oracle["ratio"] == 1
    assert model.visual_oracle["action_steps"] == 10
    model, _ = run_oracle(None, visual_threshold=0.25, action_threshold=0.02)
    assert model.visual_oracle["first_chunk"]
    assert model.visual_oracle["action_steps"] == 4
    assert len(model.calls) == 4
