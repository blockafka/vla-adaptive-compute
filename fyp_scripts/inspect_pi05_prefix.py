#!/usr/bin/env python3
"""Inspect PI05 prefix structure and component latency with synthetic observations."""

import argparse
from pathlib import Path
import statistics
import time

import torch

from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.common.flow_matching import euler_integrate
from lerobot.policies.common.vla_utils import make_att_2d_masks
from lerobot.policies.pi05.modeling_pi05 import PI05Policy


def timed(device, function):
    torch.cuda.synchronize(device)
    start = time.perf_counter()
    result = function()
    torch.cuda.synchronize(device)
    return result, (time.perf_counter() - start) * 1000


def assemble_prefix(model, image_embeddings, image_masks, tokens, text_mask):
    """Assemble the ordinary PI05 prefix from already encoded images."""
    embeddings = list(image_embeddings)
    pad_masks = []
    for image_embedding, image_mask in zip(image_embeddings, image_masks, strict=True):
        pad_masks.append(image_mask[:, None].expand(-1, image_embedding.shape[1]))

    embeddings.append(model.paligemma_with_expert.embed_language_tokens(tokens))
    pad_masks.append(text_mask)
    embeddings = torch.cat(embeddings, dim=1)
    pad_mask = torch.cat(pad_masks, dim=1)
    ar_mask = torch.zeros_like(pad_mask)
    return embeddings, pad_mask, ar_mask


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--runs", type=int, default=5)
    args = parser.parse_args()
    if args.warmup < 0 or args.runs < 1:
        parser.error("warmup must be non-negative and runs must be positive")
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        parser.error("a CUDA device is required")

    model_path = Path(__file__).resolve().parents[2] / "model" / "pi05_libero_finetuned_v044"
    config = PreTrainedConfig.from_pretrained(model_path, local_files_only=True)
    config.device = str(device)
    config.compile_model = False
    config.n_action_steps = 10
    policy = PI05Policy.from_pretrained(model_path, config=config, local_files_only=True).to(device).eval()
    model = policy.model
    if getattr(model, "proprio_history_proj", None) is not None:
        raise ValueError("This inspection script expects PI05 without proprioceptive memory")
    vlm = model.paligemma_with_expert
    language_model = vlm.paligemma.model.language_model
    language_model.config._attn_implementation = "eager"

    # Two real cameras and one absent camera, matching the LIBERO checkpoint.
    camera_names = [name for name in config.image_features if "empty_camera" not in name]
    batch = {name: torch.rand(1, *config.image_features[name].shape, device=device) for name in camera_names}
    images, image_masks = policy._preprocess_images(batch)
    tokens = torch.ones((1, config.tokenizer_max_length), dtype=torch.long, device=device)
    text_mask = torch.zeros_like(tokens, dtype=torch.bool)
    text_mask[:, :32] = True  # Illustrative length; real instructions vary.
    noise = torch.randn(1, config.chunk_size, config.max_action_dim, device=device)
    records = {name: [] for name in ("vision", "embed_other", "mask", "prefix", "action")}

    with torch.inference_mode():
        for iteration in range(args.warmup + args.runs):
            def encode_images():
                return model._embed_images(images, image_masks)

            image_embeddings, vision_ms = timed(device, encode_images)

            def prepare_prefix():
                return assemble_prefix(model, image_embeddings, image_masks, tokens, text_mask)

            (embeddings, pad_mask, ar_mask), embed_ms = timed(device, prepare_prefix)

            def prepare_masks():
                mask_2d = make_att_2d_masks(pad_mask, ar_mask)
                mask_4d = model._prepare_attention_masks_4d(mask_2d)
                positions = torch.cumsum(pad_mask, dim=1) - 1
                return mask_2d, mask_4d, positions

            (mask_2d, mask_4d, positions), mask_ms = timed(device, prepare_masks)

            def prefix_forward():
                return vlm.forward(
                    attention_mask=mask_4d,
                    position_ids=positions,
                    past_key_values=None,
                    inputs_embeds=[embeddings, None],
                    use_cache=True,
                )

            (_, kv_cache), prefix_ms = timed(device, prefix_forward)

            def denoise_step(x, timestep):
                return model.denoise_step(
                    prefix_pad_masks=pad_mask,
                    past_key_values=kv_cache,
                    x_t=x,
                    timestep=timestep,
                )

            def generate_actions():
                return euler_integrate(
                    denoise_step, noise, config.num_inference_steps,
                    precompute_times=model.precompute_denoise_times,
                )

            _, action_ms = timed(device, generate_actions)
            if iteration >= args.warmup:
                for name, value in zip(records, (vision_ms, embed_ms, mask_ms, prefix_ms, action_ms), strict=True):
                    records[name].append(value)

        print("\n--- Prefix structure (synthetic input, batch=1) ---")
        offset = 0
        for index, (image_emb, valid) in enumerate(zip(image_embeddings, image_masks, strict=True)):
            end = offset + image_emb.shape[1]
            name = camera_names[index] if index < len(camera_names) else "empty camera"
            print(f"{name}: [{offset}, {end}), valid={bool(valid.item())}, feature={tuple(image_emb.shape)}")
            offset = end
        print(f"text: [{offset}, {embeddings.shape[1]}), valid={int(text_mask.sum())}/{text_mask.shape[1]}")
        print(f"prefix={tuple(embeddings.shape)}, mask={tuple(mask_2d.shape)}, valid={int(pad_mask.sum())}")
        print(f"valid-to-valid attention allowed: {bool(mask_2d[0][pad_mask[0]][:, pad_mask[0]].all())}")
        print(f"position_ids: cumsum(valid)-1, first={int(positions[0, 0])}, last={int(positions[0, -1])}")
        print(f"KV layers={len(kv_cache)}, first key={tuple(kv_cache.layers[0].keys.shape)}, value={tuple(kv_cache.layers[0].values.shape)}")
        print("KV is reused within the action chunk; cross-chunk reuse is not implemented.")
        print("Positions use RoPE; camera validity, token layout and masks must match when reusing cache.")

        # Verify the separately assembled prefix matches the model's own method.
        original_prefix = model.embed_prefix(images, image_masks, tokens, text_mask)
        for actual, expected in zip((embeddings, pad_mask, ar_mask), original_prefix, strict=True):
            torch.testing.assert_close(actual, expected)
        print("Separately assembled prefix matches model.embed_prefix.")

        # Gemma's eager attention returns the weights, though the decoder discards them.
        captured = []

        def capture_attention(module, inputs, output):
            captured.append(output[1])

        hook = language_model.layers[-1].self_attn.register_forward_hook(capture_attention)
        try:
            _, attention_ms = timed(device, prefix_forward)
        finally:
            hook.remove()
        weights = captured[0]
        if weights is None:
            print("Last-layer attention weights unavailable from this backend.")
        else:
            print(f"last-layer attention={tuple(weights.shape)} (query, key are the last two dimensions)")
            print(f"image-image=[:{offset}, :{offset}]; text-image=[{offset}:, :{offset}]; mask padding before aggregation")
        print("\n--- Latency (ms, mean; CUDA synchronized, compile disabled) ---")
        for name, values in records.items():
            print(f"{name}: {statistics.mean(values):.2f}")
        print(f"sum of component means: {sum(statistics.mean(v) for v in records.values()):.2f}")
        print(f"prefix with last-layer attention hook: {attention_ms:.2f} ms (single run; compare with prefix above)")
        print("Excludes image preprocessing, tokenization, action postprocessing and environment; not B0 latency.")
        print("Attention hook measures capture only, not aggregation, storage or ranking overhead.")


if __name__ == "__main__":
    main()
