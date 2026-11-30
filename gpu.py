"""Headless Sim-Auto rollout. Run inside the pinned FlashDreams Linux environment."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download, snapshot_download

from assets import CAMERAS, ENGINE_REV, MODEL, MODEL_REV, SAMPLE_REV, TOKENIZER_REV, sample_files
from media import FPS, Movie, Trace, write_json
from vision import PERIOD, SIZE, control_phase, decoded

WAN_REV = "921dbaf3f1674a56f47e83fb80a34bac8a8f203e"


@torch.inference_mode()
def generate(folder, cache, seconds, wsm_end="loop", scene="daytime"):
    from cosmos3_nano_sim_auto.config import (
        DEFAULT_ATTENTION_SCOPE, DEFAULT_DENOISE_STEPS, DEFAULT_HISTORY_FRAMES,
        DEFAULT_TEMPORAL_WINDOW_SECONDS, denoise_schedule,
    )
    from cosmos3_nano_sim_auto.impl.conditioning.control_provider import RenderedControls
    from cosmos3_nano_sim_auto.impl.decode import make_multiview_chunk_decoder
    from cosmos3_nano_sim_auto.impl.rollout import ChunkRollout
    from cosmos3_nano_sim_auto.impl.transformer.attention import attention_implementation
    from cosmos3_nano_sim_auto.inputs import (
        MultiviewSample, condition_latents, control_tokens, make_control_encode_fn,
        make_control_encode_streams, prompt_token_ids,
    )
    from cosmos_interactive.checkpoint_load import load_exported_checkpoint

    if not torch.cuda.is_available():
        raise RuntimeError("Sim-Auto requires a CUDA GPU")
    device = "cuda"
    target = seconds * FPS
    horizon = 1 + 4 * math.ceil(target / 4)
    calls = []
    if scene == "residential":
        from residential import frame_indices, render_inputs
        controls, image_paths, source = render_inputs(folder, cache, horizon, wsm_end)
        prompt, captions = source["scene_prompt"], []
        control_paths = [folder / "source-wsm.nut"] * len(CAMERAS)
    else:
        files = sample_files(cache)
        controls = [np.stack(list(decoded(path))) for path in files["wsm"]]
        image_paths, control_paths = files["rgb"], files["wsm"]
        source = dict(scene="daytime_scene", sample_revision=SAMPLE_REV)
        prompt = ""
        captions = [json.loads(path.read_text(encoding="utf-8"))["caption_structured"]["chunk_0_300"]["caption"]
                    for path in files["captions"]]
    # Open only the first RGB frame for conditioning. Later real RGB is withheld.
    import av
    opening = []
    for path in image_paths:
        with av.open(str(path)) as image:
            frame = next(image.decode(video=0)).reformat(width=SIZE[0], height=SIZE[1], format="rgb24")
            opening.append(torch.from_numpy(frame.to_ndarray()).permute(2, 0, 1)[None].float() / 127.5 - 1)
    sample = MultiviewSample(name=source["scene"], model_mode="image2video", prompt=prompt,
                             resolution="480", cameras=CAMERAS, control_paths=tuple(map(str, control_paths)),
                             view_captions=tuple(captions), image_paths=tuple(map(str, image_paths)))
    weights = snapshot_download(MODEL, revision=MODEL_REV,
                                allow_patterns=["model.safetensors.index.json", "transformer/*.safetensors"])
    tokenizer = snapshot_download("Qwen/Qwen3-VL-8B-Instruct", revision=TOKENIZER_REV,
                                  allow_patterns=["*.json", "*.txt", "*.jinja"])
    vae = hf_hub_download("Wan-AI/Wan2.2-TI2V-5B", "Wan2.2_VAE.pth", revision=WAN_REV)
    network = load_exported_checkpoint(weights, device=device).eval()
    spec = network.config.spec.vfm
    dtype = network.config.dtype
    geo = sample.geometry(pixel_frames=horizon, latent_patch_size=spec.latent_patch_size,
                          frames_per_chunk=spec.ar_chunk_latent_frames, fps=FPS)
    encode = make_control_encode_fn(dtype=dtype, device=device, checkpoint_path=vae)
    initial = control_tokens(condition_latents(opening, encode, geometry=geo),
                             latent_patch_size=spec.latent_patch_size)
    del encode

    def control_frames(start, end):
        if scene == "residential":
            phases = frame_indices(start, end, source["source_frames"], wsm_end)
            calls.append(dict(requested_start=int(start), source_indices=phases.tolist()))
        else:
            phases = control_phase(np.arange(start, end), wsm_end)
        return torch.from_numpy(np.concatenate([clip[phases] for clip in controls])).to(device)

    provider = RenderedControls(control_frames, make_control_encode_streams(
        len(CAMERAS), dtype=dtype, device=device, checkpoint_path=vae),
        geometry=geo, latent_patch_size=spec.latent_patch_size)
    prompts = prompt_token_ids(sample, pixel_frames=horizon if scene == "residential" else PERIOD,
                               fps=FPS, tokenizer_path=tokenizer)
    rollout = ChunkRollout(network, geometry=geo, control_tokens=provider, condition_tokens=initial,
                           text_ids=prompts.text_ids, view_text_tokens=prompts.view_text_tokens,
                           seed=0, fps=FPS, t_list=denoise_schedule(spec.fixed_step_t_list, DEFAULT_DENOISE_STEPS),
                           history_frames=DEFAULT_HISTORY_FRAMES, token_frames=DEFAULT_HISTORY_FRAMES,
                           attention_impl=attention_implementation(flex=True), maskless_attention=True,
                           attention_scope=DEFAULT_ATTENTION_SCOPE,
                           decomposed_temporal_window_seconds=DEFAULT_TEMPORAL_WINDOW_SECONDS)
    decode = make_multiview_chunk_decoder(num_views=len(CAMERAS), dtype=dtype, device=device)
    trace = Trace(folder, "cosmos", seconds, cameras=list(CAMERAS), view_size=list(SIZE), seed=0,
                  model=MODEL, model_revision=MODEL_REV, engine_revision=ENGINE_REV, **source,
                  tokenizer_revision=TOKENIZER_REV, wan_revision=WAN_REV, gpu=torch.cuda.get_device_name(),
                  gpu_memory_bytes=torch.cuda.get_device_properties(device).total_memory,
                  torch=str(torch.__version__), cuda=torch.version.cuda, period_frames=None if wsm_end=="continuous" else PERIOD,
                  control_offset=1, initial_frames_discarded=1, history_latents=DEFAULT_HISTORY_FRAMES,
                  captions=captions, wsm_end=wsm_end)
    decoded_to = 0
    with Movie(folder / "drive.mp4", 2 * SIZE[0], SIZE[1]) as movie:
        while not rollout.is_finished:
            step, _ = rollout.step()
            if step.start != max(1, decoded_to):
                raise RuntimeError(f"Discontinuous latent chunk at {step.start}")
            views = decode(rollout.latent_for(decoded_to, step.end))
            # The decoder returns [view, time, channel, height, width] in [-1,1].
            frames = views.permute(1, 3, 0, 4, 2).reshape(-1, SIZE[1], 2 * SIZE[0], 3)
            raw_count = len(frames)
            if not torch.isfinite(frames).all().item():
                raise RuntimeError("Non-finite Sim-Auto output")
            first = 1 if decoded_to == 0 else 0
            keep = min(raw_count - first, target - movie.count)
            if keep <= 0:
                raise RuntimeError("Empty generation step")
            pixels = (frames[first:first+keep].clamp(-1, 1).add(1).mul(127.5).round()
                      .to(torch.uint8).cpu().numpy())
            for pair in pixels:
                movie.add(pair)
            trace.record(keep, latent_from=step.start, latent_to=step.end, raw_frames=raw_count,
                         control_until=provider.next_frame, passes=step.denoising_passes,
                         clean_pass=bool(step.clean_pass), memory_tokens=step.memory_tokens)
            decoded_to = step.end
    trace.manifest["peak_gpu_tensor_bytes"] = torch.cuda.max_memory_allocated(device)
    if scene == "residential":
        write_json(folder / "control-indices.json", calls)
    trace.finish()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--seconds", type=int, required=True, choices=range(4, 3601), metavar="4..3600")
    parser.add_argument("--scene", choices=("daytime","residential"), default="daytime")
    parser.add_argument("--wsm-end", choices=("loop", "hold", "continuous"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if any(args.out.iterdir()):
        parser.error("--out must be empty to start a new rollout")
    ending = args.wsm_end or ("continuous" if args.scene == "residential" else "loop")
    if args.scene == "daytime" and ending == "continuous":
        parser.error("Use --scene residential for a continuous drive longer than the 10-second sample")
    generate(args.out, args.cache, args.seconds, ending, args.scene)
