"""Caption every video with an open vision-language model (Qwen3-VL). Cached, resumable.

    uv run python -m src.task2.experts.caption_video                # all videos
    uv run python -m src.task2.experts.caption_video --limit 50     # timing check

The model sees N_FRAMES evenly spaced frames with their timestamps (the same frames as the
frame expert) and writes one English description: setting, people, actions in order,
on-screen text, and the kind of video. Speech is not given; the transcript expert covers it.
Output: cache/video/captions_<tag>/<video_id>.json = {"caption": ...}
Decoding is greedy, so re-running gives the same captions.
"""
import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from tqdm import tqdm

from src.common.device import pick_device, require_gpu_placement
from src.common.paths import CACHE
from src.task2 import data
from src.task2.experts.frames import N_FRAMES, decode_frames

DEFAULT_MODEL = "Qwen/Qwen3-VL-4B-Instruct"
PROMPT_VERSION = "v1"  # part of the cache tag; change it whenever PROMPT changes
MAX_NEW_TOKENS = 256

PROMPT = ("Describe this short video in English so that someone could find it from a description. "
          "Cover: the kind of video (for example tutorial, vlog, compilation, game footage, animation, "
          "dashcam, sports clip); the setting; the people, animals or characters and what they look "
          "like (clothing, colours); what happens, in order; and any on-screen text, quoted and "
          "translated to English if needed. Be specific and factual. Write one paragraph.")


def caption_tag(model_name=DEFAULT_MODEL, version=PROMPT_VERSION):
    return f"{model_name.split('/')[-1]}_{version}"


def cache_dir(tag):
    return CACHE / "video" / f"captions_{tag}"


def load_captions(video_ids, tag):
    """{video_id: caption}; fails if any video is not captioned yet."""
    d = cache_dir(tag)
    missing = [v for v in video_ids if not (d / f"{v}.json").exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} videos not captioned in {d}; run src.task2.experts.caption_video")
    return {v: json.loads((d / f"{v}.json").read_text())["caption"] for v in video_ids}


class Qwen3VL:
    """Qwen3-VL loaded in bf16 on the GPU, fed with frames from decode_frames."""

    def __init__(self, name):
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
        self.processor = AutoProcessor.from_pretrained(name)
        cuda = pick_device() == "cuda"
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            name, dtype=torch.bfloat16 if cuda else torch.float32, device_map="auto" if cuda else "cpu").eval()
        require_gpu_placement(self.model, name)

    def inputs(self, frames, frame_numbers, fps, text):
        """Model inputs for one video followed by `text`, as a single user turn."""
        from transformers.video_utils import VideoMetadata
        conversation = [{"role": "user", "content": [{"type": "video"}, {"type": "text", "text": text}]}]
        prompt = self.processor.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False)
        # Frames are decoded by decode_frames (no torchcodec needed); the metadata gives the
        # model each frame's timestamp, which Qwen3-VL writes into the prompt.
        meta = VideoMetadata(total_num_frames=len(frames), fps=fps, frames_indices=frame_numbers,
                             duration=frame_numbers[-1] / fps)
        inputs = self.processor(text=[prompt], videos=[np.stack([np.asarray(f) for f in frames])],
                                video_metadata=[meta], do_sample_frames=False, return_tensors="pt")
        return inputs.to(self.model.device)


class Qwen3VLCaptioner(Qwen3VL):
    def caption(self, frames, frame_numbers, fps):
        inputs = self.inputs(frames, frame_numbers, fps, PROMPT)
        with torch.no_grad():
            gen = self.model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
        return self.processor.batch_decode(gen[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--limit", type=int, help="only the first N videos")
    args = ap.parse_args()

    out = cache_dir(caption_tag(args.model))
    out.mkdir(parents=True, exist_ok=True)
    ids = data.load_video_ids()[: args.limit]
    todo = [v for v in ids if not (out / f"{v}.json").exists()]
    print(f"{len(ids) - len(todo)} cached, {len(todo)} to caption -> {out}")
    if not todo:
        return
    model = Qwen3VLCaptioner(args.model)
    start = time.time()
    # One worker decodes the next video while the GPU captions the current one.
    with ThreadPoolExecutor(1) as pool:
        nxt = pool.submit(decode_frames, data.video_path(todo[0]), N_FRAMES)
        for i, v in enumerate(tqdm(todo)):
            frames, numbers, fps = nxt.result()
            if i + 1 < len(todo):
                nxt = pool.submit(decode_frames, data.video_path(todo[i + 1]), N_FRAMES)
            text = model.caption(frames, numbers, fps)
            (out / f"{v}.json").write_text(json.dumps({"caption": text}, ensure_ascii=False))
    print(f"{(time.time() - start) / len(todo):.1f} s per video")


if __name__ == "__main__":
    main()
