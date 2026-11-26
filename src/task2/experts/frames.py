"""Frame expert: embed evenly spaced frames of every video with an image-text model.

    uv run python -m src.task2.experts.frames                 # all videos
    uv run python -m src.task2.experts.frames --limit 20      # smoke test

Each video gives N_FRAMES frames at evenly spaced times; each frame is embedded with SigLIP 2.
Output: cache/video/frames_<tag>/<video_id>.npy, an (N_FRAMES, D) float16 array of
L2-normalised frame embeddings. Cached per video, so an interrupted run resumes.
A query is scored against a video by its best-matching frame (`scores`).
"""
import argparse
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from tqdm import tqdm

from src.common.device import pick_device
from src.common.paths import CACHE
from src.task2 import data

MODEL = "google/siglip2-so400m-patch16-384"
TAG = "siglip2_so400m_f16"
N_FRAMES = 16  # about one frame every 2 s at the median length of 35 s
# SigLIP models are trained with text padded to exactly 64 tokens; other padding hurts.
TEXT_LEN = 64


def cache_dir(tag=TAG):
    return CACHE / "video" / f"frames_{tag}"


def decode_frames(path, n=N_FRAMES):
    """(n RGB PIL frames, their frame numbers, frames per second) at evenly spaced times.

    Takes the frame nearest the middle of each of n equal segments. Decodes every frame and
    picks from them; at 640 px and at most 3 min this is fast and avoids keyframe-seek inaccuracy.
    """
    import av
    with av.open(str(path)) as c:
        stream = c.streams.video[0]
        stream.thread_type = "AUTO"
        frames = [(f.time, f) for f in c.decode(stream) if f.time is not None]
    if not frames:
        raise ValueError(f"no decodable video frames in {path}")
    times = np.array([t for t, _ in frames])
    targets = times[0] + (times[-1] - times[0]) * (np.arange(n) + 0.5) / n
    picks = np.abs(times[None, :] - targets[:, None]).argmin(axis=1)
    span = times[-1] - times[0]
    fps = (len(frames) - 1) / span if span > 0 else 1.0
    return [frames[i][1].to_image() for i in picks], picks.tolist(), fps


def sample_frames(path, n=N_FRAMES):
    """n RGB PIL frames at evenly spaced times (see decode_frames)."""
    return decode_frames(path, n)[0]


def _features(out):
    """transformers returns a tensor from get_*_features in some versions, an output object in others."""
    return out if torch.is_tensor(out) else out.pooler_output


class Siglip:
    def __init__(self, name=MODEL):
        from transformers import AutoModel, AutoProcessor
        self.device = pick_device()
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.model = AutoModel.from_pretrained(name, dtype=self.dtype).to(self.device).eval()
        self.processor = AutoProcessor.from_pretrained(name)

    @torch.no_grad()
    def images(self, imgs):
        x = self.processor(images=imgs, return_tensors="pt").to(self.device)
        f = _features(self.model.get_image_features(pixel_values=x["pixel_values"].to(self.dtype)))
        return torch.nn.functional.normalize(f.float(), dim=-1).cpu().numpy()

    @torch.no_grad()
    def texts(self, texts, batch=32):
        out = []
        for i in range(0, len(texts), batch):
            x = self.processor(text=texts[i:i + batch], padding="max_length", max_length=TEXT_LEN,
                               truncation=True, return_tensors="pt").to(self.device)
            f = _features(self.model.get_text_features(input_ids=x["input_ids"]))
            out.append(torch.nn.functional.normalize(f.float(), dim=-1).cpu().numpy())
        return np.concatenate(out)


def load_frames(video_ids, tag=TAG):
    """(n_videos, N_FRAMES, D) frame embeddings; fails if any video is not embedded yet."""
    d = cache_dir(tag)
    missing = [v for v in video_ids if not (d / f"{v}.npy").exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} videos have no frame embeddings in {d}; run src.task2.experts.frames")
    return np.stack([np.load(d / f"{v}.npy") for v in video_ids]).astype(np.float32)


def scores(queries, video_ids, tag=TAG):
    """(n_queries, n_videos): cosine similarity of the query to the video's best frame."""
    frames = load_frames(video_ids, tag)
    q = Siglip().texts(queries["query"].tolist())
    return np.einsum("qd,vfd->qvf", q, frames).max(axis=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, help="only the first N videos")
    ap.add_argument("--workers", type=int, default=4, help="threads decoding videos ahead of the GPU")
    args = ap.parse_args()

    out = cache_dir()
    out.mkdir(parents=True, exist_ok=True)
    ids = data.load_video_ids()[: args.limit]
    todo = [v for v in ids if not (out / f"{v}.npy").exists()]
    print(f"{len(ids) - len(todo)} cached, {len(todo)} to embed -> {out}")
    if not todo:
        return
    model = Siglip()
    print("device:", model.device)
    # Decode in chunks: pool.map over all videos would let decoding run arbitrarily far ahead
    # of the GPU and hold every decoded frame in memory.
    chunk = 4 * args.workers
    with ThreadPoolExecutor(args.workers) as pool, tqdm(total=len(todo)) as bar:
        for i in range(0, len(todo), chunk):
            part = todo[i:i + chunk]
            for v, imgs in zip(part, pool.map(lambda v: sample_frames(data.video_path(v)), part)):
                np.save(out / f"{v}.npy", model.images(imgs).astype(np.float16))
                bar.update()


if __name__ == "__main__":
    main()
