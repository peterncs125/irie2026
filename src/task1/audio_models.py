"""Audio-text embedding models behind one interface, selected by an "audio tag".

Each model embeds audio windows and text into a shared space (L2-normalised vectors), so
a clip can be scored by cosine similarity to a query. The tag names the model and the
window length; cached clip embeddings live in cache/audio/<tag>/.

    tag                 model                                window
    clap_fusion_w10     LAION-CLAP 630k-audioset-fusion      10 s (the encoder's input length)
    clap_msa_w10        LAION-CLAP music_speech_audioset     10 s (larger HTSAT-base encoder,
                                                                   also trained on music/speech)
    clap_630k_w10       LAION-CLAP 630k (no AudioSet)        10 s (different training data)
    clap_ma_w10         LAION-CLAP music_audioset            10 s (HTSAT-base, music + AudioSet)
    peav_{small,base,large}_w30   Meta PE-AV (facebook/pe-av-*)   30 s

PE-AV reads long inputs (text up to 8,192 tokens, audio up to minutes), but windows keep
memory bounded for hour-long clips and let a clip score by its best-matching part.
"""
from functools import lru_cache

import numpy as np
import torch

from src.device import pick_device


def _normalise(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)


class LaionClap:
    sr, window_s = 48000, 10

    def __init__(self, ckpt="630k-audioset-fusion-best.pt", fusion=True, amodel="HTSAT-tiny"):
        from src.task1.clap import load_clap
        self.model = load_clap(ckpt, fusion=fusion, amodel=amodel)

    def embed_audio(self, waves):
        with torch.no_grad():
            return _normalise(self.model.get_audio_embedding_from_data(waves))

    def embed_text(self, texts):
        from src.task1.clap import embed_text
        return embed_text(self.model, texts)


class PeAv:
    sr, window_s = 48000, 30

    def __init__(self, name):
        from transformers import PeAudioVideoModel, PeAudioVideoProcessor
        self.device = pick_device()
        self.processor = PeAudioVideoProcessor.from_pretrained(name)
        dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
        # With transformers 5.24 + timm 1.0, the video branch builds its timm head with 2
        # outputs while the checkpoint has 1024, so 3 video weights fail to load. They are
        # reinitialised here; audio and text weights load normally and are all this class
        # uses. Video retrieval would need that head fixed first.
        self.model = PeAudioVideoModel.from_pretrained(name, dtype=dtype, ignore_mismatched_sizes=True)
        self.model = self.model.to(self.device).eval()

    def _run(self, fn, inputs):
        # The processor returns float32 audio, but PE-AV's audio front end does not cast
        # its input to the model's dtype (bf16 on GPU), so floating tensors are cast here.
        # Token ids and masks are integer/bool and stay as they are.
        dtype = self.model.dtype
        inputs = {k: v.to(self.device, dtype=dtype) if v.is_floating_point() else v.to(self.device)
                  for k, v in inputs.items()}
        with torch.inference_mode():
            return _normalise(fn(**inputs).float().cpu().numpy())

    def embed_audio(self, waves):
        inputs = self.processor(audio=list(waves), sampling_rate=self.sr, return_tensors="pt", padding=True)
        return self._run(self.model.get_audio_embeds, inputs)

    def embed_text(self, texts):
        inputs = self.processor(text=list(texts), return_tensors="pt", padding=True)
        return self._run(self._text_audio_embeds, inputs)

    def _text_audio_embeds(self, input_ids, attention_mask=None, **_):
        """Text embedding in the audio-text space, computed as PeAudioModel.forward does.

        The library's get_text_audio_embeds helpers are broken in transformers 5.24 (one
        calls a missing method, the other reads hidden states it never requested), so the
        same steps are spelled out: last-layer first-token state -> text-audio head.
        """
        audio_model = self.model.audio_model
        out = audio_model.text_model(input_ids=input_ids, attention_mask=attention_mask,
                                     output_hidden_states=True, return_dict=True)
        return audio_model.text_audio_head(out.hidden_states[-1][:, 0])


MODELS = {
    "clap_fusion_w10": LaionClap,
    # Settings for the other checkpoints follow the LAION-CLAP README: neither uses fusion,
    # and the music/speech checkpoints use the larger HTSAT-base audio encoder.
    "clap_msa_w10": lambda: LaionClap("music_speech_audioset_epoch_15_esc_89.98.pt", False, "HTSAT-base"),
    "clap_630k_w10": lambda: LaionClap("630k-best.pt", False, "HTSAT-tiny"),
    "clap_ma_w10": lambda: LaionClap("music_audioset_epoch_15_esc_90.14.pt", False, "HTSAT-base"),
    "peav_small_w30": lambda: PeAv("facebook/pe-av-small"),
    "peav_base_w30": lambda: PeAv("facebook/pe-av-base"),
    "peav_large_w30": lambda: PeAv("facebook/pe-av-large"),
}


@lru_cache(maxsize=1)
def load_audio_model(tag):
    """The model for an audio tag, loaded once per process."""
    if tag not in MODELS:
        raise ValueError(f"unknown audio tag {tag!r}; choose from {sorted(MODELS)}")
    return MODELS[tag]()
