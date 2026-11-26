# External models and data

All models are open-weight and run locally; no closed models or APIs are used. They download
from Hugging Face on first use (`scripts/setup.sh`).

| model / data | licence | task | used for |
|---|---|---|---|
| [LAION-CLAP](https://huggingface.co/lukewys/laion_clap) (`630k-audioset-fusion-best.pt`, `music_speech_audioset_epoch_15_esc_89.98.pt`) | CC0 1.0 | 1 | two audio-text models |
| [PE-AV large](https://huggingface.co/facebook/pe-av-large) | Apache 2.0 | 1 | third audio-text model |
| [Qwen2-Audio-7B-Instruct](https://huggingface.co/Qwen/Qwen2-Audio-7B-Instruct) | Apache 2.0 | 1 | clip captions |
| [Audio Flamingo 3](https://huggingface.co/nvidia/audio-flamingo-3-hf) | NVIDIA OneWay Noncommercial | 1 | clip captions |
| [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) | Apache 2.0 | 1 | query rewriting |
| [bge-m3](https://huggingface.co/BAAI/bge-m3) | MIT | 1, 2 | matching queries against captions and transcripts |
| [faster-whisper large-v3](https://huggingface.co/Systran/faster-whisper-large-v3) | MIT | 2 | speech transcripts |
| [SigLIP 2 so400m-patch16-384](https://huggingface.co/google/siglip2-so400m-patch16-384) | Apache 2.0 | 2 | frame embeddings |
| [Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct) | Apache 2.0 | 2 | video captions, re-ranking |
| [RWS-Bench](https://huggingface.co/datasets/jingjin412/rws-bench-corpus) | audio: per-clip CC licences (`data/audio/ATTRIBUTION.csv`); labels: CC BY-NC 4.0 | 1 | corpus, queries, judgments (from the course) |
| Short Video Retrieval Challenge | non-commercial teaching use (from the course) | 2 | videos, queries, answers |

**Not used.** No external training data and no online lookups. Freesound metadata of the
audio clips was deliberately not used: linking the anonymised clips back to Freesound would
reconstruct what the organisers removed, which the "no answer leakage" rule forbids. No
attempt is made to identify the source of any video.
