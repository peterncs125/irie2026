# External models and data

Tasks 1 and 2 use only open-weight models that run locally; nothing is sent to a closed model or an API.
They download from Hugging Face on first use (`scripts/setup.sh`, `task1_final/four_rewriters.py`,
`task1_final/run_final.sh`). The Research Exploration section additionally reports a comparison with GPT
sessions (see `runs/20261226_research/README.md`); those outputs are not part of any submission.

| model / data | licence | task | used for |
|---|---|---|---|
| [LAION-CLAP](https://huggingface.co/lukewys/laion_clap) (`630k-audioset-fusion-best.pt`, `music_speech_audioset_epoch_15_esc_89.98.pt`) | CC0 1.0 | 1 | two audio-text models |
| [PE-AV large](https://huggingface.co/facebook/pe-av-large) | Apache 2.0 | 1 | third audio-text model |
| [Qwen2-Audio-7B-Instruct](https://huggingface.co/Qwen/Qwen2-Audio-7B-Instruct) | Apache 2.0 | 1 | clip captions |
| [Audio Flamingo 3](https://huggingface.co/nvidia/audio-flamingo-3-hf) | NVIDIA OneWay Noncommercial | 1 | clip captions |
| [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) | Apache 2.0 | 1 | query rewriting |
| Qwen4-35B-A3B, Q8_0 GGUF (`ggml-org/Qwen4-35B-A3B-GGUF`) | Apache 2.0 | 1 final, research | query rewriting (second ranker) |
| Qwen3.8-27B, Q8_0 GGUF (`bartowski/Qwen3.8-27B-GGUF`) | Apache 2.0 | 1 final, research | query rewriting (third ranker) |
| Muse Glimmer 1.5 30B, Q8_0 GGUF (`ggml-org/Muse-Glimmer-1.5-30B-GGUF`) | see the model card | 1 final, research | query rewriting (fourth ranker) |
| [bge-reranker-v2-m3](https://huggingface.co/BAAI/bge-reranker-v2-m3) | Apache 2.0 | 1 final | cross-encoder re-ranking of the top 20 (post against clip captions) |
| [llama.cpp](https://github.com/ggml-org/llama.cpp), tag `b13019` | MIT | 1 final, research | serves the three GGUF rewriters locally |
| [bge-m3](https://huggingface.co/BAAI/bge-m3) | MIT | 1, 2 | matching queries against captions and transcripts |
| [faster-whisper large-v3](https://huggingface.co/Systran/faster-whisper-large-v3) | MIT | 2 | speech transcripts |
| [SigLIP 2 so400m-patch16-384](https://huggingface.co/google/siglip2-so400m-patch16-384) | Apache 2.0 | 2 | frame embeddings |
| [Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct) | Apache 2.0 | 2 | video captions, re-ranking |
| [RWS-Bench](https://huggingface.co/datasets/jingjin412/rws-bench-corpus) | audio: per-clip CC licences (`data/audio/ATTRIBUTION.csv`); labels: CC BY-NC 4.0 | 1 | corpus, queries, judgments (from the course) |
| Short Video Retrieval Challenge | non-commercial teaching use (from the course) | 2 | videos, queries, answers |

**Not used.** No external training data and no online lookups. The LoRA fine-tuning of PE-AV's text
encoder (Task 1 final) uses only the competition's training labels and captions generated from the
competition's own clips. Freesound metadata of the
audio clips was deliberately not used: linking the anonymised clips back to Freesound would
reconstruct what the organisers removed, which the "no answer leakage" rule forbids. No
attempt is made to identify the source of any video.
