# External models and data

Every model is open-weight and runs locally; no closed models or model APIs are used anywhere.
Models are downloaded from Hugging Face on first use; `scripts/setup.sh` triggers all downloads.

## Task 1 (text → audio)
| name | licence | used for |
|---|---|---|
| [LAION-CLAP](https://huggingface.co/lukewys/laion_clap) checkpoints `630k-audioset-fusion-best.pt` and `music_speech_audioset_epoch_15_esc_89.98.pt` | CC0 1.0 | two of the three audio-text models (audio and query embeddings) |
| [PE-AV large](https://huggingface.co/facebook/pe-av-large) (Meta Perception Encoder Audio-Visual) | Apache 2.0 | third audio-text model |
| [Qwen2-Audio-7B-Instruct](https://huggingface.co/Qwen/Qwen2-Audio-7B-Instruct) | Apache 2.0 | clip captions |
| [Audio Flamingo 3](https://huggingface.co/nvidia/audio-flamingo-3-hf) | NVIDIA OneWay Noncommercial | clip captions |
| [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) | Apache 2.0 | rewriting queries into sound descriptions |
| [bge-m3](https://huggingface.co/BAAI/bge-m3) | MIT | text embeddings for matching queries against captions |
| [RWS-Bench](https://huggingface.co/datasets/jingjin412/rws-bench-corpus) | audio: per-clip Creative Commons licences (`data/audio/ATTRIBUTION.csv`); labels: CC BY-NC 4.0 | the task's corpus, queries and training judgments (provided by the course) |

## Task 2 (text → video)
| name | licence | used for |
|---|---|---|
| [faster-whisper large-v3](https://huggingface.co/Systran/faster-whisper-large-v3) | MIT | speech transcripts |
| [SigLIP 2 so400m-patch16-384](https://huggingface.co/google/siglip2-so400m-patch16-384) | Apache 2.0 | frame and query embeddings |
| [Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct) | Apache 2.0 | video captions and re-ranking the top 20 |
| [bge-m3](https://huggingface.co/BAAI/bge-m3) | MIT | matching queries against transcripts and captions |
| Short Video Retrieval Challenge data | provided by the course for non-commercial teaching use | the task's videos, queries and answers |

## Not used
No external datasets were used for training, and no online lookups are made. In particular, Freesound metadata (titles, tags,
descriptions) of the corpus clips was deliberately not used: linking the anonymised clips back
to Freesound would reconstruct information the organisers removed, which the "no answer
leakage" rule forbids. Likewise, no attempt is made to identify the source of any Task 2
video; the video files carry no titles or other metadata.

Models tried during development but not part of the final method (Qwen2.5-32B/14B,
Qwen3-Omni-30B Captioner, Qwen3-Embedding-4B, PE-AV small/base, further LAION-CLAP
checkpoints) are listed with their results in `task1_results.md`.
