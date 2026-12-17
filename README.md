# TP06 — Khmer Spark-TTS Docker Deployment

**Student:** DOEUN Bunheng · **Class:** I5_AMS_A · **School:** Institute of Technology of Cambodia (ITC)

Deploy a fine-tuned Khmer Text-to-Speech model with **Docker Compose** and an **NVIDIA GPU**.

- **Model:** [theanthefinest/Khmer-Spark-TTS](https://huggingface.co/theanthefinest/Khmer-Spark-TTS) — Spark-TTS 0.5B fine-tuned on ~4 h of Khmer speech (OpenSLR SLR42, 16 speakers)
- **Base architecture:** [SparkAudio/Spark-TTS-0.5B](https://huggingface.co/SparkAudio/Spark-TTS-0.5B) (LLM + BiCodec codec + wav2vec2 feature extractor)
- **UI:** Gradio (text → speech with gender / pitch / speed control)

---

## Project Structure

```
├── app.py               # Gradio app (adapted from the official HF Space)
├── Dockerfile           # CUDA 12.8 + PyTorch 2.8 runtime image
├── docker-compose.yml   # GPU reservation, port 7860, model volume mount
├── requirements.txt     # Pinned Python dependencies
├── .dockerignore
└── pretrained_models/   # NOT committed — downloaded locally (see below)
    └── Spark-TTS-0.5B/
        ├── config.yaml
        ├── BiCodec/                 # frozen audio codec (base model)
        ├── wav2vec2-large-xlsr-53/  # frozen feature extractor (base model)
        └── LLM/                     # fine-tuned Khmer LLM + tokenizer
```

## Prerequisites

- Docker Desktop (WSL2 backend) with GPU support enabled
- NVIDIA GPU + driver (tested on RTX 4060 Laptop, 8 GB VRAM)
- ~10 GB free disk (models ≈ 3.5 GB + Docker image ≈ 12 GB)

Verify GPU passthrough:

```bash
docker run --rm --gpus all pytorch/pytorch:2.8.0-cuda12.8-cudnn9-runtime \
  python -c "import torch; print(torch.cuda.is_available())"
```

## 1. Download the Models

```bash
pip install -U "huggingface_hub[cli]"

# Fine-tuned Khmer LLM + tokenizer
hf download theanthefinest/Khmer-Spark-TTS \
  --include config.json generation_config.json model.safetensors tokenizer.json \
            tokenizer_config.json vocab.json merges.txt added_tokens.json \
            special_tokens_map.json chat_template.jinja \
  --local-dir pretrained_models/Spark-TTS-0.5B/LLM

# Frozen base components (codec, wav2vec2, config)
hf download SparkAudio/Spark-TTS-0.5B \
  --include "config.yaml" "BiCodec/*" "wav2vec2-large-xlsr-53/*" \
  --local-dir pretrained_models/Spark-TTS-0.5B
```

The weights are mounted read-only into the container — they are **not** baked into the image.

## 2. Run

```bash
docker compose up -d --build
```

First start takes ~80 s while the model loads onto the GPU. Open:

**http://localhost:7860**

Enter Khmer text (≤ 300 characters), choose gender / pitch / speed, and click **Generate Speech**.

## Useful Commands

```bash
docker compose logs -f      # follow logs
docker compose restart      # restart app
docker compose down         # stop and remove container
docker compose up -d --build  # rebuild after code changes
```

## Configuration

| Variable | Default | Description |
|---|---|---|
| `MODEL_DIR` | `/app/pretrained_models/Spark-TTS-0.5B` | Model location (compose mounts `./pretrained_models`) |
| `SPARK_CODE_DIR` | `/app/Spark-TTS` | Pinned Spark-TTS source (commit `2f1ea90`) |
| `DEVICE` | `cuda` | `cuda` or `cpu` (CPU is much slower) |
| `PORT` | `7860` | Gradio server port |

GPU access is requested via `deploy.resources.reservations.devices` in `docker-compose.yml`.

## API Usage

The Gradio endpoint is also callable programmatically:

```bash
curl -X POST http://localhost:7860/gradio_api/call/generate_speech \
  -H "Content-Type: application/json" \
  -d '{"data": ["សួស្តី! តើអ្នកសុខសប្បាយជាទេ?", "female", "moderate", "moderate"]}'
# -> {"event_id": "..."}

curl http://localhost:7860/gradio_api/call/generate_speech/<event_id>
# -> SSE stream with the generated 16 kHz WAV file
```

## How It Works

1. Khmer text is wrapped with control tokens (gender, pitch, speed) and fed to the fine-tuned 0.5B LLM.
2. The LLM autoregressively generates **BiCodec semantic tokens**.
3. The frozen BiCodec decoder reconstructs the waveform at 16 kHz.

Inference takes ~10 s for a short sentence on an RTX 4060.

## Troubleshooting

- **`Unrecognized model` / `HeaderTooLarge`** — model files missing or corrupted; re-download and verify sizes.
- **Container restarts during model load** — WSL2 memory pressure; allocate more RAM to Docker/WSL2 or close other GPU apps.
- **Port 7860 already in use** — change the mapping in `docker-compose.yml` (e.g. `"7861:7860"`).
- **No GPU inside container** — ensure Docker Desktop is on the WSL2 backend and `docker run --gpus all` works.

## License & Ethics

The model inherits the **CC BY-NC-SA 4.0** license from Spark-TTS (non-commercial use). Do **not** use the reference-voice mode to imitate a real person without their consent.
