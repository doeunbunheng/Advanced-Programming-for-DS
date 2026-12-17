import logging
import os
import sys
from pathlib import Path

import gradio as gr
import numpy as np
import torch

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent
MODEL_DIR = Path(os.getenv("MODEL_DIR", str(ROOT / "pretrained_models" / "Spark-TTS-0.5B")))
SPARK_CODE_DIR = Path(os.getenv("SPARK_CODE_DIR", str(ROOT / "Spark-TTS")))

if str(SPARK_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(SPARK_CODE_DIR))

from cli.SparkTTS import SparkTTS

if not (MODEL_DIR / "LLM").is_dir():
    raise RuntimeError(
        f"Model directory not found: {MODEL_DIR}. "
        "Download Khmer-Spark-TTS weights and Spark-TTS-0.5B components first."
    )

if os.getenv("DEVICE"):
    DEVICE = torch.device(os.getenv("DEVICE"))
else:
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

logger.info("Loading Khmer Spark-TTS model from %s on %s ...", MODEL_DIR, DEVICE)

model = SparkTTS(
    model_dir=str(MODEL_DIR),
    device=DEVICE,
)

model.model.eval()

logger.info("Khmer Spark-TTS loaded successfully!")


def generate_speech(text, gender, pitch, speed):

    if not text or not text.strip():
        raise gr.Error("Please enter Khmer text.")

    text = text.strip()

    if len(text) > 300:
        raise gr.Error("Please limit your input to 300 characters.")

    try:
        logger.info("Generating Khmer speech...")

        with torch.inference_mode():
            audio = model.inference(
                text=text,
                gender=gender,
                pitch=pitch,
                speed=speed,
            )

        if isinstance(audio, torch.Tensor):
            audio = audio.detach().float().cpu().numpy()

        audio = np.asarray(audio, dtype=np.float32).squeeze()

        if audio.size == 0:
            raise ValueError("The model returned empty audio.")

        audio = np.clip(audio, -1.0, 1.0)

        return int(model.sample_rate), audio

    except Exception as error:
        logger.exception("Speech generation failed")
        raise gr.Error(f"Speech generation failed: {error}") from error


with gr.Blocks(
    title="Khmer Spark-TTS",
    theme=gr.themes.Soft(),
) as demo:

    gr.Markdown(
        """
        # Khmer Spark-TTS

        ### Khmer Text-to-Speech Generation

        Generate natural Khmer speech using a fine-tuned
        Spark-TTS 0.5B model.

        Enter Khmer text and customize your generated voice.
        """
    )

    with gr.Row():

        with gr.Column(scale=2):

            text_input = gr.Textbox(
                label="Khmer Text",
                placeholder="សួស្តី! សូមសាកល្បងបង្កើតសំឡេងខ្មែរ។",
                lines=5,
                max_lines=8,
            )

            with gr.Row():

                gender_input = gr.Radio(
                    choices=["female", "male"],
                    value="female",
                    label="Gender",
                )

                pitch_input = gr.Dropdown(
                    choices=[
                        "very_low",
                        "low",
                        "moderate",
                        "high",
                        "very_high",
                    ],
                    value="moderate",
                    label="Pitch",
                )

                speed_input = gr.Dropdown(
                    choices=[
                        "very_low",
                        "low",
                        "moderate",
                        "high",
                        "very_high",
                    ],
                    value="moderate",
                    label="Speed",
                )

            generate_button = gr.Button(
                "Generate Speech",
                variant="primary",
            )

            audio_output = gr.Audio(
                label="Generated Khmer Audio",
                type="numpy",
            )

    generate_button.click(
        fn=generate_speech,
        inputs=[
            text_input,
            gender_input,
            pitch_input,
            speed_input,
        ],
        outputs=audio_output,
    )

    gr.Examples(
        examples=[
            [
                "សួស្តី! តើអ្នកសុខសប្បាយជាទេ?",
                "female",
                "moderate",
                "moderate",
            ],
            [
                "ប្រទេសកម្ពុជាមានវប្បធម៌ដ៏សម្បូរបែប។",
                "male",
                "moderate",
                "moderate",
            ],
            [
                "ខ្ញុំស្រឡាញ់ភាសាខ្មែរ និងប្រទេសកម្ពុជា។",
                "female",
                "high",
                "moderate",
            ],
        ],
        inputs=[
            text_input,
            gender_input,
            pitch_input,
            speed_input,
        ],
    )

    gr.Markdown(
        """
        ---

        **Model:** [Khmer Spark-TTS](https://huggingface.co/theanthefinest/Khmer-Spark-TTS)

        **Base architecture:** [Spark-TTS](https://github.com/SparkAudio/Spark-TTS)
        """
    )

demo.queue()

demo.launch(
    server_name="0.0.0.0",
    server_port=int(os.getenv("PORT", "7860")),
)
