FROM pytorch/pytorch:2.8.0-cuda12.8-cudnn9-runtime

ARG SPARK_TTS_COMMIT=2f1ea9082400547242641f5271b6f941c9f439d1

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    GRADIO_ANALYTICS_ENABLED=False \
    HF_HUB_OFFLINE=1 \
    MODEL_DIR=/app/pretrained_models/Spark-TTS-0.5B \
    SPARK_CODE_DIR=/app/Spark-TTS \
    PORT=7860

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends git libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

RUN git init /app/Spark-TTS \
    && cd /app/Spark-TTS \
    && git remote add origin https://github.com/SparkAudio/Spark-TTS.git \
    && git fetch --depth 1 origin ${SPARK_TTS_COMMIT} \
    && git checkout FETCH_HEAD

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

COPY app.py /app/app.py

EXPOSE 7860

CMD ["python", "app.py"]
