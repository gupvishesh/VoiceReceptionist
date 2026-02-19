# ============================================
# Voice Receptionist — Multi-stage Dockerfile
# ============================================
# Build with: docker build --build-arg TARGET=cpu -t voice-receptionist .
# Or:         docker build --build-arg TARGET=gpu -t voice-receptionist-gpu .

ARG TARGET=cpu

# ============================================
# Base Stage — Common dependencies
# ============================================
FROM python:3.11-slim-bookworm AS base

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    DEBIAN_FRONTEND=noninteractive

# System dependencies for audio processing
RUN apt-get update && apt-get install -y --no-install-recommends \
    portaudio19-dev \
    libsndfile1 \
    ffmpeg \
    libasound2-dev \
    pulseaudio \
    espeak-ng \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy requirements first for layer caching
COPY requirements.txt .

# ============================================
# CPU Stage
# ============================================
FROM base AS cpu

# Install CPU-only PyTorch first, then other deps
RUN pip install --no-cache-dir \
    torch --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir -r requirements.txt

# Download spaCy model
RUN python -m spacy download en_core_web_sm

# Copy application code
COPY . .

# Create model cache directory
RUN mkdir -p /app/models

ENV USE_GPU=false \
    WHISPER_COMPUTE_TYPE=int8 \
    MODEL_CACHE_DIR=/app/models

CMD ["python", "-m", "src.main"]

# ============================================
# GPU Stage
# ============================================
FROM nvidia/cuda:12.1.1-cudnn8-runtime-ubuntu22.04 AS gpu-base

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    DEBIAN_FRONTEND=noninteractive

# Install Python 3.11 and audio deps on Ubuntu
RUN apt-get update && apt-get install -y --no-install-recommends \
    software-properties-common && \
    add-apt-repository ppa:deadsnakes/ppa && \
    apt-get update && apt-get install -y --no-install-recommends \
    python3.11 \
    python3.11-venv \
    python3.11-dev \
    python3-pip \
    portaudio19-dev \
    libsndfile1 \
    ffmpeg \
    libasound2-dev \
    pulseaudio \
    espeak-ng \
    && rm -rf /var/lib/apt/lists/*

# Set Python 3.11 as default
RUN update-alternatives --install /usr/bin/python python /usr/bin/python3.11 1 && \
    update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.11 1

WORKDIR /app

COPY requirements.txt .

FROM gpu-base AS gpu

# Install GPU PyTorch with CUDA 12.1, then other deps
RUN pip install --no-cache-dir \
    torch --index-url https://download.pytorch.org/whl/cu121 && \
    pip install --no-cache-dir -r requirements.txt

# Download spaCy model
RUN python -m spacy download en_core_web_sm

COPY . .

RUN mkdir -p /app/models

ENV USE_GPU=true \
    WHISPER_COMPUTE_TYPE=float16 \
    MODEL_CACHE_DIR=/app/models \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility

CMD ["python", "-m", "src.main"]

# ============================================
# Final stage selector
# ============================================
FROM ${TARGET} AS final
