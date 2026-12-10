# Reproducible environment for training + inference of My VLA (Module 1).
# NOTE: verify the base-image tag against your driver / CUDA version before long runs:
#   docker run --rm --gpus all <image> python -c "import torch;print(torch.cuda.is_available())"
ARG BASE_IMAGE=pytorch/pytorch:2.8.0-cuda12.6-cudnn9-runtime
FROM ${BASE_IMAGE}

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/workspace/.hf_cache

WORKDIR /workspace/my_vla_model

# System libs needed by PyAV / matplotlib
RUN apt-get update && apt-get install -y --no-install-recommends \
        git ffmpeg libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Install python deps first (better layer caching). torch is already in the base image.
COPY requirements.txt .
RUN grep -v -E "^torch" requirements.txt > /tmp/req_notorch.txt && pip install -r /tmp/req_notorch.txt

# Install the project
COPY . .
RUN pip install -e .

# Dataset/checkpoints/results are mounted, never baked into the image:
#   docker run --gpus all -v $PWD/data:/workspace/my_vla_model/data \
#       -v $PWD/checkpoints:/workspace/my_vla_model/checkpoints \
#       -v $PWD/results:/workspace/my_vla_model/results \
#       -e HF_TOKEN=$HF_TOKEN my-vla python scripts/train.py
ENTRYPOINT ["python"]
CMD ["scripts/run_inference.py", "--help"]
