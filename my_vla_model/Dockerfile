# syntax=docker/dockerfile:1
# My VLA (Module 1) on Ubuntu 24.04 - one image for training, evaluation, inference and benchmarking.
#
#   CPU image (default, small):   docker build -t my-vla:cpu .
#   GPU image (NVIDIA, CUDA 12.6): docker build -t my-vla:gpu --build-arg TORCH_FLAVOR=cu126 .
#
# Ubuntu 24.04 provides the OS and system Python 3.12; PyTorch comes from the official PyTorch wheel index
# (the CUDA wheels bundle their own CUDA runtime, so no CUDA base image is needed - the host only needs the
# NVIDIA driver + NVIDIA Container Toolkit and `--gpus all`).
FROM ubuntu:24.04

ARG TORCH_FLAVOR=cpu            # cpu | cu126 | cu128   (must exist on https://download.pytorch.org/whl/)
ARG RUN_TESTS=1                 # 1 = run the test-suite during the build and fail the build if it breaks
ARG UID=1000
ARG GID=1000

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:$PATH \
    HF_HOME=/home/vla/.cache/huggingface \
    MY_VLA_ROOT=/workspace/my_vla_model \
    MY_VLA_DATASET_DIR=/data/physicalai_av \
    TOKENIZERS_PARALLELISM=false \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility

# ---- 1) system packages ---------------------------------------------------------------------------------
#  python3-venv/pip/dev : Python 3.12 + virtualenv (Ubuntu 24.04 forbids system-wide pip installs)
#  ffmpeg, libgl1, libglib2.0-0t64 : mp4 camera decoding (PyAV) and matplotlib/Pillow runtime libs
#  git : pip VCS installs (e.g. Alpamayo later);  tini : clean signal handling / no zombie processes
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates curl git tini ffmpeg libgl1 libglib2.0-0t64 \
        python3 python3-venv python3-pip python3-dev \
    && rm -rf /var/lib/apt/lists/*

# ---- 2) unprivileged user (ubuntu:24.04 already has user "ubuntu" with UID 1000 -> replace it) ----------------
RUN (u=$(getent passwd ${UID} | cut -d: -f1); [ -n "$u" ] && userdel -r "$u" || true) \
    && (g=$(getent group ${GID} | cut -d: -f1); [ -n "$g" ] && groupdel "$g" || true) \
    && groupadd -g ${GID} vla && useradd -m -u ${UID} -g ${GID} -s /bin/bash vla \
    && mkdir -p /workspace/my_vla_model/data /workspace/my_vla_model/checkpoints /workspace/my_vla_model/results \
       /data/physicalai_av "${HF_HOME}" \
    && chown -R vla:vla /workspace /data /home/vla

# ---- 3) Python environment ---------------------------------------------------------------------------------
RUN python3 -m venv /opt/venv && pip install --upgrade pip wheel
RUN pip install torch --index-url "https://download.pytorch.org/whl/${TORCH_FLAVOR}"

WORKDIR /workspace/my_vla_model

# dependencies before code -> this layer stays cached while you edit source files
COPY requirements.txt .
RUN grep -v -E "^torch|^#|^$" requirements.txt > /tmp/req.txt && pip install -r /tmp/req.txt

# ---- 4) the project ---------------------------------------------------------------------------------------
# only code + small experiment-defining files go into the image (data/, checkpoints/, results/ never do)
COPY pyproject.toml README.md ./
COPY src/ src/
COPY scripts/ scripts/
COPY configs/ configs/
COPY tests/ tests/
COPY docs/ docs/
RUN pip install --no-deps -e . && chown -R vla:vla /workspace

# build-time self-test: imports + (optionally) the whole test-suite; a broken image never gets built
RUN python -c "import torch, transformers, scipy, pandas, pyarrow, PIL, yaml, matplotlib, tqdm; \
import vla, training, evaluation, inference, benchmark; \
print('torch', torch.__version__, '| cuda build:', torch.version.cuda)" \
    && if [ "${RUN_TESTS}" = "1" ]; then python -m pytest -q -p no:cacheprovider; fi

# ---- 5) entrypoint ----------------------------------------------------------------------------------------
COPY docker/entrypoint.sh /usr/local/bin/entrypoint.sh
RUN chmod +x /usr/local/bin/entrypoint.sh
USER vla

# Datasets, checkpoints, results and the Hugging Face cache are mounted volumes, never baked into the image.
VOLUME ["/workspace/my_vla_model/data", "/workspace/my_vla_model/checkpoints", "/workspace/my_vla_model/results", "/data/physicalai_av", "/home/vla/.cache/huggingface"]

ENTRYPOINT ["/usr/bin/tini", "--", "/usr/local/bin/entrypoint.sh"]
CMD ["help"]
