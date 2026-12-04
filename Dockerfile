FROM python:3.12-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/.hf_cache \
    PYTHONPATH=/app

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        cmake \
        g++ \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install CPU-only PyTorch first to keep container footprint lean, then remaining dependencies
COPY requirements.txt /app/requirements.txt
RUN pip install --upgrade pip && \
    pip install --index-url https://download.pytorch.org/whl/cpu torch && \
    grep -v '^torch' /app/requirements.txt > /tmp/req_no_torch.txt && \
    pip install --no-deps presidio-analyzer && \
    grep -v '^presidio-analyzer' /tmp/req_no_torch.txt > /tmp/req_rest.txt && \
    pip install -r /tmp/req_rest.txt spacy && \
    python -m spacy download en_core_web_sm && \
    rm -f /tmp/req_no_torch.txt /tmp/req_rest.txt

# Copy repository source and compile Stage 1 C++17 fast-path scanner via pybind11
COPY . /app
RUN python cpp_scanner/setup.py build_ext --inplace

# Pre-build INT8 ONNX model artifact if not mounted/bundled at build time
RUN if [ ! -f /app/model/artifacts/struct_deberta_int8.onnx ]; then \
        python -m model.train --num-samples 3200 --epochs 3 --batch-size 16 && \
        python -m model.export_onnx --parity-samples 80 && \
        rm -rf /app/model/checkpoints /app/.hf_cache; \
    fi

# Enforce 100% offline execution at runtime
ENV HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1

CMD ["pytest", "-v", "tests/test_pipeline.py"]
