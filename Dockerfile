# ── Multi-stage build ────────────────────────────────────────────
#   builder: exports ONNX models (needs PyTorch temporarily)
#   runtime: lightweight image with ONNX Runtime only

# ── Stage 1: Export models from PyTorch → ONNX ──────────────────
FROM python:3.13-slim AS builder

WORKDIR /build

# Copy entire project (needed for export scripts)
COPY . .

# Install build dependencies (heavy — PyTorch + transformers)
RUN pip install --no-cache-dir -r requirements.txt
RUN pip install --no-cache-dir onnx onnxscript

# Export vision + text encoders to ONNX, then quantize to int8
RUN PYTHONIOENCODING=utf-8 python src/model/export_onnx.py
RUN PYTHONIOENCODING=utf-8 python src/model/quantize.py
RUN PYTHONIOENCODING=utf-8 python src/model/export_text_onnx.py

# Save tokenizer as standalone JSON
RUN python -c "\
from transformers import CLIPTokenizer; \
tok = CLIPTokenizer.from_pretrained('openai/clip-vit-base-patch32'); \
tok.save_pretrained('models/tokenizer'); \
print('Tokenizer saved')"

# Also save projection weights (export_onnx.py handles this)

# ── Stage 2: Runtime — no PyTorch ───────────────────────────────
FROM python:3.13-slim

WORKDIR /app

# Install lightweight runtime dependencies only
RUN pip install --no-cache-dir \
    onnxruntime \
    numpy \
    Pillow \
    requests \
    tokenizers \
    opencv-python-headless

# Copy models from builder (ONNX files, projection, tokenizer)
COPY --from=builder /build/models/ ./models/

# Copy application source
COPY src/ ./src/
COPY scripts/ ./scripts/

# Environment for Immich connection
ENV IMMICH_SERVER_URL=""
ENV IMMICH_API_KEY=""
ENV IMMICH_EMAIL=""
ENV IMMICH_PASSWORD=""

# Default: show help
ENTRYPOINT ["python", "-m", "src.bridge.watcher"]
CMD ["--help"]