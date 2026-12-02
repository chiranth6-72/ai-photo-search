---
type: task
status: closed
labels: wayfinder:task
resolved: 2025-12-02
---

## Question

Detect faces in photos using a lightweight ONNX model (not PyTorch MTCNN). Output bounding boxes that can later be fed to a face recognition model.

### Why this ticket exists

Face detection is the first step of face labeling. We need to locate faces before we can identify them. Using ONNX keeps the runtime consistent with the rest of the stack.

### Deliverables

1. Research and select a small ONNX face detection model (e.g., UltraFace, RFB-320, or YOLOv8-face exported to ONNX)
2. `src/faces/detect.py` — Load ONNX model → detect faces → return bounding boxes
3. Demo: `python detect.py --image group_photo.jpg` — shows boxes/crops

### What we'll learn

- Face detection architectures (single-shot vs two-stage)
- NMS (non-maximum suppression) — merging overlapping boxes
- Working with ONNX models beyond CLIP

### Notes

- MTCNN has complex export to ONNX; prefer a model natively available in ONNX format
- Candidate: UltraFace (RFB-320) — 1.5 MB, runs well on CPU
- Quality doesn't need to be perfect — this is for personal photos, not surveillance

### Blocked by

0003 — Build index + search (not technically blocked, but order makes sense)