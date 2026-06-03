"""Spike: local AnimeGANv2 (ONNX, CPU) — truly free + unlimited photo->anime filter.

Usage: python scripts/spike_animegan.py <image> <repo> <out_name>
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download, list_repo_files

IMG = sys.argv[1] if len(sys.argv) > 1 else "runs/MR28BbxL_YQ/frames/scene_01.jpg"
REPO = sys.argv[2] if len(sys.argv) > 2 else "vumichien/AnimeGANv2_Shinkai"
OUT = sys.argv[3] if len(sys.argv) > 3 else "animegan_shinkai.png"
MAX_SIDE = 720

files = list_repo_files(REPO)
onnx_name = next(f for f in files if f.endswith(".onnx"))
model_path = hf_hub_download(REPO, onnx_name)
print("model:", REPO, "/", onnx_name)

sess = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
inp = sess.get_inputs()[0]
print("input:", inp.name, inp.shape, inp.type)

bgr = cv2.imread(IMG)
rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
h, w = rgb.shape[:2]
scale = MAX_SIDE / max(h, w) if max(h, w) > MAX_SIDE else 1.0
nh = max(32, int(h * scale) // 32 * 32)
nw = max(32, int(w * scale) // 32 * 32)
res = cv2.resize(rgb, (nw, nh)).astype(np.float32) / 127.5 - 1.0

nchw = len(inp.shape) == 4 and inp.shape[1] == 3
x = res.transpose(2, 0, 1)[None] if nchw else res[None]
y = sess.run(None, {inp.name: x.astype(np.float32)})[0][0]
if y.shape[0] == 3:
    y = y.transpose(1, 2, 0)
out_img = ((y + 1) * 127.5).clip(0, 255).astype(np.uint8)

Path("runs/_spike").mkdir(parents=True, exist_ok=True)
dest = Path("runs/_spike") / OUT
cv2.imwrite(str(dest), cv2.cvtColor(out_img, cv2.COLOR_RGB2BGR))
print("saved", dest)
