"""Offline anime engine: AnimeGANv2 (ONNX, CPU) — free + unlimited, no GPU/quota.

Same interface as anime.convert_frames so pipeline can swap engines. Styles are
whole-image anime filters that preserve the outfit/composition (faces come out
soft — this is the trade-off vs the FLUX engine).
"""
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download, list_repo_files

from .config import Scene, MAX_IMAGE_PX

STYLE_REPOS = {
    "shinkai": "vumichien/AnimeGANv2_Shinkai",
    "hayao": "vumichien/AnimeGANv2_Hayao",
    "paprika": "vumichien/AnimeGANv2_Paprika",
}

_SESSIONS = {}


def _session(style: str) -> ort.InferenceSession:
    if style not in _SESSIONS:
        repo = STYLE_REPOS[style]
        onnx_name = next(f for f in list_repo_files(repo) if f.endswith(".onnx"))
        model_path = hf_hub_download(repo, onnx_name)
        _SESSIONS[style] = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
    return _SESSIONS[style]


def _stylize(sess: ort.InferenceSession, bgr, max_side: int = MAX_IMAGE_PX):
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    scale = max_side / max(h, w) if max(h, w) > max_side else 1.0
    nh = max(32, int(h * scale) // 32 * 32)
    nw = max(32, int(w * scale) // 32 * 32)
    res = cv2.resize(rgb, (nw, nh)).astype(np.float32) / 127.5 - 1.0
    inp = sess.get_inputs()[0]
    nchw = len(inp.shape) == 4 and inp.shape[1] == 3
    x = (res.transpose(2, 0, 1)[None] if nchw else res[None]).astype(np.float32)
    y = sess.run(None, {inp.name: x})[0][0]
    if y.shape[0] == 3:
        y = y.transpose(1, 2, 0)
    out = ((y + 1) * 127.5).clip(0, 255).astype(np.uint8)
    return cv2.cvtColor(out, cv2.COLOR_RGB2BGR)


def convert_frames(scenes: list[Scene], work: Path, style: str = "shinkai",
                   **_ignored) -> list[Scene]:
    """Convert each frame to anime locally on CPU, saving work/anime/scene_NN.png.
    Skips already-converted frames (resume). No quota — runs fully offline."""
    work = Path(work)
    anime_dir = work / f"anime_animegan_{style}"
    anime_dir.mkdir(parents=True, exist_ok=True)
    sess = _session(style)
    ok: list[Scene] = []
    for s in scenes:
        out = anime_dir / f"scene_{s.index:02d}.png"
        if out.exists():
            s.frame_path = str(out.relative_to(work)).replace("\\", "/")
            ok.append(s)
            continue
        bgr = cv2.imread(str(work / s.frame_path))
        if bgr is None:
            print(f"[animegan] scene {s.index} đọc ảnh lỗi — bỏ qua")
            continue
        cv2.imwrite(str(out), _stylize(sess, bgr))
        s.frame_path = str(out.relative_to(work)).replace("\\", "/")
        ok.append(s)
        print(f"[animegan] scene {s.index} OK")
    return ok
