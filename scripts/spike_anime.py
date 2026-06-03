"""Throwaway spike: validate the free HF Photo-to-Anime engine on one real image.

Confirms the gradio_client API shape and output quality before building the
pipeline around it. (Task 1 in the implementation plan.)
"""
import base64
import json
import os
import shutil
import sys
from pathlib import Path

from gradio_client import Client

SPACE = "prithivMLmods/Qwen-Image-Edit-2509-LoRAs-Fast"


def resolve_token() -> str | None:
    """HF token from env HF_TOKEN, else from a gitignored .hf_token file."""
    tok = os.environ.get("HF_TOKEN")
    if tok:
        return tok.strip()
    f = Path(".hf_token")
    if f.exists():
        return f.read_text(encoding="utf-8").strip()
    return None


def to_data_uri(path: str) -> str:
    data = Path(path).read_bytes()
    b64 = base64.b64encode(data).decode()
    ext = Path(path).suffix.lower().lstrip(".")
    mime = "jpeg" if ext in ("jpg", "jpeg") else ext
    return f"data:image/{mime};base64,{b64}"


def main() -> None:
    src = sys.argv[1] if len(sys.argv) > 1 else "input/origin/outfit01/origin.jpg"
    space = os.environ.get("SPACE", SPACE)
    prompt = os.environ.get(
        "PROMPT",
        "anime illustration, keep the same outfit, pose and full body, clean background",
    )
    lora = os.environ.get("LORA", "Photo-to-Anime")
    steps = float(os.environ.get("STEPS", "4"))
    guidance = float(os.environ.get("GUIDANCE", "1.0"))
    out_name = os.environ.get("OUT", "outfit01_anime.png")

    client = Client(space, token=resolve_token(), httpx_kwargs={"timeout": 180})
    data_uri = to_data_uri(src)
    kwargs = dict(prompt=prompt, lora_adapter=lora, seed=0, randomize_seed=True,
                  guidance_scale=guidance, steps=steps, api_name="/infer")
    # 2509 takes a single `image_b64`; 2511 takes `images_b64_json` (JSON list).
    if "2511" in space:
        kwargs["images_b64_json"] = json.dumps({"images": [data_uri]})
    else:
        kwargs["image_b64"] = data_uri
    result = client.predict(**kwargs)
    print("RAW RESULT:", result)
    out = result[0] if isinstance(result, (list, tuple)) else result
    dest_dir = Path("runs/_spike")
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / out_name
    shutil.copy(out, dest)
    print("Saved ->", dest)


if __name__ == "__main__":
    main()
