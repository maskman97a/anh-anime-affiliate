"""Spike: FLUX.1-Kontext-Dev instruction edit -> anime, preserving outfit."""
import shutil
import sys
from pathlib import Path

from gradio_client import Client, handle_file

DEFAULT_PROMPT = (
    "Turn this photo into a 2D anime illustration with clean cel shading and "
    "anime art style, big expressive eyes, keep the exact same outfit, hairstyle, "
    "pose and full body, plain white background"
)


def main() -> None:
    tok = Path(".hf_token").read_text(encoding="utf-8").strip()
    c = Client("mcp-tools/FLUX.1-Kontext-Dev", token=tok, httpx_kwargs={"timeout": 300})
    src = sys.argv[1] if len(sys.argv) > 1 else "runs/_spike/o1_1024.jpg"
    prompt = sys.argv[2] if len(sys.argv) > 2 else DEFAULT_PROMPT
    out_name = sys.argv[3] if len(sys.argv) > 3 else "outfit01_kontext.png"
    res = c.predict(
        input_image=handle_file(src),
        prompt=prompt,
        seed=0,
        randomize_seed=True,
        guidance_scale=2.5,
        steps=20,
        api_name="/infer",
    )
    print("RESULT:", str(res)[:160])
    img = res[0] if isinstance(res, (list, tuple)) else res
    if isinstance(img, dict):
        path = img.get("path") or img.get("url")
    else:
        path = img
    out = Path("runs/_spike") / out_name
    shutil.copy(path, out)
    print("saved", out)


if __name__ == "__main__":
    main()
