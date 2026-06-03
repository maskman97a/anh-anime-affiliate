"""Spike: test temp-late/manga-anime (AnimeGAN-style) photo->anime, Version 1."""
import base64
import sys
from pathlib import Path

from gradio_client import Client


def to_data_uri(path: str) -> str:
    data = Path(path).read_bytes()
    return "data:image/jpeg;base64," + base64.b64encode(data).decode()


def choice_value(ch):
    return ch[1] if isinstance(ch, (list, tuple)) else ch


def main() -> None:
    tok = Path(".hf_token").read_text(encoding="utf-8").strip()
    c = Client("temp-late/manga-anime", token=tok, httpx_kwargs={"timeout": 180})
    versions = []
    for comp in c.config.get("components", []):
        if comp.get("type") == "radio":
            versions = comp.get("props", {}).get("choices", [])
    print("versions:", versions)
    ver = choice_value(versions[0])  # Version 1 = stylized
    print("using version:", repr(ver))

    src = sys.argv[1] if len(sys.argv) > 1 else "runs/_spike/o1_1024.jpg"
    res = c.predict(to_data_uri(src), ver, api_name="/predict")
    print("RESULT type:", type(res), "head:", str(res)[:80])

    out = Path("runs/_spike/outfit01_mangaanime_v1.png")
    if isinstance(res, str) and Path(res).exists():
        import shutil
        shutil.copy(res, out)
    else:
        b64 = res.split(",", 1)[1] if isinstance(res, str) and res.startswith("data:") else res
        out.write_bytes(base64.b64decode(b64))
    print("saved", out)


if __name__ == "__main__":
    main()
