import argparse
from anime_lookbook.pipeline import run
from anime_lookbook.config import DEFAULT_SCENE_THRESHOLD, DEFAULT_PROMPT


def main():
    ap = argparse.ArgumentParser(description="YouTube Short -> anime lookbook video")
    ap.add_argument("url", help="YouTube Short URL")
    ap.add_argument("--engine", choices=["animegan", "flux"], default="animegan",
                    help="animegan = local CPU, free + unlimited (default); "
                         "flux = cloud FLUX Kontext, đẹp hơn nhưng giới hạn quota ZeroGPU")
    ap.add_argument("--anime-style", choices=["shinkai", "hayao", "paprika"],
                    default="paprika", help="phong cách AnimeGAN (khi engine=animegan)")
    ap.add_argument("--scene-threshold", type=float, default=DEFAULT_SCENE_THRESHOLD)
    ap.add_argument("--prompt", default=DEFAULT_PROMPT, help="prompt anime (khi engine=flux)")
    ap.add_argument("--resolution", default=None, help="vd 1080x1920 (mặc định: bằng video gốc)")
    args = ap.parse_args()
    run(args.url, threshold=args.scene_threshold, prompt=args.prompt,
        resolution=args.resolution, engine=args.engine, anime_style=args.anime_style)


if __name__ == "__main__":
    main()
