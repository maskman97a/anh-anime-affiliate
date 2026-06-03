from anime_lookbook.assemble import build_concat_list
from anime_lookbook.config import Scene

def test_build_concat_list_uses_durations_and_repeats_last():
    scenes = [
        Scene(1, 0.0, 2.5, "anime/scene_01.png"),
        Scene(2, 2.5, 1.5, "anime/scene_02.png"),
    ]
    text = build_concat_list(scenes, base="/abs")
    assert text == (
        "file '/abs/anime/scene_01.png'\n"
        "duration 2.5\n"
        "file '/abs/anime/scene_02.png'\n"
        "duration 1.5\n"
        "file '/abs/anime/scene_02.png'\n"
    )

def test_build_concat_list_empty():
    assert build_concat_list([], base="/abs") == ""
