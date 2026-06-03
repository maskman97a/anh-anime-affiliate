import json
from anime_lookbook.config import Scene, run_dir
from anime_lookbook.scenes import parse_scene_timestamps
from anime_lookbook.scenes import choose_timestamps
from anime_lookbook.scenes import build_scenes, save_scenes, load_scenes

def test_scene_dataclass_roundtrip():
    s = Scene(index=1, t_start=0.0, duration=2.5, frame_path="frames/scene_01_t0.0s.jpg")
    assert s.index == 1
    assert s.duration == 2.5
    assert s.frame_path.endswith("scene_01_t0.0s.jpg")

def test_run_dir_builds_under_runs():
    p = run_dir("abc123")
    assert p.parts[-2:] == ("runs", "abc123")


def test_parse_scene_timestamps_reads_pts_time():
    text = open("tests/fixtures/scenes_raw_sample.txt", encoding="utf-8").read()
    ts = parse_scene_timestamps(text)
    assert ts == [0.0, 2.5025, 4.2042, 5.4054]

def test_parse_scene_timestamps_empty():
    assert parse_scene_timestamps("no matches here") == []


def test_choose_timestamps_prepends_zero_and_dedupes():
    # normal case: detected scenes within [2, 40] are kept, 0.0 ensured first
    ts = choose_timestamps([2.5, 4.2], total=6.0)
    assert ts == [0.0, 2.5, 4.2]

def test_choose_timestamps_keeps_existing_zero():
    ts = choose_timestamps([0.0, 2.5], total=6.0)
    assert ts == [0.0, 2.5]

def test_choose_timestamps_fallback_when_too_few():
    # 0 detected scenes -> even spacing every 2.5s up to total
    ts = choose_timestamps([], total=6.0, interval=2.5)
    assert ts == [0.0, 2.5, 5.0]

def test_choose_timestamps_fallback_when_too_many():
    detected = [float(i) * 0.5 for i in range(1, 100)]  # 99 scenes -> too many
    ts = choose_timestamps(detected, total=10.0, interval=2.5)
    assert ts == [0.0, 2.5, 5.0, 7.5]


def test_build_scenes_computes_durations():
    scenes = build_scenes([0.0, 2.5, 4.0], total=6.0)
    assert [s.duration for s in scenes] == [2.5, 1.5, 2.0]
    assert [s.index for s in scenes] == [1, 2, 3]
    assert scenes[0].frame_path == "frames/scene_01_t0.0s.jpg"
    assert scenes[2].frame_path == "frames/scene_03_t4.0s.jpg"

def test_save_and_load_scenes_roundtrip(tmp_path):
    scenes = build_scenes([0.0, 2.5], total=4.0)
    p = tmp_path / "scenes.json"
    save_scenes(scenes, p)
    loaded = load_scenes(p)
    assert loaded == scenes
