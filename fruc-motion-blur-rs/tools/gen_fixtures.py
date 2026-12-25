"""Generate golden fixtures for the Rust port from the ORIGINAL Python engine.

Usage (from fruc-motion-blur-rs, with the Python app one folder up):

    PYTHONHASHSEED=0 python tools/gen_fixtures.py

Writes JSON files to crates/core/tests/fixtures/. Pure computation: ProbeInfo objects are built
by hand, ffprobe output is faked by patching `_capture`, output naming runs against small fake
folders in a temp directory, and the user's settings are never read. The output is
deterministic (one seeded RNG, sorted keys), so re-running it gives byte-identical files.
Never edit the fixtures by hand: change this script and re-run it.
"""
from __future__ import annotations

import json
import math
import os
import random
import subprocess
import sys
import tempfile
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
WS = HERE.parent                      # fruc-motion-blur-rs
PY_ROOT = WS.parent                   # the Python app
sys.path.insert(0, str(PY_ROOT))

from fruc_app import ffmpeg as F  # noqa: E402
from fruc_app.models import ProbeInfo, RenderSettings, format_time  # noqa: E402
from fruc_app.settings import load_settings  # noqa: E402

OUT_DIR = WS / "crates" / "core" / "tests" / "fixtures"
rng = random.Random(20261212)
FFMPEG = Path(r"C:\Program Files\FRUC Motion Blur\ffmpeg\ffmpeg.exe")

# --------------------------------------------------------------------------- helpers


def dumps(obj) -> str:
    return json.dumps(obj, allow_nan=False, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def write(name: str, cases: list) -> None:
    """One case per line so diffs stay readable."""
    text = "[\n" + ",\n".join(dumps(c) for c in cases) + "\n]\n"
    json.loads(text)
    (OUT_DIR / name).write_text(text, encoding="utf-8", newline="\n")
    print(f"{name}: {len(cases)} cases")


def frac(f: Fraction) -> str:
    return f"{f.numerator}/{f.denominator}"


def probe_dict(p: ProbeInfo) -> dict:
    return {
        "width": p.width, "height": p.height, "fps": frac(p.fps), "duration": p.duration,
        "codec": p.codec, "audio_codec": p.audio_codec, "pixel_format": p.pixel_format,
        "video_stream_index": p.video_stream_index,
    }


def settings_dict(s: RenderSettings) -> dict:
    d = s.to_dict()
    assert all(not isinstance(v, float) or math.isfinite(v) for v in d.values())
    return d


MULTIPLIERS = (2, 3, 4, 6, 8, 12, 16)
PERFS = ("fast", "medium", "slow")
GRIDS = (1, 2, 4)
MIXERS = ("linear", "hermite")
CODECS = ("h264", "hevc", "av1")
FPS_SET = [
    Fraction(30000, 1001), Fraction(24000, 1001), Fraction(60000, 1001), Fraction(120),
    Fraction(144), Fraction("239.76"), Fraction(30), Fraction(60), Fraction(25), Fraction(50),
    Fraction(240), Fraction(165), Fraction(1000), Fraction(2997, 100), Fraction(15),
    Fraction(120000, 1001), Fraction(48), Fraction(90),
]
AUDIO = ("aac", "ac3", "eac3", "mp3", "opus", "flac", None, "AAC", "pcm_s16le")
BLURS = (0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 0.375, 0.625, 0.875, 1.125, 1.375,
         1.625, 1.875, 0.3, 0.33, 0.995, 1.005, 1.999, 0.255, 0.265, 1.115, 1.0000001)


def random_fps() -> Fraction:
    if rng.random() < 0.5:
        return rng.choice(FPS_SET)
    while True:
        f = Fraction(rng.randint(1, 240000), rng.randint(1, 1001))
        if 0 < f <= 2000:
            return f


def random_blur() -> float:
    r = rng.random()
    if r < 0.4:
        return rng.choice(BLURS)
    if r < 0.7:
        return round(rng.uniform(0.25, 2.0), 2)
    return rng.uniform(0.25, 2.0)


def random_probe() -> ProbeInfo:
    return ProbeInfo(
        width=rng.choice((1280, 1920, 2560, 3840, 640, 1918)),
        height=rng.choice((720, 1080, 1440, 2160, 360, 1078)),
        fps=random_fps(),
        duration=rng.choice((10.0, 12.5, 0.04, 3600.25, rng.uniform(0.1, 7200))),
        codec=rng.choice(("h264", "hevc", "av1", "vp9")),
        audio_codec=rng.choice(AUDIO),
        pixel_format=rng.choice(("yuv420p", "yuv420p10le", None)),
        video_stream_index=rng.choice((None, 0, 1, 2, 5)),
    )


def random_settings() -> RenderSettings:
    return RenderSettings(
        multiplier=rng.choice(MULTIPLIERS), performance=rng.choice(PERFS),
        grid=rng.choice(GRIDS), frame_mixer=rng.choice(MIXERS), blur_amount=random_blur(),
        video_codec=rng.choice(CODECS), qp=rng.randint(18, 40),
        parallel_jobs=rng.randint(1, 4), auto_mp4=rng.random() < 0.7,
        keep_ts=rng.random() < 0.3, device_index=rng.choice((0, 0, 1, 3, 15)),
    ).validate()


INPUTS = [
    r"C:\Videos\clip.mp4", r"C:\Users\me\Videos\Raw Clips\Counter-Strike 2\tas 1.mp4",
    r"D:\a b\c d\ünïcödé clip.mkv", r"E:\x.webm", r"C:\clips\name with 'quote'.mov",
    r"\\server\share\clip.mp4", r"C:\trailing space dir \v.mp4", r"rel\clip.mp4",
]
OUTPUTS = [
    r"C:\Videos\clip_FRUC4x_blur_60fps.temp.ts", r"D:\out dir\x.ts", r"E:\o.mkv", r"out.ts",
    r"C:\Users\me\Videos\Raw Clips\a_FRUC16x_blur_59.94fps_HEVC (2).temp.ts",
]

# --------------------------------------------------------------------------- commands


def gen_commands() -> tuple[list, list]:
    filters: list = []
    commands: list = []

    def add_filter(p: ProbeInfo, s: RenderSettings) -> None:
        filters.append({"probe": probe_dict(p), "settings": settings_dict(s),
                        "want": F.filter_chain(p, s)})

    # Every multiplier x mixer x perf x grid, over several frame rates and blur amounts.
    for m in MULTIPLIERS:
        for mixer in MIXERS:
            for perf in PERFS:
                for grid in GRIDS:
                    for fps in (Fraction(60000, 1001), Fraction(144), Fraction("239.76")):
                        for blur in (1.0, 1.5):
                            p = ProbeInfo(1920, 1080, fps, 12.5, "h264", "aac", "yuv420p",
                                          rng.choice((None, 0, 2)))
                            add_filter(p, RenderSettings(multiplier=m, performance=perf, grid=grid,
                                                         frame_mixer=mixer, blur_amount=blur))
    # Every frame rate and every blur amount.
    for fps in FPS_SET:
        for m in MULTIPLIERS:
            add_filter(ProbeInfo(2560, 1440, fps, 10.0, video_stream_index=None),
                       RenderSettings(multiplier=m))
    for blur in BLURS:
        for m in (4, 16):
            add_filter(ProbeInfo(1920, 1080, Fraction(60), 10.0, video_stream_index=1),
                       RenderSettings(multiplier=m, blur_amount=blur, frame_mixer="hermite"))
    for _ in range(300):
        add_filter(random_probe(), random_settings())

    # Full render/remux command lines.
    def add_command(inp: str, out: str, mp4: str, p: ProbeInfo, s: RenderSettings) -> None:
        i, o, m4 = Path(inp), Path(out), Path(mp4)
        render = F.build_render_command(FFMPEG, i, o, p, s)
        remux = F.build_remux_command(FFMPEG, o, m4)
        assert render[0] == str(FFMPEG) and remux[0] == str(FFMPEG)
        commands.append({
            "input": str(i), "intermediate": str(o), "mp4": str(m4), "program": str(FFMPEG),
            "probe": probe_dict(p), "settings": settings_dict(s),
            "want_render": render[1:], "want_remux": remux[1:],
            "want_render_text": F.command_text(render), "want_remux_text": F.command_text(remux),
        })

    for codec in CODECS:
        for audio in AUDIO:
            for m in (4, 12):
                for idx in (None, 0, 2):
                    p = ProbeInfo(1920, 1080, Fraction(60000, 1001), 12.5, "h264", audio,
                                  "yuv420p", idx)
                    add_command(INPUTS[0], OUTPUTS[0], r"C:\Videos\clip.mp4.out.mp4", p,
                                RenderSettings(multiplier=m, video_codec=codec))
    for _ in range(200):
        add_command(rng.choice(INPUTS), rng.choice(OUTPUTS), rng.choice(INPUTS) + ".mp4",
                    random_probe(), random_settings())
    return filters, commands


# --------------------------------------------------------------------------- frame rates


def gen_fps() -> list:
    cases: list = []
    values = [
        "60000/1001", "60/1", "0/0", "N/A", None, "", "24000/1001", "30", " 30 ", "29.97",
        "1e3", "2.5e1", "1E2", ".5", "60.", "-5", "-30/1", "0", "0/1", "3/0", "2000", "2001",
        "2000/1", "4001/2", "1_000/1", "60 / 1", "60/ 1", "+60", "abc", "60/1/1", "1.5/2",
        "0x10", "1e-3", "999999/1000", "1/1000", "inf", "nan", "60000/1001 ", "\t60\n",
        "120000/2002", "1_2", "_12", "12_", "1__2", "6e1", "6E+1", "600e-1", "1.e1",
        "  ", "/", "1/", "/1", "1//1",
    ]
    for avg in values:
        for real in ("60/1", "0/0", None, "24000/1001", "1e3", "abc"):
            try:
                want = frac(F.select_fps(avg, real))
            except ValueError as exc:
                want = None
                assert str(exc) == "FFprobe did not report a usable frame rate"
            cases.append({"kind": "select_fps", "avg": avg, "real": real, "want": want})
    fps_values = FPS_SET + [Fraction(1, 3), Fraction(2, 3), Fraction(1001, 1000), Fraction(59999, 1000),
                            Fraction(5995, 100), Fraction(29999, 1000), Fraction(24005, 1000),
                            Fraction(599995, 10000), Fraction(1, 1000)]
    fps_values += [random_fps() for _ in range(120)]
    for fps in fps_values:
        cases.append({"kind": "fps_filename_text", "fps": frac(fps), "want": F.fps_filename_text(fps)})
        p = ProbeInfo(1, 1, fps, 1.0)
        cases.append({"kind": "fps_text", "fps": frac(fps), "want": p.fps_text})
    return cases


# --------------------------------------------------------------------------- settings


WEIRD = [
    None, True, False, 0, 1, -1, 2, 4, 8, 16, 99, 2.0, 1.5, 4.0, "4", "fast", "Fast", "slow",
    "hevc", "av1", "vp9", "hermite", "linear", "nan", "inf", "-inf", "1e3", " 35 ", "1_000",
    [], {}, [1], {"a": 1}, 1e308, -1e308, float("inf"), float("-inf"), float("nan"), 10 ** 30,
    "", "C:\\out", 0.24, 2.01, 27.9, 40.5, 17.999, "28.9", "true", 3, 12, 0.25, "0.5", 15.9,
    16.0, -0.5, "  2 ", "1.5x", "+30", "3e1",
]
KEYS = [
    "multiplier", "performance", "grid", "frame_mixer", "blur_amount", "video_codec", "qp",
    "parallel_jobs", "auto_mp4", "keep_ts", "output_same_as_source", "output_directory",
    "appearance", "device_index", "advanced_open", "reduced_motion",
    # Rust-only names and unknown keys: the Python app ignores them in its flat format.
    "flow_quality", "mixer", "codec", "keep_intermediate", "engine", "low_priority", "future",
]


def gen_settings() -> list:
    texts: list[str] = [
        "", "not json", "[]", "[1, 2]", "null", "3", '"x"', "{}", "\ufeff{}",
        '{"qp": 1e999, "blur_amount": null, "multiplier": 8}',
        '{"qp": NaN, "multiplier": 16}', '{"qp": Infinity, "grid": 2}', '{"qp": -Infinity}',
        '{"qp": 30, "qp": 31}', '{"multiplier": 4.0, "grid": 2.0}', '{"multiplier": true}',
        '{"qp": 1' + "0" * 400 + '}', '{"device_index": -1' + "0" * 400 + '}',
        '{"multiplier": [], "frame_mixer": {"bad": true}, "qp": 1e999, "blur_amount": "NaN", '
        '"parallel_jobs": null, "device_index": "broken", "auto_mp4": "false", '
        '"reduced_motion": true, "video_codec": "av1"}',
        '{"multiplier": 99, "blur_amount": 9, "video_codec": "vp9", "qp": 100, '
        '"parallel_jobs": 99, "device_index": -5}',
        '{"multiplier": 16, "blur_amount": 1.5, "video_codec": "av1", "qp": 31, '
        '"parallel_jobs": 3, "reduced_motion": true, "future_setting": true}',
        '{"performance": "slow", "frame_mixer": "hermite", "keep_ts": true, '
        '"flow_quality": "medium", "mixer": "linear", "keep_intermediate": false}',
        '{"output_directory": "D:\\\\Renders", "output_same_as_source": false}',
        '{"output_directory": "\\u00fc\\u00e9"}',
        '{"blur_amount": "1_0", "qp": "2_9", "device_index": "_1"}',
    ]
    for key in KEYS:
        for value in WEIRD:
            texts.append(json.dumps({key: value}))
    for _ in range(250):
        keys = rng.sample(KEYS, rng.randint(1, len(KEYS)))
        texts.append(json.dumps({k: rng.choice(WEIRD) for k in keys}))
    cases: list = []
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "settings.json"
        for text in texts:
            path.write_text(text, encoding="utf-8")
            assert '"version"' not in text
            cases.append({"text": text, "want": settings_dict(load_settings(path))})
    return cases


# --------------------------------------------------------------------------- output names


def gen_output_paths() -> list:
    cases: list = []
    base_files = [
        [], ["clip_FRUC4x_blur_59.94fps.mp4"], ["clip_FRUC4x_blur_59.94fps.temp.ts"],
        ["clip_FRUC4x_blur_59.94fps.ts"],
        ["clip_FRUC4x_blur_59.94fps.mp4", "clip_FRUC4x_blur_59.94fps (1).mp4",
         "clip_FRUC4x_blur_59.94fps (2).temp.ts"],
        ["clip_FRUC4x_blur_59.94fps (1).mp4"],
        ["CLIP_fruc4x_BLUR_59.94FPS.MP4"],
        ["clip_FRUC4x_blur_59.94fps_HEVC.mp4", "clip_FRUC4x_blur_59.94fps_AV1.temp.mkv"],
        ["clip_FRUC4x_blur_59.94fps.mkv", "clip_FRUC4x_blur_59.94fps_AV1.mkv"],
    ]
    dirs_variants = [[], ["clip_FRUC4x_blur_59.94fps.mp4"], ["clip_FRUC4x_blur_59.94fps.temp.ts"]]
    fps_values = (Fraction(60000, 1001), Fraction(60), Fraction(24000, 1001))
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        n = 0

        def run(files, dirs, input_name, fps, s, out_dir):
            nonlocal n
            n += 1
            case_root = root / f"c{n}"
            case_root.mkdir()
            where = case_root / out_dir if out_dir else case_root
            where.mkdir(parents=True, exist_ok=True)
            (case_root / input_name).write_bytes(b"src")
            for f in files:
                (where / f).write_bytes(b"x")
            for d in dirs:
                (where / d).mkdir()
            if out_dir:
                s.output_same_as_source = False
                s.output_directory = str(case_root / out_dir)
            p = ProbeInfo(1920, 1080, fps, 10.0)
            inter, mp4 = F.output_paths(case_root / input_name, p, s)
            rel = lambda q: None if q is None else q.relative_to(case_root).as_posix()  # noqa: E731
            sd = settings_dict(s)
            sd["output_directory"] = out_dir
            cases.append({"files": files, "dirs": dirs, "input": input_name, "fps": frac(fps),
                          "settings": sd, "want": [rel(inter), rel(mp4)]})

        for files in base_files:
            for codec in CODECS:
                for auto_mp4 in (True, False):
                    for keep in (True, False):
                        run(files, [], "clip.mp4", Fraction(60000, 1001),
                            RenderSettings(video_codec=codec, auto_mp4=auto_mp4, keep_ts=keep), "")
        for dirs in dirs_variants:
            run([], dirs, "clip.mp4", Fraction(60000, 1001), RenderSettings(), "")
        for fps in fps_values:
            for m in MULTIPLIERS:
                run([], [], "my clip.final.mkv", fps, RenderSettings(multiplier=m), "")
        for files in base_files[:5]:
            run(files, [], "clip.mp4", Fraction(60000, 1001), RenderSettings(), "renders")
            run(files, [], "clip.mp4", Fraction(60000, 1001), RenderSettings(), "new\\deep dir")
        # The intermediate name would be the input itself (an input named like an output).
        run([], [], "clip_FRUC4x_blur_60fps.ts", Fraction(60), RenderSettings(auto_mp4=False), "")
        # Long runs of taken names.
        many = ["clip_FRUC4x_blur_60fps.mp4"] + [f"clip_FRUC4x_blur_60fps ({i}).mp4" for i in range(1, 12)]
        run(many, [], "clip.mp4", Fraction(60), RenderSettings(), "")
        run(many[::2], [], "clip.mp4", Fraction(60), RenderSettings(), "")
        for _ in range(60):
            s = random_settings()
            fps = rng.choice(fps_values)
            stem = f"clip_FRUC{s.multiplier}x_blur_{F.fps_filename_text(fps)}fps"
            if s.video_codec != "h264":
                stem += "_" + s.video_codec.upper()
            pool = [stem + t + e for t in ("", " (1)", " (2)", " (3)")
                    for e in (".mp4", ".ts", ".temp.ts", ".mkv", ".temp.mkv")]
            run(rng.sample(pool, rng.randint(0, 8)), [], "clip.mp4", fps, s, "")
    return cases


# --------------------------------------------------------------------------- ffprobe output


def video(**extra):
    return {"codec_type": "video", "index": 2, "width": 1920, "height": 1080,
            "avg_frame_rate": "60000/1001", "codec_name": "h264", **extra}


def gen_probe() -> list:
    raw: list[tuple[str, int, str]] = []

    def j(streams, duration="12.5", fmt=True):
        data = {"streams": streams}
        if fmt:
            data["format"] = {"duration": duration} if duration is not ... else {}
        return json.dumps(data)

    audio = {"codec_type": "audio", "codec_name": "aac", "index": 1}
    raw += [(j([video(), audio]), 0, ""), (j([video()]), 0, ""), (j([audio, video()]), 0, "")]
    for d in ("N/A", "nan", "inf", "-2", None, "0", 3.5, "1e3", True, [], "12.25", "1_0"):
        raw.append((j([video(duration=d)]), 0, ""))
    for d in ("N/A", "nan", "inf", "-1", "0", None, ..., 7, "7.5"):
        raw.append((j([video()], d), 0, ""))
    raw.append((j([video()], fmt=False), 0, ""))
    cover = video(index=0, disposition={"attached_pic": 1}, width=500, height=500)
    raw += [(j([cover, video()]), 0, ""), (j([video(disposition={"attached_pic": 1})]), 0, ""),
            (j([video(disposition={"attached_pic": 0, "default": 1})]), 0, "")]
    raw += [(j([]), 0, ""), (j([audio]), 0, ""), (json.dumps({}), 0, ""),
            (json.dumps({"format": {"duration": "1"}}), 0, "")]
    for k, v in (("width", 0), ("height", -5), ("width", "1920"), ("width", 1920.7), ("width", "x"),
                 ("width", None), ("height", True), ("width", " 640 "), ("width", "1_920"),
                 ("width", float("inf")), ("width", "1920.0")):
        raw.append((j([video(**{k: v})]), 0, ""))
    for k in ("width", "height", "index", "avg_frame_rate", "codec_name"):
        s = video()
        del s[k]
        raw.append((j([s]), 0, ""))
    for avg, real in (("0/0", "24000/1001"), ("0/0", "0/0"), (None, "30/1"), ("N/A", None),
                      ("3001/1", "60/1"), ("-60/1", "60/1"), ("abc", "25"), ("30000/1001", "x")):
        s = video(avg_frame_rate=avg, r_frame_rate=real)
        if avg is None:
            del s["avg_frame_rate"]
        raw.append((j([s]), 0, ""))
    for codec in ("", None, "hevc", 5, "av1"):
        raw.append((j([video(codec_name=codec)]), 0, ""))
    raw += [(j([video(pix_fmt="yuv420p10le"), {"codec_type": "audio"}]), 0, ""),
            (j([video(index="3")]), 0, ""), (j([video(index=None)]), 0, ""),
            (j([video(index=4.9)]), 0, "")]
    raw += [("", 1, "Error opening input\nclip.mp4: No such file or directory\n"),
            ("", 1, ""), ("", 2, "   \n  "), ("{}", 3, "one line"), ("not json", 0, ""),
            ("", 0, ""), (j([video()]), 1, "last line only\n")]
    cases: list = []
    for stdout, code, stderr in raw:
        result = subprocess.CompletedProcess([], code, stdout, stderr)
        with patch("fruc_app.ffmpeg._capture", return_value=result):
            try:
                p = F.probe_media(Path("ffprobe"), Path("clip.mp4"))
                want = {"ok": probe_dict(p)}
            except RuntimeError as exc:
                want = {"error": str(exc)}
        cases.append({"stdout": stdout, "returncode": code, "stderr": stderr, "want": want})
    return cases


# --------------------------------------------------------------------------- progress etc.


def gen_progress() -> list:
    cases: list = []
    blocks = [
        ["frame=10", "fps=0.0", "out_time_us=2500000", "out_time=00:00:02.500000", "speed=1.5x", "progress=continue"],
        ["out_time_us=N/A", "out_time=01:02:03.500000", "progress=continue"],
        ["out_time_us=-1000", "progress=continue"], ["out_time=N/A", "progress=end"],
        ["out_time_us=12a", "out_time=00:00:01", "progress=continue"], ["progress=end"],
        ["  out_time_us = 5  ", "speed=N/A"], ["a=b=c", "noequals", "", "   ", "=x"],
        ["out_time_us=", "out_time=1:2:3"], ["out_time=-00:00:01.5"], ["out_time=00:61:00.25"],
        ["out_time_us=+500", "out_time=00:00:09"], ["out_time_us=9999999999999"],
        ["out_time=1:2"], ["out_time=a:b:c"], ["out_time=00:00:1e1"], ["out_time_us=--5"],
        ["out_time_us=1_000"], ["out_time=00:00:nan"], ["out_time=00:00:inf"],
    ]
    for _ in range(40):
        us = rng.randint(0, 10 ** 10)
        blocks.append([f"out_time_us={us}", f"speed={rng.uniform(0, 20):.3g}x", "progress=continue"])
    for lines in blocks:
        values = F.parse_progress(lines)
        try:
            seconds = F.progress_seconds(values)
            if not math.isfinite(seconds):
                seconds = repr(seconds)  # JSON has no infinity: "inf"
            cases.append({"lines": lines, "want_values": values, "want_seconds": seconds})
        except ValueError as exc:
            # A Python bug: "--5" passes its isdigit() check and then int() raises.
            cases.append({"lines": lines, "want_values": values, "want_error": str(exc)})
    return cases


def gen_misc() -> list:
    cases: list = []
    for secs in (None, 0, 0.4, 0.999, 1, 59.9, 60, 61.5, 3599, 3600, 3723.9, 86399, 86400,
                 360000, -5, -0.5, 1e7, 7.0000001):
        cases.append({"kind": "format_time", "secs": secs, "want": format_time(secs)})
    for _ in range(40):
        secs = rng.uniform(0, 400000)
        cases.append({"kind": "format_time", "secs": secs, "want": format_time(secs)})
    arg_sets = [
        ["ffmpeg"], ["C:\\Program Files\\ffmpeg.exe", "-i", "in put.mp4"], ["a", ""],
        ["a\tb", "c\"d", "e\\\\\"f", "trail\\", "trail space\\", "x\\\\"],
        ["say \"hi\"", "\\\\server\\share", "-vf", "fps=1:a\\\\:b"], ["ünï", "日本"],
        ["", ""], ["a b\\\\"], ["\"", "\\\"", "\\"], ["a\nb"], ["x y\t"],
    ]
    pool = ["a", " ", "\t", "\"", "\\", "b", "ü", "-", ":", "\\\\", "'"]
    for _ in range(80):
        arg_sets.append(["".join(rng.choice(pool) for _ in range(rng.randint(0, 8)))
                         for _ in range(rng.randint(1, 4))])
    for args in arg_sets:
        cases.append({"kind": "command_text", "args": args, "want": F.command_text(args)})
    return cases


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    filters, commands = gen_commands()
    write("filter_chain.json", filters)
    write("commands.json", commands)
    write("fps.json", gen_fps())
    write("settings_load.json", gen_settings())
    write("output_paths.json", gen_output_paths())
    write("probe.json", gen_probe())
    write("progress.json", gen_progress())
    write("misc.json", gen_misc())


if __name__ == "__main__":
    main()
