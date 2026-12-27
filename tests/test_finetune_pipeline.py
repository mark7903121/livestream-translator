"""Unit tests for the Weverse fine-tune pipeline guards (no models, no
network: every subprocess and download is faked)."""
import json
import sys
import tempfile
import types
import wave
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "finetune"))

import convert_model  # noqa: E402
import download_data  # noqa: E402
import download_weverse  # noqa: E402
import prepare_dataset  # noqa: E402
import run_weverse_pipeline as pipeline  # noqa: E402
from prepare_dataset import parse_vtt  # noqa: E402
from run_weverse_pipeline import remaining_stages, stale_data_files  # noqa: E402


def exit_message(func):
    """Run func, which has to stop with an error, and return the text."""
    try:
        func()
    except SystemExit as e:
        assert e.code, "stopped without reporting an error"
        return str(e.code)
    raise AssertionError("did not stop")


def result(code=0, stdout="", stderr=""):
    return types.SimpleNamespace(returncode=code, stdout=stdout, stderr=stderr)


def test_resume_skips_done_stages():
    assert remaining_stages([]) == ["download", "prepare", "train", "convert"]
    assert remaining_stages(["download", "prepare"]) == ["train", "convert"]
    assert remaining_stages(
        ["download", "prepare", "train", "convert"]) == []


def test_stale_data_keeps_this_round_partials():
    with tempfile.TemporaryDirectory() as d:
        data = Path(d)
        for name in ["4-111.wav", "4-111.ko.vtt", "4-111.m4a.part",
                     "QS8z2HjAa24.wav", "QS8z2HjAa24.ko.vtt"]:
            (data / name).write_text("x")
        stale = {p.name for p in stale_data_files(data, {"4-111"})}
        assert stale == {"QS8z2HjAa24.wav", "QS8z2HjAa24.ko.vtt"}


def test_parse_vtt_mmss_and_note_block():
    vtt = ("WEBVTT\n\nNOTE this is a comment\n안녕 should not appear\n\n"
           "01:02.500 --> 01:05.000\n안녕하세요 피어나\n\n"
           "00:01:10.000 --> 00:01:13.000\n감사합니다\n")
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "x.ko.vtt"
        p.write_text(vtt, encoding="utf-8")
        cues = parse_vtt(p)
    assert cues[0] == (62.5, 65.0, "안녕하세요 피어나")
    assert cues[1][0] == 70.0 and "감사합니다" in cues[1][2]
    assert all("should not" not in c[2] for c in cues)


def test_parse_vtt_accepts_srt_commas():
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "x.ko.vtt"
        p.write_text("1\n00:00:01,000 --> 00:00:04,500\n안녕하세요\n",
                     encoding="utf-8")
        assert parse_vtt(p) == [(1.0, 4.5, "안녕하세요")]


def test_official_korean_track_before_fan_made():
    with tempfile.TemporaryDirectory() as d:
        data = Path(d)
        (data / "4-1.ko_KR_fan1.vtt").write_text("fan")
        (data / "4-1.ko_KR.vtt").write_text("official")
        (data / "4-1.en_US.vtt").write_text("english")
        with mock.patch.object(download_weverse, "DATA", data):
            assert download_weverse.adopt_korean_sub("4-1")
            assert not download_weverse.adopt_korean_sub("4-2")
        assert (data / "4-1.ko.vtt").read_text() == "official"


def test_fallback_caption_must_be_korean():
    def body(text):
        return ("WEBVTT\n\n00:01.000 --> 00:03.000\n" + text * 60).encode()
    assert download_weverse.is_korean_caption(body("안녕"))
    assert not download_weverse.is_korean_caption(body("こんにちは"))
    assert not download_weverse.is_korean_caption("안녕".encode() * 100)


def run_download(root, run):
    """download_weverse.main() for one finished video (4-1) and one new
    one (4-2), with run() in place of yt-dlp and ffmpeg."""
    data = root / "data"
    data.mkdir()
    for name in ["4-1.wav", "4-1.ko.vtt"]:
        (data / name).write_text("x")
    urls = root / "urls.txt"
    urls.write_text("https://weverse.io/a/live/4-1\n"
                    "https://weverse.io/a/live/4-2\n", encoding="utf-8-sig")
    ffmpeg = types.SimpleNamespace(get_ffmpeg_exe=lambda: "ffmpeg")
    with mock.patch.dict(sys.modules, {"imageio_ffmpeg": ffmpeg}), \
            mock.patch.multiple(download_weverse, HERE=root, DATA=data,
                                URLS=urls), \
            mock.patch.object(download_weverse.subprocess, "run", run):
        download_weverse.main()


def test_expired_login_is_a_failure_not_a_skip():
    with tempfile.TemporaryDirectory() as d:
        message = exit_message(lambda: run_download(
            Path(d), lambda cmd, **kw: result(1)))
        assert "1 videos failed" in message


def test_video_without_korean_subs_is_skipped():
    with tempfile.TemporaryDirectory() as d:
        # Stops with SystemExit if the video counted as failed.
        run_download(Path(d), lambda cmd, **kw: result(0, stdout="{}"))


def fake_tools(root, ffmpeg_code):
    data = root / "data"

    def run(cmd, **kw):
        if cmd[0] == "ffmpeg":
            Path(cmd[-1]).write_text("pcm")
            return result(ffmpeg_code)
        if "--skip-download" in cmd:
            (data / "4-2.ko_KR.vtt").write_text("x")
        else:
            (data / "4-2.mp4").write_text("x")
        return result(0)
    return run


def test_failed_conversion_leaves_no_wav():
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        message = exit_message(
            lambda: run_download(root, fake_tools(root, 1)))
        assert "1 videos failed" in message
        assert not (root / "data" / "4-2.wav").exists()
        assert (root / "data" / "4-2.mp4").exists()  # kept for the rerun


def test_download_success_keeps_only_wav_and_subs():
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        run_download(root, fake_tools(root, 0))
        assert {p.name for p in (root / "data").iterdir()} == {
            "4-1.wav", "4-1.ko.vtt", "4-2.wav", "4-2.ko.vtt"}


def test_fimlog_download_stops_on_zero_videos():
    with tempfile.TemporaryDirectory() as d:
        with mock.patch.object(download_data, "DATA", Path(d)), \
                mock.patch.object(download_data, "yt_dlp",
                                  lambda *a: result(1, stderr="no network")):
            assert "no network" in exit_message(download_data.main)


def test_prepare_stops_without_pairs():
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "4-1.ko.vtt").write_text("WEBVTT\n")  # no .wav
        with mock.patch.object(prepare_dataset, "DATA", Path(d)):
            assert "no audio" in exit_message(prepare_dataset.main)


def test_prepare_stops_when_whisper_dies():
    calls = []

    class DeadWhisper:
        def transcribe(self, samples, lang):
            calls.append(lang)
            raise OSError("connection refused")

        def close(self):
            calls.append("closed")

    limit = prepare_dataset.MAX_ERRORS_IN_A_ROW
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        cues = [f"00:{i * 2:02d}.000 --> 00:{i * 2 + 2:02d}.000\n안녕하세요\n"
                for i in range(limit + 5)]
        (root / "4-1.ko.vtt").write_text(
            "WEBVTT\n\n" + "\n".join(cues), encoding="utf-8")
        with wave.open(str(root / "4-1.wav"), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            wf.writeframes(bytes(2 * 16000 * 2 * (limit + 5)))
        accurate = types.SimpleNamespace(WhisperRecognizer=DeadWhisper)
        with mock.patch.dict(sys.modules, {"accurate": accurate}), \
                mock.patch.multiple(prepare_dataset, HERE=root, DATA=root,
                                    SEGMENTS=root / "segments"):
            message = exit_message(prepare_dataset.main)
        assert "connection refused" in message
        assert calls == ["ko"] * limit + ["closed"]
        assert not (root / "manifest.json").exists()


def test_training_check_reports_the_reason():
    error = "Traceback ...\nno usable NVIDIA GPU (torch 2.6.0+cpu)\n"
    with mock.patch.object(pipeline.subprocess, "run",
                           lambda *a, **kw: result(1, stderr=error)):
        problems = pipeline.training_problems()
    assert len(problems) == 1 and "torch 2.6.0+cpu" in problems[0]
    with mock.patch.object(pipeline.subprocess, "run",
                           lambda *a, **kw: result(0, stdout="GPU: x")):
        assert pipeline.training_problems() == []
    compile(pipeline.TRAIN_CHECK, "TRAIN_CHECK", "exec")


def run_pipeline(root, done, stage_code):
    (root / "cookies.txt").write_text("login")
    (root / "weverse_urls.txt").write_text("https://weverse.io/a/live/4-1\n")
    state = root / ".weverse-pipeline.json"
    if done:
        state.write_text(json.dumps({"done": done}))
    with mock.patch.multiple(pipeline, HERE=root, DATA=root / "data",
                             STATE=state, preflight=lambda done: None), \
            mock.patch.object(convert_model, "fetch_tools", lambda: None), \
            mock.patch.object(pipeline.subprocess, "run",
                              lambda *a, **kw: result(stage_code)):
        pipeline.main()


def test_cookies_kept_until_download_succeeds():
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        assert "'download' failed" in exit_message(
            lambda: run_pipeline(root, [], 1))
        assert (root / "cookies.txt").exists()


def test_cookies_deleted_on_resume_after_download():
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        assert "'prepare' failed" in exit_message(
            lambda: run_pipeline(root, ["download"], 1))
        assert not (root / "cookies.txt").exists()


def test_interrupted_fetch_is_not_taken_as_finished():
    def cut_off(url, path):
        Path(path).write_text("half")
        raise OSError("connection reset")

    with tempfile.TemporaryDirectory() as d:
        target = Path(d) / "mel_filters.npz"
        with mock.patch.object(convert_model.urllib.request, "urlretrieve",
                               cut_off), \
                mock.patch.object(convert_model.socket, "setdefaulttimeout"):
            try:
                convert_model.fetch("https://example.invalid/x", target)
            except OSError:
                pass
            else:
                raise AssertionError("error was swallowed")
        assert not target.exists()


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
    print("finetune pipeline tests passed")
