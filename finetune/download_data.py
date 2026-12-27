"""Download FIM-LOG audio + Korean subtitles from the official channel.

Personal use only. Videos are found by search; only LE SSERAFIM official
channel uploads are kept.
"""
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).parent
DATA = HERE / "data"
OFFICIAL_CHANNEL = "UCs-QBT4qkj_YiQw1ZntDO3g"
MAX_VIDEOS = 20


def yt_dlp(*args):
    return subprocess.run([sys.executable, "-m", "yt_dlp", *args],
                          capture_output=True, text=True)


def main():
    DATA.mkdir(exist_ok=True)
    print("Searching official FIM-LOG videos...")
    result = yt_dlp(
        "--no-warnings", "--flat-playlist",
        "--print", "%(id)s\t%(channel_id)s\t%(title)s",
        f"ytsearch60:FIM-LOG LE SSERAFIM",
    )
    videos = []
    for line in result.stdout.splitlines():
        parts = line.split("\t")
        if len(parts) == 3 and parts[1] == OFFICIAL_CHANNEL:
            videos.append((parts[0], parts[2]))
    videos = videos[:MAX_VIDEOS]
    print(f"Found {len(videos)} official videos.")
    (DATA / "videos.json").write_text(
        json.dumps(videos, ensure_ascii=False, indent=2), encoding="utf-8")
    for vid, title in videos:
        if (DATA / f"{vid}.wav").exists() and (DATA / f"{vid}.ko.vtt").exists():
            print(f"skip {vid} (done)")
            continue
        print(f"downloading {vid} {title[:50]}")
        import imageio_ffmpeg
        r = yt_dlp(
            "--no-warnings", "--ffmpeg-location",
            imageio_ffmpeg.get_ffmpeg_exe(),
            "--write-subs", "--sub-langs", "ko",
            "--sub-format", "vtt",
            "-f", "bestaudio[abr<=96]/bestaudio",
            "-x", "--audio-format", "wav",
            "--postprocessor-args", "-ar 16000 -ac 1",
            "-o", str(DATA / f"{vid}.%(ext)s"),
            f"https://www.youtube.com/watch?v={vid}",
        )
        if r.returncode != 0:
            print(f"  failed: {r.stderr.strip()[-200:]}")
    ready = [p for p in DATA.glob("*.ko.vtt")
             if (DATA / (p.name.split(".")[0] + ".wav")).exists()]
    if not ready:
        sys.exit("ERROR: no video with both audio and Korean subtitles. "
                 "Check the network and update yt-dlp. "
                 + (result.stderr or "").strip()[-200:])
    print(f"Download finished, {len(ready)} videos ready. "
          "Next: prepare_dataset.py")


if __name__ == "__main__":
    main()
