"""Cut subtitle-aligned segments and filter against the current model.

Official subtitles are edited, not verbatim. Each segment is transcribed
with the existing whisper.cpp server; segments whose transcription is far
from the subtitle (likely edited/descriptive/misaligned) are dropped.
Requires the main backend's whisper model + whisper-server.exe, and
ffmpeg on PATH (bundled with yt-dlp downloads via imageio? no: install
ffmpeg or put ffmpeg.exe next to this script).
"""
import json
import re
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
DATA = HERE / "data"
SEGMENTS = HERE / "segments"
BACKEND = HERE.parent / "backend"
MAX_ERRORS_IN_A_ROW = 10
sys.path.insert(0, str(BACKEND))


def parse_vtt(path):
    cues, cur = [], None
    skip_block = False
    for line in path.read_text(encoding="utf-8").splitlines():
        # Timestamps may omit the hour field (MM:SS.mmm) under 1 hour;
        # the caption fallback may also return SRT, which uses a comma.
        m = re.match(r"(?:(\d+):)?(\d+):(\d+)[.,](\d+) --> "
                     r"(?:(\d+):)?(\d+):(\d+)[.,](\d+)", line)
        if m:
            g = [int(x) if x else 0 for x in m.groups()]
            cur = [g[0]*3600+g[1]*60+g[2]+g[3]/1000,
                   g[4]*3600+g[5]*60+g[6]+g[7]/1000, ""]
            cues.append(cur)
            skip_block = False
        elif line.startswith(("NOTE", "STYLE", "REGION")):
            skip_block = True  # comment/style block, not speech
            cur = None
        elif (cur and not skip_block and line.strip()
              and not line.startswith(("WEBVTT", "Kind:", "Language:"))):
            cur[2] += re.sub(r"<[^>]+>", "", line.strip()) + " "
    out = []
    for start, end, text in cues:
        text = text.strip()
        if not (2.0 <= end - start <= 15.0):
            continue
        if text.startswith("[") or text.startswith("("):
            continue  # descriptive caption, not speech
        if not any("\uac00" <= ch <= "\ud7a3" for ch in text):
            continue
        out.append((start, end, text))
    return out


def cer(ref, hyp):
    ref = re.sub(r"\s+", "", ref)
    hyp = re.sub(r"\s+", "", hyp)
    if not ref:
        return 1.0
    dp = list(range(len(hyp) + 1))
    for i, rc in enumerate(ref, 1):
        prev, dp[0] = dp[0], i
        for j, hc in enumerate(hyp, 1):
            cur = min(dp[j] + 1, dp[j-1] + 1, prev + (rc != hc))
            prev, dp[j] = dp[j], cur
    return dp[-1] / len(ref)


def main():
    if not any((DATA / (p.name.split(".")[0] + ".wav")).exists()
               for p in DATA.glob("*.ko.vtt")):
        sys.exit(f"ERROR: no audio + Korean subtitle pairs in {DATA}; "
                 "the download step has to be repeated.")
    from accurate import WhisperRecognizer
    SEGMENTS.mkdir(exist_ok=True)
    whisper = WhisperRecognizer()
    manifest = []
    kept = dropped = errors_in_a_row = 0
    try:
        for vtt in sorted(DATA.glob("*.ko.vtt")):
            vid = vtt.name.split(".")[0]
            wav_path = DATA / f"{vid}.wav"
            if not wav_path.exists():
                continue
            with wave.open(str(wav_path)) as wf:
                channels, rate = wf.getnchannels(), wf.getframerate()
                frames = wf.readframes(wf.getnframes())
            audio = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768
            if channels > 1:
                audio = audio.reshape(-1, channels).mean(axis=1)
            if rate != 16000:
                n = int(len(audio) * 16000 / rate)
                audio = np.interp(np.linspace(0, len(audio) - 1, n),
                                  np.arange(len(audio)), audio).astype(np.float32)
            print(f"{vid}: audio {rate} Hz {channels}ch -> 16k mono")
            for idx, (start, end, text) in enumerate(parse_vtt(vtt)):
                seg = audio[int(start*16000):int(end*16000)]
                if len(seg) < 16000:
                    continue
                try:
                    hyp = whisper.transcribe(seg, "ko")
                except Exception as e:
                    dropped += 1
                    errors_in_a_row += 1
                    if errors_in_a_row >= MAX_ERRORS_IN_A_ROW:
                        # The server died or hangs. Going on would train
                        # on a fraction of the data, then delete the rest.
                        sys.exit("ERROR: whisper-server stopped answering "
                                 f"({e}); see backend/logs/whisper.log, "
                                 "then rerun. Nothing was deleted.")
                    continue
                errors_in_a_row = 0
                if cer(text, hyp) > 0.45:
                    dropped += 1
                    continue
                name = f"{vid}_{idx:04d}.wav"
                with wave.open(str(SEGMENTS / name), "wb") as wf:
                    wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(16000)
                    wf.writeframes((seg.clip(-1, 1) * 32767).astype("<i2").tobytes())
                manifest.append({"audio": name, "text": text})
                kept += 1
            print(f"{vid}: kept so far {kept}, dropped {dropped}", flush=True)
    finally:
        whisper.close()
    (HERE / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    hours = sum(1 for _ in manifest)
    print(f"Done: {kept} segments kept, {dropped} dropped.")
    if kept < 200:
        # 21 replays should yield thousands of segments. Far fewer
        # means subtitles/audio are misaligned; training on that
        # would overwrite the good -fim model with a worse one.
        # Raw data is kept (pipeline deletes it only on success).
        sys.exit(f"ERROR: only {kept} segments kept (<200); "
                 "subtitle/audio alignment looks wrong, not training.")
    print("Next: train_lora.py")


if __name__ == "__main__":
    main()
