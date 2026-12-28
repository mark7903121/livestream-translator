"""Download the SenseVoice int8 model from the official sherpa-onnx repo
on Hugging Face, verifying SHA-256 before use. Skips files already present
and valid. Only connects to huggingface.co."""
import hashlib
import sys
import urllib.request
from pathlib import Path

BASE = Path(__file__).resolve().parent
MODEL_DIR = BASE / "models" / "sense-voice"
REPO = "csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17"
FILES = {
    "model.int8.onnx": (
        239233841,
        "c71f0ce00bec95b07744e116345e33d8cbbe08cef896382cf907bf4b51a2cd51",
    ),
    "tokens.txt": (
        315894,
        "f449eb28dc567533d7fa59be34e2abca8784f771850c78a47fb731a31429a1dc",
    ),
}
TEST_WAVS = ["en.wav", "ja.wav", "ko.wav", "zh.wav"]


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url, dest):
    print(f"Downloading {dest.name} ...", flush=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "weverse-live-translate/0.1"})
    done = 0
    with urllib.request.urlopen(req, timeout=30) as resp, \
            open(tmp, "wb") as out:
        total = int(resp.headers.get("Content-Length") or 0)
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            out.write(chunk)
            done += len(chunk)
            if total:
                print(f"\r  {done // (1 << 20)} / {total // (1 << 20)} MB",
                      end="", flush=True)
    print()
    tmp.replace(dest)


def ensure(name, size, sha):
    dest = MODEL_DIR / name
    if dest.exists() and dest.stat().st_size == size and sha256_of(dest) == sha:
        print(f"{name}: already present and verified.")
        return
    download(f"https://huggingface.co/{REPO}/resolve/main/{name}", dest)
    if dest.stat().st_size != size or sha256_of(dest) != sha:
        dest.unlink(missing_ok=True)
        sys.exit(f"ERROR: {name} failed SHA-256 verification and was deleted. "
                 "Check your network and run again.")
    print(f"{name}: downloaded and verified.")


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    for name, (size, sha) in FILES.items():
        ensure(name, size, sha)
    if "--with-tests" in sys.argv:
        wav_dir = MODEL_DIR / "test_wavs"
        wav_dir.mkdir(exist_ok=True)
        for name in TEST_WAVS:
            dest = wav_dir / name
            if not dest.exists():
                download(
                    f"https://huggingface.co/{REPO}/resolve/main/test_wavs/{name}",
                    dest,
                )
    print("Model ready.")


if __name__ == "__main__":
    main()
