"""Download accuracy-stage models (Whisper + HY-MT + llama.cpp).

Total download is about 3.2 GB. Whisper and both zips have a pinned size
and SHA-256; HY-MT has no pinned hash, so its length is checked against
the server's Content-Length. Mismatches are deleted. Sources:
- Whisper large-v3-turbo q8_0: huggingface.co/ggerganov/whisper.cpp
- whisper.cpp Windows CUDA build: github.com/ggml-org/whisper.cpp releases
- HY-MT1.5-1.8B GGUF Q6_K: huggingface.co/tencent/HY-MT1.5-1.8B-GGUF
  (WLT_HY_MODEL=7b downloads HY-MT1.5-7B Q4_K_M instead, about 4.6 GB)
- llama.cpp Windows Vulkan build: github.com/ggml-org/llama.cpp releases
"""
import hashlib
import http.client
import os
import sys
import urllib.request
import zipfile
from pathlib import Path

BASE = Path(__file__).resolve().parent
HY_DIR = BASE / "models" / "hy-mt"
LLAMA_DIR = BASE / "tools" / "llama"

WHISPER_DIR = BASE / "models" / "whisper"
WHISPER_TOOLS = BASE / "tools" / "whisper"
WHISPER_MODEL = ("ggml-large-v3-turbo-q8_0.bin", 874188075,
                 "317eb69c11673c9de1e1f0d459b253999804ec71ac4c23c17ecf5fbe24e259a1")
WHISPER_ZIP = (
    "whisper-bin-win-cuda-12.4.0-x64.zip",
    735571214,
    "34f872ce724ca1ff0a4afca481853e5ee74250f8cb22153e499f953562846039",
    "https://github.com/ggml-org/whisper.cpp/releases/download/b5907/"
    "whisper-bin-win-cuda-12.4.0-x64.zip",
)
# (name, repo, smallest plausible size). Exact size and SHA-256 are not
# known here, so an existing file can only be checked for a gross
# truncation: the real files are about 1.47 GB and 4.62 GB, and the
# limits leave room for rounding in those figures.
HY_FILES = {
    "1.8b": ("HY-MT1.5-1.8B-Q6_K.gguf", "HY-MT1.5-1.8B-GGUF", 1_300_000_000),
    "7b": ("HY-MT1.5-7B-Q4_K_M.gguf", "HY-MT1.5-7B-GGUF", 4_200_000_000),
}
LLAMA_ZIP = (
    "llama-b13171-bin-win-vulkan-x64.zip",
    39010051,
    "71436f810fce3195ce5f90603184cc14da31f5401c60d1624ef8c723ff74a0cd",
    "https://github.com/ggml-org/llama.cpp/releases/download/b13171/"
    "llama-b13171-bin-win-vulkan-x64.zip",
)


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url, dest):
    print(f"Downloading {dest.name} ...", flush=True)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(
        url, headers={"User-Agent": "model-downloader"})
    done = 0
    try:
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
    except (OSError, http.client.HTTPException) as exc:
        tmp.unlink(missing_ok=True)
        sys.exit(f"\nERROR: downloading {dest.name} failed ({exc}). "
                 "Check your network and run again.")
    print()
    # A dropped connection just looks like the end of the file.
    if total and done != total:
        tmp.unlink(missing_ok=True)
        sys.exit(f"ERROR: {dest.name} is incomplete ({done} of {total} "
                 "bytes) and was deleted. Run again.")
    tmp.replace(dest)


def ensure(url, dest, size, sha, min_size=1_000_000):
    if dest.exists() and (size is None or dest.stat().st_size == size) and (
        sha is None or sha256_of(dest) == sha
    ) and dest.stat().st_size > min_size:
        print(f"{dest.name}: already present"
              + (" and verified." if sha else
                 " (size looks right; no pinned SHA-256)."))
        return
    if dest.exists():
        print(f"{dest.name}: existing file is damaged or incomplete, "
              "downloading it again.")
    download(url, dest)
    if (size and dest.stat().st_size != size) or (
            sha and sha256_of(dest) != sha) or (
            dest.stat().st_size <= 1_000_000):  # an error page, not a model
        dest.unlink(missing_ok=True)
        sys.exit(f"ERROR: {dest.name} failed verification and was deleted. "
                 "Check your network and run again.")
    print(f"{dest.name}: downloaded"
          + (" and verified." if sha else
             " (length checked; no pinned SHA-256)."))


def extract_zip(zip_path, dest_dir, exe_name):
    dest_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        for member in zf.namelist():
            if member.startswith("/") or ".." in Path(member).parts:
                sys.exit(f"ERROR: unsafe path in zip: {member}")
        zf.extractall(dest_dir)
    zip_path.unlink(missing_ok=True)
    print(f"{exe_name} extracted.")


def main():
    name, size, sha = WHISPER_MODEL
    ensure(
        f"https://huggingface.co/ggerganov/whisper.cpp/resolve/main/{name}",
        WHISPER_DIR / name, size, sha,
    )
    if sys.platform.startswith("win"):
        zip_name, zip_size, zip_sha, zip_url = WHISPER_ZIP
        if not list(WHISPER_TOOLS.rglob("whisper-server.exe")):
            zip_path = BASE / "tools" / zip_name
            ensure(zip_url, zip_path, zip_size, zip_sha)
            extract_zip(zip_path, WHISPER_TOOLS, "whisper.cpp")
        else:
            print("whisper-server.exe: already present.")
    want_7b = os.environ.get("WLT_HY_MODEL", "").strip().lower() in (
        "7b", "7b-force")
    name, repo, min_size = HY_FILES["7b" if want_7b else "1.8b"]
    ensure(
        f"https://huggingface.co/tencent/{repo}/resolve/main/{name}",
        HY_DIR / name, None, None, min_size,
    )
    if sys.platform.startswith("win"):
        zip_name, zip_size, zip_sha, zip_url = LLAMA_ZIP
        if not list(LLAMA_DIR.rglob("llama-server.exe")):
            zip_path = BASE / "tools" / zip_name
            ensure(zip_url, zip_path, zip_size, zip_sha)
            extract_zip(zip_path, LLAMA_DIR, "llama.cpp")
        else:
            print("llama-server.exe: already present.")
    print("Accuracy models ready.")


if __name__ == "__main__":
    main()
