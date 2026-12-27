"""Download Weverse live replay audio + official Korean subtitles.

Auth: cookies.txt exported from the logged-in Chrome session
(Chrome App-Bound Encryption blocks --cookies-from-browser).
Audio only, converted to 16kHz mono wav; source file deleted after
conversion. Videos without a Korean subtitle track are skipped and
their audio deleted. Personal use only; do not redistribute.
"""
import http.cookiejar
import json
import re
import subprocess
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).parent
DATA = HERE / "data"
URLS = HERE / "weverse_urls.txt"


def find_caption_urls(obj, out=None):
    """Recursively collect caption/subtitle URLs from yt-dlp info JSON.
    The Weverse extractor does not expose subtitle tracks, but the raw
    API payloads it embeds may still reference caption files."""
    if out is None:
        out = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(v, str) and v.startswith("http") and (
                    "caption" in k.lower() or "subtitle" in k.lower()
                    or ".vtt" in v or "caption" in v.lower()):
                out.append(v)
            else:
                find_caption_urls(v, out)
    elif isinstance(obj, list):
        for v in obj:
            find_caption_urls(v, out)
    return out


def adopt_korean_sub(vid):
    """Keep one Korean track as <vid>.ko.vtt. yt-dlp names them after the
    site's codes (ko_KR, ko_KR_fan1); official ones go before fan-made."""
    target = DATA / f"{vid}.ko.vtt"
    if not target.exists():
        ko = sorted(DATA.glob(f"{vid}.ko*.vtt"),
                    key=lambda p: ("_fan" in p.name, p.name))
        if ko:
            ko[0].replace(target)
    return target.exists()


def is_korean_caption(body):
    return (b"-->" in body and len(body) > 200 and
            re.search("[\uac00-\ud7a3]", body.decode("utf-8", "replace"))
            is not None)


def fetch_captions_fallback(url, vid, auth):
    """Dump raw info JSON and try to fetch a Korean caption file.
    False: there is none. None: could not find out, worth a retry."""
    r = subprocess.run(
        [sys.executable, "-m", "yt_dlp", *auth, "-j",
         "--no-playlist", "--no-warnings", url],
        capture_output=True, text=True)
    if r.returncode != 0:
        return None
    try:
        info = json.loads(r.stdout)
    except json.JSONDecodeError:
        return None
    urls = find_caption_urls(info)
    ko = [u for u in urls if re.search(r"ko|korean", u, re.I)] or urls
    jar = http.cookiejar.MozillaCookieJar()
    cookie_file = HERE / "cookies.txt"
    if cookie_file.exists():
        try:
            jar.load(str(cookie_file), ignore_discard=True,
                     ignore_expires=True)
        except Exception:
            pass
    opener = urllib.request.build_opener(
        urllib.request.HTTPCookieProcessor(jar))
    for u in ko:
        try:
            with opener.open(u, timeout=30) as resp:
                body = resp.read()
        except Exception:  # yt-dlp guesses .ttml and .vtt; one may be 404
            continue
        if is_korean_caption(body):
            (DATA / f"{vid}.ko.vtt").write_bytes(body)
            print(f"{vid}: captions fetched via API fallback")
            return True
    return False


def main():
    import imageio_ffmpeg
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    DATA.mkdir(exist_ok=True)
    urls = [l.strip() for l in
            URLS.read_text(encoding="utf-8-sig").splitlines() if l.strip()]
    ok = skipped = 0
    failed = []
    for url in urls:
        vid = url.rstrip("/").split("/")[-1]
        if (DATA / f"{vid}.wav").exists() and (DATA / f"{vid}.ko.vtt").exists():
            print(f"{vid}: already downloaded, skip")
            ok += 1
            continue
        cookie_file = HERE / "cookies.txt"
        auth = (["--cookies", str(cookie_file)] if cookie_file.exists()
                else ["--cookies-from-browser", "chrome"])
        # Phase 1: subtitles only. Weverse serves no audio-only format,
        # so never download media before confirming Korean subs exist.
        print(f"{vid}: checking Korean subtitles...", flush=True)
        r = subprocess.run([
            sys.executable, "-m", "yt_dlp", *auth,
            "--skip-download",
            "--write-subs", "--write-auto-subs",
            "--sub-langs", "ko.*", "--sub-format", "vtt",
            "--no-playlist", "--no-warnings",
            "-o", str(DATA / f"{vid}.%(ext)s"), url,
        ])
        if not adopt_korean_sub(vid):
            # An expired login or a network error is not "no subtitles":
            # counted as skipped, the stage would succeed and the
            # pipeline would delete cookies.txt with videos missing.
            found = (None if r.returncode != 0
                     else fetch_captions_fallback(url, vid, auth))
            if found is None:
                print(f"{vid}: could not check subtitles (login expired, "
                      "network, or video removed?)")
                failed.append(url)
                continue
            if not found:
                print(f"{vid}: no Korean subtitles found, skip "
                      "(no media downloaded)")
                skipped += 1
                continue
        # Phase 2: lowest video format (audio is all we keep).
        print(f"{vid}: subtitles OK, downloading lowest format...",
              flush=True)
        r = subprocess.run([
            sys.executable, "-m", "yt_dlp",
            *auth,
            "--ffmpeg-location", ffmpeg,
            "-f", "worst",
            "--no-playlist", "--no-warnings",
            "-o", str(DATA / f"{vid}.%(ext)s"), url,
        ])
        audio = sorted(
            (p for p in DATA.glob(f"{vid}.*")
             if p.suffix not in (".vtt", ".wav", ".part", ".ytdl")),
            key=lambda p: p.stat().st_size, reverse=True)
        if r.returncode != 0 or not audio:
            print(f"{vid}: download failed (cookies expired?)")
            failed.append(url)
            continue
        # A half-written .wav would count as "already downloaded" on the
        # next run, so it only gets its real name once it is complete.
        part = DATA / f"{vid}.wav.part"
        r = subprocess.run([ffmpeg, "-y", "-v", "error", "-i", str(audio[0]),
                            "-ac", "1", "-ar", "16000", "-f", "wav",
                            str(part)])
        if r.returncode != 0:
            print(f"{vid}: audio conversion failed (disk full?)")
            failed.append(url)
            continue
        part.replace(DATA / f"{vid}.wav")
        for p in audio:
            p.unlink()
        ok += 1
    print(f"Done: {ok} ready, {skipped} no Korean subs, "
          f"{len(failed)} failed.")
    for url in failed:
        print("  failed:", url)
    if ok == 0:
        sys.exit("ERROR: nothing downloaded; cookies.txt may be "
                 "expired -- re-export it from a logged-in Weverse tab.")
    if failed:
        # Fail loudly while cookies.txt still exists so a rerun can
        # retry just the missing videos; already-downloaded ones skip.
        sys.exit(f"ERROR: {len(failed)} videos failed; rerun to retry "
                 "only those (cookies.txt kept for the retry). If the "
                 "same one keeps failing, delete its line from "
                 "weverse_urls.txt and rerun.")


if __name__ == "__main__":
    main()
