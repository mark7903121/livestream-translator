"""Stage-aware orchestrator for the Weverse-replay fine-tune round.

Why this exists: the old .bat deleted segments/checkpoints/merged at
every start, so a failure after the (hours-long) download or training
forced a full redo -- and cookies.txt was already deleted by then.
This pipeline records completed stages in .weverse-pipeline.json and
resumes from the first unfinished stage. Cleanup for minimal storage
happens only after the stage that makes the data obsolete succeeds,
and previous-round leftovers are cleared once, on the first run.
"""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import convert_model

HERE = Path(__file__).parent
STATE = HERE / ".weverse-pipeline.json"
DATA = HERE / "data"
STAGES = ["download", "prepare", "train", "convert"]
SCRIPTS = {
    "download": "download_weverse.py",
    "prepare": "prepare_dataset.py",
    "train": "train_lora.py",
    "convert": "convert_model.py",
}
# Leftovers from the previous (FIM-LOG) round or from this round once
# the final model is installed. Deleted for minimal storage.
LEFTOVERS = ["segments", "checkpoints", "merged", "manifest.json",
             "openai-whisper", "whisper.cpp", "ggml-fim.bin"]
# Runs in its own process: torch must not hold GPU memory in this one,
# and a broken install must not take the pipeline down with it.
TRAIN_CHECK = """
import sys
import accelerate, imageio_ffmpeg, torch, yt_dlp
from peft import LoraConfig, get_peft_model
from transformers import (Seq2SeqTrainer, Seq2SeqTrainingArguments,
                          WhisperForConditionalGeneration, WhisperProcessor)
if not torch.cuda.is_available():
    sys.exit(f'no usable NVIDIA GPU (torch {torch.__version__})')
free = torch.cuda.mem_get_info()[0] / 1e9
print(f'GPU: {torch.cuda.get_device_name(0)}, {free:.1f} GB free')
"""


def remaining_stages(done):
    return [s for s in STAGES if s not in done]


def video_ids():
    urls = (HERE / "weverse_urls.txt").read_text(
        encoding="utf-8-sig").splitlines()
    return [u.strip().rstrip("/").split("/")[-1] for u in urls if u.strip()]


def stale_data_files(data_dir, keep_ids):
    """Files in data/ that are not part of this round (e.g. last
    round's FIM-LOG audio). Partial downloads of this round are kept
    so yt-dlp can resume them."""
    if not data_dir.exists():
        return []
    return [p for p in data_dir.iterdir()
            if p.is_file() and p.name.split(".")[0] not in keep_ids]


def remove(path):
    if path.is_dir():
        shutil.rmtree(path, ignore_errors=True)
    elif path.exists():
        path.unlink()


def training_problems():
    r = subprocess.run([sys.executable, "-c", TRAIN_CHECK],
                       capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    if r.returncode == 0:
        print(r.stdout.strip(), flush=True)
        return []
    lines = (r.stderr or "").strip().splitlines()
    return ["training cannot start: "
            f"{lines[-1] if lines else f'exit code {r.returncode}'}. If a "
            "package is missing or torch is a '+cpu' build, delete "
            "finetune\\.venv and run run-finetune.bat to rebuild it."]


def preflight(done):
    """Check every later stage's prerequisites before the expensive
    download starts, so failures surface in seconds, not hours."""
    problems = []
    if "download" not in done:
        ids = video_ids()
        missing = [v for v in ids
                   if not ((DATA / f"{v}.wav").exists()
                           and (DATA / f"{v}.ko.vtt").exists())]
        cookies = HERE / "cookies.txt"
        if missing and cookies.exists():
            if "weverse.io" not in cookies.read_text(
                    encoding="utf-8", errors="replace"):
                problems.append("cookies.txt has no weverse.io cookies. "
                                "Export it again from a logged-in "
                                "Weverse tab.")
        elif missing:
            problems.append(
                f"cookies.txt not found in {HERE} and {len(missing)} "
                "videos still need downloading. Export Weverse cookies "
                "with the 'Get cookies.txt LOCALLY' extension first.")
    if "prepare" not in done:
        backend = HERE.parent / "backend"
        if not list((backend / "models" / "whisper").glob("*.bin")):
            problems.append("backend whisper model missing; run "
                            "start-backend.bat once first.")
        if not list((backend / "tools" / "whisper").rglob(
                "whisper-server*")):
            problems.append("whisper-server not found under "
                            "backend/tools/whisper; run "
                            "start-backend.bat once first.")
    if "train" not in done:
        problems += training_problems()
    if os.name == "nt" and "convert" not in done and not list(
            (HERE.parent / "backend" / "tools" / "whisper").rglob(
                "whisper-quantize.exe")):
        print("NOTE: whisper-quantize.exe not found; the new model will "
              "be about twice as large (more GPU memory).")
    free_gb = shutil.disk_usage(HERE).free / 1e9
    if free_gb < 12:
        problems.append(f"only {free_gb:.1f} GB free on this drive; "
                        "training + conversion need ~12 GB peak.")
    if problems:
        for p in problems:
            print("PREFLIGHT:", p)
        sys.exit("Fix the above and rerun; no data was deleted.")


def main():
    if "--check" in sys.argv[1:]:  # used by run-finetune.bat
        preflight(["download"])
        return
    done = []
    if STATE.exists():
        done = json.loads(STATE.read_text()).get("done", [])
    if "download" in done:
        # The last run may have been closed before it got to this.
        remove(HERE / "cookies.txt")
    preflight(done)
    if not STATE.exists():
        # First run of this round: clear previous-round leftovers,
        # keep any partial downloads belonging to this round.
        for name in LEFTOVERS:
            remove(HERE / name)
        for p in stale_data_files(DATA, set(video_ids())):
            p.unlink()
        STATE.write_text(json.dumps({"done": done}))
    if "convert" not in done:
        try:
            convert_model.fetch_tools()
        except Exception as e:
            sys.exit(f"Cannot download the converter: {e}. Check the "
                     "network and rerun; the last stage needs it.")
    for stage in remaining_stages(done):
        print(f"\n=== stage: {stage} ===", flush=True)
        r = subprocess.run([sys.executable, str(HERE / SCRIPTS[stage])])
        if r.returncode != 0:
            sys.exit(f"Stage '{stage}' failed. Fix and rerun this "
                     "file; completed stages are kept and skipped. "
                     "(cookies.txt is kept until download succeeds.)")
        done.append(stage)
        STATE.write_text(json.dumps({"done": done}))
        if stage == "download":
            remove(HERE / "cookies.txt")  # credential: delete ASAP
        if stage == "prepare":
            remove(DATA)  # raw audio/subs no longer needed
    for name in LEFTOVERS:
        remove(HERE / name)
    remove(DATA)
    remove(STATE)
    print("\nDone. Only the updated -fim model remains. "
          "Start it with start-backend-fim.bat.")


if __name__ == "__main__":
    main()
