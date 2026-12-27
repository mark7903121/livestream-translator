"""Convert merged HF model to whisper.cpp ggml q8_0 and install it.

convert-h5-to-ggml.py takes (model_dir, openai/whisper repo, output_dir):
the second argument is the OpenAI whisper repo, used only for
whisper/assets/mel_filters.npz -- not the whisper.cpp repo. It also
requires vocab.json and added_tokens.json inside the model dir, which
WhisperProcessor.save_pretrained does not always write, so fetch any
missing ones from the base model repo.
"""
import shutil
import socket
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

HERE = Path(__file__).parent
BACKEND = HERE.parent / "backend"
DEST = BACKEND / "models" / "whisper" / "ggml-large-v3-turbo-q8_0-fim.bin"
BASE_MODEL = "openai/whisper-large-v3-turbo"
MEL_FILTERS_URL = (
    "https://github.com/openai/whisper/raw/"
    "c5d42560760a05584c1c79546a098287e5a771eb/whisper/assets/mel_filters.npz"
)


def fetch(url, path):
    """Download under a temporary name, so that an interrupted download
    is not taken for a finished one on the next run."""
    socket.setdefaulttimeout(60)
    part = path.with_name(path.name + ".part")
    urllib.request.urlretrieve(url, part)
    part.replace(path)


def ensure_mel_filters():
    """Return a dir shaped like the openai/whisper repo for the converter."""
    root = HERE / "openai-whisper"
    target = root / "whisper" / "assets" / "mel_filters.npz"
    if not target.exists():
        print("Downloading mel_filters.npz from openai/whisper...")
        target.parent.mkdir(parents=True, exist_ok=True)
        fetch(MEL_FILTERS_URL, target)
    return root


def ensure_tokenizer_files(model_dir):
    missing = [n for n in ("vocab.json", "added_tokens.json")
               if not (model_dir / n).exists()]
    if not missing:
        return
    from huggingface_hub import hf_hub_download
    for name in missing:
        print(f"Fetching {name} from {BASE_MODEL}...")
        shutil.copy(hf_hub_download(BASE_MODEL, name), model_dir / name)


def fetch_tools():
    """Converter source and mel filters. The Weverse pipeline calls this
    before training, so a dead link shows up before the long stages."""
    repo = HERE / "whisper.cpp"
    if not repo.exists():
        print("Downloading whisper.cpp source for the converter...")
        zip_path = HERE / "whisper.cpp.zip"
        fetch("https://github.com/ggml-org/whisper.cpp/archive/refs/tags/b5907.zip",
              zip_path)
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(HERE)
        (HERE / "whisper.cpp-b5907").rename(repo)
        zip_path.unlink()
    return repo, ensure_mel_filters()


def main():
    merged = HERE / "merged"
    if not merged.exists():
        sys.exit("merged/ not found; run train_lora.py first")
    repo, openai_repo = fetch_tools()
    ensure_tokenizer_files(merged)
    ggml = HERE / "ggml-fim.bin"
    subprocess.run([sys.executable,
                    str(repo / "models" / "convert-h5-to-ggml.py"),
                    str(merged), str(openai_repo), str(HERE)],
                   check=True)
    produced = HERE / "ggml-model.bin"
    if not produced.exists():
        candidates = list(HERE.glob("ggml-model*.bin"))
        if not candidates:
            sys.exit("converter produced no ggml file")
        produced = candidates[0]
    ggml.unlink(missing_ok=True)
    produced.rename(ggml)
    DEST.parent.mkdir(parents=True, exist_ok=True)
    quantize = list((BACKEND / "tools" / "whisper").rglob("whisper-quantize.exe"))
    # Install via a temp file + atomic replace, so a failed quantize
    # cannot corrupt the currently working -fim model.
    tmp_dest = DEST.with_suffix(".tmp")
    if quantize:
        subprocess.run([str(quantize[0]), str(ggml), str(tmp_dest), "q8_0"],
                       check=True)
        ggml.unlink()
    else:
        print("whisper-quantize.exe not found; installing unquantized model")
        shutil.move(ggml, tmp_dest)
    try:
        tmp_dest.replace(DEST)
    except PermissionError:
        # Windows refuses to replace a model that is loaded right now.
        sys.exit(f"ERROR: {DEST.name} is in use. Close the backend window "
                 "and rerun; only this conversion is repeated.")
    print(f"Installed {DEST}")
    print("Use it by setting WLT_WHISPER_MODEL to that path before "
          "starting the backend (see finetune README).")


if __name__ == "__main__":
    main()
