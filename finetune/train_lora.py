"""LoRA fine-tune whisper-large-v3-turbo on member speech (RTX 3060 Ti).

8 GB VRAM settings: fp16 base frozen, LoRA r=32 on attention projections,
gradient checkpointing, batch 2 x grad-accum 8. Expect several hours for
2 epochs over ~5 hours of audio. Output: merged model in ./merged.
"""
import json
import wave
from pathlib import Path

import numpy as np
import torch
from peft import LoraConfig, get_peft_model
from transformers import (Seq2SeqTrainer, Seq2SeqTrainingArguments,
                          WhisperForConditionalGeneration, WhisperProcessor)

HERE = Path(__file__).parent
BASE_MODEL = "openai/whisper-large-v3-turbo"


class Dataset(torch.utils.data.Dataset):
    def __init__(self, manifest, processor):
        self.rows = manifest
        self.processor = processor

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        with wave.open(str(HERE / "segments" / row["audio"])) as wf:
            frames = wf.readframes(wf.getnframes())
        audio = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768
        features = self.processor.feature_extractor(
            audio, sampling_rate=16000).input_features[0]
        labels = self.processor.tokenizer(row["text"]).input_ids
        return {"input_features": features, "labels": labels}


def collate(batch, processor):
    features = torch.tensor(np.stack([b["input_features"] for b in batch]))
    max_len = max(len(b["labels"]) for b in batch)
    pad = processor.tokenizer.pad_token_id
    labels = torch.full((len(batch), max_len), -100, dtype=torch.long)
    for i, b in enumerate(batch):
        labels[i, :len(b["labels"])] = torch.tensor(b["labels"])
    return {"input_features": features, "labels": labels}


def main():
    assert torch.cuda.is_available(), "CUDA GPU not found"
    print("GPU:", torch.cuda.get_device_name(0))
    manifest = json.loads((HERE / "manifest.json").read_text(encoding="utf-8"))
    print(f"{len(manifest)} training segments")
    if not manifest:
        raise SystemExit("manifest is empty; rerun prepare_dataset.py")
    missing = [row["audio"] for row in manifest
               if not (HERE / "segments" / row["audio"]).exists()]
    if missing:  # would otherwise crash at a random step, hours in
        raise SystemExit(f"{len(missing)} segment files are missing (e.g. "
                         f"{missing[0]}); rerun prepare_dataset.py")
    processor = WhisperProcessor.from_pretrained(
        BASE_MODEL, language="korean", task="transcribe")
    model = WhisperForConditionalGeneration.from_pretrained(
        BASE_MODEL, torch_dtype=torch.float16)
    model.config.forced_decoder_ids = None
    model.config.suppress_tokens = []
    model.generation_config.language = "korean"
    model.generation_config.task = "transcribe"
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    lora = LoraConfig(r=32, lora_alpha=64, lora_dropout=0.05,
                      target_modules=["q_proj", "v_proj"])
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()
    args = Seq2SeqTrainingArguments(
        output_dir=str(HERE / "checkpoints"),
        per_device_train_batch_size=2,
        gradient_accumulation_steps=8,
        learning_rate=1e-4,
        warmup_steps=50,
        num_train_epochs=2,
        fp16=True,
        logging_steps=20,
        save_strategy="epoch",
        report_to=[],
        # Windows spawn cannot pickle the lambda collator below;
        # workers > 0 crash training at the first batch.
        dataloader_num_workers=0,
        remove_unused_columns=False,
    )
    trainer = Seq2SeqTrainer(
        model=model, args=args,
        train_dataset=Dataset(manifest, processor),
        data_collator=lambda b: collate(b, processor),
    )
    trainer.train()
    if not all(torch.isfinite(p).all() for p in model.parameters()
               if p.requires_grad):
        raise SystemExit("training diverged (NaN/inf weights); stopped so "
                         "that the installed -fim model is not replaced")
    print("Merging LoRA into base model...")
    merged = model.merge_and_unload()
    merged.save_pretrained(HERE / "merged")
    processor.save_pretrained(HERE / "merged")
    print("Saved ./merged. Next: convert_model.py")


if __name__ == "__main__":
    main()
