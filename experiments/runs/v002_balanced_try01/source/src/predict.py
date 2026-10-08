"""Score linguistic name patterns with a saved LoRA classifier."""

import argparse
import json
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from common import normalize_text


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument(
        "--text", action="append", required=True, help="Repeat to score a batch"
    )
    parser.add_argument(
        "--device", default="cuda:0" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()
    folder = Path(args.model_dir)
    config = json.loads((folder / "run_config.json").read_text(encoding="utf-8"))
    tokenizer = AutoTokenizer.from_pretrained(folder)
    tokenizer.padding_side = "right"
    texts = [normalize_text(text) for text in args.text]
    raw = tokenizer(texts, add_special_tokens=False, truncation=False)
    for ids in raw["input_ids"]:
        if not ids or len(ids) > config["max_length"]:
            raise ValueError(f"Input must have 1..{config['max_length']} tokens")
        if any(token in tokenizer.all_special_ids for token in ids):
            raise ValueError("Input contains a tokenizer control token")
    device = torch.device(args.device)
    dtype = (
        torch.bfloat16
        if device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8
        else torch.float32
    )
    base = AutoModelForSequenceClassification.from_pretrained(
        config["base_model"],
        revision=config["base_revision"],
        num_labels=1,
        torch_dtype=dtype,
        attn_implementation="sdpa",
        pad_token_id=tokenizer.pad_token_id,
    )
    base.config.use_cache = False
    model = PeftModel.from_pretrained(base, folder).to(device).eval()
    inputs = tokenizer.pad(raw, padding=True, return_tensors="pt").to(device)
    # PEFT keeps adapters/the head in FP32; autocast handles the BF16 backbone.
    with (
        torch.inference_mode(),
        torch.autocast(
            device_type=device.type,
            dtype=torch.bfloat16,
            enabled=dtype == torch.bfloat16,
        ),
    ):
        scores = model(**inputs).logits.float().flatten().sigmoid().cpu().tolist()
    for text, score in zip(texts, scores):
        print(
            json.dumps(
                {
                    "text": text,
                    "korean_name_pattern_score": score,
                    "score_calibrated": False,
                },
                ensure_ascii=False,
            )
        )


if __name__ == "__main__":
    main()
