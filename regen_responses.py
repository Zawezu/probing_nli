"""Regenerate model responses (without hooks or activation saving) with a higher token budget.

Useful when `max_new_tokens=4` in `activations.py` truncated verbose responses (e.g.
`llm_jp_3` in Japanese) before the model emitted its classification label. Writes
directly to `data/responses/<model>/<lang>/<split>/responses_merged.json` in original
dataset order, matching `merge_response_batches`.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from collections import Counter
from pathlib import Path

# Ensure the repository root is on sys.path even when this script lives in a subdirectory.
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch as t
from tqdm import tqdm

from activations import ActivationRecorder, device
from experiment_3 import Response
from sick import SICKMergedDataset
from utils import LANGUAGES


def regen_responses_for_split(
    recorder: ActivationRecorder,
    language: str,
    split: str,
    batch_size: int,
    max_new_tokens: int,
    output_root: Path,
    dry_run_batches: int | None = None,
) -> Path | None:
    """Generate responses for one (model, language, split) and save responses_merged.json."""
    assert recorder.tokenizer is not None and recorder.hf_model is not None

    dataset = SICKMergedDataset(language, split)

    if recorder.tokenizer.pad_token_id is None:
        recorder.tokenizer.pad_token_id = recorder.tokenizer.eos_token_id

    sentence_a_all = [pair[0] for pair in dataset.sentence_pairs]
    sentence_b_all = [pair[1] for pair in dataset.sentence_pairs]
    all_messages = recorder.generate_messages_batch(
        (sentence_a_all, sentence_b_all),
        language,
        hypothesis_only=recorder.hypothesis_only,
    )
    all_original_ids = dataset.original_ids

    all_input_ids: list[list[int]] = recorder.tokenizer.apply_chat_template(
        all_messages,
        add_generation_prompt=True,
        tokenize=True,
        padding=False,
        return_dict=True,
    )["input_ids"]

    # Sort deterministically by exact prompt length to minimize padding waste.
    ordered_indices = sorted(
        range(len(all_input_ids)),
        key=lambda i: (len(all_input_ids[i]), i),
    )
    batches = [
        ordered_indices[start : start + batch_size]
        for start in range(0, len(ordered_indices), batch_size)
    ]
    if dry_run_batches is not None:
        batches = batches[:dry_run_batches]

    eos_token_ids = recorder._get_eos_token_ids()
    generate_eos_arg: int | list[int] | None = (
        eos_token_ids[0]
        if len(eos_token_ids) == 1
        else (eos_token_ids if eos_token_ids else None)
    )

    records: list[dict] = []
    for batch_indices in tqdm(
        batches,
        desc=f"{recorder.output_name} {language}/{split} (max_new_tokens={max_new_tokens})",
        total=len(batches),
    ):
        messages_batch = [all_messages[i] for i in batch_indices]
        batch_input_ids = [all_input_ids[i] for i in batch_indices]
        batch_original_ids = [all_original_ids[i] for i in batch_indices]

        tokens = recorder.tokenizer.pad(
            {"input_ids": batch_input_ids},
            padding=True,
            pad_to_multiple_of=8,
            return_tensors="pt",
        ).to(device)

        with t.inference_mode():
            generated_ids = recorder.hf_model.generate(
                input_ids=tokens.input_ids,
                attention_mask=tokens.attention_mask,
                max_new_tokens=max_new_tokens,
                num_beams=1,
                do_sample=False,
                eos_token_id=generate_eos_arg,
                pad_token_id=recorder.tokenizer.eos_token_id,
            )

        input_length = tokens.input_ids.shape[1]
        decoded = recorder.tokenizer.batch_decode(
            generated_ids[:, input_length:],
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        cleaned = [
            text.encode("utf-8", errors="replace").decode("utf-8") for text in decoded
        ]

        for msgs, resp, orig_id, sample_idx in zip(
            messages_batch, cleaned, batch_original_ids, batch_indices
        ):
            records.append(
                {
                    "message": msgs,
                    "response": resp,
                    "original_id": orig_id,
                    "sample_index": sample_idx,
                }
            )

    # Restore original dataset order (matches merge_response_batches).
    records.sort(key=lambda rec: rec["sample_index"])

    parsed = [Response(rec, i, language) for i, rec in enumerate(records)]
    unk_count = sum(1 for r in parsed if r.label == -1)
    top_responses = Counter(r.response for r in parsed).most_common(5)
    print(
        f"[{recorder.output_name} {language}/{split}] "
        f"n={len(records)}, unk={unk_count} ({100.0 * unk_count / max(1, len(records)):.2f}%) | "
        f"top={top_responses}"
    )

    if dry_run_batches is not None:
        print("Dry run enabled — skipping file write.")
        return None

    out_dir = output_root / recorder.output_name / language / split
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "responses_merged.json"

    # Atomic write so an interrupted run never leaves a truncated JSON file.
    fd, tmp_path = tempfile.mkstemp(dir=out_dir, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(records, f, ensure_ascii=False)
        os.replace(tmp_path, out_path)
    except BaseException:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise

    print(f"Saved {len(records)} responses to {out_path}")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Regenerate responses_merged.json with a higher max_new_tokens (no activation hooks)."
    )
    parser.add_argument(
        "-m",
        "--model",
        default="llm_jp_3",
        help="Model name in utils.MODEL_IDS (default: llm_jp_3)",
    )
    parser.add_argument(
        "-l",
        "--languages",
        nargs="+",
        default=["jp", "es", "nl", "en"],
        choices=LANGUAGES,
        help="Languages to regenerate (default: jp es nl en)",
    )
    parser.add_argument(
        "-s",
        "--splits",
        nargs="+",
        default=["test"],
        choices=["train", "test", "val"],
        help="Splits to regenerate (default: test)",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=32,
        help="Maximum generated tokens per prompt (default: 32)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Generation batch size (default: 64)",
    )
    parser.add_argument(
        "--hypothesis-only",
        action="store_true",
        help="Use hypothesis-only prompts (writes to <model>_hypothesis_only)",
    )
    parser.add_argument(
        "--output-root",
        default=str((REPO_ROOT / "data" / "responses").resolve()),
        help="Root directory for responses (default: data/responses)",
    )
    parser.add_argument(
        "--dry-run-batches",
        type=int,
        default=None,
        help="If set, run only N batches and print stats without overwriting files",
    )

    args = parser.parse_args()
    output_root = Path(args.output_root).resolve()

    # utils.py / sick.py / activations.py expect cwd == REPO_ROOT.
    os.chdir(REPO_ROOT)

    recorder = ActivationRecorder(args.model, hypothesis_only=args.hypothesis_only)
    recorder.load_model()

    for language in args.languages:
        for split in args.splits:
            regen_responses_for_split(
                recorder=recorder,
                language=language,
                split=split,
                batch_size=args.batch_size,
                max_new_tokens=args.max_new_tokens,
                output_root=output_root,
                dry_run_batches=args.dry_run_batches,
            )


if __name__ == "__main__":
    main()
