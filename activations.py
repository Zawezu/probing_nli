from transformers import AutoModelForCausalLM, AutoTokenizer
import torch as t
from torch.utils.data import Dataset, DataLoader
from torch import Tensor
from tqdm import tqdm
from pathlib import Path
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import importlib.util
import json
import os
import sys
from icecream import ic

from sick import SICKMergedDataset
from utils import (
    ACTIVATIONS_FOLDER,
    MODELS_FOLDER,
    CHAT_TEMPLATES,
    SYSTEM_PROMPTS,
    FEW_SHOT_EXAMPLES,
    SPLITS,
    get_n_layers_txt_filepath,
    get_number_of_layers_from_file,
)

device: t.device = t.device("cuda" if t.cuda.is_available() else "cpu")

# Optional in-process LRU cache for merged activation tensors. The same merged .pt
# file is loaded repeatedly during the experiments (e.g. the control and standard
# task passes load the identical activations), so caching avoids redundant disk I/O.
# Disabled by default (size 0) because each tensor can be tens of MB and a large
# cache may exhaust memory; set MERGED_ACTIVATION_CACHE_SIZE to the number of tensors
# to keep (e.g. 2 * num_layers to span a full control+standard pass for one language).
_MERGED_ACTIVATION_CACHE: "OrderedDict[str, Tensor]" = OrderedDict()
_MERGED_ACTIVATION_CACHE_SIZE: int = int(os.environ.get("MERGED_ACTIVATION_CACHE_SIZE", "0"))


def _load_merged_activation_tensor(merged_filepath: str) -> Tensor:
    """Load the activations tensor from a merged .pt file, using an optional LRU cache.

    The returned tensor is shared between callers; downstream probe/prediction code
    copies it (or only reads from it) before mutating, so sharing is safe.
    """
    if _MERGED_ACTIVATION_CACHE_SIZE <= 0:
        return t.load(merged_filepath, weights_only=True)["activations"]

    cached = _MERGED_ACTIVATION_CACHE.get(merged_filepath)
    if cached is not None:
        _MERGED_ACTIVATION_CACHE.move_to_end(merged_filepath)
        return cached

    activations: Tensor = t.load(merged_filepath, weights_only=True)["activations"]
    _MERGED_ACTIVATION_CACHE[merged_filepath] = activations
    while len(_MERGED_ACTIVATION_CACHE) > _MERGED_ACTIVATION_CACHE_SIZE:
        _MERGED_ACTIVATION_CACHE.popitem(last=False)
    return activations


class SpecialCase:
    def __init__(
        self,
        language: str,
        split: str,
        start_from_batch: int | None,
        end_at_batch: int | None = None,
    ) -> None:
        """
        Args:
            language: Language code (e.g. 'en', 'jp').
            split: Dataset split (e.g. 'train', 'test').
            start_from_batch: First batch to generate; None means skip this split entirely.
            end_at_batch: Stop before this batch (exclusive); None means no early stop.
        """
        self.language: str = language
        self.split: str = split
        self.start_from_batch: int | None = start_from_batch
        self.end_at_batch: int | None = end_at_batch

    def __str__(self) -> str:
        return f"SpecialCase(language={self.language}, split={self.split}, start_from_batch={self.start_from_batch}, end_at_batch={self.end_at_batch})"


class ActivationRecorder:
    def __init__(
        self,
        model_name,
        tokenizer=None,
        hf_model=None,
        hypothesis_only: bool = False,
    ) -> None:
        """
        Args:
            model_name: Key used to locate the model on disk and construct file paths.
            tokenizer: Pre-loaded HuggingFace tokenizer; loaded lazily if None.
            hf_model: Pre-loaded HuggingFace causal LM; loaded lazily if None.
            hypothesis_only: If True, omit the premise from prompts and save outputs
                under `<model_name>_hypothesis_only` so baseline files stay separate.
        """
        self.activations: dict[str, t.Tensor] = {}
        self.model_name: str = model_name
        self.hypothesis_only: bool = hypothesis_only
        self.output_name: str = (
            f"{model_name}_hypothesis_only" if hypothesis_only else model_name
        )

        self.tokenizer = tokenizer
        self.hf_model = hf_model

    def get_activation(self, name):
        """Return a forward hook that stores the output of a layer under `name`.

        Only the first forward pass is recorded; subsequent calls are ignored so
        that activations from the generation step (beyond the prompt) are excluded.
        """

        def hook(model, input, output) -> None:
            # We only record the activations if the dictionary does not have an entry for them
            # This ensures that the only activations recorded are those for the first forward pass
            if name not in self.activations:
                # 'output' is a tuple for some models; we want the first element (the tensor)
                hidden = output[0] if isinstance(output, tuple) else output
                # .clone() is essential: slicing returns a view, which would keep the full
                # [batch, seq_len, hidden_dim] tensor alive in memory until cleared.
                self.activations[name] = hidden[:, -1, :].detach().clone()
            # else:
            #     print("Activations already recorded")

        return hook

    def _get_eos_token_ids(self) -> list[int]:
        """Collect EOS and chat turn-end token IDs for early stopping in generate()."""
        assert self.tokenizer is not None and self.hf_model is not None

        eos_token_ids: list[int] = []

        def _add(token_id: int | None) -> None:
            if (
                isinstance(token_id, int)
                and token_id >= 0
                and token_id not in eos_token_ids
            ):
                eos_token_ids.append(token_id)

        gen_eos = getattr(self.hf_model.generation_config, "eos_token_id", None)
        if isinstance(gen_eos, int):
            _add(gen_eos)
        elif gen_eos is not None:
            for tid in gen_eos:
                _add(tid)

        _add(self.tokenizer.eos_token_id)

        unk_id = self.tokenizer.unk_token_id
        for turn_end in ("<|im_end|>", "<|END_OF_TURN_TOKEN|>"):
            tid = self.tokenizer.convert_tokens_to_ids(turn_end)
            if isinstance(tid, int) and tid != unk_id:
                _add(tid)

        return eos_token_ids

    def _save_batch(
        self,
        acts_by_layer: dict[int, t.Tensor],
        language: str,
        split: str,
        batch_id: int,
        sample_indices: list[int] | None = None,
        ensure_dir: bool = True,
    ) -> None:
        """write a single batch of activations for every layer."""
        if ensure_dir and acts_by_layer:
            Path(get_activations_filepath(self.output_name, language, split, None, None)).mkdir(
                parents=True, exist_ok=True
            )

        for layer_num, acts in acts_by_layer.items():
            metadata: dict[str, int | str | bool | list[int]] = {
                "layer": layer_num,
                "model": self.output_name,
                "batch_id": batch_id,
            }
            if self.hypothesis_only:
                metadata["hypothesis_only"] = True
            if sample_indices is not None:
                metadata["sample_indices"] = sample_indices

            data_to_save: dict[str, t.Tensor | dict[str, int | str | bool | list[int]]] = {
                "activations": acts,
                "metadata": metadata,
            }
            save_path: str = get_activations_filepath(self.output_name, language, split, layer_num, batch_id)

            t.save(data_to_save, save_path)
            # print(
            #     f"Saved {len(acts)} samples for layer {layer_num} (batch {batch_id}) to {save_path}"
            # )

        print(
            f"Saved samples for batch {batch_id} to {get_activations_filepath(self.output_name, language, split, 'n', batch_id)}"
        )

    def _save_batch_responses(
        self,
        messages_batch: list[list[dict]],
        responses: list[str],
        original_ids: list[int],
        language: str,
        split: str,
        batch_id: int,
        sample_indices: list[int] | None = None,
        ensure_dir: bool = True,
    ) -> None:
        """Serialize one batch of model responses to a JSON file.

        Each record contains the full message list, the decoded response string,
        the original SICK pair ID, and optionally the dataset index so responses
        can be re-aligned later.
        """
        assert (
            len(messages_batch) == len(responses) == len(original_ids)
        ), "Cannot save batch responses. The lengths of the lists do not match."
        if sample_indices is not None:
            assert len(sample_indices) == len(original_ids), (
                "Cannot save batch responses. sample_indices length does not match."
            )

        responses_filepath = get_responses_filepath(self.output_name, language, split, batch_id)

        if ensure_dir:
            Path(responses_filepath).parent.mkdir(parents=True, exist_ok=True)

        if sample_indices is not None:
            records = [
                {
                    "message": messages,
                    "response": response,
                    "original_id": original_id,
                    "sample_index": sample_index,
                }
                for messages, response, original_id, sample_index in zip(
                    messages_batch, responses, original_ids, sample_indices
                )
            ]
        else:
            records = [
                {"message": messages, "response": response, "original_id": original_id}
                for messages, response, original_id in zip(messages_batch, responses, original_ids)
            ]

        with open(responses_filepath, "w", encoding="utf-8") as f:
            json.dump(records, f, ensure_ascii=False)

        print(f"Saved {len(records)} responses for batch {batch_id} to {responses_filepath}")

    def generate_activations(
        self,
        language: str,
        split: str,
        save_to_disk=True,
        amount_of_batches_to_generate=None,
        batch_size: int = 128,
        start_from_batch: int = 0,
        end_at_batch: int | None = None,
        save_executor: ThreadPoolExecutor | None = None,
        register_hooks: bool = True,
    ) -> None:
        """
        Run the model on the SICK dataset and record per-layer activations (last token).

        For each batch the model generates a short response; activations are captured via
        forward hooks and the last token position is extracted. Results are saved to disk
        asynchronously in a thread pool.

        Args:
            language: Language code (e.g. 'en', 'jp').
            split: Dataset split ('train', 'test', or 'val').
            save_to_disk: If True, persist activations and responses to disk.
            amount_of_batches_to_generate: Cap on batches produced after `start_from_batch`;
                None means no cap.
            batch_size: Number of samples per batch fed to the model.
            start_from_batch: Skip batches before this index, allowing crash recovery.
            end_at_batch: Stop before this batch index (exclusive); None means run to the end.
            save_executor: Optional shared ThreadPoolExecutor managed by the caller
                (e.g. `generate_all_activations`). If None, a local executor is created.
            register_hooks: If True, register and remove forward hooks around this call.
                Set to False when the caller manages shared hooks across splits.
        """
        if self.tokenizer is None or self.hf_model is None:
            print(
                f"The tokenizer or model were not loaded for the ActivationLoader of {self.model_name}. Loading now."
            )
            self.load_model()

        assert self.tokenizer is not None and self.hf_model is not None

        dataset: SICKMergedDataset = SICKMergedDataset(language, split)

        # Ensure padding works consistently when batch-padding pre-tokenized sequences.
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        # Pre-tokenize the whole split once on CPU (exact lengths, no template rendering
        # in the GPU loop).
        sentence_a_all = [pair[0] for pair in dataset.sentence_pairs]
        sentence_b_all = [pair[1] for pair in dataset.sentence_pairs]
        all_messages = self.generate_messages_batch(
            (sentence_a_all, sentence_b_all),
            language,
            hypothesis_only=self.hypothesis_only,
        )
        all_original_ids = dataset.original_ids

        if all_messages:
            all_input_ids: list[list[int]] = self.tokenizer.apply_chat_template(
                all_messages,
                add_generation_prompt=True,
                tokenize=True,
                padding=False,
                return_dict=True,
            )["input_ids"]
        else:
            all_input_ids = []

        # Sort deterministically by exact token length to minimize padding waste.
        # Original indices are stored in batch metadata and un-permuted on merge.
        ordered_indices: list[int] = sorted(
            range(len(all_input_ids)),
            key=lambda i: (len(all_input_ids[i]), i),
        )
        batches: list[list[int]] = [
            ordered_indices[start : start + batch_size]
            for start in range(0, len(ordered_indices), batch_size)
        ]

        eos_token_ids = self._get_eos_token_ids()
        generate_eos_arg: int | list[int] | None = (
            eos_token_ids[0]
            if len(eos_token_ids) == 1
            else (eos_token_ids if eos_token_ids else None)
        )

        n_layers: int = len(self.hf_model.model.layers)

        hook_handles = []
        if register_hooks:
            for layer_num in range(n_layers):
                handle = self.hf_model.model.layers[layer_num].register_forward_hook(
                    self.get_activation(f"layer_{layer_num}")
                )
                hook_handles.append(handle)

        batch_id: int = start_from_batch

        num_batches: int = len(batches)
        print(num_batches)

        # Olmo needs more tokens to produce Japanese responses (although it still does very poorly with 16)
        if self.model_name == "olmo_model" and language == "jp":
            max_new_tokens: int = 16
        # In all other cases, 4 new tokens is enough to generate a meaningful response most of the time
        else:
            max_new_tokens = 4

        if save_to_disk:
            # Create output directories once per split instead of per layer/batch.
            Path(get_activations_filepath(self.output_name, language, split, None, None)).mkdir(
                parents=True, exist_ok=True
            )
            Path(get_responses_filepath(self.output_name, language, split, 0)).parent.mkdir(
                parents=True, exist_ok=True
            )

        owns_executor = save_to_disk and save_executor is None
        active_executor = ThreadPoolExecutor(max_workers=2) if owns_executor else save_executor
        try:
            for batch_num, batch_indices in tqdm(
                enumerate(batches),
                desc="Extracting all layers per batch",
                total=num_batches,
            ):
                if batch_num < start_from_batch:  # skip until we reach the resume point
                    continue
                if end_at_batch is not None and batch_num >= end_at_batch:
                    break

                messages_batch = [all_messages[i] for i in batch_indices]
                batch_input_ids = [all_input_ids[i] for i in batch_indices]
                batch_original_ids = [all_original_ids[i] for i in batch_indices]

                tokens = self.tokenizer.pad(
                    {"input_ids": batch_input_ids},
                    padding=True,
                    pad_to_multiple_of=8,
                    return_tensors="pt",
                ).to(device)

                with t.inference_mode():
                    generated_ids = self.hf_model.generate(
                        input_ids=tokens.input_ids,
                        attention_mask=tokens.attention_mask,
                        max_new_tokens=max_new_tokens,
                        num_beams=1,
                        do_sample=False,
                        eos_token_id=generate_eos_arg,
                        pad_token_id=self.tokenizer.eos_token_id,
                    )

                # Stack on GPU and transfer to CPU in a single copy/sync.
                stacked_cpu = t.stack(
                    [self.activations[f"layer_{layer_num}"] for layer_num in range(n_layers)],
                    dim=0,
                ).cpu()
                # .clone() gives each layer independent storage so t.save writes only that
                # layer instead of serializing the entire stacked tensor into every .pt file.
                batch_acts_by_layer: dict[int, t.Tensor] = {
                    layer_num: stacked_cpu[layer_num].clone()
                    for layer_num in range(n_layers)
                }

                # Release references to this batch's activations (avoid per-batch empty_cache()
                # syncs and allocator churn).
                self.activations.clear()

                input_length = tokens.input_ids.shape[1]
                decoded_responses = self.tokenizer.batch_decode(
                    generated_ids[:, input_length:],
                    skip_special_tokens=True,
                    clean_up_tokenization_spaces=False,
                )
                trimmed_responses = [
                    text.encode("utf-8", errors="replace").decode("utf-8")
                    for text in decoded_responses
                ]

                # Save batch and reset
                if save_to_disk:
                    assert active_executor is not None
                    active_executor.submit(
                        self._save_batch,
                        batch_acts_by_layer,
                        language,
                        split,
                        batch_id,
                        batch_indices,
                        False,
                    )
                    active_executor.submit(
                        self._save_batch_responses,
                        messages_batch,
                        trimmed_responses,
                        batch_original_ids,
                        language,
                        split,
                        batch_id,
                        batch_indices,
                        False,
                    )
                batch_id += 1

                if amount_of_batches_to_generate and batch_id - start_from_batch >= amount_of_batches_to_generate:
                    break
        finally:
            self.activations.clear()
            for handle in hook_handles:
                handle.remove()
            if owns_executor and active_executor is not None:
                active_executor.shutdown(wait=True)

    # @staticmethod
    # def get_attn_implementation() -> str:
    #     """Return "flash_attention_2", raising if the package is not installed.

    #     The flash-attn wheel pinned in pyproject.toml is built for one specific
    #     Python/torch/CUDA combination. When it does not match this environment uv skips
    #     it silently, so check for it here rather than letting the model load fail with a
    #     less specific error.
    #     """
    #     if importlib.util.find_spec("flash_attn") is None:
    #         raise ImportError(
    #             "flash_attn is not installed, so activations cannot be generated with "
    #             "flash_attention_2. Check that the wheel pinned in pyproject.toml matches "
    #             f"this environment (Python {sys.version_info.major}."
    #             f"{sys.version_info.minor}, torch {t.__version__}), then run `uv sync`."
    #         )
    #     return "flash_attention_2"

    @staticmethod
    def get_attn_implementation() -> str:
        """Use flash_attention_2 if installed, otherwise fall back to SDPA."""
        if importlib.util.find_spec("flash_attn") is None:
            print("flash_attn not installed, falling back to sdpa attention.")
            return "sdpa"
        return "flash_attention_2"

    def load_model(self) -> None:
        """Load the tokenizer and model from a local directory.

        Applies the chat template stored in CHAT_TEMPLATES when present (otherwise
        keeps the tokenizer's bundled template), sets padding to the left side,
        and writes the layer count to a text file so it can be read without
        loading the model again later.
        """
        model_filepath: str = f"{MODELS_FOLDER}/{self.model_name}"
        self.tokenizer = AutoTokenizer.from_pretrained(model_filepath, local_files_only=True)

        if self.model_name in CHAT_TEMPLATES:
            self.tokenizer.chat_template = CHAT_TEMPLATES[self.model_name]
        self.tokenizer.padding_side = "left"

        self.hf_model = AutoModelForCausalLM.from_pretrained(
            model_filepath,
            local_files_only=True,
            dtype=t.bfloat16,
            attn_implementation=self.get_attn_implementation(),
        ).to(
            device
        )  # type: ignore
        self.hf_model.eval()

        get_n_layers_txt_filepath(self.output_name, len(self.hf_model.model.layers))

    def get_number_of_layers(self) -> int:
        """Return the number of transformer layers in the model.

        Reads directly from the loaded model if available; otherwise falls back to
        the cached text file written during `load_model`. Loads the model as a last
        resort if the file is missing.
        """
        if self.hf_model is not None:
            return len(self.hf_model.model.layers)
        else:
            print(f"Model not loaded. Getting the number of layers from {get_n_layers_txt_filepath(self.output_name)}")
            try:
                return get_number_of_layers_from_file(self.output_name)
            except FileNotFoundError:
                print("Could not find . Loading model")
                self.load_model()
                return self.get_number_of_layers()

    @staticmethod
    def generate_prompt(sent_a, sent_b, language, hypothesis_only: bool = False) -> str:
        """Format a premise/hypothesis pair (or hypothesis alone) as an NLI prompt.

        Supported languages: 'en', 'es', 'jp', 'nl'. Raises KeyError for others.
        """
        if hypothesis_only:
            match language:
                case "en":
                    return f"Hypothesis: {sent_b}\nClassification: "
                case "es":
                    return f"Hipótesis: {sent_b}\nClasificación: "
                case "jp":
                    return f"仮説：{sent_b}\n分類："
                case "nl":
                    return f"Hypothese: {sent_b}\nClassificatie: "
                case _:
                    raise KeyError(f"Language {language} is not supported")

        match language:
            case "en":
                return f"Premise: {sent_a}\nHypothesis: {sent_b}\nClassification: "
            case "es":
                return f"Premisa: {sent_a}\nHipótesis: {sent_b}\nClasificación: "
            case "jp":
                return f"前提：{sent_a}\n仮説：{sent_b}\n分類："
            case "nl":
                return f"Premisse: {sent_a}\nHypothese: {sent_b}\nClassificatie: "
            case _:
                raise KeyError(f"Language {language} is not supported")

    @staticmethod
    def generate_messages_batch(
        sentence_tuple_batch,
        language: str,
        few_shot: bool = False,
        hypothesis_only: bool = False,
    ) -> list[list[dict]]:
        """Build a batch of chat-formatted messages for NLI classification.

        Args:
            sentence_tuple_batch: A tuple of (sentence_A_list, sentence_B_list) as
                returned by the DataLoader.
            language: Language code used to select the system prompt and prompt template.
            few_shot: If True, prepend a single in-context example before the user prompt.
            hypothesis_only: If True, omit the premise from each prompt.

        Returns:
            A list of message lists, each compatible with the tokenizer's chat template.
        """
        if hypothesis_only and few_shot:
            raise ValueError("hypothesis_only=True cannot be combined with few_shot=True (few-shot examples include a premise).")

        system_prompt = SYSTEM_PROMPTS[language]

        prompts: list[str] = [
            ActivationRecorder.generate_prompt(sent_a, sent_b, language, hypothesis_only=hypothesis_only)
            for sent_a, sent_b in zip(sentence_tuple_batch[0], sentence_tuple_batch[1])
        ]

        # If few_shot, give an example of a NLI answer. This is off by default, since few-shot
        # may interfere with the probing results.
        if few_shot:
            few_shot_user, few_shot_assistant = FEW_SHOT_EXAMPLES[language]
            return [
                [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": few_shot_user},
                    {"role": "assistant", "content": few_shot_assistant},
                    {"role": "user", "content": p},
                ]
                for p in prompts
            ]
        else:
            return [
                [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": p},
                ]
                for p in prompts
            ]

    def generate_all_activations(
        self,
        languages_to_generate: list,
        splits_to_generate: list,
        amount_of_batches_to_generate: int | None,
        save_to_disk: bool,
        batch_size: int,
        special_cases: list[SpecialCase] | None = None,
    ) -> None:
        """Generate activations for all requested language/split combinations.

        Iterates over every (language, split) pair and calls `generate_activations`,
        reusing registered hooks and the save ThreadPoolExecutor across splits so
        disk writes overlap with the next split's forward passes. `special_cases`
        can override the start/end batch for specific pairs or skip them entirely
        (when `SpecialCase.start_from_batch` is None).
        """
        active_special_cases = special_cases or []
        worklist: list[tuple[str, str, int, int | None]] = []

        for language in languages_to_generate:
            for split in splits_to_generate:
                print(f"{'-'*20}\nGenerating language {language}, split {split}\n{'-'*20}")
                start_from_batch: int = 0
                skip_split = False
                end_at_batch: int | None = None

                # Handle special cases where we want to start generating from another batch or skip a split.
                for special_case in active_special_cases:
                    if special_case.language == language and special_case.split == split:
                        if special_case.start_from_batch is None:
                            skip_split = True
                            print(f"Handling special case: {special_case}. Skipping split")
                        else:
                            start_from_batch = special_case.start_from_batch
                            print(
                                f"Handling special case: {special_case}. Starting from batch {special_case.start_from_batch}"
                            )
                        if special_case.end_at_batch is not None:
                            end_at_batch = special_case.end_at_batch
                            print(
                                f"Handling special case: {special_case}. Ending at batch {special_case.end_at_batch}"
                            )
                        break

                if not skip_split:
                    worklist.append((language, split, start_from_batch, end_at_batch))

        if not worklist:
            return

        if self.tokenizer is None or self.hf_model is None:
            print(
                f"The tokenizer or model were not loaded for the ActivationLoader of {self.model_name}. Loading now."
            )
            self.load_model()

        assert self.tokenizer is not None and self.hf_model is not None

        n_layers: int = len(self.hf_model.model.layers)
        hook_handles = [
            self.hf_model.model.layers[layer_num].register_forward_hook(
                self.get_activation(f"layer_{layer_num}")
            )
            for layer_num in range(n_layers)
        ]
        save_executor = ThreadPoolExecutor(max_workers=2) if save_to_disk else None
        try:
            for language, split, start_from_batch, end_at_batch in worklist:
                self.generate_activations(
                    language,
                    split,
                    save_to_disk=save_to_disk,
                    amount_of_batches_to_generate=amount_of_batches_to_generate,
                    batch_size=batch_size,
                    start_from_batch=start_from_batch,
                    end_at_batch=end_at_batch,
                    save_executor=save_executor,
                    register_hooks=False,
                )
        finally:
            self.activations.clear()
            for handle in hook_handles:
                handle.remove()
            if save_executor is not None:
                save_executor.shutdown(wait=True)


class ActivationDataset(Dataset):
    def __init__(
        self,
        language: str,
        split: str,
        layer_num: int,
        probing_task: str,
        model_name: str,
        force_original_labels: bool = False,
    ) -> None:
        """
        PyTorch Dataset that pairs pre-computed activations with SICK labels.

        Activations are read from the merged `.pt` file for the given model/language/
        split/layer. Labels are drawn from the corresponding SICKMergedDataset using
        the requested probing task ('standard', 'control', etc.).

        Args:
            language: Language code (e.g. 'en', 'jp').
            split: Dataset split ('train', 'test', or 'val').
            layer_num: Transformer layer whose activations to load.
            probing_task: Label column to use (e.g. 'standard', 'control').
            model_name: Name of the model whose activations to load.
            force_original_labels: If True and language is 'jp', use the original
                English-aligned labels instead of the Japanese-specific labels.
        """
        self.language: str = language
        self.split: str = split
        self.layer_num: int = layer_num
        self.probing_task: str = probing_task
        self.model_name: str = model_name
        self.force_original_labels: bool = force_original_labels
        self.original_dataset: SICKMergedDataset = SICKMergedDataset(
            language, split, force_original_labels=force_original_labels
        )

        self.activations, self.labels = self.load_activations_from_merged()

    def __getitem__(self, i: int) -> tuple[Tensor, Tensor]:
        return self.activations[i], self.labels[i]

    def __len__(self) -> int:
        return len(self.activations)

    def load_activations_from_merged(self) -> tuple[Tensor, Tensor]:
        """
        Load activations and labels from a merged activation file.
        """
        # Reuse the dataset already built in __init__ instead of constructing a
        # second identical one (both parse the same merged SICK data).
        original_dataset: SICKMergedDataset = self.original_dataset

        # Load merged activation file
        merged_filepath: str = (
            f"{get_activations_filepath(self.model_name, self.language, self.split, self.layer_num, None)}_merged.pt"
        )

        if not Path(merged_filepath).exists():
            raise FileNotFoundError(
                f"Merged activation file not found at {merged_filepath}. "
                f"Make sure activations have been merged for {self.model_name}, "
                f"language={self.language}, split={self.split}, layer={self.layer_num}"
            )

        activations: Tensor = _load_merged_activation_tensor(merged_filepath)

        # Get labels for all samples
        num_samples = len(activations)
        labels: Tensor = t.IntTensor(original_dataset.get_labels(0, num_samples, self.probing_task))

        return activations, labels


def get_activations_filepath(
    model_name: str,
    language: str,
    split: str,
    layer_num: int | str | None,
    batch_id: int | str | None,
) -> str:
    """Return the file path for an activation file.

    Path format depends on which arguments are provided:
      - layer_num and batch_id both given: path to a single batch file.
      - layer_num given, batch_id None: directory prefix for that layer (used to
        build the merged-file path by appending '_merged.pt').
      - Both None: directory for the model/language/split combination.
      - layer_num None, batch_id given: invalid; raises KeyError.
    """
    if layer_num is not None and batch_id is not None:
        # if type(batch_id) == int:
        if isinstance(batch_id, int):
            return f"{ACTIVATIONS_FOLDER}/{model_name}/{language}/{split}/layer{layer_num}_batch{batch_id}.pt"
        # elif type(batch_id) == str:
        elif isinstance(batch_id, str):
            return f"{ACTIVATIONS_FOLDER}/{model_name}/{language}/{split}/layer{layer_num}_{batch_id}.pt"
    elif layer_num is not None and batch_id is None:
        return f"{ACTIVATIONS_FOLDER}/{model_name}/{language}/{split}/layer{layer_num}"
    elif layer_num is None and batch_id is not None:
        raise KeyError("If layer_num is None, batch_id cannot be None")
    else:
        return f"{ACTIVATIONS_FOLDER}/{model_name}/{language}/{split}"


def get_responses_filepath(
    model_name: str,
    language: str,
    split: str,
    batch_id: int | str,
) -> str:
    """Return the file path for a batch of saved model responses."""
    return f"./data/responses/{model_name}/{language}/{split}/responses_batch{batch_id}.json"


def delete_individual_file(filepath, ignore_substring, actually_delete) -> None:
    """Delete (or dry-run delete) a single file.

    Skips the file if `ignore_substring` is non-empty and appears in the filename.
    When `actually_delete` is False, only prints what would be deleted.
    """
    # print(filepath.name)
    if not (ignore_substring and ignore_substring in filepath.name):
        if actually_delete:
            filepath.unlink()
            print(f"Deleted {filepath}")
        else:
            print(f"Would delete {filepath}")
    # else:
    #     print(f"Ignoring {filepath} because {ignore_substring} is in its filename")


def delete_activations_file(
    model_name: str,
    language: str,
    split: str,
    layer_num: int | str | None = None,
    batch_id: int | None = None,
    ignore_substring: str = "",
    actually_delete: bool = False,
) -> None:
    """
    Delete activation pt file(s).

    If both layer_num and batch_id are provided, deletes the specific file.
    If batch_id is None and layer_num is provided, deletes all batches for that layer.
    If layer_num is None and batch_id is provided, deletes all layers for that batch.
    If both are None, deletes all activations for this model/language/split.
    """
    directory = Path(get_activations_filepath(model_name, language, split, None, None))

    if not directory.exists():
        print(f"Directory not found: {directory}")
        return

    deleted_count = 0
    if layer_num is not None and batch_id is not None:
        # Delete specific file
        filepath = Path(get_activations_filepath(model_name, language, split, layer_num, batch_id))
        delete_individual_file(filepath, ignore_substring, actually_delete)
        deleted_count = 1
    elif layer_num is not None and batch_id is None:
        # Delete all batches for this layer
        pattern = f"layer{layer_num}_*.pt"
        for filepath in directory.glob(pattern):
            delete_individual_file(filepath, ignore_substring, actually_delete)
            deleted_count += 1
    elif layer_num is None and batch_id is not None:
        # Delete all layers for this batch
        pattern = f"layer*_batch{batch_id}.pt"
        for filepath in directory.glob(pattern):
            delete_individual_file(filepath, ignore_substring, actually_delete)
            deleted_count += 1
    else:
        # Delete all activations for this model/language/split
        pattern = "layer*_*.pt"
        for filepath in directory.glob(pattern):
            delete_individual_file(filepath, ignore_substring, actually_delete)
            deleted_count += 1

    if deleted_count == 0:
        print(f"No files found matching the criteria in {directory}")


def merge_activation_batches(model_name: str, language: str, split: str, layer_num: int | str) -> str:
    """Concatenate all batch activation files for one layer into a single merged file.

    Batch files are discovered via the pattern `layer{layer_num}_batch*.pt` and sorted
    numerically. The resulting tensor is saved as `layer{layer_num}_merged.pt` alongside
    the batch files.

    Returns:
        Path to the merged file.
    """
    # Get the directory containing batch files
    directory = Path(f"{ACTIVATIONS_FOLDER}/{model_name}/{language}/{split}")

    if not directory.exists():
        raise FileNotFoundError(f"Directory not found: {directory}")

    # Find all batch files for this layer, sorted numerically by batch number
    pattern: str = f"layer{layer_num}_batch*.pt"
    batch_files: list[Path] = sorted(directory.glob(pattern), key=lambda p: int(p.stem.split("_batch")[1]))

    if not batch_files:
        raise FileNotFoundError(f"No batch files found for {model_name}/{language}/{split}/layer{layer_num}")

    # Load and concatenate all activations
    all_activations: list[Tensor] = []
    all_sample_indices: list[int] = []
    has_sample_indices = True
    for batch_file in batch_files:
        data = t.load(batch_file)
        all_activations.append(data["activations"])
        batch_indices = data.get("metadata", {}).get("sample_indices")
        if batch_indices is None:
            has_sample_indices = False
        else:
            all_sample_indices.extend(batch_indices)

    # Concatenate all activations along the batch dimension
    concat_activations: Tensor = t.cat(all_activations, dim=0)

    # Restore original dataset order if length-sorted batch metadata is present
    if has_sample_indices and len(all_sample_indices) == len(concat_activations):
        if len(set(all_sample_indices)) != len(all_sample_indices):
            raise ValueError(
                f"Duplicate sample_indices found while merging {model_name}/{language}/{split}/layer{layer_num}"
            )
        order = t.argsort(t.tensor(all_sample_indices, dtype=t.long))
        merged_activations: Tensor = concat_activations[order]
    else:
        merged_activations = concat_activations

    # Save merged file
    merged_filepath: str = f"{get_activations_filepath(model_name, language, split, layer_num, None)}_merged.pt"

    data_to_save = {
        "activations": merged_activations,
        "metadata": {
            "layer": layer_num,
            "model": model_name,
            "merged": True,
            "num_batches": len(batch_files),
        },
    }

    t.save(data_to_save, merged_filepath)
    print(f"Merged {len(batch_files)} batch files for {model_name}, {language}, {split}, layer{layer_num}")
    print(f"Merged activations shape: {merged_activations.shape}")
    print(f"Saved to {merged_filepath}")

    return merged_filepath


def merge_response_batches(model_name: str, language: str, split: str) -> str:
    """Concatenate all per-batch response JSON files into a single merged JSON file.

    Batch files are discovered via `responses_batch*.json` and sorted numerically.
    The merged file is saved as `responses_merged.json` in the same directory.

    Returns:
        Path to the merged file.
    """
    directory = Path(f"./data/responses/{model_name}/{language}/{split}")

    if not directory.exists():
        raise FileNotFoundError(f"Directory not found: {directory}")

    pattern = "responses_batch*.json"
    response_files = sorted(directory.glob(pattern), key=lambda p: int(p.stem.split("_batch")[1]))

    if not response_files:
        raise FileNotFoundError(f"No response files found for {model_name}/{language}/{split}")

    all_records: list[dict] = []
    for response_file in response_files:
        with open(response_file, "r", encoding="utf-8") as f:
            all_records.extend(json.load(f))

    # Restore original dataset order if length-sorted sample indices were recorded
    if all_records and all("sample_index" in rec for rec in all_records):
        all_records.sort(key=lambda rec: rec["sample_index"])

    merged_filepath = f"./data/responses/{model_name}/{language}/{split}/responses_merged.json"

    with open(merged_filepath, "w", encoding="utf-8") as f:
        json.dump(all_records, f, ensure_ascii=False)

    print(f"Merged {len(response_files)} response files for {model_name}, {language}, {split}")
    print(f"Total responses: {len(all_records)}")
    print(f"Saved to {merged_filepath}")

    return merged_filepath


if __name__ == "__main__":
    save_to_disk: bool = True
    amount_of_batches_to_generate: int | None = None
    splits_to_generate: list[str] = SPLITS

    model_name: str = sys.argv[1]

    languages_to_generate_arg: str = sys.argv[2]
    languages_to_generate: list[str] = languages_to_generate_arg.split(",")

    batch_size = int(sys.argv[3])

    extra_args: list[str] = sys.argv[4:]
    allowed_flags = {"debug", "hypothesis_only"}
    unknown_flags = [flag for flag in extra_args if flag not in allowed_flags]
    if unknown_flags:
        raise ValueError(
            f"Unknown flag(s): {', '.join(unknown_flags)}. Supported flags: debug, hypothesis_only."
        )

    debug: bool = "debug" in extra_args
    hypothesis_only: bool = "hypothesis_only" in extra_args

    if debug:
        splits_to_generate = ["train"]
        amount_of_batches_to_generate = 2
        batch_size = 4
        print("Running in debug mode")

    activation_recorder: ActivationRecorder = ActivationRecorder(
        model_name, hypothesis_only=hypothesis_only
    )

    ic(
        debug,
        hypothesis_only,
        save_to_disk,
        amount_of_batches_to_generate,
        splits_to_generate,
        model_name,
        activation_recorder.output_name,
        batch_size,
    )

    # ------------------------------

    special_cases: list[SpecialCase] = []

    activation_recorder.generate_all_activations(
        languages_to_generate,
        splits_to_generate,
        amount_of_batches_to_generate,
        save_to_disk,
        batch_size,
        special_cases=special_cases,
    )
