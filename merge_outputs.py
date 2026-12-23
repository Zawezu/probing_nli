"""Merge per-batch activation and response files into *_merged outputs."""

import argparse

from activations import merge_activation_batches, merge_response_batches
from utils import LANGUAGES, MODEL_NAMES, SPLITS, get_number_of_layers_from_file


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Merge per-batch activation (.pt) and response (.json) files."
    )
    parser.add_argument(
        "-m",
        "--models",
        nargs="+",
        default=MODEL_NAMES,
        help="Model names to merge (default: all MODEL_NAMES).",
    )
    parser.add_argument(
        "-l",
        "--languages",
        nargs="+",
        default=LANGUAGES,
        help="Languages to merge (default: all LANGUAGES).",
    )
    parser.add_argument(
        "-s",
        "--splits",
        nargs="+",
        default=SPLITS,
        help="Splits to merge (default: all SPLITS).",
    )
    parser.add_argument(
        "--hypothesis-only",
        action="store_true",
        help="Append '_hypothesis_only' to each model name.",
    )
    args = parser.parse_args()

    for model_name in args.models:
        out_name = (
            f"{model_name}_hypothesis_only"
            if args.hypothesis_only and not model_name.endswith("_hypothesis_only")
            else model_name
        )
        num_layers = get_number_of_layers_from_file(out_name)
        for language in args.languages:
            for split in args.splits:
                for layer_num in range(num_layers):
                    merge_activation_batches(out_name, language, split, layer_num)
                merge_response_batches(out_name, language, split)


if __name__ == "__main__":
    main()
