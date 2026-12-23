"""Print the majority-class baseline macro-F1 for every language.

The majority class is determined from the train split, and the baseline
is the macro-F1 of a classifier that always predicts it on the test split.
"""

from sick import calculate_majority_class_baseline_f1
from utils import LANGUAGES


def main() -> None:
    for language in LANGUAGES:
        f1 = calculate_majority_class_baseline_f1("standard", language)
        print(f"{language}: {f1:.4f}")


if __name__ == "__main__":
    main()
