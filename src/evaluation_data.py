
"""Validation utilities for independent evaluation datasets."""


def normalize_text(text):
    return " ".join(text.casefold().split())


def validate_independent_evaluation(
    evaluation_data,
    original_data,
    additional_data,
    label_to_id,
):
    """Validate labels, duplicates and exact dataset overlap."""

    if not isinstance(evaluation_data, list) or not evaluation_data:
        raise ValueError(
            "Independent evaluation data must be a non-empty list."
        )

    reference_texts = {
        normalize_text(item["text"])
        for item in original_data + additional_data
    }

    seen_texts = set()

    for index, item in enumerate(evaluation_data, start=1):
        if not isinstance(item, dict):
            raise ValueError(
                f"Invalid ticket at position {index}."
            )

        text = item.get("text")
        label = item.get("label")

        if not isinstance(text, str) or not text.strip():
            raise ValueError(
                f"Empty ticket at position {index}."
            )

        if label not in label_to_id:
            raise ValueError(
                f"Invalid label at position {index}: {label}"
            )

        normalized = normalize_text(text)

        if normalized in reference_texts:
            raise ValueError(
                f"Training/evaluation overlap at ticket {index}."
            )

        if normalized in seen_texts:
            raise ValueError(
                f"Duplicate evaluation ticket at position {index}."
            )

        seen_texts.add(normalized)

    return evaluation_data
