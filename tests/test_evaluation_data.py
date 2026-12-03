
"""Tests for independent evaluation dataset validation."""

import pytest

from src.evaluation_data import validate_independent_evaluation


LABEL2ID = {
    "PASSWORD_RESET": 0,
    "ACCESS_ISSUE": 1,
}

ORIGINAL = [
    {
        "text": "Please reset my password.",
        "label": "PASSWORD_RESET",
    }
]

ADDITIONAL = [
    {
        "text": "My account is locked.",
        "label": "ACCESS_ISSUE",
    }
]


def validate(records):
    return validate_independent_evaluation(
        evaluation_data=records,
        original_data=ORIGINAL,
        additional_data=ADDITIONAL,
        label_to_id=LABEL2ID,
    )


def test_valid_independent_dataset():
    records = [
        {
            "text": "I forgot my login credentials.",
            "label": "PASSWORD_RESET",
        }
    ]

    assert validate(records) == records


def test_reject_empty_dataset():
    with pytest.raises(ValueError, match="non-empty"):
        validate([])


def test_reject_empty_ticket():
    with pytest.raises(ValueError, match="Empty ticket"):
        validate([
            {"text": "   ", "label": "PASSWORD_RESET"}
        ])


def test_reject_invalid_label():
    with pytest.raises(ValueError, match="Invalid label"):
        validate([
            {"text": "A new request.", "label": "UNKNOWN"}
        ])


def test_reject_original_dataset_overlap():
    with pytest.raises(ValueError, match="overlap"):
        validate([
            {
                "text": "  PLEASE   reset my PASSWORD. ",
                "label": "PASSWORD_RESET",
            }
        ])


def test_reject_additional_dataset_overlap():
    with pytest.raises(ValueError, match="overlap"):
        validate([
            {
                "text": "MY ACCOUNT IS LOCKED.",
                "label": "ACCESS_ISSUE",
            }
        ])


def test_reject_duplicate_evaluation_tickets():
    with pytest.raises(ValueError, match="Duplicate"):
        validate([
            {
                "text": "New helpdesk request.",
                "label": "ACCESS_ISSUE",
            },
            {
                "text": "  NEW   HELPDESK REQUEST. ",
                "label": "ACCESS_ISSUE",
            },
        ])


def test_reject_invalid_record():
    with pytest.raises(ValueError, match="Invalid ticket"):
        validate(["not a dictionary"])
