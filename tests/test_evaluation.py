import pytest

from llmeval.evaluation.dataset import load_jsonl, load_sample_dataset
from llmeval.evaluation.scorers import score_prediction, token_f1


def test_score_exact_and_partial_answers():
    perfect = score_prediction("Paris", "Paris")
    assert perfect["exact_match"] == 1
    assert perfect["token_f1"] == 1

    padded = score_prediction("Paris, France", "Paris")
    assert padded["exact_match"] == 0
    assert padded["normalized_match"] == 0
    assert padded["contains"] == 1
    assert padded["token_f1"] == pytest.approx(2 / 3)

    casefold = score_prediction("paris", "Paris")
    assert casefold["exact_match"] == 0
    assert casefold["normalized_match"] == 1


def test_token_f1_empty_and_disjoint():
    assert token_f1("", "") == 1
    assert token_f1("alpha", "") == 0
    assert token_f1("alpha", "beta") == 0


def test_sample_dataset_loads():
    items = load_sample_dataset()
    assert len(items) == 8
    assert items[0].id == "capital-france"


def test_jsonl_reports_the_bad_line(tmp_path):
    path = tmp_path / "bad.jsonl"
    path.write_text('{"prompt": "only"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="missing expected"):
        load_jsonl(path)
