"""3.1: token-length utility and sentence splitting."""

import pytest

from sarag.sentences import split_sentences
from sarag.tokens import MAX_CONTENT_TOKENS, MODEL_MAX_INPUT_TOKENS


def sentences(text):
    return [text[s:e] for s, e in split_sentences(text)]


# --- token counter ------------------------------------------------------------


def test_counts_content_tokens_without_special_tokens(counter):
    assert counter.count("hello world") == 2
    assert counter.count("") == 0
    assert counter.count_batch(["hello world", "embeddings"]) == [2, 4]
    assert counter.tokenize("embeddings") == ["em", "##bed", "##ding", "##s"]


def test_limits_leave_room_for_special_tokens(counter):
    assert counter.max_input_tokens == MODEL_MAX_INPUT_TOKENS == 512
    assert counter.max_content_tokens == MAX_CONTENT_TOKENS == 510


def test_long_text_is_not_truncated(counter):
    assert counter.count(" ".join(["data"] * 2000)) == 2000


def test_offsets_point_at_token_characters(counter):
    text = "Hello  world, BIBREF3."
    pieces = [text[s:e].lower() for s, e in counter.offsets(text)]
    assert pieces == ["hello", "world", ",", "bi", "bre", "f", "3", "."]


def test_counts_add_up_over_whitespace_joins(counter):
    parts = ["We use BERT [1].", "  Embeddings, e.g. GloVe, help.  ", "F1 is 0.9."]
    assert counter.count("\n\n".join(parts)) == sum(counter.count_batch(parts))


# --- sentence splitting -------------------------------------------------------


def test_splits_simple_sentences_and_strips_whitespace():
    text = "  First sentence. Second one!  Third?  "
    assert sentences(text) == ["First sentence.", "Second one!", "Third?"]


def test_does_not_split_abbreviations_initials_or_decimals():
    text = (
        "Smith et al. BIBREF0 use it, e.g. GloVe. See Fig. 2 and Eq. 3. "
        "J. Smith reports 0.9 F1 vs. 0.8. The U.S. Army agrees."
    )
    assert sentences(text) == [
        "Smith et al. BIBREF0 use it, e.g. GloVe.",
        "See Fig. 2 and Eq. 3.",
        "J. Smith reports 0.9 F1 vs. 0.8.",
        "The U.S. Army agrees.",
    ]


def test_splits_after_closing_quotes_and_before_digits():
    text = 'He said "Stop." Then we left. 2 models remain.'
    assert sentences(text) == ['He said "Stop."', "Then we left.", "2 models remain."]


def test_lower_case_continuation_is_not_a_boundary():
    assert sentences("We use approx. three layers. ok fine") == [
        "We use approx. three layers. ok fine"
    ]


@pytest.mark.parametrize("text", ["", "   ", "\n\n"])
def test_whitespace_only_text_has_no_sentences(text):
    assert split_sentences(text) == []


def test_text_without_final_punctuation_is_one_sentence():
    assert sentences("A heading without a period") == ["A heading without a period"]
