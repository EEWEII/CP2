"""Level 2 runner with a fake DeepSeek API (task 7.3)."""

import json
import sqlite3
import threading
from pathlib import Path
from types import SimpleNamespace

import httpx2
import openai
import pytest

from conftest import hashing_embedder
from sarag.cache import EmbeddingCache, LLMCache
from sarag.config import ConfigError
from sarag.generation import PROMPT_VERSION
from sarag.level1 import load_records
from sarag.level2 import resolve_level2_config, run_level2, select_questions
from sarag.llm import MissingAPIKeyError
from sarag.qasper import record_to_paper

FIXTURES = Path(__file__).parent / "fixtures"

ANSWERS = {  # fixture question -> scripted raw model answer
    "Which encoder do they use?": "The BERT encoder [1]",
    "Do they evaluate on English data?": "yes. [1]",
    "Who funded the work?": "Unanswerable",
    "How well does the model do?": "an F1 of 0.9 [2][9]",
}


def _response(text):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=text), finish_reason="stop")],
        model="deepseek-flash",
        usage=SimpleNamespace(model_dump=lambda exclude_none=True: {"prompt_tokens": 10}),
    )


class FakeAPI:
    """Answers from :data:`ANSWERS`; ``fail`` maps a question to an exception to raise."""

    def __init__(self, fail=None):
        self.fail = fail or {}
        self.calls = []
        self.interrupted = False
        self._lock = threading.Lock()
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        question = kwargs["messages"][-1]["content"].rsplit("Question: ", 1)[1]
        with self._lock:
            if self.interrupted:  # the "process" is gone: nothing more gets answered
                raise KeyboardInterrupt
            self.calls.append(kwargs)
            outcome = self.fail.get(question)
            if isinstance(outcome, KeyboardInterrupt):
                self.interrupted = True
        if outcome is not None:
            raise outcome
        return _response(ANSWERS[question])


@pytest.fixture(scope="module")
def paper():
    record = json.loads((FIXTURES / "qasper_record.json").read_text(encoding="utf-8"))
    return record_to_paper(record)


def l2_config(mode="retrieval", **overrides):
    config = {"name": f"test-l2-{mode}", "split": "validation",
              "generation": {"mode": mode, "concurrency": 2}}
    if mode == "retrieval":
        config["chunking"] = {"strategy": "SEC+H", "params": {"target": 64}}
        config["retrieval"] = {"method": "dense", "budget": 200}
    config.update(overrides)
    return config


def run(tmp_path, counter, paper, api, config=None):
    return run_level2(
        config or l2_config(), [paper],
        results_root=tmp_path / "results",
        api_key="sk-test",
        api_client=api,
        llm_cache=LLMCache(tmp_path / "llm.sqlite"),
        embedder=hashing_embedder,
        cache=EmbeddingCache(tmp_path / "emb", model_id="hashing"),
        counter=counter,
    )


def summary_of(run_dir):
    return json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))


def test_level2_run_writes_records_and_per_type_summary(tmp_path, counter, paper):
    api = FakeAPI()
    run_dir = run(tmp_path, counter, paper, api)
    assert {p.name for p in run_dir.iterdir()} == {"config.yaml", "per_question.jsonl",
                                                   "summary.json"}
    records = {r["question_id"]: r for r in load_records(run_dir)}
    assert list(records) == [q.id for q in paper.questions]  # split order
    assert records["q-yes-no"]["answer"] == "Yes" and records["q-yes-no"]["f1"] == 1.0
    assert records["q-extractive"]["answer"] == "The BERT encoder"
    assert records["q-extractive"]["answer_type"] == "extractive"  # tie: first annotator
    assert records["q-abstractive"]["invalid_citations"] == [9]
    assert all(r["context_tokens"] <= 200 and r["retrieved"] for r in records.values())

    summary = summary_of(run_dir)
    assert summary["n"] == 4 and summary["counts"] == {"questions": 4, "answered": 4, "failed": 0}
    assert {t: v["n"] for t, v in summary["by_type"].items()} == {
        "extractive": 1, "abstractive": 1, "yes_no": 1, "unanswerable": 1}
    assert summary["by_type"]["unanswerable"]["f1"] == 1.0
    assert summary["answer_kinds"]["Unanswerable"] == {"n": 1, "share": 0.25}
    assert summary["unanswerable_on_answerable_questions"] == {"n": 0, "of": 3}
    assert summary["api_calls"] == 4 == len(api.calls)
    assert summary["models_returned"] == ["deepseek-flash"]
    assert summary["prompt_version"] == PROMPT_VERSION
    assert all(call["temperature"] == 0.0 for call in api.calls)


def test_rerun_is_served_from_the_cache(tmp_path, counter, paper):
    first = run(tmp_path, counter, paper, FakeAPI())
    api = FakeAPI()
    second = run(tmp_path, counter, paper, api)
    assert api.calls == []
    assert summary_of(second)["api_calls"] == 0
    assert summary_of(second)["llm_cache"]["hits"] == 4
    strip = lambda rs: [{k: v for k, v in r.items() if k not in ("cached", "api_calls")}  # noqa: E731
                        for r in rs]
    assert strip(load_records(first)) == strip(load_records(second))


def test_interrupted_run_resumes_without_repeating_calls(tmp_path, counter, paper):
    config = l2_config(generation={"mode": "retrieval", "concurrency": 1})
    api = FakeAPI(fail={"Who funded the work?": KeyboardInterrupt()})  # third question
    with pytest.raises(KeyboardInterrupt):
        run(tmp_path, counter, paper, api, config)
    assert len(api.calls) == 3  # two answered, the third interrupted
    with sqlite3.connect(tmp_path / "llm.sqlite") as conn:
        assert conn.execute("SELECT COUNT(*) FROM responses").fetchone()[0] == 2
    interrupted = sorted((tmp_path / "results").iterdir())
    assert len(interrupted) == 1 and not (interrupted[0] / "summary.json").exists()

    resumed_api = FakeAPI()
    run_dir = run(tmp_path, counter, paper, resumed_api, config)
    asked = [c["messages"][-1]["content"].rsplit("Question: ", 1)[1] for c in resumed_api.calls]
    assert asked == ["Who funded the work?", "How well does the model do?"]
    summary = summary_of(run_dir)
    assert summary["api_calls"] == 2 and summary["llm_cache"]["hits"] == 2
    assert summary["counts"]["answered"] == 4


def test_failed_call_is_recorded_and_scored_zero(tmp_path, counter, paper):
    request = httpx2.Request("POST", "https://api.deepseek.com/chat/completions")
    bad = openai.BadRequestError("HTTP 400", response=httpx2.Response(400, request=request),
                                 body=None)
    run_dir = run(tmp_path, counter, paper, FakeAPI(fail={"Do they evaluate on English data?": bad}))
    records = {r["question_id"]: r for r in load_records(run_dir)}
    failed = records["q-yes-no"]
    assert failed["error"] and failed["answer"] == "" and failed["f1"] == 0.0
    assert failed["answer_type"] == "yes_no"
    summary = summary_of(run_dir)
    assert summary["counts"]["failed"] == 1 and summary["counts"]["answered"] == 3
    assert summary["n"] == 4


def test_reference_modes(tmp_path, counter, paper):
    api = FakeAPI()
    no_context = load_records(run(tmp_path, counter, paper, api, l2_config("no-context")))
    assert all(r["n_blocks"] == 0 and "retrieved" not in r for r in no_context)
    assert all("Context:" not in c["messages"][-1]["content"] for c in api.calls)

    api = FakeAPI()
    oracle = {r["question_id"]: r for r in
              load_records(run(tmp_path, counter, paper, api, l2_config("oracle")))}
    assert oracle["q-unanswerable"]["n_blocks"] == 0
    assert oracle["q-extractive"]["n_blocks"] >= 1
    first_user = next(c["messages"][-1]["content"] for c in api.calls
                      if c["messages"][-1]["content"].endswith("Which encoder do they use?"))
    assert "The encoder uses BERT." in first_user


def test_tuning_on_test_is_refused(tmp_path, counter, paper):
    config = l2_config(split="test", tuning=True)
    with pytest.raises(ConfigError, match="only allowed on the validation split"):
        resolve_level2_config(config)
    api = FakeAPI()
    with pytest.raises(ConfigError):
        run(tmp_path, counter, paper, api, config)
    assert api.calls == [] and not (tmp_path / "results").exists()
    assert resolve_level2_config(l2_config(split="test"))["tuning"] is False


def test_missing_api_key_stops_before_any_question(tmp_path, monkeypatch, paper):
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.chdir(tmp_path)  # no .env here
    with pytest.raises(MissingAPIKeyError):
        run_level2(l2_config(), [paper], results_root=tmp_path / "results",
                   llm_cache=LLMCache(tmp_path / "llm.sqlite"))
    assert not (tmp_path / "results").exists()


@pytest.mark.parametrize("change", [
    {"level": 1},
    {"generation": {"mode": "summary"}},
    {"generation": {"mode": "retrieval", "prompt_version": PROMPT_VERSION - 1}},
    {"generation": {"mode": "retrieval", "concurrency": 0}},
    {"generation": {"mode": "retrieval", "temperature": 0.5}},
    {"retrieval": {"method": "dense", "budget": 1000, "top_k": [1]}},
    {"questions": {"limit": 0}},
    {"bogus": 1},
])
def test_invalid_level2_configs_are_rejected(change):
    with pytest.raises(ConfigError):
        resolve_level2_config(l2_config(**change))


def test_reference_modes_take_no_chunking():
    with pytest.raises(ConfigError, match="no-context mode uses no chunking"):
        resolve_level2_config({**l2_config("no-context"), "chunking": {"strategy": "F"}})


def test_resolved_config_records_prompt_and_generation_defaults():
    cfg = resolve_level2_config(l2_config())
    gen = cfg["generation"]
    assert gen["prompt_version"] == PROMPT_VERSION
    assert gen["model"] == "deepseek-chat" and gen["params"]["temperature"] == 0.0
    assert cfg["chunking"]["params"]["target"] == 64
    assert cfg["questions"] == {"limit": None, "seed": None}


def test_select_questions_is_seeded_and_keeps_split_order(paper):
    other = record_to_paper({**json.loads((FIXTURES / "qasper_record.json").read_text("utf-8")),
                             "id": "other"})
    papers = [paper, other]
    ids = lambda items: [(p.document.id, q.id) for p, q in items]  # noqa: E731
    assert len(select_questions(papers, None, None)) == 8
    assert ids(select_questions(papers, 3, None)) == ids(select_questions(papers, None, None))[:3]
    sample = ids(select_questions(papers, 5, 13))
    assert sample == ids(select_questions(papers, 5, 13))
    everything = ids(select_questions(papers, None, None))
    assert sample == [x for x in everything if x in sample] and len(sample) == 5
