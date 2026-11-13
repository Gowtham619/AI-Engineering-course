"""Each test below demonstrates one pytest technique. Read it alongside the lesson."""
import datetime

import pytest

import summarizer
from aicourse.llm import MockLLM
from summarizer import (load_documents, max_words_setting, report_name, slugify, summarize,
                        write_report)


# 1. A plain test: arrange, act, assert.
def test_slugify_basic():
    assert slugify("Hello, World!") == "hello-world"


# 2. Parametrize: one test body, many cases, each reported separately.
@pytest.mark.parametrize("title, expected", [
    ("Already-a-slug", "already-a-slug"),
    ("  spaces   everywhere  ", "spaces-everywhere"),
    ("RAG vs. Fine-Tuning (2026)", "rag-vs-fine-tuning-2026"),
    ("snake_case_title", "snake-case-title"),
])
def test_slugify_cases(title, expected):
    assert slugify(title) == expected


# 3. Expecting an exception, and checking its message.
def test_slugify_rejects_titles_without_letters():
    with pytest.raises(ValueError, match="no letters or digits"):
        slugify("!!!")


# 4. A fixture: shared setup, requested by naming it as an argument.
#    tmp_path is a built-in fixture giving a fresh temporary folder per test.
@pytest.fixture
def docs_folder(tmp_path):
    folder = tmp_path / "docs"
    folder.mkdir()
    (folder / "b.txt").write_text("Second document.")
    (folder / "a.txt").write_text("First document.")
    (folder / "notes.md").write_text("Not a text file.")
    return folder


def test_load_documents_reads_txt_files_in_order(docs_folder):
    assert load_documents(docs_folder) == {"a": "First document.", "b": "Second document."}


# 5. monkeypatch: replace an attribute for the duration of one test.
#    Here it freezes the clock by replacing the module's _today function.
def test_report_name_uses_todays_date(monkeypatch):
    monkeypatch.setattr(summarizer, "_today", lambda: datetime.date(2026, 3, 9))
    assert report_name("Weekly Summary") == "weekly-summary-2026-03-09.md"


# 6. monkeypatch for environment variables. Changes are undone after the test.
def test_max_words_setting(monkeypatch):
    monkeypatch.delenv("SUMMARY_MAX_WORDS", raising=False)
    assert max_words_setting() == 50
    monkeypatch.setenv("SUMMARY_MAX_WORDS", "20")
    assert max_words_setting() == 20


@pytest.mark.parametrize("bad", ["many", "0", "-5"])
def test_max_words_setting_rejects_bad_values(monkeypatch, bad):
    monkeypatch.setenv("SUMMARY_MAX_WORDS", bad)
    with pytest.raises(ValueError):
        max_words_setting()


# 7. A fake instead of a real model. Assert on what was sent, not only on what came back.
def test_summarize_builds_the_prompt_and_returns_the_reply():
    llm = MockLLM(responses=["  A short summary.  "])
    assert summarize(llm, "A long document...", max_words=12) == "A short summary."
    sent = llm.calls[0]
    assert "at most 12 words" in sent["messages"][0]["content"]
    assert "A long document..." in sent["messages"][0]["content"]
    assert sent["system"]


def test_summarize_does_not_call_the_model_for_empty_text():
    llm = MockLLM()
    with pytest.raises(ValueError):
        summarize(llm, "   ")
    assert llm.calls == []


# 8. A fake that misbehaves, to test the unhappy path.
def test_summarize_rejects_truncated_replies():
    class Truncating(MockLLM):
        def complete(self, messages, *, system=None, max_tokens=16000):
            return super().complete(messages, system=system, max_tokens=1)

    with pytest.raises(RuntimeError, match="max_tokens"):
        summarize(Truncating(responses=["a reply that is far too long"]), "text")


# 9. An integration test: several units together, still with no network.
def test_write_report_end_to_end(docs_folder, tmp_path, monkeypatch):
    monkeypatch.setattr(summarizer, "_today", lambda: datetime.date(2026, 3, 9))
    monkeypatch.setenv("SUMMARY_MAX_WORDS", "10")
    llm = MockLLM(responses=["Summary of A.", "Summary of B."])

    path = write_report(llm, docs_folder, tmp_path / "out")

    assert path.name == "summary-2026-03-09.md"
    assert path.read_text() == "## a\n\nSummary of A.\n\n## b\n\nSummary of B.\n"
    assert len(llm.calls) == 2
    assert "at most 10 words" in llm.calls[0]["messages"][0]["content"]


def test_write_report_with_no_documents(tmp_path):
    with pytest.raises(FileNotFoundError):
        write_report(MockLLM(), tmp_path, tmp_path / "out")
