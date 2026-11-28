import runpy
import sys
from pathlib import Path

import pytest

import comparator
import executor
import extractor


@pytest.fixture
def fake_tasks(monkeypatch):
    """Replaces the three tasks' main() with fakes that record how they were called."""
    calls = {}

    def fake_extract(input_file_1, input_file_2, **kwargs):
        calls["extractor"] = (input_file_1, input_file_2, kwargs)
        return [extractor.Extraction(Path(p), {}, Path(f"out/{Path(p).stem}.yaml"))
                for p in (input_file_1, input_file_2)]

    monkeypatch.setattr(extractor, "main", fake_extract)
    monkeypatch.setattr(comparator, "main", lambda *a: calls.setdefault("comparator", a))
    monkeypatch.setattr(executor, "main", lambda *a: calls.setdefault("executor", a))
    return calls


def run(monkeypatch, *argv):
    monkeypatch.setattr(sys, "argv", ["run_everything", *argv])
    runpy.run_path("run_everything.py", run_name="__main__")


def test_runs_all_three_tasks_in_order(monkeypatch, fake_tasks):
    run(monkeypatch, "v0.pdf", "v1.pdf", "--hf-token", "hf_abc")

    assert fake_tasks["extractor"] == (
        "v0.pdf", "v1.pdf", {"save": True, "backend": "auto", "hf_token": "hf_abc"})
    assert fake_tasks["comparator"] == (
        Path("out/v0.yaml"), Path("out/v1.yaml"),
        "Comparator_Outputs/v0_v1_name_diff.txt",
        "Comparator_Outputs/v0_v1_requirement_diff.txt",
    )
    assert fake_tasks["executor"] == (
        "Comparator_Outputs/v0_v1_name_diff.txt",
        "Comparator_Outputs/v0_v1_requirement_diff.txt",
        "Executor_Outputs/v0_v1_executor_data.csv",
    )


def test_token_is_optional(monkeypatch, fake_tasks):
    run(monkeypatch, "v0.pdf", "v1.pdf")

    assert fake_tasks["extractor"][2]["hf_token"] is None  # extractor falls back to HF_TOKEN


@pytest.mark.parametrize("backend", ["auto", "hf", "local"])
def test_backend_is_passed_to_the_extractor(monkeypatch, fake_tasks, backend):
    run(monkeypatch, "v0.pdf", "v1.pdf", "--backend", backend)

    assert fake_tasks["extractor"][2]["backend"] == backend


def test_rejects_unknown_backend(monkeypatch, fake_tasks):
    with pytest.raises(SystemExit):
        run(monkeypatch, "v0.pdf", "v1.pdf", "--backend", "gpu")
    assert "extractor" not in fake_tasks


@pytest.mark.parametrize("argv", [[], ["only_one.pdf"], ["a.pdf", "b.pdf", "c.pdf"]])
def test_needs_exactly_two_pdfs(monkeypatch, fake_tasks, argv):
    with pytest.raises(SystemExit):
        run(monkeypatch, *argv)
    assert "extractor" not in fake_tasks
