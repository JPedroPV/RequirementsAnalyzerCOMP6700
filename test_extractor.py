import json
import sys
from types import SimpleNamespace

import pymupdf as fitz
import pytest

# The tests never load a model or call the API, so neither llama-cpp-python nor a
# Hugging Face token is needed (extractor only imports each backend's library when used).
import extractor


def make_pdf(path, pages):
    doc = fitz.open()
    for text in pages:
        page = doc.new_page()
        if text:
            page.insert_text((72, 72), text)
    doc.save(path)
    return path


# ------------------------------ merge ------------------------------
def test_merge_combines_same_name_case_insensitively():
    result = extractor.merge([
        {"name": "Registry", "requirements": ["Use TLS."]},
        {"name": "registry", "requirements": ["use tls.", "Restrict access."]},
    ])

    assert result == {
        "Registry": {"name": "Registry", "requirements": ["Use TLS.", "Restrict access."]}
    }


def test_merge_skips_blank_names_and_requirements():
    result = extractor.merge([
        {"name": "  ", "requirements": ["ignored"]},
        {"name": "Daemon", "requirements": ["", "  Run rootless.  "]},
    ])

    assert result == {"Daemon": {"name": "Daemon", "requirements": ["Run rootless."]}}


def test_merge_drops_prompt_echoes():
    # Real echoes from earlier zero-shot runs on the CIS PDFs.
    result = extractor.merge([
        {"name": "List every element and the requirements for each one",
         "requirements": ["Task: List every element and the requirements for each one"]},
        {"name": "Elements", "requirements": ["List every element"]},
        {"name": "Docker Build", "requirements": ["use only this text"]},
        {"name": "Administrative Privileges",
         "requirements": ["List every element and the requirements for each one",
                          "Run commands with administrative privileges."]},
        {"name": "Rules", "requirements": [
            "Copy requirements faithfully and keep each one short. List each element once and "
            "never repeat a requirement. If the text contains no elements, return "
            "{'elements': []}'"]},
    ])

    assert result == {
        "Docker Build": {"name": "Docker Build", "requirements": []},
        "Administrative Privileges": {"name": "Administrative Privileges",
                                      "requirements": ["Run commands with administrative privileges."]},
        "Rules": {"name": "Rules", "requirements": []},
    }


@pytest.mark.parametrize("text", [
    # Real CIS text that mentions "elements" / "the text" without being an instruction.
    "Audit records capture source addresses, destination addresses, and other useful elements.",
    "Bold or Cautions (usually just the word itself and the rest of the text normal).",
    "Ensure daemon.json file ownership is set to root:root",
])
def test_prompt_echo_keeps_document_text(text):
    assert not extractor.is_prompt_echo(text)


def test_merge_accepts_requirements_as_a_string():
    result = extractor.merge([{"name": "Daemon", "requirements": "Run rootless."}])

    assert result == {"Daemon": {"name": "Daemon", "requirements": ["Run rootless."]}}


# ----------------------------- prompts -----------------------------
@pytest.mark.parametrize("prompt_type", list(extractor.PROMPT_BUILDERS))
def test_prompts_include_chunk_and_rules(prompt_type):
    prompt = extractor.PROMPT_BUILDERS[prompt_type]("CHUNK-TEXT")

    assert "CHUNK-TEXT" in prompt
    assert extractor.QUESTION in prompt
    assert extractor.RULES in prompt


def test_one_shot_prompt_embeds_example():
    example = {"elements": [{"name": "Ulimit", "requirements": ["Set it."]}]}
    prompt = extractor.build_one_shot_prompt("doc", "EXAMPLE-TEXT", example)

    assert "EXAMPLE-TEXT" in prompt
    assert json.dumps(example, indent=2) in prompt


def test_cot_prompt_asks_for_reasoning():
    assert '"reasoning"' in extractor.build_cot_prompt("doc")


# ------------------------ example assignment ------------------------
def test_assign_example_elements_picks_matching_chunk():
    chunks = [
        "Configure the default ulimit for containers.",
        "Do not use insecure registries for images.",
    ]
    elements = [
        {"name": "Registries", "requirements": ["Never allow insecure registries."]},
        {"name": "Ulimit", "requirements": ["Set the default ulimit."]},
    ]

    per_chunk = extractor.assign_example_elements(chunks, elements)

    assert per_chunk == [
        {"elements": [{"name": "Ulimit", "requirements": ["Set the default ulimit."]}]},
        {"elements": [{"name": "Registries",
                       "requirements": ["Never allow insecure registries."]}]},
    ]


# --------------------------- PDF / YAML IO ---------------------------
def test_extract_text_labels_pages(tmp_path):
    pdf = make_pdf(tmp_path / "doc.pdf", ["first page", "second page"])

    text, n_pages = extractor.extract_text(pdf)

    assert n_pages == 2
    assert text.startswith("[Page 1]\nfirst page")
    assert "[Page 2]\nsecond page" in text


def test_extract_text_rejects_pdf_without_text(tmp_path):
    pdf = make_pdf(tmp_path / "blank.pdf", [""])

    with pytest.raises(ValueError, match="no text found"):
        extractor.extract_text(pdf)


@pytest.mark.parametrize("suffix", [".yaml", ".yml", ".txt"])
def test_load_example_reads_pdf_and_yaml(tmp_path, suffix):
    pdf = make_pdf(tmp_path / "ex.pdf", ["example text"])
    yml = tmp_path / f"ex{suffix}"
    yml.write_text("Ulimit:\n  name: Ulimit\n  requirements:\n  - ' Set it. '\n",
                   encoding="utf-8")

    text, output = extractor.load_example(pdf, yml)

    assert "example text" in text
    assert output == {"elements": [{"name": "Ulimit", "requirements": ["Set it."]}]}


@pytest.mark.parametrize("content, message", [
    ("Ulimit:\n  requirements: []\n", "non-empty"),
    ("- just a list\n", "must map"),
    ("Ulimit: [unclosed\n", "not valid"),
])
def test_load_example_rejects_bad_yaml(tmp_path, content, message):
    pdf = make_pdf(tmp_path / "ex.pdf", ["example text"])
    yml = tmp_path / "ex.yaml"
    yml.write_text(content, encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        extractor.load_example(pdf, yml)


def test_load_example_rejects_wrong_file_types(tmp_path):
    yml = tmp_path / "ex.yaml"
    yml.write_text("a: b\n", encoding="utf-8")

    with pytest.raises(ValueError, match="example PDF"):
        extractor.load_example(tmp_path / "missing.pdf", yml)


def test_dump_llm_outputs(tmp_path):
    records = [
        {"llm": "gemma", "prompt": "p1", "prompt_type": "zero-shot", "output": "o1"},
        {"llm": "gemma", "prompt": "p2", "prompt_type": "zero-shot", "output": "o2"},
    ]

    out = extractor.dump_llm_outputs(records, tmp_path / "logs" / "out.txt")

    text = out.read_text(encoding="utf-8")
    assert text.count("*LLM Name*\ngemma") == 2
    assert "*Prompt Used*\np1" in text and "*LLM Output*\no2" in text
    assert "=" * 80 in text


# ------------------- model calls (with a fake model) -------------------
def test_extract_retries_after_bad_json(monkeypatch):
    replies = iter([("{not json", "stop"),
                    ('{"elements": [{"name": "A", "requirements": ["r"]}]}', "stop")])
    monkeypatch.setattr(extractor, "_ask", lambda chunk, kwargs, log: next(replies))

    assert extractor._extract("chunk", 0, {}, []) == [{"name": "A", "requirements": ["r"]}]


def test_extract_gives_up_after_max_retries(monkeypatch):
    calls = []
    monkeypatch.setattr(extractor, "_ask",
                        lambda chunk, kwargs, log: calls.append(1) or ("{bad", "stop"))

    assert extractor._extract("chunk", 0, {}, []) == []
    assert len(calls) == extractor.MAX_RETRIES


def test_ask_uses_cot_schema_and_logs(monkeypatch):
    seen = {}

    class FakeLlama:
        def create_chat_completion(self, **kwargs):
            seen.update(kwargs)
            return {"choices": [{"message": {"content": "{}"}, "finish_reason": "stop"}]}

    monkeypatch.setattr(extractor, "_llm", FakeLlama())
    monkeypatch.setattr(extractor, "_prompt_type", "chain-of-thought")
    monkeypatch.setattr(extractor, "_backend", "local")
    log = []

    assert extractor._ask("chunk", {}, log) == ("{}", "stop")
    assert seen["response_format"]["schema"] is extractor.COT_SCHEMA
    assert log == [{"prompt": extractor.build_cot_prompt("chunk"), "output": "{}"}]


# ----------------------- Hugging Face backend -----------------------
class FakeInferenceClient:
    """Stands in for huggingface_hub.InferenceClient: returns canned replies in order."""

    def __init__(self, *replies):
        self.replies, self.calls = list(replies), []

    def chat_completion(self, **kwargs):
        self.calls.append(kwargs)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        message = SimpleNamespace(content=reply)
        return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="stop")])


@pytest.fixture
def hf_backend(monkeypatch):
    monkeypatch.setattr(extractor, "_backend", "hf")
    monkeypatch.setattr(extractor, "_prompt_type", "zero-shot")
    monkeypatch.setattr(extractor.time, "sleep", lambda s: None)  # skip retry back-off

    def use(*replies):
        client = FakeInferenceClient(*replies)
        monkeypatch.setattr(extractor, "_llm", client)
        return client
    return use


def test_hf_ask_adds_json_hint_and_logs(hf_backend):
    client = hf_backend('{"elements": []}')
    log = []

    assert extractor._ask("chunk", {}, log) == ('{"elements": []}', "stop")
    prompt = client.calls[0]["messages"][0]["content"]
    assert prompt.endswith(extractor.JSON_HINT)
    assert log == [{"prompt": prompt, "output": '{"elements": []}'}]


def test_hf_extract_reads_json_wrapped_in_fences(hf_backend):
    hf_backend('Sure!\n```json\n{"elements": [{"name": "A", "requirements": ["r"]}]}\n```')

    assert extractor._extract("chunk", 0, {}, []) == [{"name": "A", "requirements": ["r"]}]


def test_hf_extract_retries_after_api_error(hf_backend):
    client = hf_backend(RuntimeError("429 Too Many Requests"),
                        '{"elements": [{"name": "A", "requirements": ["r"]}]}')

    assert extractor._extract("chunk", 0, {}, []) == [{"name": "A", "requirements": ["r"]}]
    assert len(client.calls) == 2


def test_local_extract_does_not_swallow_errors(monkeypatch):
    monkeypatch.setattr(extractor, "_backend", "local")

    def broken(chunk, kwargs, log):
        raise RuntimeError("model crashed")
    monkeypatch.setattr(extractor, "_ask", broken)

    with pytest.raises(RuntimeError, match="model crashed"):
        extractor._extract("chunk", 0, {}, [])


@pytest.mark.parametrize("content, expected", [
    ('{"elements": []}', {"elements": []}),
    ('```json\n{"elements": []}\n```', {"elements": []}),
    ('Here you go: {"elements": [{"name": "A"}]} Hope that helps.', {"elements": [{"name": "A"}]}),
])
def test_parse_reply(content, expected):
    assert extractor.parse_reply(content) == expected


def test_parse_reply_rejects_text_without_json():
    with pytest.raises(json.JSONDecodeError):
        extractor.parse_reply("no json here")


class FakeStdin:
    def __init__(self, tty):
        self.tty = tty

    def isatty(self):
        return self.tty


def not_logged_in(monkeypatch):
    """Ignore any real `hf auth login` on the machine running the tests."""
    monkeypatch.setattr(extractor, "cached_login_token", lambda: None)


def test_hf_backend_requires_token(monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    not_logged_in(monkeypatch)
    monkeypatch.setattr(sys, "stdin", FakeStdin(tty=False))  # e.g. CI: nobody to ask

    with pytest.raises(SystemExit, match="HF_TOKEN"):
        extractor.load_tokenizer("hf")


def test_hf_backend_asks_for_token_in_a_terminal(monkeypatch):
    import getpass
    import huggingface_hub

    monkeypatch.setenv("HF_TOKEN", "")  # empty = unset; and undone after the test
    not_logged_in(monkeypatch)
    monkeypatch.setattr(sys, "stdin", FakeStdin(tty=True))
    monkeypatch.setattr(getpass, "getpass", lambda prompt: "  hf_typed  ")
    used = {}

    def fake_download(repo, filename, token):
        used["token"] = token
        raise RuntimeError("offline")  # stop before loading a real tokenizer
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)

    with pytest.raises(SystemExit, match="could not download"):
        extractor.load_tokenizer("hf")
    assert used["token"] == "hf_typed"
    assert extractor.os.environ["HF_TOKEN"] == "hf_typed"  # for the worker threads


@pytest.mark.parametrize("arg, env, login, expected", [
    ("hf_arg", "hf_env", "hf_login", "hf_arg"),    # --hf-token wins
    (None, "hf_env", "hf_login", "hf_env"),        # then HF_TOKEN
    (None, "", "hf_login", "hf_login"),            # then the `hf auth login` account
    ("  hf_arg  ", "", None, "hf_arg"),            # spaces from copy-paste are dropped
])
def test_resolve_hf_token(monkeypatch, arg, env, login, expected):
    monkeypatch.setenv("HF_TOKEN", env)  # also undoes resolve_hf_token setting it
    monkeypatch.setattr(extractor, "cached_login_token", lambda: login)
    monkeypatch.setattr(sys, "stdin", FakeStdin(tty=True))  # must not prompt

    assert extractor.resolve_hf_token(arg) == expected
    assert extractor.os.environ["HF_TOKEN"] == expected  # for the worker threads


@pytest.mark.parametrize("backend", ["hf", "local"])
def test_choose_backend_keeps_explicit_choice(monkeypatch, backend):
    monkeypatch.setattr(extractor, "find_hf_token",
                        lambda token=None: pytest.fail("no token lookup needed"))

    assert extractor.choose_backend(backend) == backend


def test_choose_backend_auto_uses_hf_when_a_token_is_found(monkeypatch):
    monkeypatch.setattr(extractor, "find_hf_token", lambda token=None: "hf_found")

    assert extractor.choose_backend("auto") == "hf"


def test_choose_backend_auto_falls_back_to_local_without_a_token(monkeypatch):
    monkeypatch.setattr(extractor, "find_hf_token", lambda token=None: "")
    monkeypatch.setattr(extractor, "llama_cpp_installed", lambda: True)
    monkeypatch.setattr(sys, "stdin", FakeStdin(tty=True))  # must not prompt for a token

    assert extractor.choose_backend("auto") == "local"


def test_choose_backend_auto_exits_with_neither_token_nor_llama_cpp(monkeypatch):
    monkeypatch.setattr(extractor, "find_hf_token", lambda token=None: "")
    monkeypatch.setattr(extractor, "llama_cpp_installed", lambda: False)

    with pytest.raises(SystemExit, match="hf auth login"):
        extractor.choose_backend("auto")


def test_main_auto_backend_loads_the_chosen_backend(monkeypatch, tmp_path):
    pdf = make_pdf(tmp_path / "doc.pdf", ["text"])
    monkeypatch.setattr(extractor, "find_hf_token", lambda token=None: "")
    monkeypatch.setattr(extractor, "llama_cpp_installed", lambda: True)
    seen = {}

    def fake_load_tokenizer(backend, model, token=None):
        seen["backend"] = backend
        raise SystemExit("stop after choosing the backend")
    monkeypatch.setattr(extractor, "load_tokenizer", fake_load_tokenizer)

    with pytest.raises(SystemExit):
        extractor.main(pdf)  # default backend: auto
    assert seen["backend"] == "local"


def test_cached_login_token_reads_hf_login(monkeypatch):
    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "get_token", lambda: "hf_saved")
    assert extractor.cached_login_token() == "hf_saved"

    def broken():
        raise OSError("token file unreadable")
    monkeypatch.setattr(huggingface_hub, "get_token", broken)
    assert extractor.cached_login_token() is None


def test_parse_args_hf_token(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["extractor.py", "a.pdf", "--hf-token", "hf_abc"])

    assert extractor.parse_args().hf_token == "hf_abc"


def test_main_passes_hf_token_to_tokenizer(monkeypatch, tmp_path):
    pdf = make_pdf(tmp_path / "doc.pdf", ["text"])
    seen = {}

    def fake_load_tokenizer(backend, model, token=None):
        seen["token"] = token
        raise SystemExit("stop after the token check")
    monkeypatch.setattr(extractor, "load_tokenizer", fake_load_tokenizer)

    with pytest.raises(SystemExit):
        extractor.main(pdf, hf_token="hf_abc")
    assert seen["token"] == "hf_abc"


def test_hf_backend_exits_if_no_token_is_typed(monkeypatch):
    import getpass

    monkeypatch.delenv("HF_TOKEN", raising=False)
    not_logged_in(monkeypatch)
    monkeypatch.setattr(sys, "stdin", FakeStdin(tty=True))
    monkeypatch.setattr(getpass, "getpass", lambda prompt: "")

    with pytest.raises(SystemExit, match="needs an API token"):
        extractor.load_tokenizer("hf")


# ------------------------------ CLI args ------------------------------
@pytest.mark.parametrize("argv", [
    ["--example-pdf", "ex.pdf"],
    ["--example-pdf", "ex.pdf", "--example-yaml", "ex.yaml"],  # needs --prompt one-shot
])
def test_parse_args_rejects_bad_example_flags(monkeypatch, argv):
    monkeypatch.setattr(sys, "argv", ["extractor.py", *argv])

    with pytest.raises(SystemExit):
        extractor.parse_args()


def test_parse_args_accepts_one_shot_example(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["extractor.py", "--prompt", "one-shot",
                                      "--example-pdf", "ex.pdf", "--example-yaml", "ex.yaml"])

    args = extractor.parse_args()

    assert args.prompt == "one-shot"
    assert args.example_pdf.name == "ex.pdf"
    assert args.backend == extractor.BACKEND


def test_parse_args_hf_backend(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["extractor.py", "--backend", "hf"])

    args = extractor.parse_args()

    assert args.backend == "hf"
    assert args.hf_model == extractor.HF_MODEL
    assert args.max_chunks is None
    assert args.save is False


@pytest.mark.parametrize("argv, expected", [
    (["my.pdf"], ["my.pdf"]),                         # positional
    (["v0.pdf", "v1.pdf"], ["v0.pdf", "v1.pdf"]),     # two PDFs
    (["v0.pdf", "--backend", "hf", "v1.pdf"], ["v0.pdf", "v1.pdf"]),  # options in between
    (["--pdf", "my.pdf"], ["my.pdf"]),                # old flag still works
    ([], []),                                         # neither: main() uses PDF_PATH
])
def test_parse_args_pdfs(monkeypatch, argv, expected):
    monkeypatch.setattr(sys, "argv", ["extractor.py", *argv])

    assert [str(p) for p in extractor.parse_args().pdfs] == expected


@pytest.mark.parametrize("argv", [
    ["a.pdf", "--pdf", "b.pdf"],                      # PDF given both ways
    ["a.pdf", "b.pdf", "c.pdf"],                      # more than two
])
def test_parse_args_rejects_bad_pdf_arguments(monkeypatch, argv):
    monkeypatch.setattr(sys, "argv", ["extractor.py", *argv])

    with pytest.raises(SystemExit):
        extractor.parse_args()


@pytest.mark.parametrize("second", [None, "missing.pdf", "notes.txt"])
def test_main_rejects_bad_pdf_before_loading_model(monkeypatch, tmp_path, second):
    (tmp_path / "notes.txt").write_text("not a pdf", encoding="utf-8")
    first = make_pdf(tmp_path / "ok.pdf", ["text"]) if second else tmp_path / "missing.pdf"
    monkeypatch.setattr(extractor, "load_tokenizer",
                        lambda *a: pytest.fail("model loaded before the PDF was checked"))

    with pytest.raises(SystemExit, match="PDF not found"):
        extractor.main(first, tmp_path / second if second else None)


def test_main_checks_options(monkeypatch):
    monkeypatch.setattr(extractor, "load_tokenizer",
                        lambda *a: pytest.fail("model loaded before the options were checked"))

    with pytest.raises(SystemExit, match="given together"):
        extractor.main(prompt_type="one-shot", example_pdf="ex.pdf")


def test_parse_args_rejects_zero_max_chunks(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["extractor.py", "--max-chunks", "0"])

    with pytest.raises(SystemExit):
        extractor.parse_args()


# -------------------- main(), end to end with a fake API --------------------
class FakeDocClient:
    """Fake InferenceClient that answers based on which document's text is in the prompt,
    so results don't depend on which worker thread handles which chunk."""

    def __init__(self):
        self.calls = []

    def chat_completion(self, **kwargs):
        self.calls.append(kwargs)
        name = "Alpha" if "alpha" in kwargs["messages"][0]["content"] else "Beta"
        reply = json.dumps({"elements": [{"name": name, "requirements": [f"Secure {name}."]}]})
        message = SimpleNamespace(content=reply)
        return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="stop")])


@pytest.fixture
def fake_pipeline(monkeypatch, tmp_path):
    """Runs main() with the hf backend against FakeDocClient, counting characters as tokens.
    Returns (client, make_doc, out_dir); make_doc(name, word) makes a 3-page PDF that splits
    into several 1000-token chunks at page boundaries."""
    client = FakeDocClient()

    def fake_init_worker(model_ref, prompt_type, n_ctx, backend):
        extractor._llm, extractor._prompt_type, extractor._backend = client, prompt_type, backend

    for name in ("_llm", "_prompt_type", "_backend"):  # restore what fake_init_worker sets
        monkeypatch.setattr(extractor, name, getattr(extractor, name))
    monkeypatch.setattr(extractor, "load_tokenizer",
                        lambda backend, model, token=None: (model, "fake", len))
    monkeypatch.setattr(extractor, "init_worker", fake_init_worker)
    monkeypatch.setattr(extractor, "CHUNK_TOKENS", 1000)
    out_dir = tmp_path / "out"
    monkeypatch.setattr(extractor, "OUTPUT_DIR", out_dir)

    def make_doc(name, word):
        lines = "\n".join(f"Ensure {word} setting {i} is configured securely." for i in range(14))
        return make_pdf(tmp_path / name, [lines, lines, lines])
    return client, make_doc, out_dir


@pytest.mark.parametrize("save", [True, False])
def test_main_two_pdfs_returns_one_extraction_each(fake_pipeline, capsys, save):
    client, make_doc, out_dir = fake_pipeline
    v0, v1 = make_doc("v0.pdf", "alpha"), make_doc("v1.pdf", "beta")

    first, second = extractor.main(v0, v1, backend="hf", max_chunks=1, save=save)

    assert len(client.calls) == 2  # one chunk of each document
    assert first.pdf == v0 and second.pdf == v1
    assert first.kdes == {"Alpha": {"name": "Alpha", "requirements": ["Secure Alpha."]}}
    assert second.kdes == {"Beta": {"name": "Beta", "requirements": ["Secure Beta."]}}
    out = capsys.readouterr().out
    assert f"=== {v0} ===" in out and f"=== {v1} ===" in out
    if save:
        assert first.yaml_path == out_dir / "v0-zero-shot-1chunk-kdes.yaml"
        assert second.yaml_path == out_dir / "v1-zero-shot-1chunk-kdes.yaml"
        assert "Secure Beta." in second.yaml_path.read_text(encoding="utf-8")
        assert (out_dir / "v0-zero-shot-1chunk-llm-outputs.txt").is_file()
    else:
        assert first.yaml_path is None and second.yaml_path is None
        assert not out_dir.exists()


def test_cli_single_pdf_prints_json(fake_pipeline, monkeypatch, capsys):
    client, make_doc, out_dir = fake_pipeline
    doc = make_doc("doc.pdf", "alpha")
    monkeypatch.setattr(sys, "argv", ["extractor.py", str(doc), "--backend", "hf",
                                      "--max-chunks", "1"])

    extractor.cli()

    assert len(client.calls) == 1
    assert "[Page 1]" in client.calls[0]["messages"][0]["content"]
    assert json.loads(capsys.readouterr().out) == {
        "Alpha": {"name": "Alpha", "requirements": ["Secure Alpha."]}
    }
    assert not out_dir.exists()  # no --save
