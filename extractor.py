"""Extract elements and their requirements from a large PDF with Gemma 3.
LangChain is used only for chunking (RecursiveCharacterTextSplitter).

Backends (--backend; run `python extractor.py --help` for every option):
    auto   (default) hf if a Hugging Face token is found, otherwise local, so a missing
           token doesn't stop the run.
    hf     Gemma 3 1B (google/gemma-3-1b-it) through the Hugging Face Inference API, so no
           GPU or model download is needed. Requires a Hugging Face account that has
           accepted the Gemma license on https://huggingface.co/google/gemma-3-1b-it. Its
           API token is taken from --hf-token, else the HF_TOKEN environment variable, else
           the account logged in on this machine (`hf auth login`); with none of these and a
           terminal, --backend hf asks for the token. On GitHub Actions, run the "Extractor"
           workflow by hand; it asks for the token when you start it.
    local  The same model as a GGUF file, run on this machine with llama.cpp.
           Chunks are processed in parallel: each worker process loads its own copy of the
           model (a llama.cpp model can't serve two requests at once).

Setup:
    pip install pymupdf langchain-text-splitters huggingface-hub tokenizers
    pip install llama-cpp-python                         # local backend only

Usage:
    Fill in the CONFIG section below, then run:
    python extractor.py Documents/docker-cis-v1.pdf     # PDF to extract from
    python extractor.py v0.pdf v1.pdf --save             # two PDFs (e.g. versions to compare)
    python extractor.py                                  # no PDF given: uses PDF_PATH
    python extractor.py my.pdf --prompt one-shot --save  # also write files to OUTPUT_DIR
    python extractor.py my.pdf --prompt chain-of-thought
    python extractor.py my.pdf --prompt one-shot --example-pdf ex.pdf --example-yaml ex.yaml
    hf auth login && python extractor.py my.pdf          # use the logged-in account
    python extractor.py my.pdf --hf-token hf_...         # or give a token directly
    HF_TOKEN=hf_... python extractor.py my.pdf           # or from the environment
    python extractor.py my.pdf --max-chunks 1            # quick check: first chunk only
    python extractor.py my.pdf --backend local           # run the model on this machine

One-shot example (--example-pdf + --example-yaml; otherwise a built-in example is used):
    The PDF is the example input: keep it short (a page or two). Its text has to fit in the
    model's context next to a document chunk, so chunks shrink to make room for it.
    The YAML (.yaml, .yml or .txt) is the expected output for that PDF, in the same format
    this script writes:
        Insecure Registries:
          name: Insecure Registries
          requirements:
          - The Docker daemon must not be configured to use insecure registries.

Prompt types:
    zero-shot         instructions only
    one-shot          instructions + one worked example (example PDF text -> its YAML, as JSON)
    chain-of-thought  model writes brief step-by-step reasoning in a "reasoning" field
                      before the "elements" list; the reasoning is discarded afterwards

With --save, every LLM call (prompt + raw reply) is also logged to
OUTPUT_DIR/<pdf name>-<prompt type>-llm-outputs.txt by dump_llm_outputs().

Output (printed; with --save also saved to OUTPUT_DIR/<pdf name>-<prompt type>-kdes.yaml):
    {
      "Element name": {
        "name": "Element name",
        "requirements": ["req 1", "req 2"]
      },
      ...
    }
"""
import argparse, json, math, os, re, time, yaml, sys
import multiprocessing as mp
from collections import namedtuple
from multiprocessing.pool import ThreadPool
from pathlib import Path

import pymupdf as fitz
from langchain_text_splitters import RecursiveCharacterTextSplitter

# llama_cpp (local backend) and huggingface_hub / tokenizers (hf backend) are imported only
# when that backend is used, so neither has to be installed to use the other.

# ============================ CONFIG ============================
PDF_PATH = Path("Documents/docker-cis-v2.pdf")
QUESTION = "List every element and the requirements for each one."
PROMPT_TYPE = "zero-shot"            # "zero-shot" | "one-shot" | "chain-of-thought"
BACKEND = "auto"   # "auto" (hf if a Hugging Face token is found, else local) | "hf" | "local"
BACKENDS = ("auto", "hf", "local")
OUTPUT_DIR = Path("Extractor_Outputs")   # where --save writes the YAML and the LLM log

REPO = "unsloth/gemma-3-1b-it-GGUF"  # local backend: GGUF build of the model
FILE = "*BF16.gguf"
HF_MODEL = "google/gemma-3-1b-it"    # hf backend: the same model on the Hugging Face Hub
HF_PROVIDER = "auto"                 # Inference Provider to route to ("auto" = first available)
HF_WORKERS = 3                       # concurrent API requests (keep low to avoid rate limits)
HF_TIMEOUT = 300                     # seconds per API request
ANSWER_TOKENS = 4000
CHUNK_TOKENS = 8000
CHUNK_OVERLAP = 800
EXAMPLE_CHUNK_TOKENS = 2000  # one-shot example chunks: a few recommendations, not 8k tokens' worth
N_CTX = 16384         # per worker: one chunk + prompt + answer fits easily
ONE_SHOT_N_CTX = 32768  # one-shot also carries an example chunk + its answer (Gemma 3 1B max)
WORKERS = 5           # model copies on the GPU (~3-4 GB each); tune by watching nvidia-smi
MAX_RETRIES = 5       # attempts per chunk before giving up on it
# ================================================================

ELEMENTS_SCHEMA = {
    "type": "array",
    "items": {
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "requirements": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["name", "requirements"],
    },
}

SCHEMA = {
    "type": "object",
    "properties": {"elements": ELEMENTS_SCHEMA},
    "required": ["elements"],
}

# Chain of thought: "reasoning" comes first so the model thinks before it answers.
COT_SCHEMA = {
    "type": "object",
    "properties": {"reasoning": {"type": "string"}, "elements": ELEMENTS_SCHEMA},
    "required": ["reasoning", "elements"],
}

# ----------------------------- prompts -----------------------------
RULES = (
    "Use only this text. Copy requirements faithfully and keep each one short. "
    "List each element once and never repeat a requirement. "
    'If the text contains no elements, return {"elements": []}.'
)

EXAMPLE_TEXT = """\
[Page 20]
2.3 Ensure the default ulimit is configured appropriately (Manual)
Profile Applicability:
• Level 1 - Docker - Linux
Description:
Set the default ulimit options as appropriate in your environment.
Remediation:
Run Docker in daemon mode and pass --default-ulimit as an argument with the
respective ulimits as appropriate in your environment.
2.4 Ensure that the Docker daemon is not configured to use insecure registries (Automated)
Description:
Docker considers a private registry either secure or insecure. You should not use
insecure registries.
Audit:
Verify that no insecure registries are in use."""

EXAMPLE_OUTPUT = {
    "elements": [
        {
            "name": "Default ulimit",
            "requirements": [
                "Set the default ulimit options as appropriate in your environment.",
                "Pass --default-ulimit as an argument when running the Docker daemon.",
            ],
        },
        {
            "name": "Insecure Registries",
            "requirements": [
                "The Docker daemon must not be configured to use insecure registries.",
            ],
        },
    ]
}


def build_zero_shot_prompt(chunk):
    """Instructions only, no examples."""
    return f"Document text:\n\n{chunk}\n\nTask: {QUESTION}\n{RULES}"


def load_example(pdf_path, yaml_path):
    """Load a one-shot example: the PDF's text (input) and its expected-output YAML.

    The YAML uses this script's own output format: {key: {name: str, requirements: [str]}}.
    Returns (example_text, {"elements": [...]}), the shape the model is asked to produce.
    """
    pdf_path, yaml_path = Path(pdf_path).expanduser(), Path(yaml_path).expanduser()
    if not pdf_path.is_file() or pdf_path.suffix.lower() != ".pdf":
        raise ValueError(f"example PDF not found or not a .pdf file: {pdf_path}")
    if not yaml_path.is_file() or yaml_path.suffix.lower() not in (".yaml", ".yml", ".txt"):
        raise ValueError(f"example YAML not found or not a .yaml/.yml/.txt file: {yaml_path}")

    text, _ = extract_text(pdf_path)
    try:
        data = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as err:
        raise ValueError(f"example YAML is not valid: {err}") from err
    if not isinstance(data, dict) or not data:
        raise ValueError("example YAML must map element names to {name, requirements}")

    elements = []
    for key, el in data.items():
        reqs = el.get("requirements") if isinstance(el, dict) else None
        if not (isinstance(reqs, list) and reqs and all(isinstance(r, str) for r in reqs)):
            raise ValueError(f"example element '{key}' needs a non-empty "
                             "'requirements' list of strings")
        name = el.get("name", key)
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"example element '{key}' has an invalid 'name'")
        elements.append({"name": name.strip(), "requirements": [r.strip() for r in reqs]})
    return text, {"elements": elements}


_WORD = re.compile(r"[a-z0-9][a-z0-9_./:=+-]*[a-z0-9]")


def _words(s):
    return {w for w in _WORD.findall(s.lower()) if len(w) >= 4}


def assign_example_elements(chunks, elements):
    """Give each example requirement to the example chunk whose text matches it best.

    The example YAML covers the whole example PDF, but each prompt only shows one chunk of
    it, so the example answer must only contain what that chunk covers. A requirement is
    scored against each chunk by the IDF-weighted share of its words found there (words
    found in every chunk count for little) and goes to the highest-scoring chunk.
    Returns one {"elements": [...]} per chunk.
    """
    chunk_words = [_words(c) for c in chunks]
    n = len(chunks)
    df = {}
    for ws in chunk_words:
        for w in ws:
            df[w] = df.get(w, 0) + 1
    idf = lambda w: math.log((n + 1) / (df.get(w, 0) + 0.5))

    per_chunk = [{} for _ in chunks]  # element name -> requirements, in YAML order
    for el in elements:
        for req in el["requirements"]:
            words = _words(f"{el['name']} {req}")
            total = sum(idf(w) for w in words) or 1.0
            scores = [sum(idf(w) for w in words if w in cw) / total for cw in chunk_words]
            best = max(range(n), key=scores.__getitem__)
            per_chunk[best].setdefault(el["name"], []).append(req)
    return [{"elements": [{"name": k, "requirements": v} for k, v in pc.items()]}
            for pc in per_chunk]


def build_one_shot_prompt(chunk, example_text=EXAMPLE_TEXT, example_output=EXAMPLE_OUTPUT):
    """Instructions plus one worked example showing the expected element/requirement split."""
    return (
        f"Task: {QUESTION}\n"
        "An element is a configurable item, component or setting that the document "
        "places requirements on. Here is one example.\n\n"
        f"Example text:\n\n{example_text}\n\n"
        f"Example answer:\n{json.dumps(example_output, indent=2, ensure_ascii=False)}\n\n"
        "Now do the same for the document text below. Do not copy the example's elements "
        "unless they also appear in this text.\n\n"
        f"Document text:\n\n{chunk}\n\n"
        f"Task: {QUESTION}\n{RULES}"
    )


def build_cot_prompt(chunk):
    """Asks for step-by-step reasoning (in the "reasoning" field) before the answer."""
    return (
        f"Document text:\n\n{chunk}\n\n"
        f"Task: {QUESTION}\n"
        "Think step by step before answering, and write those steps in the \"reasoning\" "
        "field, briefly:\n"
        "1. Find each numbered recommendation or section heading in the text.\n"
        "2. For each one, decide which element (component, file, setting or feature) it is about.\n"
        "3. Collect the requirements for that element from its title, description, audit "
        "and remediation text.\n"
        "4. Merge recommendations that are about the same element.\n"
        "Then put the final answer in the \"elements\" field.\n"
        f"{RULES}"
    )


PROMPT_BUILDERS = {
    "zero-shot": build_zero_shot_prompt,
    "one-shot": build_one_shot_prompt,
    "chain-of-thought": build_cot_prompt,
}

# llama.cpp enforces the JSON schema while generating; the Inference API can't be relied on
# to, so the hf backend states the expected shape in the prompt instead.
JSON_HINT = ('Reply with JSON only, no other text, in this shape: '
             '{"elements": [{"name": "...", "requirements": ["...", "..."]}]}')
COT_JSON_HINT = ('Reply with JSON only, no other text, in this shape: '
                 '{"reasoning": "...", "elements": [{"name": "...", "requirements": ["..."]}]}')

# --------------------------- worker side ---------------------------
_llm = None          # local: one llama.cpp model per worker process; hf: an InferenceClient
_prompt_type = None  # set per worker: globals aren't inherited under "spawn"
_backend = "local"


def init_worker(model_ref, prompt_type, n_ctx, backend="local"):
    """model_ref is the GGUF file path (local) or the Hub model id (hf)."""
    global _llm, _prompt_type, _backend
    _prompt_type, _backend = prompt_type, backend
    if backend == "hf":
        from huggingface_hub import InferenceClient
        _llm = InferenceClient(model=model_ref, provider=HF_PROVIDER,
                               token=os.environ.get("HF_TOKEN"), timeout=HF_TIMEOUT)
        return
    from llama_cpp import Llama
    _llm = Llama(
        model_path=model_ref,
        n_ctx=n_ctx,
        n_gpu_layers=-1,
        flash_attn=True,
        n_batch=2048,
        n_ubatch=2048,
        verbose=False,
    )


def _ask(chunk, prompt_kwargs, log):
    """One model call. Appends {"prompt", "output"} to `log` so every call can be dumped later."""
    prompt = PROMPT_BUILDERS[_prompt_type](chunk, **prompt_kwargs)
    cot = _prompt_type == "chain-of-thought"
    if _backend == "hf":
        prompt += "\n" + (COT_JSON_HINT if cot else JSON_HINT)
        r = _llm.chat_completion(
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
            max_tokens=ANSWER_TOKENS,
        )
        choice = r.choices[0]
        content, reason = choice.message.content or "", choice.finish_reason
    else:
        r = _llm.create_chat_completion(
            messages=[{"role": "user", "content": prompt}],
            response_format={"type": "json_object", "schema": COT_SCHEMA if cot else SCHEMA},
            temperature=0.2,
            repeat_penalty=1.15,      # discourages the repetition loops
            max_tokens=ANSWER_TOKENS,
        )
        choice = r["choices"][0]
        content, reason = choice["message"]["content"], choice["finish_reason"]
    log.append({"prompt": prompt, "output": content})
    return content, reason


def parse_reply(content):
    """Parse the model's JSON reply. Without a schema-constrained decoder (hf backend) the
    model may wrap the JSON in ```json fences or add a sentence around it, so fall back to
    the outermost {...}. Raises json.JSONDecodeError if no JSON object can be found."""
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        start, end = content.find("{"), content.rfind("}")
        if start == -1 or end <= start:
            raise
        return json.loads(content[start:end + 1])


def _extract(chunk, idx, prompt_kwargs, log, depth=0):
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            content, reason = _ask(chunk, prompt_kwargs, log)
        except Exception as err:
            if _backend != "hf":
                raise
            # Network errors, rate limits (429) and cold starts (503): wait and retry.
            print(f"Warning: chunk {idx + 1} API request failed (attempt {attempt}): {err}",
                  file=sys.stderr)
            time.sleep(min(2 ** attempt, 60))
            continue
        try:
            data = parse_reply(content)
            elements = data.get("elements", []) if isinstance(data, dict) else []
            return [el for el in elements if isinstance(el, dict)]
        except json.JSONDecodeError:
            print(f"Warning: chunk {idx + 1} incomplete JSON "
                  f"(finish_reason={reason}, attempt {attempt}).", file=sys.stderr)
            if reason == "length" and depth < 3 and len(chunk) > 2000:
                # Too much to say for one reply: split at a line break near the middle.
                mid = chunk.rfind("\n", 0, len(chunk) // 2) or len(chunk) // 2
                return (_extract(chunk[:mid], idx, prompt_kwargs, log, depth + 1)
                        + _extract(chunk[mid:], idx, prompt_kwargs, log, depth + 1))
    print(f"Error: chunk {idx + 1} skipped after {MAX_RETRIES} attempts.", file=sys.stderr)
    return []


def extract_elements(job):
    """job = (document index, chunk index, chunk text, extra prompt-builder arguments)."""
    doc, idx, chunk, prompt_kwargs = job
    log = []
    return doc, idx, _extract(chunk, idx, prompt_kwargs, log), log


# ---------------------------- main side ----------------------------
def extract_text(path):
    doc = fitz.open(path)
    pages = [f"[Page {i + 1}]\n{page.get_text()}" for i, page in enumerate(doc)]
    if not "".join(p.split("\n", 1)[-1] for p in pages).strip():
        raise ValueError(f"no text found in {path}. "
                         "The PDF is probably scanned images and needs OCR first.")
    return "\n\n".join(pages), len(pages)


def split_text(n_tokens, text, chunk_tokens=CHUNK_TOKENS):
    """Split into chunks measured in Gemma tokens, preferring page, then paragraph boundaries.
    n_tokens(str) -> int counts tokens with the model's tokenizer."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_tokens,
        chunk_overlap=min(CHUNK_OVERLAP, chunk_tokens // 10),
        length_function=n_tokens,
        separators=["\n\n[Page ", "\n\n", "\n", ". ", " ", ""],
        keep_separator="start",
    )
    return splitter.split_text(text)


def dump_llm_outputs(records, out_path):
    """Write every LLM call to a text file, one block per call:

        *LLM Name*      model used
        *Prompt Used*   full prompt sent (including the document chunk)
        *Prompt Type*   zero-shot / one-shot / chain-of-thought
        *LLM Output*    raw model reply

    `records` is a list of dicts with keys "llm", "prompt", "prompt_type" and "output".
    """
    blocks = [
        f"*LLM Name*\n{r['llm']}\n\n"
        f"*Prompt Used*\n{r['prompt']}\n\n"
        f"*Prompt Type*\n{r['prompt_type']}\n\n"
        f"*LLM Output*\n{r['output']}\n"
        for r in records
    ]
    out_path = Path(out_path).expanduser()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(("\n" + "=" * 80 + "\n\n").join(blocks), encoding="utf-8")
    return out_path


# The model sometimes repeats the prompt's instructions back as an element or a requirement
# ("List every element: List all elements in the text", "Docker Build: use only this text").
# These are the prompt's own phrasings; the CIS documents don't use them. Plain "elements"
# alone isn't enough: the documents say e.g. "other useful elements that could assist".
PROMPT_ECHO = re.compile(
    r"^\s*elements?\s*$"                                    # an element just called "Elements"
    r"|\b(?:list|provide|copy|extract|identify|return)\b[^.]{0,40}\belements?\b"
    r"|\b(?:only|from|in) (?:this|the) text\b"
    r"|^\s*task\s*:"
    r"|\brequirements? for each\b"
    r"|\bcopy requirements faithfully\b|\bnever repeat a requirement\b"
    r"|\bstep by step\b|\bexample (?:text|answer)\b",
    re.IGNORECASE,
)


def is_prompt_echo(text):
    """True if `text` repeats the prompt's instructions instead of coming from the document."""
    return bool(PROMPT_ECHO.search(text))


def merge(results):
    """Same name -> combined, de-duplicated requirements.

    Drops prompt echoes (see PROMPT_ECHO): elements whose name repeats the instructions and
    requirements that do. An element with a real name keeps its place even if all of its
    requirements were echoes, since the document does have that element.
    """
    merged = {}
    for el in results:
        name = el.get("name")
        name = name.strip() if isinstance(name, str) else ""
        if not name or is_prompt_echo(name):
            continue
        reqs = el.get("requirements") or []
        if isinstance(reqs, str):  # without a schema-constrained decoder (hf backend)
            reqs = [reqs]
        kept = [r for r in (str(r).strip() for r in reqs if r is not None)
                if r and not is_prompt_echo(r)]
        entry = merged.setdefault(name.lower(), {"name": name, "requirements": []})
        seen = {r.lower() for r in entry["requirements"]}
        for req in kept:
            if req.lower() not in seen:
                entry["requirements"].append(req)
                seen.add(req.lower())
    return {v["name"]: v for v in merged.values()}


def check_options(n_inputs, prompt_type, backend, max_chunks, example_pdf, example_yaml):
    """Raises ValueError if main()'s options can't be used together."""
    if n_inputs > 2:
        raise ValueError("give at most two input PDFs")
    if prompt_type not in PROMPT_BUILDERS:
        raise ValueError(f"unknown prompt type {prompt_type!r}; use one of: "
                         + ", ".join(PROMPT_BUILDERS))
    if backend not in BACKENDS:
        raise ValueError(f"unknown backend {backend!r}; use one of: " + ", ".join(BACKENDS))
    if max_chunks is not None and max_chunks < 1:
        raise ValueError("--max-chunks must be at least 1")
    if bool(example_pdf) != bool(example_yaml):
        raise ValueError("--example-pdf and --example-yaml must be given together")
    if example_pdf and prompt_type != "one-shot":
        raise ValueError("--example-pdf/--example-yaml can only be used with --prompt one-shot")


# Shared with run_everything.py so both scripts describe these options the same way.
BACKEND_HELP = (
    "how to run Gemma 3 1B. 'hf': through the Hugging Face Inference API (needs a "
    "Hugging Face token, no GPU or model download). 'local': the GGUF build on this machine "
    "with llama.cpp (needs llama-cpp-python; ~2 GB download on the first run, GPU "
    "recommended). 'auto': 'hf' if a Hugging Face token is found, otherwise 'local' "
    "(default: %(default)s)"
)
HF_TOKEN_HELP = (
    "Hugging Face API token. If omitted, the HF_TOKEN environment variable is used, "
    "else the account logged in on this machine with `hf auth login`. With --backend hf "
    "and no token found, it is asked for in the terminal. A token typed here is saved in "
    "your shell history, so `hf auth login` is safer on shared machines"
)


def parse_args():
    p = argparse.ArgumentParser(
        prog="extractor.py",
        description="Extract the key data elements (KDEs) and their requirements from one or\n"
                    "two PDFs with Gemma 3 1B. The KDEs are printed as JSON; --save also\n"
                    "writes them as YAML, plus a log of every LLM call.",
        epilog=f"""examples:
  python extractor.py Documents/docker-cis-v0.pdf
  python extractor.py Documents/docker-cis-v0.pdf Documents/docker-cis-v1.pdf --save
  python extractor.py doc.pdf --prompt chain-of-thought
  python extractor.py doc.pdf --prompt one-shot --example-pdf ex.pdf --example-yaml ex.yaml
  python extractor.py doc.pdf --backend local
  python extractor.py doc.pdf --max-chunks 1           (quick check: first chunk only)

Hugging Face token: log in once with `hf auth login` (or use --hf-token / HF_TOKEN).
Saved files go to {OUTPUT_DIR}/<pdf name>-<prompt>-kdes.yaml and -llm-outputs.txt.""",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    inputs = p.add_argument_group("input")
    inputs.add_argument("pdfs", nargs="*", type=Path, metavar="PDF",
                        help="one or two PDFs to extract from, e.g. two versions of a "
                             f"document to compare (default: {PDF_PATH})")
    inputs.add_argument("--pdf", dest="pdf_flag", type=Path, metavar="PDF",
                        help="same as giving one PDF argument (kept for older commands)")
    inputs.add_argument("--max-chunks", type=int, metavar="N",
                        help="only process the first N chunks of each PDF, for a quick check "
                             "(default: the whole document)")

    prompting = p.add_argument_group("prompting")
    prompting.add_argument("--prompt", choices=PROMPT_BUILDERS, default=PROMPT_TYPE,
                           help="'zero-shot': instructions only. 'one-shot': instructions "
                                "plus one worked example. 'chain-of-thought': the model "
                                "reasons step by step before answering "
                                "(default: %(default)s)")
    prompting.add_argument("--example-pdf", type=Path, metavar="PDF",
                           help="one-shot only: a short example PDF (a page or two) to use "
                                "instead of the built-in example; needs --example-yaml")
    prompting.add_argument("--example-yaml", type=Path, metavar="FILE",
                           help="one-shot only: the output expected for --example-pdf, in "
                                "this script's YAML output format (.yaml, .yml or .txt)")

    model = p.add_argument_group("model")
    model.add_argument("--backend", choices=BACKENDS, default=BACKEND, help=BACKEND_HELP)
    model.add_argument("--hf-token", metavar="TOKEN", help=HF_TOKEN_HELP)
    model.add_argument("--hf-model", default=HF_MODEL, metavar="REPO",
                       help="Hugging Face Hub model id for the hf backend "
                            "(default: %(default)s)")

    output = p.add_argument_group("output")
    output.add_argument("--save", action="store_true",
                        help=f"also write the KDE YAML and the LLM log to {OUTPUT_DIR}/; with "
                             "--max-chunks the file names get an '-Nchunk(s)' suffix "
                             "(default: only print the KDEs)")

    args = p.parse_intermixed_args()  # lets options go between the two PDFs
    if args.pdfs and args.pdf_flag:
        p.error("give the PDF either as an argument or with --pdf, not both")
    args.pdfs = [args.pdf_flag] if args.pdf_flag else list(args.pdfs or [])
    try:
        check_options(len(args.pdfs), args.prompt, args.backend, args.max_chunks,
                      args.example_pdf, args.example_yaml)
    except ValueError as err:
        p.error(str(err))
    return args


def cached_login_token():
    """The token saved on this machine by `hf auth login`, or None if not logged in."""
    try:
        from huggingface_hub import get_token
        return get_token()
    except Exception:  # huggingface_hub missing or its token file unreadable
        return None


def find_hf_token(hf_token=None):
    """The Hugging Face API token (it identifies the account) from the first of: the
    hf_token argument (--hf-token), the HF_TOKEN environment variable, or the account logged
    in on this machine (`hf auth login`). "" if there is none. Never prompts."""
    return (hf_token or os.environ.get("HF_TOKEN") or cached_login_token() or "").strip()


def llama_cpp_installed():
    import importlib.util
    return importlib.util.find_spec("llama_cpp") is not None


def choose_backend(backend, hf_token=None):
    """Resolve backend "auto": "hf" when a Hugging Face token can be found (see
    find_hf_token), else "local", so a missing token doesn't stop the run. "hf" and "local"
    are returned unchanged. Exits if "auto" finds neither a token nor llama-cpp-python."""
    if backend != "auto":
        return backend
    if find_hf_token(hf_token):
        print("Backend: hf (found a Hugging Face token)", file=sys.stderr)
        return "hf"
    if not llama_cpp_installed():
        sys.exit("Error: no Hugging Face token was found and llama-cpp-python isn't installed, "
                 "so there is no way to run the model. Either log in with `hf auth login` "
                 "(or pass --hf-token / set HF_TOKEN) to use the Hugging Face API, or "
                 "`pip install llama-cpp-python` to run the model locally.")
    print("Backend: local (no Hugging Face token found; log in with `hf auth login` to use "
          "the Hugging Face API instead)", file=sys.stderr)
    return "local"


def resolve_hf_token(hf_token=None):
    """The token for the hf backend: find_hf_token(), else a hidden prompt when running in
    a terminal. Exits if there is still none."""
    token = find_hf_token(hf_token)
    if not token and sys.stdin is not None and sys.stdin.isatty():
        # Run from a terminal (e.g. the run_everything binary): ask instead of failing.
        import getpass
        token = getpass.getpass("Hugging Face API token (input hidden): ").strip()
    if not token:
        sys.exit("Error: the Hugging Face backend needs an API token: log in with "
                 "`hf auth login`, pass --hf-token, or set the HF_TOKEN environment variable "
                 "(on GitHub Actions: enter it when starting the Extractor workflow). "
                 "Or use --backend local to run the model locally.")
    os.environ["HF_TOKEN"] = token  # init_worker reads it from here
    return token


def load_tokenizer(backend, hf_model=HF_MODEL, hf_token=None):
    """Returns (model_ref, llm_name, n_tokens): what init_worker loads, the name written to
    the LLM log, and a function counting the model's tokens in a string."""
    if backend == "hf":
        token = resolve_hf_token(hf_token)
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer
        try:
            # Also checks the token early: Gemma is gated, so this fails without access.
            tok = Tokenizer.from_file(hf_hub_download(hf_model, "tokenizer.json", token=token))
        except Exception as err:
            sys.exit(f"Error: could not download the {hf_model} tokenizer ({err}). Check that "
                     "HF_TOKEN is valid and that its account has accepted the model's license "
                     f"at https://huggingface.co/{hf_model}.")
        n_tokens = lambda s: len(tok.encode(s, add_special_tokens=False).ids)
        return hf_model, f"{hf_model} (Hugging Face Inference API)", n_tokens

    from llama_cpp import Llama
    # Tokenizer only (no weights on the GPU): downloads the file once and gives its path.
    tok = Llama.from_pretrained(repo_id=REPO, filename=FILE, vocab_only=True, verbose=False)
    n_tokens = lambda s: len(tok.tokenize(s.encode("utf-8"), add_bos=False))
    return tok.model_path, f"{REPO} ({Path(tok.model_path).name})", n_tokens


Extraction = namedtuple("Extraction", "pdf kdes yaml_path")
Extraction.__doc__ = """One input file's result: its path, its KDEs ({name: {name, requirements}})
and the saved KDE YAML's path (None unless main() was called with save=True)."""


def save_outputs(pdf_path, prompt_type, max_chunks, kdes, records):
    """Write the KDE YAML and the LLM log to OUTPUT_DIR. Returns the YAML's path."""
    name = f"{pdf_path.stem}-{prompt_type}"
    if max_chunks:  # partial run: don't overwrite a full run's results
        name += f"-{max_chunks}chunk" + ("s" if max_chunks > 1 else "")
    stem = Path(OUTPUT_DIR).expanduser() / name
    yaml_path = stem.with_name(stem.name + "-kdes.yaml")
    yaml_path.parent.mkdir(parents=True, exist_ok=True)
    yaml_path.write_text(
        yaml.safe_dump(kdes, sort_keys=False, allow_unicode=True, width=100),
        encoding="utf-8",
    )
    print(f"Saved to {yaml_path}", file=sys.stderr)
    log_path = dump_llm_outputs(records, stem.with_name(stem.name + "-llm-outputs.txt"))
    print(f"LLM log ({len(records)} call(s)) saved to {log_path}", file=sys.stderr)
    return yaml_path


def main(input_file_1=None, input_file_2=None, *, prompt_type=PROMPT_TYPE, backend=BACKEND,
         save=False, max_chunks=None, example_pdf=None, example_yaml=None, hf_model=HF_MODEL,
         hf_token=None):
    """Extract the KDEs of one or two PDFs, e.g. two versions of a document to compare.

    With no input file, PDF_PATH is used. The model is loaded once and the chunks of both
    documents share one worker pool. Each document's KDEs are printed; with save=True they
    are also written to OUTPUT_DIR, along with the LLM log. hf_token is the Hugging Face API
    token for the hf backend; see resolve_hf_token() for where it's looked for otherwise.

    Returns one Extraction(pdf, kdes, yaml_path) per input file, in order:

        first, second = extractor.main("v0.pdf", "v1.pdf", save=True)
        comparator.main(first.yaml_path, second.yaml_path, "names.txt", "reqs.txt")

    Exits with an error message (SystemExit) on bad options or unreadable input files.
    """
    pdf_paths = [Path(p).expanduser() for p in (input_file_1, input_file_2) if p is not None]
    pdf_paths = pdf_paths or [PDF_PATH]
    try:
        check_options(len(pdf_paths), prompt_type, backend, max_chunks, example_pdf, example_yaml)
    except ValueError as err:
        sys.exit(f"Error: {err}")
    # Check before downloading the model/tokenizer, which can take a while.
    for pdf_path in pdf_paths:
        if not pdf_path.is_file() or pdf_path.suffix.lower() != ".pdf":
            sys.exit(f"Error: PDF not found or not a .pdf file: {pdf_path}")
    backend = choose_backend(backend, hf_token)
    model_ref, llm_name, n_tokens = load_tokenizer(backend, hf_model, hf_token)

    # One-shot with an example PDF: chunk the example the same way as the document and
    # give each example chunk only the part of the example YAML it covers.
    example_kwargs = [{}]  # per example chunk; [{}] = builder defaults
    if example_pdf:
        try:
            ex_text, ex_output = load_example(example_pdf, example_yaml)
        except ValueError as err:
            sys.exit(f"Error: {err}")
        ex_chunks = ([ex_text] if n_tokens(ex_text) <= EXAMPLE_CHUNK_TOKENS
                     else split_text(n_tokens, ex_text, EXAMPLE_CHUNK_TOKENS))
        ex_answers = assign_example_elements(ex_chunks, ex_output["elements"])
        example_kwargs = [{"example_text": c, "example_output": a}
                          for c, a in zip(ex_chunks, ex_answers)]
        print(f"One-shot example: {example_pdf} -> {example_yaml} "
              f"({len(ex_chunks)} chunk(s))", file=sys.stderr)

    # Whatever the prompt adds besides the chunk (instructions, example) eats into the
    # chunk's share of the context, so shrink chunks when the one-shot example is large.
    n_ctx = ONE_SHOT_N_CTX if prompt_type == "one-shot" else N_CTX
    builder = PROMPT_BUILDERS[prompt_type]
    overhead = max(n_tokens(builder("", **kw)) for kw in example_kwargs) + 200  # + chat template
    chunk_tokens = min(CHUNK_TOKENS, n_ctx - ANSWER_TOKENS - overhead)
    if chunk_tokens < 1000:
        sys.exit(f"Error: the prompt without the document is ~{overhead:,} tokens, leaving no "
                 f"room for document text in n_ctx={n_ctx:,}. Use a shorter example PDF.")
    if chunk_tokens < CHUNK_TOKENS:
        print(f"Example is large: chunks reduced to {chunk_tokens:,} tokens.", file=sys.stderr)

    # Split every document first, so one pool works through all of their chunks together.
    docs = []  # (pdf path, chunks)
    for pdf_path in pdf_paths:
        try:
            text, n_pages = extract_text(pdf_path)
        except ValueError as err:
            sys.exit(f"Error: {err}")
        total = n_tokens(text)
        chunks = [text] if total <= chunk_tokens else split_text(n_tokens, text, chunk_tokens)
        print(f"{pdf_path}: {n_pages} pages, ~{total:,} tokens, {len(chunks)} chunk(s).",
              file=sys.stderr)
        if max_chunks and len(chunks) > max_chunks:
            print(f"  --max-chunks {max_chunks}: processing {max_chunks} of them.",
                  file=sys.stderr)
            chunks = chunks[:max_chunks]
        docs.append((pdf_path, chunks))

    # Pair each document chunk with the example chunk at the same relative position, so
    # similar sections of two versions of a document line up.
    n_ex = len(example_kwargs)
    jobs = [(d, i, c, example_kwargs[round(i * (n_ex - 1) / max(len(chunks) - 1, 1))])
            for d, (_, chunks) in enumerate(docs) for i, c in enumerate(chunks)]
    workers = min(HF_WORKERS if backend == "hf" else WORKERS, len(jobs))
    print(f"Prompt: {prompt_type}. Backend: {backend}. "
          f"{len(jobs)} chunk(s) across {workers} worker(s).", file=sys.stderr)

    # local: one process per model copy; "spawn" is required since CUDA can't be shared with
    # forked child processes. hf: the work is waiting on HTTP requests, so threads will do.
    pool_cls = ThreadPool if backend == "hf" else mp.get_context("spawn").Pool
    initargs = (model_ref, prompt_type, n_ctx, backend)
    results, logs = {}, {}  # keyed by (document index, chunk index)
    with pool_cls(workers, initializer=init_worker, initargs=initargs) as pool:
        for d, i, elements, log in pool.imap_unordered(extract_elements, jobs):
            results[d, i], logs[d, i] = elements, log
            print(f"Finished {len(results)}/{len(jobs)} ({docs[d][0].name}, chunk {i + 1})",
                  file=sys.stderr)

    extractions = []
    for d, (pdf_path, chunks) in enumerate(docs):
        # Merge in document order so element/requirement order is stable run to run.
        kdes = merge([el for i in range(len(chunks)) for el in results[d, i]])
        records = [{"llm": llm_name, "prompt_type": prompt_type, **call}
                   for i in range(len(chunks)) for call in logs[d, i]]
        if len(docs) > 1:
            print(f"=== {pdf_path} ===")
        print(json.dumps(kdes, indent=2, ensure_ascii=False))
        yaml_path = (save_outputs(pdf_path, prompt_type, max_chunks, kdes, records)
                     if save and OUTPUT_DIR else None)
        extractions.append(Extraction(pdf_path, kdes, yaml_path))
    return extractions


def cli():
    """Command-line entry point: parses the arguments and runs main()."""
    args = parse_args()
    main(*args.pdfs, prompt_type=args.prompt, backend=args.backend, save=args.save,
         max_chunks=args.max_chunks, example_pdf=args.example_pdf,
         example_yaml=args.example_yaml, hf_model=args.hf_model, hf_token=args.hf_token)


if __name__ == "__main__":
    cli()
