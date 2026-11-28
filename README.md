# Team Members

| Name              | BannerID  | Email              |
| ----------------- | --------- | ------------------ |
| Joe Lin           | 904167907 | jzl0277@auburn.edu |
| Jeremy Wang       | 904202081 | jdw0134@auburn.edu |
| Pedro Vasconcelos | 904197253 | jpv0016@auburn.edu |

# Usage

## Dockerfiles ZIP

Make sure that dockerfiles.zip is in the same directory as all the code (and still zipped) since the code will extract the files into a folder that it will call for task 3.

## Venv

To install our packages with pip, we recommend installing and running from a python  virtual environment

To create the virtual environment do:

```Shell
python -m venv .venv
```

(this will be named .venv and create a directory of the same name)

To activate this venv do:

```Shell
source .venv/bin/activate
```

To install the packages needed to run our scripts do this while in a venv:

```Shell
pip install -r requirements.txt
```

And when you're done and wish the leave the venv run:

```Shell
deactivate
```

## Conda

Assuming you have conda installed to use conda with our project, create the environment with the packages needed with:

```Shell
conda env create --file environment.yml
```

And activate it with:

```Shell
conda activate requirements-analyzer
```

Deactivate by doing:

```Shell
conda deactivate
```

# Task-1: Extractor

*The LLM we are using for Task 1 is: [Gemma 3 1B, instruction-tuned (`google/gemma-3-1b-it`)](https://huggingface.co/google/gemma-3-1b-it)*

`extractor.py` reads a PDF, splits it into chunks, asks Gemma 3 1B for the key data elements (KDEs) and their requirements in each chunk, and merges the answers into one nested dictionary:

```yaml
Insecure Registries:
  name: Insecure Registries
  requirements:
  - The Docker daemon must not be configured to use insecure registries.
```

The model can run in two ways (the "backend"), chosen with `--backend`:

| Backend             | What runs the model                                                                                                                                                                                   | Needs                                                                                                                                                                                                             |
| ------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `hf`              | The [Hugging Face Inference API](https://huggingface.co/docs/inference-providers), with the original `google/gemma-3-1b-it`                                                                          | A Hugging Face API token (see [Hugging Face token](#hugging-face-token)), from an account that has accepted the Gemma license on the [model page](https://huggingface.co/google/gemma-3-1b-it). No GPU or model download. |
| `local`           | [llama.cpp](https://github.com/abetlen/llama-cpp-python) on your machine, using the GGUF build of the model ([`unsloth/gemma-3-1b-it-GGUF`](https://huggingface.co/unsloth/gemma-3-1b-it-GGUF), BF16) | `llama-cpp-python`. The model (~2 GB) downloads on the first run. A GPU is recommended.                                                                                                                         |

The default, `--backend auto`, uses `hf` when a Hugging Face token can be found and `local` otherwise, so a missing token doesn't stop the run. If neither a token nor `llama-cpp-python` is available, it stops and explains both options. Run `python extractor.py --help` for every option.

## Usage

```Shell
python extractor.py [PDF_1 [PDF_2]] [--prompt TYPE] [--backend auto|hf|local] [--save] [--max-chunks N]
```

Give one PDF, or two (for example two versions of a document to compare in Task 2):

```Shell
python extractor.py Documents/docker-cis-v0.pdf Documents/docker-cis-v1.pdf --save
```

If no PDF is given, `PDF_PATH` from the CONFIG section at the top of `extractor.py` is used (`Documents/docker-cis-v2.pdf`). By default the result is only printed to the console; add `--save` to also write files (see [Saving the output](#saving-the-output)).

### From Python

`extractor.main(input_file_1, input_file_2)` takes the same options as keyword arguments (`prompt_type`, `backend`, `save`, `max_chunks`, `example_pdf`, `example_yaml`, `hf_model`) and returns one result per input file, with `.pdf`, `.kdes` (the extracted dictionary) and `.yaml_path` (the saved YAML, or `None` without `save=True`):

```python
import extractor, comparator

first, second = extractor.main("Documents/docker-cis-v0.pdf", "Documents/docker-cis-v1.pdf",
                               prompt_type="zero-shot", save=True)
comparator.main(first.yaml_path, second.yaml_path, "names.txt", "requirements.txt")
```

### Zero-shot

Instructions only, no examples.

```Shell
python extractor.py Documents/docker-cis-v0.pdf --prompt zero-shot
```

`zero-shot` is the default, so `--prompt zero-shot` can be left out.

### One-shot

Instructions plus one worked example of the expected output. Without extra options, the built-in example (two CIS recommendations and their KDEs) is used:

```Shell
python extractor.py Documents/docker-cis-v0.pdf --prompt one-shot
```

To use your own example, give a short example PDF (a page or two) and the output you would expect for it, in the YAML format above (the file can be `.yaml`, `.yml` or `.txt`):

```Shell
python extractor.py Documents/docker-cis-v0.pdf --prompt one-shot \
    --example-pdf example.pdf --example-yaml example.yaml
```

### Chain-of-thought

The model writes brief step-by-step reasoning before its answer (find each recommendation, decide which element it is about, collect its requirements, merge duplicates). The reasoning is dropped from the final result.

```Shell
python extractor.py Documents/docker-cis-v0.pdf --prompt chain-of-thought
```

### Hugging Face token

The Hugging Face backend needs a Hugging Face API token; with the default `--backend auto`, having one is what selects it. Create one at [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens) (read access is enough) on an account that has accepted the Gemma license on the [model page](https://huggingface.co/google/gemma-3-1b-it). The easiest way is to log in once on your machine with the `hf` command that comes with `huggingface-hub`; the extractor then uses that account automatically:

```Shell
hf auth login                 # paste your token when asked; saved for later runs
python extractor.py Documents/docker-cis-v0.pdf
```

The token is taken from the first of these that is given:

1. the `--hf-token` option: `python extractor.py Documents/docker-cis-v0.pdf --hf-token hf_...`
2. the `HF_TOKEN` environment variable: `export HF_TOKEN=hf_...`
3. the account logged in with `hf auth login`
4. with `--backend hf` only: a prompt in the terminal, if none of the above is set (the input is hidden). With `--backend auto` the local backend is used instead.

A token typed on the command line is saved in your shell history, so logging in (or options 2 and 4) is safer on shared machines. Use `--hf-model` to try a different model from the Hub.

### Local backend

To run the model on your own machine (needs `llama-cpp-python`; no token, but a ~2 GB download on the first run and a GPU is recommended), add `--backend local` to any of the runs above. `--backend auto` also does this when no Hugging Face token is found:

```Shell
python extractor.py Documents/docker-cis-v0.pdf --backend local --prompt chain-of-thought
```

### Quick check on part of a document

`--max-chunks N` processes only the first N chunks of the PDF, which is enough to check that everything works without waiting for the whole document:

```Shell
python extractor.py Documents/docker-cis-v0.pdf --max-chunks 1
```

### Saving the output

`--save` writes two files to `Extractor_Outputs/`:

- `<pdf name>-<prompt type>-kdes.yaml`: the extracted KDEs
- `<pdf name>-<prompt type>-llm-outputs.txt`: every prompt sent to the LLM and its raw reply, under the headings `*LLM Name*`, `*Prompt Used*`, `*Prompt Type*` and `*LLM Output*`

```Shell
python extractor.py Documents/docker-cis-v0.pdf --prompt one-shot --save
```

When `--max-chunks` is also used, the file names get a `-1chunk` (or `-Nchunks`) suffix so they don't overwrite a full run's results.

## Tests

The unit tests don't load the model or call the API, so they need neither a GPU nor a token:

```Shell
pytest test_extractor.py
```

## GitHub Actions

The **Extractor** workflow (`.github/workflows/extractor.yml`) runs when `extractor.py`, `test_extractor.py`, `requirements.txt` or the workflow itself changes on `main`. It:

1. runs `test_extractor.py`
2. runs one chunk of `Documents/docker-cis-v2.pdf` through the Hugging Face backend and prints the KDEs in the job log

Step 2 only runs when you start the workflow by hand, because it needs your Hugging Face API token. Open the **Actions** tab, select **Extractor**, click **Run workflow**, and fill in:

- **Hugging Face API token**: create one at [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens) (read access is enough) on an account that has accepted the Gemma license. It is hidden in the job log.
- **PDF** and **Prompt type**: default to `Documents/docker-cis-v2.pdf` and `zero-shot`.
- **Example PDF** and **Example expected output** (one-shot only, optional): paths in the repo to your own one-shot example, as described in [One-shot](#one-shot). Fill in both or neither; left blank, the built-in example is used.

Automatic runs (on push or pull request) only run step 1.

# Task-2: Comparator

## Usage

```Shell
python comparator.py <file1.yaml> <file2.yaml> <name_diff_txt> <req_diff_txt>
```

## Description

This takes in two yamls (outputs from Extractor), compares them finding what is the difference between the names of the key data elements between the two inputs given by <file1.yaml> and <file2.yaml>.

It starts by listing what names were in each file that wasn't in the other and putting the result into a filename that is passed in the arg <name_diff_txt>. If there are no element names unique to a file, the output txt will contain: `NO DIFFERENCES IN REGARDS TO ELEMENT NAMES`

Then, it does the same to the requirements attached to each key data element and then puts the unique ones into the file specified by <req_diff_txt>. If there are no requirements unique to a file, the output txt will contain: `NO DIFFERENCES IN REGARDS TO ELEMENT REQUIREMENTS`

If you wish to set the args and run this task on a lot of inputs you can preset, you can call the main function and specify the args in `run_comparator.py` and just run that.

# Task-3: Executor

## Usage

```Shell
python executor.py <file_name_diff.txt> <file_req_diff.txt> <output.csv>
```

## Description

This function takes in the differences files generated from task 2 Comparator and generates a rule set from Hadolint based on the differences which is used to filter Dockerfiles ran on Hadolint, after which a CSV file of the data is generated.

It starts by taking in two of the differences files generated from task 2, one for name differences and another for requirements, the function ``read_txt()`` will then take a difference file and transform it into a dictionary for easier parsing.

The next function ``find_diff()``will filter for keywords between the two files based on the rules in Hadolint, the rules were manually derived by looking at the rules on Github and looking for descriptions related to Dockerfiles, after which a file of the rules are generated.

The next function ``exec_hadolint()``will take the Dockerfiles and run Hadolint on them, for our implementation we decide to run through all of the files and filter at the end based on the rules and to save time on having to run through the ~400,000 Dockerfiles we save the dataframe (into hadolint_results.parquet) after running through all of them, since the data itself never changes, just what we filter from it.

The last function ``generate_CSV()``generates a CSV from the data generated from the last function and filters it for the FilePath, Severity, RuleID, and Count.

The last argument in gives the file path you want the CSV to output to.

# Task-4: Repository Organization

For each task we had a separate test file and when do the [github actions](https://github.com/JPedroPV/RequirementsAnalyzerCOMP6700/actions) the test cases are checked under ``/build/Test_with_pytest. ``

The binary that can be used to run the entire project is called by:

```Shell
./run_everything <input_file_1.pdf> <input_file_2.pdf> [--backend auto|hf|local] [--hf-token TOKEN]
```

For example:

```Shell
./run_everything Documents/docker-cis-v0.pdf Documents/docker-cis-v1.pdf
./run_everything Documents/docker-cis-v0.pdf Documents/docker-cis-v1.pdf --backend hf --hf-token hf_...
./run_everything Documents/docker-cis-v0.pdf Documents/docker-cis-v1.pdf --backend local
```

`./run_everything --help` lists the options and the files each task writes.

`--backend` picks how Task 1 runs the model (see [Backends](#task-1-extractor)): by default the Hugging Face API if a token is found (logged in with `hf auth login`, `--hf-token`, or `HF_TOKEN`), otherwise the local model.
