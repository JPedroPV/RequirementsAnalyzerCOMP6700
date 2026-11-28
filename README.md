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

*The LLM we are using for Task 1 is: [Gemma 3 1B, instruction-tuned, quantization-aware-trained 4-bit GGUF (`google/gemma-3-1b-it-qat-q4_0-gguf`)](https://huggingface.co/google/gemma-3-1b-it-qat-q4_0-gguf)*

`extractor.py` reads a PDF, splits it into chunks, asks Gemma 3 1B for the key data elements (KDEs) and their requirements in each chunk, and merges the answers into one nested dictionary:

```yaml
Insecure Registries:
  name: Insecure Registries
  requirements:
  - The Docker daemon must not be configured to use insecure registries.
```

The model runs on your own machine with [llama.cpp](https://github.com/abetlen/llama-cpp-python) (`llama-cpp-python`, in `requirements.txt`). It is Google's official 4-bit build of Gemma 3 1B (`gemma-3-1b-it-q4_0.gguf`, about 1 GB), downloaded from Hugging Face on the first run and reused from the Hugging Face cache after that. A GPU (or Apple Silicon) makes it much faster, but it also runs on a CPU.

## Hugging Face account

The model's Hugging Face repository is gated, so downloading it needs a Hugging Face account and an API token:

1. Create an account at [huggingface.co](https://huggingface.co/join).
2. Open the [model page](https://huggingface.co/google/gemma-3-1b-it-qat-q4_0-gguf) and accept the Gemma license.
3. Create a token at [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens) (read access is enough).
4. Log in once on your machine with the `hf` command that comes with `huggingface-hub`; the extractor then uses that account automatically:

```Shell
hf auth login                 # paste your token when asked; saved for later runs
python extractor.py Documents/docker-cis-v0.pdf
```

The token is taken from the first of these that is given:

1. the `--hf-token` option: `python extractor.py Documents/docker-cis-v0.pdf --hf-token hf_...`
2. the `HF_TOKEN` environment variable: `export HF_TOKEN=hf_...`
3. the account logged in with `hf auth login`
4. a prompt in the terminal, if none of the above is set (the input is hidden)

Without a token the run stops with an error explaining these options. A token typed on the command line is saved in your shell history, so logging in (or options 2 and 4) is safer on shared machines.

## Usage

```Shell
python extractor.py [PDF_1 [PDF_2]] [--prompt TYPE] [--hf-token TOKEN] [--save] [--max-chunks N]
```

Run `python extractor.py --help` for every option. Give one PDF, or two (for example two versions of a document to compare in Task 2):

```Shell
python extractor.py Documents/docker-cis-v0.pdf Documents/docker-cis-v1.pdf --save
```

If no PDF is given, `PDF_PATH` from the CONFIG section at the top of `extractor.py` is used (`Documents/docker-cis-v2.pdf`). By default the result is only printed to the console; add `--save` to also write files (see [Saving the output](#saving-the-output)).

### From Python

`extractor.main(input_file_1, input_file_2)` takes the same options as keyword arguments (`prompt_type`, `save`, `max_chunks`, `example_pdf`, `example_yaml`, `hf_token`) and returns one result per input file, with `.pdf`, `.kdes` (the extracted dictionary) and `.yaml_path` (the saved YAML, or `None` without `save=True`):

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

The unit tests replace the model with fakes, so they need neither the model download nor a Hugging Face token:

```Shell
pytest test_extractor.py
```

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

For each task we had a separate test file and when we do the [github actions](https://github.com/JPedroPV/RequirementsAnalyzerCOMP6700/actions) the test cases are checked under ``/build/Test_with_pytest. ``

## Binary

`run_everything` runs Tasks 1–3 in one go on two PDFs. It is built from `run_everything.py` with [PyInstaller](https://pyinstaller.org/en/stable/).

### Building it

From the repository root, in a Python 3.12 virtual environment (see [Venv](#venv)):

```Shell
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt pyinstaller

pyinstaller --noconfirm --clean --onefile --name run_everything \
    --collect-all llama_cpp \
    --collect-submodules huggingface_hub \
    --exclude-module torch --exclude-module torchvision --exclude-module transformers \
    --exclude-module onnxruntime --exclude-module scipy --exclude-module sklearn \
    --exclude-module IPython --exclude-module jedi \
    run_everything.py

cp dist/run_everything .
```

Or with Conda (see [Conda](#conda)), the same build command in the `requirements-analyzer` environment:

```Shell
conda env create --file environment.yml     # once
conda activate requirements-analyzer
pip install pyinstaller

pyinstaller --noconfirm --clean --onefile --name run_everything \
    --collect-all llama_cpp \
    --collect-submodules huggingface_hub \
    --exclude-module torch --exclude-module torchvision --exclude-module transformers \
    --exclude-module onnxruntime --exclude-module scipy --exclude-module sklearn \
    --exclude-module IPython --exclude-module jedi \
    run_everything.py

cp dist/run_everything .
```

On an Apple Silicon Mac this produces a single ~190 MB executable (`Mach-O 64-bit executable arm64`) in about a minute.

- `--onefile` bundles Python and all the libraries into a single executable, `dist/run_everything`. The last line copies it to the repository root so it can be run as `./run_everything`.
- `--collect-all llama_cpp` includes llama.cpp's compiled library, which runs the model and which PyInstaller does not find on its own.
- `--collect-submodules huggingface_hub` includes the parts of `huggingface-hub` that the model download loads by name at run time, which PyInstaller also cannot see.
- The `--exclude-module` options leave out large libraries that none of the scripts use but that other libraries mention as optional extras (PyInstaller bundles anything that is installed and mentioned). Without them the binary is about 430 MB instead of about 190 MB.
- `--noconfirm --clean` overwrite the previous build without asking and start from a clean cache.

The build takes about a minute. The binary only runs on the operating system it was built on (a binary built on macOS won't run on Linux or Windows), so build it on the machine that will run it. Rebuild after changing any of the scripts. PyInstaller also leaves a `build/` folder and a `run_everything.spec` file; later builds can reuse the spec file with `pyinstaller run_everything.spec`.

Each start takes a few seconds (up to ~20 s the first time on macOS) while the single-file binary unpacks itself, before any output appears.

### Before running it

- **Run it from the repository root.** It reads the PDFs from `Documents/` and writes to `Extractor_Outputs/`, `Comparator_Outputs/` and `Executor_Outputs/`, all relative to the folder it is started from.
- **Hadolint** must be installed and on the `PATH`, since Task 3 runs it as a separate program (on macOS: `brew install hadolint`; otherwise see the [Hadolint releases](https://github.com/hadolint/hadolint/releases)).
- **`dockerfiles.zip`** must be in the repository root. It is not in the repository (it is listed in `.gitignore`).
- **A Hugging Face account** that has accepted the Gemma license, logged in once with `hf auth login` (see [Hugging Face account](#hugging-face-account)). The first run downloads the model (about 1 GB); later runs reuse it.

### Running it

```Shell
./run_everything <input_file_1.pdf> <input_file_2.pdf> [--hf-token TOKEN]
```

The five inputs from the assignment:

```Shell
./run_everything Documents/docker-cis-v0.pdf Documents/docker-cis-v1.pdf
./run_everything Documents/docker-cis-v0.pdf Documents/docker-cis-v2.pdf
./run_everything Documents/docker-cis-v1.pdf Documents/docker-cis-v2.pdf
./run_everything Documents/docker-cis-v1.pdf Documents/docker-cis-v1.pdf
./run_everything Documents/docker-cis-v2.pdf Documents/docker-cis-v2.pdf
```

If you are not logged in with `hf auth login`, pass the token instead (or set `HF_TOKEN`, or paste it when asked):

```Shell
./run_everything Documents/docker-cis-v0.pdf Documents/docker-cis-v1.pdf --hf-token hf_...
```

`./run_everything --help` lists the options and the files each task writes. Without building the binary, `python run_everything.py` takes the same arguments.
