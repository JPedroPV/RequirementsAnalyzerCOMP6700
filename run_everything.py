import argparse, multiprocessing
import extractor, comparator, executor

if __name__ == "__main__":
    multiprocessing.freeze_support()  # needed once it's a PyInstaller binary
    p = argparse.ArgumentParser(
        prog="run_everything",
        description="Run Tasks 1-3 on two PDFs:\n"
                    "  1. extract the key data elements (KDEs) of each PDF with Gemma 3 1B,\n"
                    "     run locally with llama.cpp\n"
                    "  2. compare the two sets of KDEs\n"
                    "  3. map the differences to Hadolint rules and scan the Dockerfiles",
        epilog="""outputs (<tag> is <pdf 1 name>_<pdf 2 name>):
  Extractor_Outputs/<pdf name>-zero-shot-kdes.yaml       KDEs of each PDF
  Extractor_Outputs/<pdf name>-zero-shot-llm-outputs.txt every LLM prompt and reply
  Comparator_Outputs/<tag>_name_diff.txt                 KDE names in only one PDF
  Comparator_Outputs/<tag>_requirement_diff.txt          requirements in only one PDF
  Executor_Outputs/<tag>_executor_data.csv               Hadolint results

examples:
  run_everything Documents/docker-cis-v0.pdf Documents/docker-cis-v1.pdf
  run_everything v0.pdf v1.pdf --hf-token hf_...

The model (~1 GB) is downloaded on the first run. Its Hugging Face repository is gated, so
log in once with `hf auth login` (or use --hf-token / HF_TOKEN) on an account that has
accepted the Gemma license at https://huggingface.co/google/gemma-3-1b-it-qat-q4_0-gguf.""",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("input_file_1", metavar="PDF_1", help="first PDF, e.g. docker-cis-v0.pdf")
    p.add_argument("input_file_2", metavar="PDF_2", help="second PDF, e.g. docker-cis-v1.pdf")
    p.add_argument("--hf-token", metavar="TOKEN", help=extractor.HF_TOKEN_HELP)
    args = p.parse_args()

    # Task 1
    first, second = extractor.main(args.input_file_1, args.input_file_2, save=True,
                                   hf_token=args.hf_token)

    # Task 2
    tag = f"{first.pdf.stem}_{second.pdf.stem}"
    name_diff = f"Comparator_Outputs/{tag}_name_diff.txt"
    req_diff = f"Comparator_Outputs/{tag}_requirement_diff.txt"
    comparator.main(first.yaml_path, second.yaml_path, name_diff, req_diff)

    # Task 3
    executor.main(name_diff, req_diff, f"Executor_Outputs/{tag}_executor_data.csv")
