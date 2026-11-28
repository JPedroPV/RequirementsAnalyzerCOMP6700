import argparse, multiprocessing
import extractor, comparator, executor

if __name__ == "__main__":
    multiprocessing.freeze_support()  # needed once it's a PyInstaller binary
    p = argparse.ArgumentParser(
        prog="run_everything",
        description="Run Tasks 1-3 on two PDFs: extract KDEs, compare them, run Hadolint.")
    p.add_argument("input_file_1", help="first PDF, e.g. docker-cis-v0.pdf")
    p.add_argument("input_file_2", help="second PDF, e.g. docker-cis-v1.pdf")
    p.add_argument("--hf-token", metavar="TOKEN",
                   help="Hugging Face API token (default: the HF_TOKEN environment variable, "
                        "else the account logged in with `hf auth login`, else asked for in "
                        "the terminal)")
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
