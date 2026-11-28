import multiprocessing, sys
import extractor, comparator, executor

if __name__ == "__main__":
    multiprocessing.freeze_support()  # needed once it's a PyInstaller binary
    if len(sys.argv) != 3:
        sys.exit("Usage: run_everything <input_file_1.pdf> <input_file_2.pdf>")

    # Task 1
    first, second = extractor.main(sys.argv[1], sys.argv[2], save=True)

    # Task 2
    tag = f"{first.pdf.stem}_{second.pdf.stem}"
    name_diff = f"Comparator_Outputs/{tag}_name_diff.txt"
    req_diff = f"Comparator_Outputs/{tag}_requirement_diff.txt"
    comparator.main(first.yaml_path, second.yaml_path, name_diff, req_diff)

    # Task 3
    executor.main(name_diff, req_diff, f"Executor_Outputs/{tag}_executor_data.csv")
    