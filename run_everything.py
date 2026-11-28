import sys
import extractor
import comparator
import executor

if __name__ == "__main__":
    #Joe specify here how many args you need/usage and then feed the output file paths as the input to mine (Task 2)
    if len(sys.argv) != 2:
        print("Usage: python run_everything.py <input_file> <>")
        sys.exit(1)

    #Task 1
    
    #Task 2
    comparator.main("[path_to_file.yml]", "[path_to_file.yml]", f"Comparator_Outputs/{sys.argv[1]}_{sys.argv[2]}_name_diff.txt", f"Comparator_Outputs/{sys.argv[1]}_{sys.argv[2]}_requirement_diff.txt")

    #Task 3