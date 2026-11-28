import pytest
import executor
import os
import json
import zipfile
import pandas as pd

from unittest.mock import patch, MagicMock

# -----------------------------------------------------------------------------------------------
def test_read_txt(tmp_path):

    # Make sample file to test on
    file_content = """
    Requirements only in File A:
    - Requirement 1
    - Requirement 2

    Requirements only in File B:
    - Requirement 3
    """

    # Write to temp file
    file_path = tmp_path / "test_file.txt"
    file_path.write_text(file_content)

    # Run function
    result = executor.read_txt(file_path)

    # What we expect
    expected = {
        "File A": ["Requirement 1", "Requirement 2"],
        "File B": ["Requirement 3"]
    }

    # Check if equal
    assert result == expected

# -----------------------------------------------------------------------------------------------
def test_find_diff(tmp_path, monkeypatch):

    # Change working directory so differences.txt is created in tmp_path
    monkeypatch.chdir(tmp_path)

    # Mock read_txt to return our sample data
    def mock_read_txt(file):
        if file == "names.txt":
            return {
                "File A": [
                    "Container runs as root",
                    "Use COPY instead of ADD"
                ]
            }

        return {
            "File B": [
                "HEALTHCHECK instruction is missing"
            ]
        }

    monkeypatch.setattr(executor, "read_txt", mock_read_txt)

    # Run function
    executor.find_diff("names.txt", "requirements.txt")

    # Read output
    result = (tmp_path / "differences.txt").read_text()

    # What we expect
    expected = [
        "DL3002",
        "DL3020",
        "DL3010",
        "DL3067",
        "DL3057",
        "DL3012",
        "DL3061"
    ]

    assert result.splitlines() == expected
# -----------------------------------------------------------------------------------------------
def test_exec_hadolint(tmp_path, monkeypatch):

    # 1. Set temporary working directory
    monkeypatch.chdir(tmp_path)

    # 2. Create temporary ZIP containing a Dockerfile
    zip_path = tmp_path / "dockerfiles.zip"

    with zipfile.ZipFile(zip_path, "w") as zip_file:
        zip_file.writestr(
            "Dockerfile",
            "FROM ubuntu:latest\nRUN apt-get update"
        )

    # 3. Create differences file
    differences = tmp_path / "differences.txt"
    differences.write_text("DL3007")

    # 4. Mock Hadolint JSON output
    findings = [
        {
            "code": "DL3007",
            "message": "Using latest is prone to errors",
            "line": 1,
            "column": 1
        },
        {
            "code": "DL3006",
            "message": "Always tag the version of an image",
            "line": 1,
            "column": 1
        }
    ]

    mock_result = MagicMock()
    mock_result.stdout = json.dumps(findings)

    # 5. Execute function with mocked subprocess
    with patch.object(
        executor.subprocess,
        "run",
        return_value=mock_result
    ) as mock_run:

        result = executor.exec_hadolint(zip_path, differences)

        # Verify Hadolint was executed
        assert mock_run.call_count == 1

        # Verify correct executable and Dockerfile were passed
        command = mock_run.call_args[0][0]

        assert command[0] == "hadolint"
        assert command[1] == "--format"
        assert command[2] == "json"
        assert command[3].endswith("Dockerfile")

    # 6. Verify ZIP extraction
    extracted_file = tmp_path / "extracted_dockerfiles" / "Dockerfile"

    assert extracted_file.exists()
    assert extracted_file.read_text() == (
        "FROM ubuntu:latest\nRUN apt-get update"
    )

    # 7. Verify Pandas DataFrame
    assert isinstance(result, pd.DataFrame)

    # Only DL3007 should remain after filtering
    assert len(result) == 1
    assert result.iloc[0]["code"] == "DL3007"

    # Verify file information was added
    assert "file" in result.columns

    # 8. Verify Parquet cache was created
    assert (tmp_path / "hadolint_results.parquet").exists()
# -----------------------------------------------------------------------------------------------

def test_generate_CSV(tmp_path):

    # 1. Create sample Hadolint results
    df = pd.DataFrame([
        {"file": "Dockerfile1", "level": "error", "code": "DL3007"},
        {"file": "Dockerfile1", "level": "error", "code": "DL3007"},
        {"file": "Dockerfile1", "level": "warning", "code": "DL3006"},
        {"file": "Dockerfile2", "level": "error", "code": "DL3007"},
        {"file": "Dockerfile2", "level": "info", "code": "DL3020"}
    ])

    # 2. Create temporary CSV output path
    output = tmp_path / "results.csv"

    # 3. Execute function
    result = executor.generate_CSV(df, output)

    # 4. Verify returned DataFrame
    assert isinstance(result, pd.DataFrame)

    expected = pd.DataFrame([
        {"FilePath": "Dockerfile1", "DefaultSeverity": "error",
         "RULEID": "DL3007", "COUNT": 2},
        {"FilePath": "Dockerfile1", "DefaultSeverity": "warning",
         "RULEID": "DL3006", "COUNT": 1},
        {"FilePath": "Dockerfile2", "DefaultSeverity": "error",
         "RULEID": "DL3007", "COUNT": 1},
        {"FilePath": "Dockerfile2", "DefaultSeverity": "info",
         "RULEID": "DL3020", "COUNT": 1}
    ])

    pd.testing.assert_frame_equal(result, expected)

    # 5. Verify CSV was created
    assert output.exists()

    # 6. Read CSV and verify its contents
    csv_result = pd.read_csv(output)

    pd.testing.assert_frame_equal(csv_result, expected)