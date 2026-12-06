import pandas as pd
import pytest

from modelfactory.data.fingerprint import describe_schema, fingerprint_file


@pytest.fixture
def csv_file(tmp_path):
    path = tmp_path / "data.csv"
    path.write_text("a,b,target\n1,2.5,0\n3,4.5,1\n")
    return path


def test_fingerprint_is_deterministic(csv_file):
    assert fingerprint_file(csv_file) == fingerprint_file(csv_file)


def test_fingerprint_is_sha256_hex(csv_file):
    digest = fingerprint_file(csv_file)
    assert len(digest) == 64
    int(digest, 16)  # raises if not valid hex


def test_identical_content_gives_identical_fingerprint(csv_file, tmp_path):
    """The hash depends on content only, not on file name or location."""
    copy = tmp_path / "copy.csv"
    copy.write_bytes(csv_file.read_bytes())

    assert fingerprint_file(copy) == fingerprint_file(csv_file)


def test_one_byte_change_changes_fingerprint(csv_file):
    before = fingerprint_file(csv_file)
    csv_file.write_text(csv_file.read_text().replace("2.5", "2.6"))

    assert fingerprint_file(csv_file) != before


def test_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        fingerprint_file(tmp_path / "does_not_exist.csv")


def test_describe_schema():
    df = pd.DataFrame({"a": [1, 2], "b": [0.5, 1.5], "target": [0, 1]})

    schema = describe_schema(df, target="target")

    assert schema == {
        "n_rows": 2,
        "n_cols": 3,
        "target": "target",
        "columns": {"a": "int64", "b": "float64", "target": "int64"},
    }
