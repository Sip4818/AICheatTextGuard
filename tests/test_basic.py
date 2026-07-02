import pytest
from src.utils.common import assert_file_exists
from src.utils.exception import AITextException


def test_assert_file_exists(tmp_path):
    existing = tmp_path / "test.txt"
    existing.write_text("hello")
    assert_file_exists(str(existing))


def test_assert_file_exists_missing(tmp_path):
    missing = tmp_path / "nonexistent.txt"
    with pytest.raises(AITextException, match="does not exist at path"):
        assert_file_exists(str(missing))
