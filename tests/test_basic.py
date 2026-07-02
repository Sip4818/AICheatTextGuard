import pytest
from src.utils.common import assert_file_exists, is_yaml_content_empty
from src.utils.exception import AITextException


def test_assert_file_exists(tmp_path):
    existing = tmp_path / "test.txt"
    existing.write_text("hello")
    assert_file_exists(str(existing))


def test_assert_file_exists_missing(tmp_path):
    missing = tmp_path / "nonexistent.txt"
    with pytest.raises(AITextException, match="does not exist at path"):
        assert_file_exists(str(missing))


def test_is_yaml_content_empty_empty_file(tmp_path):
    f = tmp_path / "empty.yaml"
    f.write_text("")
    assert is_yaml_content_empty(str(f)) is True


def test_is_yaml_content_empty_empty_dict(tmp_path):
    f = tmp_path / "empty_dict.yaml"
    f.write_text("{}")
    assert is_yaml_content_empty(str(f)) is True


def test_is_yaml_content_empty_non_empty(tmp_path):
    f = tmp_path / "non_empty.yaml"
    f.write_text("key: value")
    assert is_yaml_content_empty(str(f)) is False


def test_is_yaml_content_empty_list(tmp_path):
    f = tmp_path / "list.yaml"
    f.write_text("- item1\n- item2")
    assert is_yaml_content_empty(str(f)) is False
