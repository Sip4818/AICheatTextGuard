import logging
import os
import pytest
import yaml
import joblib
import numpy as np
import pandas as pd
from unittest.mock import MagicMock, patch
from box import ConfigBox
from src.utils.common import (
    assert_file_exists,
    create_dir,
    download_from_gcs,
    extract_params,
    is_yaml_content_empty,
    log_file_size,
    read_csv_file,
    read_numpy,
    read_object,
    read_yaml,
    save_csv,
    save_numpy,
    save_object,
    to_dict,
    upload_to_gcs,
    write_yaml,
)
from src.utils.exception import AITextException
from src.utils.logger import logger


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


def test_read_yaml_valid(tmp_path):
    f = tmp_path / "valid.yaml"
    f.write_text("key: value")
    result = read_yaml(str(f))
    assert result == {"key": "value"}
    assert isinstance(result, ConfigBox)


def test_read_yaml_missing_file(tmp_path):
    missing = tmp_path / "nope.yaml"
    with pytest.raises(AITextException, match="does not exist"):
        read_yaml(str(missing))


def test_read_yaml_empty_file(tmp_path):
    f = tmp_path / "empty.yaml"
    f.write_text("")
    with pytest.raises(AITextException, match="empty"):
        read_yaml(str(f))


def test_read_yaml_invalid_structure(tmp_path):
    f = tmp_path / "list.yaml"
    f.write_text("- item1\n- item2")
    with pytest.raises(AITextException, match="Must be a dictionary"):
        read_yaml(str(f))


def test_read_yaml_syntax_error(tmp_path):
    f = tmp_path / "bad.yaml"
    f.write_text("key: : value")
    with pytest.raises(AITextException):
        read_yaml(str(f))


def test_write_yaml_writes_correct_content(tmp_path):
    f = tmp_path / "out.yaml"
    data = {"a": 1, "b": [2, 3]}
    write_yaml(data, str(f))
    with open(f) as fh:
        result = yaml.safe_load(fh)
    assert result == data


def test_write_yaml_creates_parent_dirs(tmp_path):
    f = tmp_path / "deep" / "nested" / "out.yaml"
    write_yaml({"key": "val"}, str(f))
    assert f.exists()
    with open(f) as fh:
        assert yaml.safe_load(fh) == {"key": "val"}


def test_create_dir_creates_directory(tmp_path):
    d = tmp_path / "new_dir"
    assert not d.exists()
    create_dir(str(d), "test")
    assert d.is_dir()


def test_create_dir_handles_existing(tmp_path):
    d = tmp_path / "existing"
    d.mkdir()
    create_dir(str(d), "test")
    assert d.is_dir()


def test_upload_to_gcs_success(tmp_path):
    f = tmp_path / "test.txt"
    f.write_text("data")
    mock_blob = MagicMock()
    mock_client = MagicMock()
    mock_client.bucket.return_value.blob.return_value = mock_blob
    with patch("src.utils.common.storage.Client", return_value=mock_client):
        upload_to_gcs("bucket", str(f), "dest/path.txt")
    mock_blob.upload_from_filename.assert_called_once_with(str(f), timeout=600)


def test_upload_to_gcs_file_not_found(tmp_path):
    missing = tmp_path / "nope.txt"
    with pytest.raises(AITextException, match="Source file not found"):
        upload_to_gcs("bucket", str(missing), "dest/path.txt")


def test_upload_to_gcs_skip_overwrite(tmp_path):
    f = tmp_path / "test.txt"
    f.write_text("data")
    mock_blob = MagicMock()
    mock_blob.exists.return_value = True
    mock_client = MagicMock()
    mock_client.bucket.return_value.blob.return_value = mock_blob
    with patch("src.utils.common.storage.Client", return_value=mock_client):
        upload_to_gcs("bucket", str(f), "dest/path.txt", overwrite=False)
    mock_blob.upload_from_filename.assert_not_called()


def test_download_from_gcs_success(tmp_path):
    dest = tmp_path / "downloaded.txt"
    mock_blob = MagicMock()
    mock_bucket = MagicMock()
    mock_bucket.exists.return_value = True
    mock_bucket.blob.return_value = mock_blob
    mock_blob.exists.return_value = True
    mock_client = MagicMock()
    mock_client.bucket.return_value = mock_bucket
    with patch("src.utils.common.storage.Client", return_value=mock_client):
        download_from_gcs("bucket", "src/path.txt", str(dest))
    mock_blob.download_to_filename.assert_called_once_with(str(dest))


def test_download_from_gcs_bucket_not_found(tmp_path):
    dest = tmp_path / "downloaded.txt"
    mock_bucket = MagicMock()
    mock_bucket.exists.return_value = False
    mock_client = MagicMock()
    mock_client.bucket.return_value = mock_bucket
    with patch("src.utils.common.storage.Client", return_value=mock_client):
        with pytest.raises(AITextException, match="does not exist"):
            download_from_gcs("bucket", "src/path.txt", str(dest))


def test_download_from_gcs_blob_not_found(tmp_path):
    dest = tmp_path / "downloaded.txt"
    mock_blob = MagicMock()
    mock_blob.exists.return_value = False
    mock_bucket = MagicMock()
    mock_bucket.exists.return_value = True
    mock_bucket.blob.return_value = mock_blob
    mock_client = MagicMock()
    mock_client.bucket.return_value = mock_bucket
    with patch("src.utils.common.storage.Client", return_value=mock_client):
        with pytest.raises(AITextException, match="does not exist in bucket"):
            download_from_gcs("bucket", "src/path.txt", str(dest))


def test_read_csv_file_valid(tmp_path):
    f = tmp_path / "data.csv"
    pd.DataFrame({"a": [1, 2], "b": [3, 4]}).to_csv(f, index=False)
    result = read_csv_file(str(f))
    assert list(result.columns) == ["a", "b"]
    assert len(result) == 2


def test_read_csv_file_non_csv_path(tmp_path):
    f = tmp_path / "data.txt"
    with pytest.raises(AITextException, match="Not a CSV file"):
        read_csv_file(str(f))


def test_read_csv_file_missing(tmp_path):
    missing = tmp_path / "nope.csv"
    with pytest.raises(AITextException):
        read_csv_file(str(missing))


def test_save_csv_saves_correctly(tmp_path):
    f = tmp_path / "out.csv"
    df = pd.DataFrame({"x": [1, 2], "y": [3, 4]})
    save_csv(df, str(f))
    result = pd.read_csv(f)
    assert result.equals(df)


def test_save_csv_creates_parent_dirs(tmp_path):
    f = tmp_path / "deep" / "nested" / "out.csv"
    df = pd.DataFrame({"a": [1]})
    save_csv(df, str(f))
    assert f.exists()


def test_read_object_valid(tmp_path):
    f = tmp_path / "model.pkl"
    joblib.dump({"key": "val"}, f)
    result = read_object(str(f))
    assert result == {"key": "val"}


def test_read_object_missing(tmp_path):
    missing = tmp_path / "nope.pkl"
    with pytest.raises(AITextException, match="Model does not exist"):
        read_object(str(missing))


def test_save_object_saves_correctly(tmp_path):
    f = tmp_path / "model.pkl"
    save_object([1, 2, 3], str(f))
    result = joblib.load(f)
    assert result == [1, 2, 3]


def test_save_object_creates_parent_dirs(tmp_path):
    f = tmp_path / "deep" / "nested" / "model.pkl"
    save_object("data", str(f))
    assert f.exists()


def test_log_file_size_valid(tmp_path):
    f = tmp_path / "test.txt"
    f.write_text("hello world")
    log_file_size(str(f))


def test_log_file_size_missing(tmp_path):
    missing = tmp_path / "nope.txt"
    with pytest.raises(AITextException):
        log_file_size(str(missing))


def test_read_numpy_valid(tmp_path):
    f = tmp_path / "arr.npy"
    arr = np.array([1, 2, 3])
    np.save(f, arr)
    result = read_numpy(str(f))
    np.testing.assert_array_equal(result, arr)


def test_read_numpy_non_npy_path(tmp_path):
    f = tmp_path / "arr.txt"
    with pytest.raises(AITextException, match="Not a npy file"):
        read_numpy(str(f))


def test_save_numpy_saves_correctly(tmp_path):
    f = tmp_path / "arr.npy"
    arr = np.array([1, 2, 3])
    save_numpy(arr, str(f))
    result = np.load(f)
    np.testing.assert_array_equal(result, arr)


def test_save_numpy_creates_parent_dirs(tmp_path):
    f = tmp_path / "deep" / "nested" / "arr.npy"
    save_numpy(np.array([1]), str(f))
    assert f.exists()


def test_extract_params_basic():
    source = {"a": 1, "b": 2.5, "c": "hello", "d": True}
    result = extract_params(source, ["a", "b", "c", "d"])
    assert result == {"a": 1, "b": 2.5, "c": "hello", "d": True}


def test_extract_params_non_primitive():
    source = {"x": 10, "y": np.array(3.14)}
    result = extract_params(source, ["x", "y"])
    assert result["x"] == 10
    assert isinstance(result["y"], float)
    assert result["y"] == 3.14


def test_to_dict_nested_configbox():
    cb = ConfigBox({"a": ConfigBox({"b": 1})})
    result = to_dict(cb)
    assert result == {"a": {"b": 1}}
    assert type(result["a"]) is dict


def test_to_dict_plain_dict():
    result = to_dict({"x": [1, 2]})
    assert result == {"x": [1, 2]}


def test_to_dict_list():
    result = to_dict([{"a": 1}, {"b": 2}])
    assert result == [{"a": 1}, {"b": 2}]


def test_to_dict_primitive():
    assert to_dict(42) == 42
    assert to_dict("hello") == "hello"


def test_aitexception_without_traceback():
    exc = AITextException("test error")
    assert "test error" in str(exc)
    assert "test_basic.py" in str(exc)


def test_aitexception_str_format():
    exc = AITextException("custom message")
    msg = str(exc)
    assert msg.startswith("custom message (File:")
    assert "Line:" in msg
    assert msg.endswith(")")


def test_logger_smoke():
    assert logger.name == "aitextguard"
    assert logger.level <= logging.INFO
    assert len(logger.handlers) >= 2
