import os
import pytest
import yaml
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
