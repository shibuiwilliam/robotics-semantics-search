from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import BaseModel, ValidationError

from robosearch.schemas import (
    StorageURI,
    is_local,
    local_path_from_uri,
    parse_storage_uri,
    uri_from_local_path,
    uri_scheme,
)

pytestmark = pytest.mark.unit


class _Holder(BaseModel):
    uri: StorageURI


@pytest.mark.parametrize(
    "uri",
    [
        "file:///data/lake/x.zarr",
        "file://localhost/data/x",
        "s3://bucket/episodes/a/telemetry.zarr",
        "gs://bucket/key",
        "file:///data/my%20dir/a%3Fb.zarr",  # percent-encoding is the canonical form
        "s3://bucket/%E3%83%87%E3%83%BC%E3%82%BF/x.zarr",
        "s3://bucket/dir/file..name",  # '..' inside a name is fine
        "s3://bucket/.hidden/x",
    ],
)
def test_valid_uris(uri: str) -> None:
    assert _Holder(uri=uri).uri == uri
    assert parse_storage_uri(uri) == uri


@pytest.mark.parametrize(
    "uri",
    [
        "",
        " file:///x",
        "http://example.com/x",
        "ftp://host/x",
        "/plain/path",
        "file://",
        "file:///",
        "file://relative/path",
        "s3://bucket",
        "s3://bucket/",
        "s3:///key",
        "gs://bucket/key?x=1",
        "s3://bucket/key#frag",
        # whitespace and control characters
        "file:///data/my dir/x.zarr",
        "s3://bucket/a b",
        "s3://bucket/a\tb",
        "s3://bucket/a\nb",
        "s3://bucket/a\x00b",
        "s3://bucket/a\x7fb",
        "s3://bucket/a\u3000b",
        "file:///data/x.zarr\n",
        # scheme case
        "FILE:///data/x",
        "S3://bucket/key",
        "Gs://bucket/key",
        # dot segments, empty segments, trailing slash
        "file:///data/../etc/passwd",
        "file:///data/./x",
        "s3://bucket/a/../b",
        "s3://bucket/a/%2e%2e/b",
        "s3://bucket/a/%2E%2E",
        # decoded-path attacks
        "file:///data/..%2f..%2fetc",
        "file:///data/%2e%2e%2fx",
        "s3://bucket/a%2Fb",
        "s3://bucket/a%2fb",
        "s3://bucket/a%00b",
        "s3://bucket/a%0Ab",
        "s3://bucket/a%09b",
        "s3://bucket/a%7Fb",
        "s3://bucket/b%",
        "s3://bucket/%zz",
        "s3://bucket/%2",
        "s3://bucket/a%G0",
        "s3://bucket/%ff",  # invalid UTF-8
        "s3://bucket/%E2%80%8Bx",  # decoded zero-width space (Cf)
        "s3://bucket/a%C2%A0b",  # decoded NBSP
        # raw format characters
        "s3://bucket/a\u200bb",
        "s3://bucket/a\u202eb",
        "file:///data/a\ufeffb",
        # authorities
        "s3://user@bucket/key",
        "s3://user:pw@bucket/key",
        "s3://bucket:9000/key",
        "gs://bucket:80/key",
        "s3://Bucket/key",
        "gs://BUCKET/key",
        "s3://buck%65t/key",
        "s3://bucket//key",
        "s3://bucket/a//b",
        "file:///data//x",
        "s3://bucket/dir/",
        "file:///data/dir/",
    ],
)
def test_invalid_uris(uri: str) -> None:
    with pytest.raises(ValidationError):
        _Holder(uri=uri)


def test_is_local() -> None:
    assert is_local("file:///data/x")
    assert not is_local("s3://bucket/x")
    assert not is_local("gs://bucket/x")


def test_json_roundtrip_is_plain_string() -> None:
    h = _Holder(uri="s3://bucket/key")
    assert h.model_dump_json() == '{"uri":"s3://bucket/key"}'
    assert _Holder.model_validate_json(h.model_dump_json()) == h


def test_scheme_is_lowercase_for_valid_uris() -> None:
    assert uri_scheme("s3://bucket/key") == "s3"


@pytest.mark.parametrize(
    "name",
    [
        "plain.zarr",
        "my dir/with space.zarr",
        "データ/テレメトリ.zarr",
        "a%b/c#d?e.zarr",
        "naïve café",
    ],
)
def test_local_path_roundtrip(tmp_path: Path, name: str) -> None:
    path = tmp_path / name
    uri = uri_from_local_path(path)
    assert uri.startswith("file:///")
    assert " " not in uri and "?" not in uri and "#" not in uri
    assert parse_storage_uri(uri) == uri
    assert is_local(uri)
    assert local_path_from_uri(uri) == path


def test_local_path_helpers_reject_bad_input() -> None:
    with pytest.raises(ValueError, match="absolute"):
        uri_from_local_path(Path("relative/x"))
    with pytest.raises(ValueError):
        uri_from_local_path(Path("/data/../etc/x"))
    with pytest.raises(ValueError):
        uri_from_local_path(Path("/"))
    with pytest.raises(ValueError, match="not a file URI"):
        local_path_from_uri("s3://bucket/key")
    with pytest.raises(ValueError):
        local_path_from_uri("http://x/y")
    assert local_path_from_uri("file:///data/my%20dir/x") == Path("/data/my dir/x")


@pytest.mark.parametrize(
    "uri",
    [
        "file:///\u00e9/x",  # raw non-ASCII and its percent-encoded twin are both accepted
        "file:///%C3%A9/x",
        "s3://bucket/a%20b/c%25d",
        "s3://bucket/a%2Bb",
    ],
)
def test_accepted_equivalent_encodings(uri: str) -> None:
    assert parse_storage_uri(uri) == uri


def test_raw_and_encoded_non_ascii_decode_to_the_same_path() -> None:
    assert local_path_from_uri("file:///\u00e9/x") == local_path_from_uri("file:///%C3%A9/x")
    assert local_path_from_uri("file:///%C3%A9/x") == Path("/\u00e9/x")


def test_decoded_space_is_allowed_but_other_whitespace_is_not() -> None:
    assert parse_storage_uri("s3://bucket/a%20b") == "s3://bucket/a%20b"
    for enc in ("%09", "%0A", "%0D", "%0B", "%0C"):
        with pytest.raises(ValueError):
            parse_storage_uri(f"s3://bucket/a{enc}b")
