"""Exercise the optional recovery path without contacting Kaggle or AWS."""
from io import BytesIO
from unittest.mock import Mock
from zipfile import ZipFile

import pytest

from scripts import fetch_categories as fetch

FILENAME = "amazon_reviews_us_Apparel_v1_00.tsv"
TSV = ("\t".join(fetch.HEADER) + "\n"
       "US\tC1\tR1\tP1\tX\tShirt\tApparel\t4\t0\t0\tN\tY\tFit\tFeels good\t2014-09-27\r\n").encode()


@pytest.mark.parametrize("zipped", [True, False])
def test_fetch_one_file(tmp_path, monkeypatch, zipped):
    path = tmp_path / FILENAME
    response = BytesIO()
    if zipped:
        with ZipFile(response, "w") as archive:
            archive.writestr(FILENAME, TSV)
    else:
        response.write(TSV)
    response.headers = {"Content-Length": str(response.tell())}
    response.seek(0)
    get = Mock(return_value=response)
    monkeypatch.setattr(fetch, "urlopen", get)
    monkeypatch.setattr(fetch, "MIN_TSV", 1)
    monkeypatch.setattr(fetch, "DISK_RESERVE", 0)
    fetch.download(path)
    assert get.call_args.args[0].endswith("/" + FILENAME)
    def verify_payload(source, bucket, key, **kwargs):
        assert (bucket, key) == ("sample-bucket", "a/" + FILENAME)
        assert source.read() == TSV

    s3 = Mock()
    s3.head_object.return_value = {"ContentLength": len(TSV)}
    s3.upload_fileobj.side_effect = verify_payload
    fetch.upload(s3, "sample-bucket", "a/", path, "Apparel")
    s3.upload_fileobj.assert_called_once()


def test_reject_extra_zip_members(tmp_path):
    path = tmp_path / FILENAME
    with ZipFile(path, "w") as archive:
        archive.writestr(FILENAME, TSV)
        archive.writestr("other.tsv", TSV)
    s3 = Mock()
    with pytest.raises(ValueError, match="single-file"):
        fetch.upload(s3, "sample-bucket", "a/", path, "Apparel")
    s3.upload_fileobj.assert_not_called()


@pytest.mark.parametrize("invalid", [
    TSV.replace(b"Apparel", b"Sports"), TSV.replace(b"2014-09-27", b"2014"),
    TSV.replace(b"marketplace", b"missing"), b"<html>Sign in</html>",
])
def test_reject_incompatible_file(invalid):
    with pytest.raises(ValueError):
        fetch.check_tsv(BytesIO(invalid), "Apparel")
