import json

import pytest

from searchdata.data_assets import inspect_jsonl, publish_manifest


def write_rows(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def test_asset_manifest_tracks_lineage_and_provenance(tmp_path):
    asset = tmp_path / "documents.jsonl"
    write_rows(asset, [{
        "doc_id": "doc-1", "title": "Guide", "text": "content",
        "content_hash": "hash", "source": "official", "source_url": "https://x/doc",
        "fetched_at": "2026-11-22T00:00:00Z", "raw_sha256": "raw",
        "source_version": "3.13", "license": "PSF",
    }])
    report = inspect_jsonl(asset, "normalized")
    assert report["valid"]
    assert report["provenance_complete_records"] == 1
    assert report["source_version_counts"] == {"known": 1}
    output = tmp_path / "manifest.json"
    published = publish_manifest(asset, output, "normalized")
    assert published["asset_sha256"]
    assert json.loads(output.read_text(encoding="utf-8"))["stage"] == "normalized"


def test_asset_manifest_rejects_duplicate_ids_and_missing_fields(tmp_path):
    asset = tmp_path / "training.jsonl"
    write_rows(asset, [{"task_id": "same"}, {"task_id": "same"}, {"task_id": ""}])
    report = inspect_jsonl(asset, "training")
    assert not report["valid"]
    assert report["duplicate_identity_count"] == 2
    with pytest.raises(ValueError, match="failed training contract"):
        publish_manifest(asset, tmp_path / "manifest.json", "training")
