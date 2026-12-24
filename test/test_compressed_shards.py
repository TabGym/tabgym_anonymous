"""A shard reads the same from its plain file and from its compressed file."""

import pytest

from tabgym.core import artifacts


def test_compressed_shard_reads_back_and_keeps_its_checksum(tmp_path):
    path = tmp_path / "rendered-00000.jsonl"
    text = "".join(f'{{"i": {i}, "t": "café   x"}}\n' for i in range(500))
    path.write_text(text, encoding="utf-8")
    plain_sum, plain_lines = artifacts.file_sha256(path), list(artifacts.shard_lines(path))
    size, stored = artifacts.compress_shard(path)
    assert size == len(text.encode()) and stored < size
    assert not path.exists() and artifacts.shard_exists(path)
    assert artifacts.read_shard(path) == text.encode()
    assert artifacts.file_sha256(path) == plain_sum
    assert list(artifacts.shard_lines(path)) == plain_lines == artifacts.jsonl_lines(text.encode())
    assert artifacts.list_shards(tmp_path) == [path]
    assert artifacts.compress_shard(path)[0] == 0


def test_rendered_corpus_loads_from_compressed_shards(tmp_path):
    from tabgym.post_training import materialize
    from test.test_parallel_corpus_load import _corpus

    root, manifest, _ = _corpus(tmp_path)
    before = [e.to_dict() for e in materialize.iter_rendered_examples(root, manifest)]
    for shard in manifest.shards:
        artifacts.compress_shard(root / shard.relative_path)
    assert not list(root.glob("*.jsonl"))
    assert [e.to_dict() for e in materialize.iter_rendered_examples(root, manifest)] == before
    assert [e.to_dict() for e in materialize.load_rendered_examples(root, manifest, workers=2)] == before
