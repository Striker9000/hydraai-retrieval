"""The retrieval chunker. Block 2 of v1.1.

WHY DETERMINISM IS THE FIRST TEST HERE
--------------------------------------
`retrieval_index.json` lives at the pack root, so it is inside the signed
content hash. If the chunker is not byte-deterministic, an unchanged pack
produces a different digest on every build, which invalidates a signature that
should still be valid and forces a re-sign for no reason.

A timestamp, an unsorted dict or a set iterated in hash order would each do it,
and none of those would be visible by reading the output. So it is pinned by a
test rather than by intention.
"""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "tools"))
from build_index import (INDEX_NAME, build_index, check_index_matches,
                         serialize, write_index)
from pack_lint import lint_pack

DOC = """# Thirteenth Amendment

**Ratified:** December 6, 1865

## Verbatim text

Neither slavery nor involuntary servitude, except as a punishment for crime.

## Mechanism

The exception clause preserved involuntary labor as criminal punishment.
"""


def _pack(base: Path, doc: str = DOC) -> Path:
    p = base / "Pack_TEST"
    (p / "sources" / "primary").mkdir(parents=True)
    (p / "sources" / "primary" / "amend13.md").write_text(doc, encoding="utf-8")
    (p / "citations.json").write_text(json.dumps({
        "primary_sources": [{
            "id": "13th_amendment",
            "title": "Thirteenth Amendment",
            "file": "sources/primary/amend13.md",
        }],
        "summarized_works": [],
    }, indent=2), encoding="utf-8")
    (p / "pack_readme.md").write_text("readme", encoding="utf-8")
    (p / "manifest.json").write_text(json.dumps({
        "pack_id": "t", "name": "T", "version": "1.0.0", 
        "author": "A", "release_date": "2026-01-01", "content_signature": "x",
    }, indent=2), encoding="utf-8")
    return p


def test_index_is_byte_deterministic(tmp_path):
    """Same inputs must produce the same bytes. The signature depends on it."""
    pack = _pack(tmp_path)
    first = serialize(build_index(pack))
    for _ in range(5):
        assert serialize(build_index(pack)) == first


def test_index_carries_no_timestamp(tmp_path):
    """A generated-at field would change the pack hash on every build."""
    pack = _pack(tmp_path)
    blob = serialize(build_index(pack)).lower()
    for banned in ("generated", "timestamp", "built_at", "created"):
        assert banned not in blob, (
            "index contains %r. Any per-run value changes the signed content "
            "hash on every rebuild and forces a needless re-sign." % banned
        )


def test_sections_become_chunks_keyed_to_the_citation(tmp_path):
    pack = _pack(tmp_path)
    idx = build_index(pack)
    ids = [c["chunk_id"] for c in idx["chunks"]]
    assert "13th_amendment#verbatim_text" in ids
    assert "13th_amendment#mechanism" in ids
    for c in idx["chunks"]:
        assert c["citation_id"] == "13th_amendment"


def test_preamble_above_the_first_heading_is_kept(tmp_path):
    """Source, date and licence metadata live there. Dropping it loses provenance."""
    pack = _pack(tmp_path)
    ids = [c["chunk_id"] for c in build_index(pack)["chunks"]]
    assert "13th_amendment#preamble" in ids


def test_document_title_is_not_duplicated_into_the_preamble(tmp_path):
    pack = _pack(tmp_path)
    pre = [c for c in build_index(pack)["chunks"]
           if c["chunk_id"].endswith("#preamble")][0]
    assert pre["doc_title"] == "Thirteenth Amendment"
    assert "# Thirteenth Amendment" not in pre["text"]


def test_duplicate_section_names_do_not_collide(tmp_path):
    """Two sections with the same heading would otherwise shadow each other."""
    doc = DOC + "\n## Mechanism\n\nA second section with the same name.\n"
    pack = _pack(tmp_path, doc)
    ids = [c["chunk_id"] for c in build_index(pack)["chunks"]]
    assert len(ids) == len(set(ids)), "chunk ids collided"
    assert "13th_amendment#mechanism" in ids
    assert "13th_amendment#mechanism_2" in ids


def test_uncited_source_is_reported_not_silently_indexed(tmp_path):
    """An answer must not quote a document the pack cannot attribute."""
    pack = _pack(tmp_path)
    (pack / "sources" / "primary" / "orphan.md").write_text(
        "# Orphan\n\n## Body\n\nNo citation points at this.\n", encoding="utf-8")
    idx = build_index(pack)
    assert "sources/primary/orphan.md" in idx["unmapped_sources"]
    assert all(c["file"] != "sources/primary/orphan.md" for c in idx["chunks"])


def test_summarized_works_are_indexed_via_summary_file(tmp_path):
    """The two citation groups use different keys. Both must be read."""
    pack = _pack(tmp_path)
    (pack / "sources" / "summaries").mkdir()
    (pack / "sources" / "summaries" / "s1.md").write_text(
        "# A Book\n\n## What it establishes\n\nA claim.\n", encoding="utf-8")
    data = json.loads((pack / "citations.json").read_text(encoding="utf-8"))
    data["summarized_works"].append({
        "id": "a_book", "title": "A Book",
        "summary_file": "sources/summaries/s1.md"})
    (pack / "citations.json").write_text(json.dumps(data, indent=2), encoding="utf-8")

    idx = build_index(pack)
    got = [c for c in idx["chunks"] if c["citation_id"] == "a_book"]
    assert got, "summarized work was not indexed"
    assert got[0]["group"] == "summarized_works"
    assert idx["unmapped_sources"] == []


def test_stale_index_is_caught_when_a_source_changes(tmp_path):
    """The source-correct / artifact-stale bug, in the retrieval layer."""
    pack = _pack(tmp_path)
    write_index(pack)
    assert check_index_matches(pack)[0] is True

    src = pack / "sources" / "primary" / "amend13.md"
    src.write_text(DOC + "\n## Added Later\n\nNot in the index.\n", encoding="utf-8")
    ok, msg = check_index_matches(pack)
    assert ok is False
    assert "stale" in msg


def test_stale_index_is_caught_when_the_index_itself_is_edited(tmp_path):
    """Retrieval reads the index, so an edited index is a wrong-source citation."""
    pack = _pack(tmp_path)
    write_index(pack)
    idx = pack / INDEX_NAME
    data = json.loads(idx.read_text(encoding="utf-8"))
    data["chunks"][0]["text"] = "text the document does not contain"
    idx.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    assert check_index_matches(pack)[0] is False


def test_lint_fails_a_pack_with_a_stale_index(tmp_path):
    pack = _pack(tmp_path)
    write_index(pack)
    assert lint_pack(pack) == []

    (pack / "sources" / "primary" / "amend13.md").write_text(
        DOC + "\n## Added\n\nx\n", encoding="utf-8")
    problems = lint_pack(pack)
    assert any("stale" in reason for _, reason in problems)


def test_a_pack_without_an_index_still_lints_clean(tmp_path):
    """Retrieval ships in v1.1. Packs built before it have no index legitimately."""
    pack = _pack(tmp_path)
    assert not (pack / INDEX_NAME).exists()
    assert lint_pack(pack) == []


def test_the_shipping_packs_index_cleanly():
    """Guards against a chunker that is wrong about the real corpus."""
    repo = Path(__file__).parent.parent
    for name in ("Pack_01_History_Sample", "Pack_02_Housing_Sample"):
        pack = repo / "packs" / name
        if not (pack / INDEX_NAME).exists():
            pytest.skip("%s has no index yet" % name)
        ok, msg = check_index_matches(pack)
        assert ok, "%s: %s" % (name, msg)
        idx = build_index(pack)
        assert idx["chunk_count"] > 0
        assert idx["unmapped_sources"] == [], (
            "%s has source files no citation points at: %s"
            % (name, idx["unmapped_sources"]))
