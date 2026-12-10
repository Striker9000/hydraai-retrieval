"""Build the retrieval index for a content pack.

WHAT THIS IS
------------
Block 2 of the v1.1 plan. Splits each markdown source in a pack into sections,
keys every section to a citation id from citations.json, and writes
`retrieval_index.json` at the pack root.

The index is what retrieval actually reads. Chunks carry the citation id so an
answer can say which document it came from, and the section heading so it can
say where in that document.

WHY THE OUTPUT IS BYTE-DETERMINISTIC, AND WHY THAT IS NOT OPTIONAL
------------------------------------------------------------------
`retrieval_index.json` sits at the pack root, so as of 2026-09-18 it is INSIDE
the signed content hash (in the full product the pack signer, which is not in
this repo, hashes the whole pack and excludes only manifest.json).

That means any nondeterminism in this file changes the pack hash. A "generated"
timestamp, an unsorted dict, a set iterated in hash order: each one makes a
rebuild produce a different digest from identical inputs, which invalidates a
signature that should still be valid and forces a pointless re-sign every time
anyone runs the build.

So: no timestamps, no run ids, sorted keys everywhere, and chunks emitted in a
sorted, stable order. Rebuilding an unchanged pack must produce a byte-identical
index. There is a test for exactly that.

WHY SECTIONS RATHER THAN FIXED-SIZE WINDOWS
-------------------------------------------
These documents are authored with level-2 headings that already mark coherent
units: "Verbatim text", "Mechanism", "Why this matters as system design". A
fixed-size window would cut the verbatim text of a constitutional amendment in
half and produce a citation pointing at a fragment. Section boundaries give a
chunk a name, which is what makes "13th Amendment, Mechanism" sayable in an
answer.

Preamble text above the first heading is kept as its own chunk, because that is
where the source, date and licence metadata live.

Usage:  python build_index.py <pack_dir> [--check]
        --check exits 1 if the index on disk differs from a fresh build,
        without writing anything. Use it in CI and in the build.
"""
import json
import re
import sys
from pathlib import Path

INDEX_NAME = "retrieval_index.json"
SCHEMA_VERSION = "1.0"

# Level-2 headings are the chunk boundary. Level 1 is the document title and is
# carried onto every chunk as context rather than becoming a chunk of its own.
_H1 = re.compile(r"^#\s+(.+?)\s*$", re.MULTILINE)
_H2_SPLIT = re.compile(r"^##\s+(.+?)\s*$", re.MULTILINE)


def _slug(text: str) -> str:
    """Stable, lowercase, url-safe fragment id for a section heading."""
    s = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return s or "section"


def _citation_map(pack_dir: Path) -> dict:
    """Map a pack-relative source path to its citation entry.

    Both citation groups are indexed. `primary_sources` uses `file` and ships
    full text; `summarized_works` uses `summary_file` and ships only our own
    summary. The keys differ deliberately, as a rights distinction, so both are
    read rather than assuming one shape.
    """
    citations_path = pack_dir / "citations.json"
    if not citations_path.exists():
        return {}
    data = json.loads(citations_path.read_text(encoding="utf-8"))
    out = {}
    for group, key in (("primary_sources", "file"), ("summarized_works", "summary_file")):
        for entry in data.get(group, []) or []:
            ref = entry.get(key)
            if ref:
                out[ref] = {
                    "citation_id": entry.get("id"),
                    "title": entry.get("title"),
                    "group": group,
                }
    return out


def _split_sections(text: str):
    """Yield (heading, body) pairs. Preamble comes back as heading None."""
    matches = list(_H2_SPLIT.finditer(text))
    if not matches:
        yield None, text.strip()
        return

    preamble = text[: matches[0].start()].strip()
    if preamble:
        yield None, preamble

    for i, m in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[m.end():end].strip()
        yield m.group(1).strip(), body


def build_index(pack_dir: Path) -> dict:
    """Build the index structure for a pack. Pure: writes nothing."""
    citations = _citation_map(pack_dir)
    sources = pack_dir / "sources"

    chunks = []
    unmapped = []

    md_files = sorted(
        (p for p in sources.rglob("*.md") if p.is_file()),
        key=lambda p: p.relative_to(pack_dir).as_posix(),
    )

    for path in md_files:
        rel = path.relative_to(pack_dir).as_posix()
        text = path.read_text(encoding="utf-8")

        cite = citations.get(rel)
        if cite is None:
            # A source file no citation points at. Recorded rather than dropped:
            # silently indexing an uncited document would let an answer quote
            # something the pack cannot attribute.
            unmapped.append(rel)
            continue

        h1 = _H1.search(text)
        doc_title = h1.group(1).strip() if h1 else (cite.get("title") or rel)

        # Strip the H1 line so the title is not duplicated inside the preamble.
        if h1:
            text = text[: h1.start()] + text[h1.end():]

        seen_slugs = {}
        for heading, body in _split_sections(text):
            if not body:
                continue
            base = _slug(heading) if heading else "preamble"
            # Two identically named sections in one document would otherwise
            # collide into one chunk id and shadow each other.
            n = seen_slugs.get(base, 0)
            seen_slugs[base] = n + 1
            frag = base if n == 0 else "%s_%d" % (base, n + 1)

            chunks.append({
                "chunk_id": "%s#%s" % (cite["citation_id"], frag),
                "citation_id": cite["citation_id"],
                "doc_title": doc_title,
                "section": heading,
                "file": rel,
                "group": cite["group"],
                "text": body,
            })

    chunks.sort(key=lambda c: c["chunk_id"])

    return {
        "schema_version": SCHEMA_VERSION,
        "chunk_count": len(chunks),
        "unmapped_sources": sorted(unmapped),
        "chunks": chunks,
    }


def serialize(index: dict) -> str:
    """One canonical serialization, so the bytes are reproducible."""
    return json.dumps(index, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def write_index(pack_dir: Path) -> Path:
    out = pack_dir / INDEX_NAME
    out.write_text(serialize(build_index(pack_dir)), encoding="utf-8")
    return out


def check_index_matches(pack_dir: Path):
    """Return (ok, message). True when the on-disk index matches a fresh build."""
    out = pack_dir / INDEX_NAME
    if not out.exists():
        return False, "%s missing. Run build_index.py to create it." % INDEX_NAME
    fresh = serialize(build_index(pack_dir))
    current = out.read_text(encoding="utf-8")
    if fresh == current:
        return True, "index matches sources"
    return False, (
        "%s is stale. It does not match a fresh build from sources/, so the "
        "index and the documents disagree about what the pack contains. "
        "Rebuild it, then re-sign." % INDEX_NAME
    )


if __name__ == "__main__":
    args = [a for a in sys.argv[1:]]
    check_only = "--check" in args
    args = [a for a in args if not a.startswith("--")]
    if len(args) != 1:
        print("usage: python build_index.py <pack_dir> [--check]")
        raise SystemExit(2)

    pack = Path(args[0])

    if check_only:
        ok, msg = check_index_matches(pack)
        print("%s: %s" % (pack.name, msg))
        raise SystemExit(0 if ok else 1)

    idx = build_index(pack)
    path = write_index(pack)
    print("%s: %d chunks -> %s" % (pack.name, idx["chunk_count"], path.name))
    if idx["unmapped_sources"]:
        print("  WARNING: %d source file(s) no citation points at:" % len(idx["unmapped_sources"]))
        for rel in idx["unmapped_sources"]:
            print("    %s" % rel)
        print("  These are NOT indexed. An answer cannot cite what the pack cannot attribute.")
