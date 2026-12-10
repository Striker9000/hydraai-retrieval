"""Content-integrity checks that run alongside the cryptographic signature.

WHY THIS IS SEPARATE FROM THE SIGNATURE (2026-09-18)
----------------------------------------------------
A signature answers exactly one question: are these bytes the bytes that were
signed. It cannot tell you whether those bytes were ever worth signing.

The failure that motivated this: a fetch 404s, curl writes the error page body
to disk under the intended filename, and now `07_Berlin_General_Act_1885.pdf`
is an HTML error page. It hashes cleanly. It signs cleanly. It verifies
cleanly. And from that point on it certifies itself as a primary source,
because everything downstream trusts the signature. Three files in exactly that
state reached a manifest on 2026-09-18 and had to be purged by hand.

That is the same shape as the CUDA defect and the "signature field exists"
release-gate check: a mechanism that runs, reports success, and tests nothing.

These checks are therefore NOT folded into the hash. `is_valid` stays strictly
about signature and hash integrity, because that is what the word means to a
buyer looking at a verification result. Content problems surface as their own
finding, and the build gate refuses to ship on them.
"""
import sys
from pathlib import Path

# Magic-byte prefixes by extension. Extend as needed.
_MAGIC = {
    ".pdf": [b"%PDF-"],
    ".png": [b"\x89PNG\r\n\x1a\n"],
    ".jpg": [b"\xff\xd8\xff"],
    ".jpeg": [b"\xff\xd8\xff"],
    ".gif": [b"GIF87a", b"GIF89a"],
    ".zip": [b"PK\x03\x04", b"PK\x05\x06"],
}

# Things that are almost always an error page wearing the wrong extension.
_HTML_MARKERS = (b"<!doctype html", b"<html", b"<head", b"<?xml")

_HEX = set("0123456789abcdef")


def check_file_types(pack_dir: Path):
    """Return [(path, reason)] for files whose bytes contradict their extension.

    Only extensions in _MAGIC are checked. A .md or .txt file has no reliable
    signature, so it is left alone rather than guessed at.
    """
    problems = []
    for path in sorted(pack_dir.rglob("*"), key=lambda p: p.as_posix()):
        if not path.is_file():
            continue
        expected = _MAGIC.get(path.suffix.lower())
        if not expected:
            continue
        try:
            head = path.read_bytes()[:64]
        except OSError as e:
            problems.append((path, "unreadable: %s" % e))
            continue
        if any(head.startswith(sig) for sig in expected):
            continue
        lowered = head.lstrip().lower()
        if any(lowered.startswith(m) for m in _HTML_MARKERS):
            problems.append((path, "HTML content in a %s file (likely a saved error page)"
                             % path.suffix.lower()))
        else:
            problems.append((path, "bytes do not match %s (first 8: %r)"
                             % (path.suffix.lower(), head[:8])))
    return problems


def check_citations(pack_dir: Path):
    """Validate citations.json, including the optional `derived_from` block.

    The standing rule from the content side is that a source we could not
    actually open does not get a record at all. Code cannot verify that someone
    opened a document. What it CAN require is a well-formed sha256, because you
    can only compute one from bytes you actually hold. That is the closest
    enforceable proxy, so a `derived_from` without a real digest is rejected
    rather than accepted as a promise.
    """
    import json

    problems = []
    citations_path = pack_dir / "citations.json"
    if not citations_path.exists():
        return problems

    try:
        data = json.loads(citations_path.read_text(encoding="utf-8"))
    except (ValueError, OSError) as e:
        return [(citations_path, "citations.json unreadable or invalid JSON: %s" % e)]

    # The two groups intentionally use different keys, and it is a rights
    # distinction rather than an inconsistency. A primary source is public
    # domain, so the pack ships its full text under `file`. A summarized work
    # is an in-copyright book, so the pack ships only our own summary under
    # `summary_file` plus a purchase link, and never the book itself. Checking
    # both against `file` would flag the correct design as broken.
    file_key = {"primary_sources": "file", "summarized_works": "summary_file"}

    seen_ids = {}
    for group in ("primary_sources", "summarized_works"):
        key = file_key[group]
        for i, entry in enumerate(data.get(group, []) or []):
            where = "%s[%d]" % (group, i)
            if not isinstance(entry, dict):
                problems.append((citations_path, "%s is not an object" % where))
                continue

            cid = entry.get("id")
            if not cid:
                problems.append((citations_path, "%s has no id" % where))
            elif cid in seen_ids:
                # ids become public identifiers the moment retrieval ships, and
                # a duplicate silently shadows one of the two sources.
                problems.append((citations_path,
                                 "duplicate citation id %r (%s and %s)"
                                 % (cid, seen_ids[cid], where)))
            else:
                seen_ids[cid] = where

            ref = entry.get(key)
            if not ref:
                problems.append((citations_path, "%s (%s) has no %s" % (where, cid, key)))
            elif not (pack_dir / ref).is_file():
                problems.append((citations_path,
                                 "%s (%s) %s points at a missing file: %s"
                                 % (where, cid, key, ref)))

            derived = entry.get("derived_from")
            if derived is None:
                continue  # optional: born-digital sources have no binary behind them
            if not isinstance(derived, dict):
                problems.append((citations_path, "%s (%s) derived_from is not an object"
                                 % (where, cid)))
                continue
            digest = derived.get("sha256")
            if not isinstance(digest, str):
                problems.append((citations_path,
                                 "%s (%s) derived_from has no sha256. A source that was "
                                 "never opened does not get a record." % (where, cid)))
            elif len(digest) != 64 or not set(digest.lower()) <= _HEX:
                problems.append((citations_path,
                                 "%s (%s) derived_from.sha256 is not a sha256 digest: %r"
                                 % (where, cid, digest)))
            size = derived.get("bytes")
            if size is not None and (not isinstance(size, int) or size <= 0):
                problems.append((citations_path,
                                 "%s (%s) derived_from.bytes is not a positive integer: %r"
                                 % (where, cid, size)))
    return problems


def check_index(pack_dir: Path):
    """Fail if retrieval_index.json does not match a fresh build from sources/.

    A stale index is the retrieval-layer version of the source-correct,
    artifact-stale bug that has bitten this project repeatedly. The documents
    say one thing, the index says another, and retrieval reads the index. The
    answer would carry a citation naming a document whose current text does not
    contain what was quoted, which is worse than no citation because it looks
    checked.

    Needs no key, so it runs in dev builds too.
    """
    from build_index import INDEX_NAME, check_index_matches

    if not (pack_dir / INDEX_NAME).exists():
        # Absent is not an error yet. Retrieval ships in v1.1 and packs built
        # before it legitimately have no index.
        return []
    ok, msg = check_index_matches(pack_dir)
    return [] if ok else [(pack_dir / INDEX_NAME, msg)]


def lint_pack(pack_dir: Path):
    """All content checks. Returns [(path, reason)], empty when the pack is clean."""
    return check_file_types(pack_dir) + check_citations(pack_dir) + check_index(pack_dir)


def format_problems(problems, pack_dir: Path) -> str:
    lines = []
    for path, reason in problems:
        try:
            shown = Path(path).relative_to(pack_dir).as_posix()
        except ValueError:
            shown = str(path)
        lines.append("  %s: %s" % (shown, reason))
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# COMMAND LINE ENTRY POINT. Added 2026-10-12.
#
# This module had no `__main__`. Running `python tools/pack_lint.py <pack>`
# did nothing and exited 0, including for a pack directory that does not
# exist. Every command-line "lint passed" from this file was meaningless.
#
# Read the module docstring above. It warns, in its own words, about "a
# mechanism that runs, reports success, and tests nothing." Without an entry
# point this file had become the exact thing it was written to prevent. Same
# defect as the CUDA log, the signature-field release check, and verify_pack.py
# shipping without a `__main__` of its own.
#
# The test that caught it: run it against a path that cannot possibly be valid
# and see whether it complains. If a checker cannot fail, it is not a checker.
# ---------------------------------------------------------------------------

def main(argv):
    # check_index imports build_index, which sits beside this file. Without
    # this, the import fails whenever pack_lint is invoked from anywhere other
    # than the tools/ directory.
    sys.path.insert(0, str(Path(__file__).resolve().parent))

    if len(argv) < 2:
        print("usage: python pack_lint.py <pack_dir> [<pack_dir> ...]")
        return 2

    total = 0
    for raw in argv[1:]:
        pack_dir = Path(raw)
        if not pack_dir.is_dir():
            print("NOT A PACK DIRECTORY: %s" % pack_dir)
            total += 1
            continue

        problems = lint_pack(pack_dir)
        if problems:
            print("FAIL %s  (%d problem%s)"
                  % (pack_dir.name, len(problems),
                     "" if len(problems) == 1 else "s"))
            print(format_problems(problems, pack_dir))
            total += len(problems)
        else:
            print("OK   %s" % pack_dir.name)

    print("")
    if total:
        print("%d problem%s found." % (total, "" if total == 1 else "s"))
        return 1
    print("All packs clean.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
