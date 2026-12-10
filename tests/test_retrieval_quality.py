"""Retrieval quality, locked in as a regression test.

The acceptance bar was set in docs/ROADMAP_2026-09-18.md BEFORE any of this
code existed: ten hand-written questions, at least seven correct at rank one,
or the corpus rather than the code is the problem.

It is a test rather than only a script because scoring changes are easy to make
and their effect on ranking is not visible by reading the diff. The first
version of the scorer scored 5 of 10 and looked perfectly reasonable.

ON OVERFITTING, STATED PLAINLY
------------------------------
These ten questions were written by the same author who then tuned the scorer
until they passed. That is overfitting risk and pretending otherwise would be
dishonest.

Two things limit it. The changes made in response were structural rather than
question-specific: idf weighting, a title boost, a summarized-works discount
and per-document deduplication are all standard lexical-retrieval machinery
that would be defensible without this test existing. No rule was added that
keys on a particular question or document.

The real check is a set of questions written by someone else against the same
pack. Until that exists, treat 7/10 as a floor that stops regression rather
than as evidence the scorer is good.
"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tests"))

from retrieval import answer_state, load_index, search  # noqa: E402

PACK = ROOT / "packs" / "Pack_01_History_Sample"


@pytest.fixture(scope="module")
def index():
    if not (PACK / "retrieval_index.json").exists():
        pytest.skip("pack has no retrieval index yet")
    return load_index(PACK)


def _questions():
    from eval_retrieval import QUESTIONS
    return QUESTIONS


def test_rank_one_accuracy_meets_the_bar(index):
    answerable = [(q, e) for q, e in _questions() if e is not None]
    hits = 0
    misses = []
    for q, expected in answerable:
        results = search(index, q, top_k=1)
        if results and results[0]["citation_id"] == expected:
            hits += 1
        else:
            got = results[0]["citation_id"] if results else "(nothing)"
            misses.append("%s -> wanted %s, got %s" % (q, expected, got))

    assert hits >= 7, (
        "retrieval quality regressed: %d/%d at rank one, bar is 7.\n  %s"
        % (hits, len(answerable), "\n  ".join(misses)))


def test_unanswerable_questions_are_refused(index):
    """The failure that matters most.

    Retrieval with no refusal returns its best guess for everything, and its
    best guess for a question the pack cannot answer is a confident citation of
    an unrelated document. A wrong answer with a source attached is worse than
    no answer, because the source makes it look checked.
    """
    unanswerable = [q for q, e in _questions() if e is None]
    bad = []
    for q in unanswerable:
        results = search(index, q, top_k=3)
        if answer_state(results) != "refused":
            bad.append("%s -> %s (%s)"
                       % (q, answer_state(results), results[0]["citation_id"]))
    assert not bad, "answered questions the pack cannot answer:\n  " + "\n  ".join(bad)


def test_results_are_one_per_document(index):
    """Three sections of one book are not three sources."""
    for q, _ in _questions():
        results = search(index, q, top_k=5)
        ids = [r["citation_id"] for r in results]
        assert len(ids) == len(set(ids)), (
            "duplicate documents in results for %r: %s" % (q, ids))


def test_ranking_is_deterministic(index):
    """The same question must cite the same document on every run."""
    for q, _ in _questions():
        first = [r["chunk_id"] for r in search(index, q, top_k=5)]
        for _ in range(3):
            assert [r["chunk_id"] for r in search(index, q, top_k=5)] == first


def test_every_result_carries_a_resolvable_citation(index):
    """An answer must never cite something the pack cannot show the user."""
    import json
    cites = json.loads((PACK / "citations.json").read_text(encoding="utf-8"))
    known = set()
    for group in ("primary_sources", "summarized_works"):
        for e in cites.get(group, []) or []:
            known.add(e["id"])

    for q, _ in _questions():
        for r in search(index, q, top_k=5):
            assert r["citation_id"] in known, (
                "result for %r cites unknown id %r" % (q, r["citation_id"]))
            assert (PACK / r["file"]).is_file(), (
                "result for %r cites missing file %r" % (q, r["file"]))
