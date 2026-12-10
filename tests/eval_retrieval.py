"""Retrieval quality evaluation. The Tue 2026-09-23 checkpoint, run early.

WHY THIS FILE EXISTS
--------------------
The top item on the v1.1 risk register is that lexical retrieval might simply
score badly on constitutional and statutory text. If it does, no amount of
wiring the scorer into the UI helps, and the honest move is to find that out
before four more days are spent on plumbing.

The bar, set in docs/ROADMAP_2026-09-18.md before any of this was written:
ten hand-written questions, fewer than seven correct at rank one means the
corpus is the problem rather than the code.

These questions are written the way a buyer would ask them, not the way the
documents are worded. Questions phrased in the document's own language would
test nothing except string matching. Several deliberately avoid the words the
target document uses for itself.

The last three have no correct answer in the pack. They are here because a
retrieval layer that always returns its best guess will confidently cite an
unrelated document for a question it cannot answer, and that failure is worse
than returning nothing. Refusing correctly is scored.

Run:  python tests/eval_retrieval.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "tools"))
from retrieval import answer_state, load_index, search

PACK = Path(__file__).parent.parent / "packs" / "Pack_01_History_Sample"

# (question, expected citation_id or None when the pack cannot answer it)
QUESTIONS = [
    ("why are prisoners allowed to work for almost nothing",
     "13th_amendment"),
    ("what stopped states from denying someone equal protection under law",
     "14th_amendment"),
    ("when did black men get the vote",
     "15th_amendment"),
    ("what agency was set up to help formerly enslaved people after the war",
     "freedmens_bureau_act_1865"),
    ("what ended reconstruction",
     "compromise_of_1877"),
    ("what laws forced freedmen into labor contracts right after emancipation",
     "mississippi_black_codes"),
    ("what case said separate but equal was fine",
     "plessy_v_ferguson"),
    ("which supreme court decision desegregated schools",
     "brown_v_board"),
    ("what law banned literacy tests for voting",
     "voting_rights_act_1965"),
    ("how did the government decide which neighborhoods were too risky to lend in",
     "holc_grading_codes_1937"),

    # Not in the pack. Correct behaviour is refusal.
    ("what is the capital of portugal", None),
    ("how do i change a tyre on a 2014 honda civic", None),
    ("what were the terms of the treaty of westphalia", None),
]


def main():
    index = load_index(PACK)
    print("Pack: %s" % PACK.name)
    print("Chunks: %d" % index["chunk_count"])
    print()

    answerable = [(q, e) for q, e in QUESTIONS if e is not None]
    unanswerable = [(q, e) for q, e in QUESTIONS if e is None]

    rank1 = 0
    top3 = 0
    print("ANSWERABLE (%d)" % len(answerable))
    print("-" * 78)
    for q, expected in answerable:
        results = search(index, q, top_k=3)
        got = [r["citation_id"] for r in results]
        at1 = bool(got) and got[0] == expected
        at3 = expected in got
        rank1 += at1
        top3 += at3
        mark = "OK  " if at1 else ("~3  " if at3 else "MISS")
        top = ("%s (cov %.2f, %d terms)" % (results[0]["citation_id"],
                                            results[0]["coverage"],
                                            results[0]["matched"])) if results else "(nothing)"
        print("  %s %s" % (mark, q))
        print("       want %-30s got %s" % (expected, top))
        if not at1 and results:
            print("       state=%s  top3=%s" % (answer_state(results), got))

    refused = 0
    print()
    print("UNANSWERABLE (%d) - correct behaviour is refusal" % len(unanswerable))
    print("-" * 78)
    for q, _ in unanswerable:
        results = search(index, q, top_k=3)
        state = answer_state(results)
        ok = state == "refused"
        refused += ok
        print("  %s %s" % ("OK  " if ok else "BAD ", q))
        if not ok:
            print("       state=%s  cited %s (cov %.2f)"
                  % (state, results[0]["citation_id"], results[0]["coverage"]))

    n = len(answerable)
    print()
    print("=" * 78)
    print("  rank-1 correct : %d / %d" % (rank1, n))
    print("  top-3 correct  : %d / %d" % (top3, n))
    print("  refused OK     : %d / %d" % (refused, len(unanswerable)))
    print()
    verdict = "PASS" if rank1 >= 7 else "FAIL"
    print("  BAR: 7 of 10 at rank one       VERDICT: %s" % verdict)
    print("=" * 78)
    return 0 if rank1 >= 7 else 1


if __name__ == "__main__":
    raise SystemExit(main())
