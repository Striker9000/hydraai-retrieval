"""The JS port must agree with the Python reference. Block 3's real gate.

WHY THIS TEST IS THE DELIVERABLE
--------------------------------
`ui/retrieval.js` is what runs on the drive. `tools/retrieval.py` is the
reference. A scorer fails quietly: an off-by-one in a threshold, a tokenizer
that splits differently, a tie broken the other way. None of those throw, and
every one of them produces a confident answer with the WRONG citation attached.

That is precisely the failure this product exists to avoid, so the two
implementations are run over the real pack and compared.

ON FLOATING POINT
-----------------
Both sides use IEEE 754 doubles, but `math.log` and `Math.log` are permitted to
differ in the last bit, and summation order changes the result. Both
implementations therefore sort matched terms before summing, and this test
compares weights within a tolerance while requiring the RANKING and the
answer state to match exactly. Ranking is what the user sees; the float is an
implementation detail.
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from retrieval import answer_state, load_index, search  # noqa: E402

PACK = ROOT / "packs" / "Pack_01_History_Sample"
JS = ROOT / "ui" / "retrieval.js"
EPSILON = 1e-9

# Deliberately mixed: phrasings a buyer would use, phrasings lifted from the
# documents, nonsense, empty, punctuation-only, stopwords-only, and a query
# with repeated terms. The edge cases are where two implementations drift.
QUERIES = [
    "why are prisoners allowed to work for almost nothing",
    "what stopped states from denying someone equal protection under law",
    "when did black men get the vote",
    "what agency was set up to help formerly enslaved people after the war",
    "what ended reconstruction",
    "what laws forced freedmen into labor contracts right after emancipation",
    "what case said separate but equal was fine",
    "which supreme court decision desegregated schools",
    "what law banned literacy tests for voting",
    "how did the government decide which neighborhoods were too risky to lend in",
    "involuntary servitude except as a punishment for crime",
    "redlining",
    "HOLC",
    "Plessy",
    "what is the capital of portugal",
    "asdfghjkl qwertyuiop",
    "",
    "   ",
    "the and or but",
    "!!! ??? ...",
    "voting voting voting voting",
    "VOTING RIGHTS ACT",
    "voting-rights, act. 1965!",
]

pytestmark = pytest.mark.skipif(
    shutil.which("node") is None,
    reason="node is not on PATH, cannot run the JS side of the parity check",
)


def _js_results():
    """Run every query through the JS implementation via node."""
    script = """
const path = require('path');
const fs = require('fs');
const R = require(process.argv[2]);
const index = R.prepareIndex(JSON.parse(fs.readFileSync(process.argv[3], 'utf8')));
const queries = JSON.parse(process.argv[4]);
const out = {};
for (const q of queries) {
  const res = R.search(index, q, 5);
  out[q] = {
    state: R.answerState(res),
    results: res.map(r => ({
      chunk_id: r.chunk_id,
      citation_id: r.citation_id,
      matched: r.matched,
      coverage: r.coverage,
      weight: r.weight
    }))
  };
}
process.stdout.write(JSON.stringify(out));
"""
    runner = ROOT / "tests" / "_parity_runner.js"
    runner.write_text(script, encoding="utf-8")
    try:
        proc = subprocess.run(
            ["node", str(runner), str(JS), str(PACK / "retrieval_index.json"),
             json.dumps(QUERIES)],
            capture_output=True, text=True, encoding="utf-8",
        )
        if proc.returncode != 0:
            raise AssertionError("node failed:\n%s" % proc.stderr)
        return json.loads(proc.stdout)
    finally:
        runner.unlink(missing_ok=True)


@pytest.fixture(scope="module")
def both():
    if not (PACK / "retrieval_index.json").exists():
        pytest.skip("pack has no retrieval index yet")
    py_index = load_index(PACK)
    py = {}
    for q in QUERIES:
        res = search(py_index, q, top_k=5)
        py[q] = {
            "state": answer_state(res),
            "results": [{
                "chunk_id": r["chunk_id"],
                "citation_id": r["citation_id"],
                "matched": r["matched"],
                "coverage": r["coverage"],
                "weight": r["weight"],
            } for r in res],
        }
    return py, _js_results()


def test_same_ranking_for_every_query(both):
    """The ordered list of chunk ids must be identical. This is what the user sees."""
    py, js = both
    for q in QUERIES:
        p = [r["chunk_id"] for r in py[q]["results"]]
        j = [r["chunk_id"] for r in js[q]["results"]]
        assert p == j, (
            "ranking diverged for %r\n  python: %s\n  js    : %s" % (q, p, j))


def test_same_answer_state_for_every_query(both):
    """cited / thin / refused decides how the UI renders. Divergence is visible."""
    py, js = both
    for q in QUERIES:
        assert py[q]["state"] == js[q]["state"], (
            "state diverged for %r: python=%s js=%s"
            % (q, py[q]["state"], js[q]["state"]))


def test_same_match_counts(both):
    """matched is an integer. It must agree exactly, no tolerance."""
    py, js = both
    for q in QUERIES:
        p = [r["matched"] for r in py[q]["results"]]
        j = [r["matched"] for r in js[q]["results"]]
        assert p == j, "matched diverged for %r: %s vs %s" % (q, p, j)


def test_weights_agree_within_float_tolerance(both):
    """log and summation may differ in the last bit. Ranking may not."""
    py, js = both
    for q in QUERIES:
        for a, b in zip(py[q]["results"], js[q]["results"]):
            assert abs(a["weight"] - b["weight"]) < EPSILON, (
                "weight diverged for %r on %s: %r vs %r"
                % (q, a["chunk_id"], a["weight"], b["weight"]))
            assert abs(a["coverage"] - b["coverage"]) < EPSILON


def test_empty_and_junk_queries_refuse_on_both_sides(both):
    """The refusal path is the one that protects against a confident wrong answer."""
    py, js = both
    for q in ("", "   ", "the and or but", "!!! ??? ...", "asdfghjkl qwertyuiop"):
        assert py[q]["state"] == "refused", "python did not refuse %r" % q
        assert js[q]["state"] == "refused", "js did not refuse %r" % q


def test_tokenizer_agrees_on_awkward_input():
    """Tokenization is where two implementations drift first."""
    if shutil.which("node") is None:
        pytest.skip("node not available")
    from retrieval import normalize as py_normalize

    cases = [
        "Voting-Rights, Act. 1965!",
        "  MIXED   Case\tWith\nWhitespace  ",
        "don't can't won't",
        "13th_amendment",
        "café naïve",
        "",
        "!!!",
        "ALLCAPS lowercase MiXeD",
    ]
    script = """
const R = require(process.argv[2]);
process.stdout.write(JSON.stringify(
  JSON.parse(process.argv[3]).map(s => R.normalize(s))
));
"""
    runner = ROOT / "tests" / "_tok_runner.js"
    runner.write_text(script, encoding="utf-8")
    try:
        proc = subprocess.run(
            ["node", str(runner), str(JS), json.dumps(cases)],
            capture_output=True, text=True, encoding="utf-8")
        assert proc.returncode == 0, proc.stderr
        js_out = json.loads(proc.stdout)
    finally:
        runner.unlink(missing_ok=True)

    for case, js_terms in zip(cases, js_out):
        assert py_normalize(case) == js_terms, (
            "tokenizer diverged on %r\n  python: %s\n  js    : %s"
            % (case, py_normalize(case), js_terms))


def test_constants_match_across_implementations():
    """A threshold that differs by implementation is a silent behaviour fork."""
    if shutil.which("node") is None:
        pytest.skip("node not available")
    import retrieval as py

    script = """
const R = require(process.argv[2]);
process.stdout.write(JSON.stringify({
  MIN_TERMS_MATCHED: R.MIN_TERMS_MATCHED,
  THIN_COVERAGE: R.THIN_COVERAGE,
  TITLE_BOOST: R.TITLE_BOOST,
  SUMMARY_PENALTY: R.SUMMARY_PENALTY,
  NO_ANSWER: R.NO_ANSWER
}));
"""
    runner = ROOT / "tests" / "_const_runner.js"
    runner.write_text(script, encoding="utf-8")
    try:
        proc = subprocess.run(["node", str(runner), str(JS)],
                              capture_output=True, text=True, encoding="utf-8")
        assert proc.returncode == 0, proc.stderr
        js_const = json.loads(proc.stdout)
    finally:
        runner.unlink(missing_ok=True)

    assert js_const["MIN_TERMS_MATCHED"] == py.MIN_TERMS_MATCHED
    assert js_const["THIN_COVERAGE"] == py.THIN_COVERAGE
    assert js_const["TITLE_BOOST"] == py.TITLE_BOOST
    assert js_const["SUMMARY_PENALTY"] == py.SUMMARY_PENALTY
    assert js_const["NO_ANSWER"] == py.NO_ANSWER


# ---------------------------------------------------------------------------
# Cross-pack merge parity.
#
# This section exists because the cross-pack merge originally lived in chat.js,
# outside the layer this test covers, and that is exactly where a real bug hid:
# idf is computed per pack, so weights are not comparable between packs, and
# "what law banned literacy tests for voting" returned a prompt-injection
# document from the AI Literacy pack as a source. The untested part was the
# part that broke. It now lives in retrieval.py / retrieval.js and is checked.
# ---------------------------------------------------------------------------

# The public sample ships two packs: a history pack and a small housing pack.
# The full product's second pack (AI literacy) is not in this repo, so the two
# checks that are specifically about that pack skip unless it is present. The
# ranking/state parity checks run over whatever packs exist.
PACK2 = ROOT / "packs" / "Pack_02_Housing_Sample"
PACK9 = ROOT / "packs" / "Pack_09_AI_Literacy"


def _cross_packs():
    packs = [("01_History_Sample", PACK)]
    if (PACK2 / "retrieval_index.json").exists():
        packs.append(("02_Housing_Sample", PACK2))
    if (PACK9 / "retrieval_index.json").exists():
        packs.append(("09_AI_Literacy", PACK9))
    return packs


CROSS_QUERIES = [
    "what law banned literacy tests for voting",
    "what ended reconstruction",
    "how can an AI be manipulated by a prompt",
    "what is prompt injection",
    "redlining",
    "what law made it illegal to refuse to sell a house because of race",
    "how did federal mortgage insurance rate neighborhoods",
    "what is the capital of portugal",
    "",
    "the and or but",
]


def _js_cross():
    script = """
const fs = require('fs');
const R = require(process.argv[2]);
const packs = JSON.parse(process.argv[3]).map(p => ({
  name: p.name,
  index: R.prepareIndex(JSON.parse(fs.readFileSync(p.path, 'utf8')))
}));
const out = {};
for (const q of JSON.parse(process.argv[4])) {
  const res = R.searchAll(packs, q, 3);
  out[q] = {
    state: R.answerState(res),
    results: res.map(r => ({ chunk_id: r.chunk_id, citation_id: r.citation_id,
                             pack: r.pack, coverage: r.coverage, weight: r.weight }))
  };
}
process.stdout.write(JSON.stringify(out));
"""
    runner = ROOT / "tests" / "_cross_runner.js"
    runner.write_text(script, encoding="utf-8")
    packs = [{"name": name, "path": str(path / "retrieval_index.json")}
             for name, path in _cross_packs()]
    try:
        proc = subprocess.run(
            ["node", str(runner), str(JS), json.dumps(packs), json.dumps(CROSS_QUERIES)],
            capture_output=True, text=True, encoding="utf-8")
        if proc.returncode != 0:
            raise AssertionError("node failed:\n%s" % proc.stderr)
        return json.loads(proc.stdout)
    finally:
        runner.unlink(missing_ok=True)


@pytest.fixture(scope="module")
def both_cross():
    from retrieval import search_all
    packs = _cross_packs()
    if len(packs) < 2:
        pytest.skip("cross-pack parity needs at least two indexed packs")
    indexes = [(name, load_index(path)) for name, path in packs]
    py = {}
    for q in CROSS_QUERIES:
        res = search_all(indexes, q, top_k=3)
        py[q] = {
            "state": answer_state(res),
            "results": [{"chunk_id": r["chunk_id"], "citation_id": r["citation_id"],
                         "pack": r["pack"], "coverage": r["coverage"],
                         "weight": r["weight"]} for r in res],
        }
    return py, _js_cross()


needs_ai_pack = pytest.mark.skipif(
    not (PACK9 / "retrieval_index.json").exists(),
    reason="the AI Literacy pack is part of the private product, not this sample",
)


def test_cross_pack_ranking_matches(both_cross):
    py, js = both_cross
    for q in CROSS_QUERIES:
        p = [(r["pack"], r["chunk_id"]) for r in py[q]["results"]]
        j = [(r["pack"], r["chunk_id"]) for r in js[q]["results"]]
        assert p == j, "cross-pack ranking diverged for %r\n  py: %s\n  js: %s" % (q, p, j)


def test_cross_pack_state_matches(both_cross):
    py, js = both_cross
    for q in CROSS_QUERIES:
        assert py[q]["state"] == js[q]["state"], q


@needs_ai_pack
def test_weak_cross_pack_results_are_dropped_when_the_best_is_confident(both_cross):
    """The bug this whole section exists for.

    Before the fix, the voting question pulled a prompt-injection document out
    of the AI Literacy pack on two matched terms, because "law" and "literacy"
    are rare THERE. A source list is an assertion that these documents bear on
    the question. Padding it with noise makes that assertion false.
    """
    py, _ = both_cross
    q = "what law banned literacy tests for voting"
    packs = {r["pack"] for r in py[q]["results"]}
    assert "09_AI_Literacy" not in packs, (
        "an AI Literacy document was cited for a voting rights question: %s"
        % [(r["pack"], r["citation_id"]) for r in py[q]["results"]])
    assert py[q]["results"][0]["citation_id"] == "voting_rights_act_1965"


@needs_ai_pack
def test_an_ai_question_still_reaches_the_ai_pack(both_cross):
    """Guard against over-correcting: cross-pack retrieval must still work."""
    py, _ = both_cross
    for q in ("how can an AI be manipulated by a prompt", "what is prompt injection"):
        packs = {r["pack"] for r in py[q]["results"]}
        assert "09_AI_Literacy" in packs, "AI question did not reach the AI pack: %s" % q


def test_a_housing_question_reaches_the_housing_pack(both_cross):
    """Same guard as the AI-pack check above, for the pack that ships here.

    A question that only the second pack can answer has to survive the merge.
    If the coverage-first ordering or the thin-result filter were wrong, the
    bigger history pack could crowd it out.
    """
    py, _ = both_cross
    if "02_Housing_Sample" not in {n for n, _ in _cross_packs()}:
        pytest.skip("housing sample pack not indexed")
    q = "what law made it illegal to refuse to sell a house because of race"
    assert py[q]["results"], "housing question returned nothing"
    assert py[q]["results"][0]["citation_id"] == "fair_housing_act_1968", (
        [(r["pack"], r["citation_id"]) for r in py[q]["results"]])
