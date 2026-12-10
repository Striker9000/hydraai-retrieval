"""Lexical retrieval over a pack's chunk index. The reference implementation.

Block 3 of v1.1. This is the Python side of a deliberate two-implementation
design: this file is the oracle, `ui/retrieval.js` is the port that actually
runs on the drive, and a parity test asserts they agree on every query.

WHY TWO IMPLEMENTATIONS
-----------------------
The browser needs JS. But a scorer is easy to get subtly wrong in a way no
human notices: an off-by-one in a threshold, a different tokenizer, a tie
broken differently. Those produce plausible answers with the wrong citation
attached, which is the failure mode this whole project is built to avoid.

Keeping a Python reference means the JS can be checked against something rather
than against intuition. When they disagree, one of them is wrong and the test
says so.

LINEAGE
-------
The algorithm descends from `hydra/knowledge_pack.py` in the CSC318 build,
which works and shipped. That version scored a query against short stored
QUESTIONS. This one scores against document SECTIONS, which are one to two
orders of magnitude longer, and that difference required two changes:

1. Distinct terms, not raw count. The original did
   `sum(1 for word in query_words if word in question_words)` over a LIST of
   query words, so repeating a word in the query scored it twice. Harmless
   against a short question, meaningless against a long section.

2. Coverage, not just a hit count. A raw count rewards length: a 700-word
   section contains more words than a 10-word one, so it wins on volume rather
   than relevance. Coverage asks what fraction of the QUERY was found, which
   does not move when the chunk gets longer.

NO EMBEDDINGS, DELIBERATELY. The drive has no embedding model, retrieval must
run instantly on a CPU with the 4.5 GB model already resident, and a lexical
scorer is auditable: you can see exactly why a chunk matched.
"""
import json
import math
import re
from pathlib import Path

# Threshold inherited from the CSC318 build, where it was MIN_KEYWORD_OVERLAP.
# Below this we refuse rather than guess.
MIN_TERMS_MATCHED = 2

# Below this fraction of the query found, treat a match as thin. The UI shows
# thin matches differently instead of presenting them as a confident answer.
THIN_COVERAGE = 0.5

NO_ANSWER = "I don't have that in my pack yet."

# A query term found in the document title or the section heading counts for
# more than the same term buried in the body. Measured, not guessed: without
# it, "what law banned literacy tests for voting" produced a THREE-WAY tie at
# identical idf weight between a Voting Rights Act section and a 15th Amendment
# section that discusses literacy tests as the thing used to evade it. Both
# genuinely contain the terms. Only one is titled for the question. The tie was
# then broken alphabetically, which is arbitrary and put the wrong one first.
TITLE_BOOST = 2.0

# A summarized work is OUR prose about someone else's in-copyright book. A
# primary source is the record itself. Two reasons this is discounted rather
# than merely tie-broken:
#
# 1. The product's promise is the primary record. An answer sourced to our own
#    summary when the statute is sitting in the same pack is a worse answer.
# 2. A rights review flagged summarized_works as the single largest legal exposure in
#    the product. Leaning on them in answers increases exposure for material
#    that is, by design, weaker evidence.
#
# Measured effect: without it, "which supreme court decision desegregated
# schools" returned three chunks of one book summary and never reached Brown.
SUMMARY_PENALTY = 0.6

# Words that match everything and therefore mean nothing. Kept deliberately
# small: an aggressive list would strip terms that carry meaning in this corpus
# ("act", "state", "right", "free" all matter here).
STOPWORDS = frozenset("""
a an and are as at be been but by can did do does for from had has have how
i if in into is it its of on or that the their them then there these they
this to was were what when where which who why will with would you your
""".split())

_WORD = re.compile(r"[a-z0-9]+")


def normalize(text):
    """Lowercase, split on non-alphanumerics, drop stopwords.

    Returns [] for None or empty input. Punctuation is a separator rather than
    part of a word, so "slavery," and "slavery" are the same term.
    """
    if not text:
        return []
    return [w for w in _WORD.findall(text.lower()) if w not in STOPWORDS]


def score_chunk(query_terms, chunk_terms, title_terms, idf, group="primary_sources"):
    """Return (matched, coverage, weight) for one chunk.

    matched  = how many DISTINCT query terms appear in the chunk
    coverage = matched / number of distinct query terms. Used for the
               cited/thin threshold, not for ranking.
    weight   = sum of the idf of the matched terms. This is the ranking signal.

    WHY IDF, MEASURED RATHER THAN ASSUMED
    -------------------------------------
    The first version ranked on coverage alone and scored 5 of 10 at rank one
    against the acceptance bar of 7. The diagnosis was that every term weighed
    the same, while term frequency in this corpus is wildly uneven:

        literacy         6 / 158 chunks
        tests            5 / 158
        law             48 / 158
        black           58 / 158

    So "what law banned literacy tests for voting" matched a chunk on
    law + voting and beat the Voting Rights Act, which matched on
    literacy + tests. Two matches either way, and the coarse signal could not
    tell that two of them were nearly unique to the right answer.

    Rare terms carry the question. idf says so arithmetically.
    """
    if not query_terms:
        return 0, 0.0, 0.0
    q = set(query_terms)
    hits = q & chunk_terms
    title_hits = q & title_terms
    weight = 0.0
    for t in sorted(hits):  # sorted so the float sum is order-stable
        w = idf.get(t, 0.0)
        weight += w * TITLE_BOOST if t in title_hits else w
    if group == "summarized_works":
        weight *= SUMMARY_PENALTY
    return len(hits), len(hits) / len(q), weight


def load_index(pack_dir):
    """Load a pack's retrieval index and pre-tokenize every chunk.

    Tokenizing once at load rather than per query keeps query cost proportional
    to the number of chunks instead of to the size of the corpus.
    """
    path = Path(pack_dir) / "retrieval_index.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    for c in data["chunks"]:
        title_blob = (c.get("section") or "") + " " + c["doc_title"]
        c["_title_terms"] = set(normalize(title_blob))
        c["_terms"] = set(normalize(c["text"])) | c["_title_terms"]
    data["_idf"] = build_idf(data["chunks"])
    return data


def build_idf(chunks):
    """Inverse document frequency per term, over the chunks of one pack.

    log(N / df). A term in every chunk scores 0 and contributes nothing; a term
    in one chunk scores log(N) and dominates. Computed from the pack itself, so
    it adapts to the corpus rather than to a hardcoded assumption about English.

    Deterministic: depends only on the chunk set, not on iteration order.
    """
    df = {}
    for c in chunks:
        for t in c["_terms"]:
            df[t] = df.get(t, 0) + 1
    n = len(chunks)
    return {t: math.log(n / d) for t, d in df.items()}


def search(index, query, top_k=5):
    """Rank chunks against a query. Returns a list of result dicts, best first.

    Ties break on chunk_id so the ranking is deterministic. Without that, two
    equally scoring chunks would swap places between runs and the same question
    would cite different documents on different days.
    """
    q = set(normalize(query))
    idf = index["_idf"]
    results = []
    for c in index["chunks"]:
        matched, coverage, weight = score_chunk(
            q, c["_terms"], c["_title_terms"], idf,
            c.get("group", "primary_sources"))
        if matched >= MIN_TERMS_MATCHED:
            results.append({
                "chunk_id": c["chunk_id"],
                "citation_id": c["citation_id"],
                "doc_title": c["doc_title"],
                "section": c["section"],
                "file": c["file"],
                "group": c.get("group", "primary_sources"),
                "text": c["text"],
                "matched": matched,
                "coverage": coverage,
                "weight": weight,
            })
    # Ranking: idf weight first. Then, on a tie, prefer a primary source over a
    # summarized work, because the product's promise is the primary record and
    # a summary is our own prose about someone else's book. Then chunk_id, so
    # the order is fully determined and the same question cites the same
    # document on every run and on both implementations.
    results.sort(key=lambda r: (-r["weight"],
                                0 if r["group"] == "primary_sources" else 1,
                                r["chunk_id"]))

    # One result per DOCUMENT, keeping its best-scoring section. Three sections
    # of the same book are three restatements of one source, and showing them
    # as three results makes a single document look like corroboration. The
    # user is choosing what to read next, so distinct documents is the useful
    # unit.
    seen = set()
    deduped = []
    for r in results:
        if r["citation_id"] in seen:
            continue
        seen.add(r["citation_id"])
        deduped.append(r)
        if len(deduped) >= top_k:
            break
    return deduped


def search_all(indexes, query, top_k=3):
    """Search several packs and merge. `indexes` is [(name, index), ...].

    WHY THIS IS NOT search() RUN TWICE AND CONCATENATED
    ---------------------------------------------------
    idf is computed PER PACK, so a weight from one pack is not comparable to a
    weight from another. Measured on the real packs:

        "law"  idf in Pack_01_History_Core = 1.19   (common there)
        "law"  idf in Pack_09_AI_Literacy  = 3.81   (rare there)

    The same word is worth three times as much in the smaller pack. Ranking a
    merged list on raw weight therefore rewards a chunk for living in a pack
    where the query's words happen to be unusual, which has nothing to do with
    whether it answers the question.

    Observed before this fix: "what law banned literacy tests for voting"
    returned a prompt-injection document from the AI Literacy pack as its third
    source, on two matched terms, because "law" and "literacy" are rare there.

    So the merge ranks on COVERAGE first, which is matched terms over query
    terms and therefore pack-independent. Weight breaks ties inside a coverage
    band, where the idf scale is at least consistent.

    Weak cross-pack results are dropped when the best result is confident.
    Padding a good answer with a barely-related passage from another pack gives
    the model extra material to blend in, and a blended answer with a source
    list attached is the manufactured provenance Phase 0 removed.
    """
    merged = []
    for name, index in indexes:
        for r in search(index, query, top_k=top_k):
            r = dict(r)
            r["pack"] = name
            merged.append(r)

    merged.sort(key=lambda r: (-r["coverage"],
                               -r["weight"],
                               0 if r["group"] == "primary_sources" else 1,
                               r["chunk_id"]))

    if merged and merged[0]["coverage"] >= THIN_COVERAGE:
        merged = [r for r in merged if r["coverage"] >= THIN_COVERAGE]

    seen = set()
    out = []
    for r in merged:
        if r["citation_id"] in seen:
            continue
        seen.add(r["citation_id"])
        out.append(r)
        if len(out) >= top_k:
            break
    return out


def answer_state(results):
    """Classify a result set into the three states the UI renders.

    cited   a confident match, shown with its source
    thin    something matched but weakly, shown with a caveat
    refused nothing cleared the floor, shown as a refusal

    The third state is the one that matters. A retrieval layer with no refusal
    always returns its best guess, and its best guess for an unanswerable
    question is a confident citation of an unrelated document.
    """
    if not results:
        return "refused"
    return "cited" if results[0]["coverage"] >= THIN_COVERAGE else "thin"
