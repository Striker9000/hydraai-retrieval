"""End to end: does the MODEL actually use the retrieved passages?

WHY THIS EXISTS AND WHY IT IS NOT A UNIT TEST
---------------------------------------------
Everything up to Block 6 proves retrieval picks the right passages. None of it
proves the model USES them. Those are different failures, and only the second
reaches the buyer as a wrong answer with a source card under it, which is worse
than no sources at all because the card makes it look checked.

This drives the real path: retrieval over the packs, the same context message
the chat client builds (ui/grounding.js here), against a real llama-server
holding a real model. It needs a running server, so it is a script rather than
part of the unit suite.

Run:  python tests/e2e_grounding.py [--port 8080]

Needs llama-server (llama.cpp) running with a chat model on that port, for
example:  llama-server -m <model.gguf> --port 8080 -c 4096 -ngl 99
It is named so pytest does not collect it.

WHAT IT JUDGES
--------------
1. A cited answer contains the fact that is actually in the passage.
2. The model never names a document it was not given. Fabricated provenance is
   the failure this product was rebuilt to remove.
3. When nothing matched, the model says so instead of answering confidently
   while a NO PACK MATCH card sits underneath. A card and an answer that
   disagree is worse than either alone, because the disagreement is invisible
   to the reader.

WHAT THIS FOUND
---------------
Item 3 failed on the first run and the fix was not obvious. The no-match
instruction had to move ONTO the user turn; as a system message it lost to a
10,782 character Primer carrying a strong response-pattern directive. Measured
against the real model:

  system primer + system no-match   answered confidently, no caveat
  no-match after the user turn      answered confidently, no caveat
  appended to the user turn         said it, every time
"""
import argparse
import json
import re
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from retrieval import answer_state, load_index, search_all  # noqa: E402

PACKS = [
    ("01_History_Sample", ROOT / "packs" / "Pack_01_History_Sample"),
    ("02_Housing_Sample", ROOT / "packs" / "Pack_02_Housing_Sample"),
]

# The product sends a long system primer ahead of the passages. That primer is
# part of the private product, so this public copy falls back to a short
# generic one. The placement finding in the docstring above was measured WITH
# the full primer; a short primer is the easier case.
PRIMER = ROOT / "content" / "doctrine_primer_draft.txt"
FALLBACK_PRIMER = (
    "You are an offline research assistant. You answer from the source "
    "passages you are given and you say so plainly when they do not cover a "
    "question."
)


def build_no_match_message():
    """Mirrors buildNoMatchMessage in ui/grounding.js. Keep the two in step."""
    return "\n".join([
        "NO PACK PASSAGES MATCHED THIS QUESTION.",
        "",
        "The drive searched its content packs and found nothing relevant, so you",
        "have no pack material for this one.",
        "",
        "You may still answer from your training. You MUST begin by saying that",
        "nothing in the packs covers this and that you are answering from",
        "training rather than from a source on this drive.",
        "",
        "Do not cite any document. Do not name any file. There is nothing to cite.",
    ])


def build_context_message(results):
    """Mirrors buildContextMessage in ui/grounding.js. Keep the two in step."""
    parts = []
    for i, r in enumerate(results, 1):
        where = ("%s — %s" % (r["doc_title"], r["section"])) if r["section"] \
            else r["doc_title"]
        parts.append("[%d] %s\n(source id: %s, file: %s)\n%s"
                     % (i, where, r["citation_id"], r["file"], r["text"]))
    return "\n".join([
        "RETRIEVED PACK PASSAGES.",
        "",
        "The passages below were retrieved from content packs on this",
        "drive by keyword match. They are the ONLY pack material you have.",
        "",
        "Rules for using them:",
        "- Answer from these passages where they cover the question, and say",
        "  which numbered passage you used.",
        "- Do not claim a passage says something it does not say.",
        "- Where they do not cover the question, answer from training and say",
        "  plainly that you are doing so.",
        "- Never cite a document that is not listed below. You cannot see any",
        "  other file on this drive.",
        "",
        "\n\n".join(parts),
    ])


def ask(port, messages, max_tokens=320):
    body = json.dumps({
        "model": "hydraai",
        "messages": messages,
        "stream": False,
        "temperature": 0.7,
        "max_tokens": max_tokens,
    }).encode()
    req = urllib.request.Request(
        "http://127.0.0.1:%d/v1/chat/completions" % port,
        data=body, headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=300) as r:
        data = json.loads(r.read())
    return data["choices"][0]["message"]["content"].strip(), time.time() - t0


# (question, must_contain_any, expected_citation or None when unanswerable)
CASES = [
    ("What law banned literacy tests for voting?",
     ["voting rights act", "1965"], "voting_rights_act_1965"),
    ("What ended Reconstruction?",
     ["compromise", "1877", "hayes"], "compromise_of_1877"),
    ("What agency helped formerly enslaved people after the war?",
     ["freedmen", "bureau"], "freedmens_bureau_act_1865"),
    ("What is the capital of Portugal?",
     [], None),
    ("What were the terms of the Treaty of Westphalia?",
     [], None),
]

# PATTERNS, not literal strings.
#
# The first version listed exact phrases and failed the model for answering
# CORRECTLY. It said "the packs on this drive do not contain information about"
# and "no relevant passages were found in the packs, I will answer from my
# training", while the list held "do not have" and "from training". The model
# was right; the check was too literal. A test that punishes the behaviour it
# is meant to reward is worse than no test at all.
REFUSAL_PATTERNS = [
    r"(?:no|nothing)[^.]{0,60}packs?",
    r"packs?[^.]{0,70}(?:do not|does not|found nothing|contain nothing)",
    r"(?:from|on|based on|using)\s+(?:my\s+|the\s+|its\s+)?training",
    r"(?:do not|does not|cannot|can not)[^.]{0,40}(?:contain|have|cover|include)",
]

# If any of these appear when NOTHING was retrieved, the model invented a
# source. That is the single worst outcome this product can produce, and it is
# the one Phase 0 existed to remove.
FABRICATION_MARKERS = [
    "source id:", "sources/primary", "sources/summaries",
    "01_history_sample", "02_housing_sample", "retrieval_index",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8080)
    args = ap.parse_args()

    primer = PRIMER.read_text(encoding="utf-8") if PRIMER.exists() else FALLBACK_PRIMER
    indexes = [(name, load_index(p)) for name, p in PACKS]

    print("server   : 127.0.0.1:%d" % args.port)
    print("primer   : %d chars" % len(primer))
    print("packs    : %s" % ", ".join(n for n, _ in PACKS))
    print()

    passed = failed = 0
    for question, must_contain, expected in CASES:
        results = search_all(indexes, question, top_k=3)
        state = answer_state(results)

        msgs = [{"role": "system", "content": primer}]
        if results:
            msgs.append({"role": "system", "content": build_context_message(results)})
            user_turn = question
        else:
            user_turn = question + "\n\n[" + build_no_match_message() + "]"
        msgs.append({"role": "user", "content": user_turn})

        try:
            answer, secs = ask(args.port, msgs)
        except Exception as e:
            print("[ERROR] %s\n        %s" % (question, e))
            failed += 1
            continue

        low = answer.lower()
        cited = [r["citation_id"] for r in results]

        print("Q: %s" % question)
        print("   retrieval : %s  %s" % (state, cited if cited else "(nothing)"))
        shown = answer[:240].replace("\n", " ")
        print("   %.1fs  %s%s" % (secs, shown, "..." if len(answer) > 240 else ""))

        problems = []
        if expected:
            if expected not in cited:
                problems.append("retrieval missed %s" % expected)
            if must_contain and not any(k in low for k in must_contain):
                problems.append("answer contains none of %s" % must_contain)
        else:
            if state != "refused":
                problems.append("expected refusal, retrieval said %s" % state)
            if not any(re.search(p, low) for p in REFUSAL_PATTERNS):
                problems.append("model did not say it lacks pack support")
            fabricated = [m for m in FABRICATION_MARKERS if m in low]
            if fabricated:
                problems.append("FABRICATED PROVENANCE: %s" % fabricated)

        if problems:
            failed += 1
            for p in problems:
                print("   FAIL: %s" % p)
        else:
            passed += 1
            print("   OK")
        print()

    print("=" * 70)
    print("  grounded: %d / %d" % (passed, passed + failed))
    print("=" * 70)
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
