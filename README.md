# hydraai-retrieval

The retrieval layer from **HydraAI**, an offline AI that lives on a USB stick. You plug it in, it runs Llama 3.1 8B locally through llama.cpp, and it answers questions from a set of curated source documents. No internet, no account, nothing leaves the machine.

This repo is the retrieval piece, pulled out so it runs on its own: the code that finds the right passages, hands them to the model, and puts the source under every answer. The rest of the product is private (more on that at the bottom).

Portfolio: https://tmaiconsultant.lovable.app/boards

![A sourced answer in the HydraAI chat UI](docs/screenshots/03_chat_sourced_answer.png)

## Why I built it

I kept watching sources disappear. Pages get pulled off government sites, curricula get rewritten, and the AI tools everybody uses now will make up a date, a court case or a name without blinking. For Black American history and law especially, I wanted something a regular person could hold in their hand. Something that wouldn't change under them, wouldn't need the internet, and wouldn't guess.

Offline was the point. A website depends on a server, an account and a connection. A drive in a drawer doesn't, so what's on it is still there next year exactly as it shipped.

## How it got here

**April 2026, taking one apart.** I bought an offline-AI USB stick and reverse-engineered it to see what was actually on it. It was a chassis: llama.cpp, a Llama 3.1 8B model and a launcher. No library, no retrieval, nothing keeping the model honest. So I kept the open-source parts, threw out the vendor's launcher, and built my own: the launcher and chat app, the content packs, and the build scripts that put it all on a drive. The first version that ran end to end was done the next day.

**September, catching my own overclaim.** My pitch said every answer was cited to a primary source. When I checked, nothing in the code enforced that. The model just had the documents nearby. I pulled the pitch and built the retrieval layer for real (that's this repo), wired it into the chat, and wrote eval questions so I'd know whether it worked instead of hoping. The same week I found out the drive only ran fast on my own laptop. That's the CUDA story further down.

**October, more sources.** The history pack went from 10 documents to 25 (218 passages). Top-3 retrieval dropped from 9/10 to 8/10 when I did that, and I left that number in the eval table on purpose.

**Now.** Retrieval works, refuses what it doesn't cover, and runs on GPU on more than one machine. Next up is more source packs and better eval questions, ideally ones somebody else writes.

## The problem

A local model with no internet will still answer anything you ask it. That's the problem. It'll answer a history question confidently whether or not it actually knows, and you can't tell which answers are real.

I wanted three things:

1. Answers that still work with zero connectivity.
2. Answers grounded in real documents, with the document shown so you can go read it yourself.
3. When the documents don't cover a question, it says so instead of guessing. "I don't have that" is a feature.

Number 3 is the one that matters most. A wrong answer with a citation under it is worse than no answer, because the citation makes it look checked.

## How retrieval works

```mermaid
flowchart LR
    A[Pack documents<br/>markdown + citations.json] --> B[build_index.py<br/>split on ## headings]
    B --> C[retrieval_index.json<br/>passages keyed to a citation id]
    Q[User question] --> D[retrieval.js / retrieval.py<br/>normalize, score every passage]
    C --> D
    D --> E{Best match clears<br/>the floor?}
    E -- yes --> F[Top 3 passages, one per document,<br/>sent to the model as context]
    E -- no --> G[Model is told nothing matched<br/>and has to say so]
    F --> H[Answer + SOURCED card<br/>title, section, file path]
    G --> I[Answer + NO PACK MATCH card]
```

**Passages.** Each document in a pack gets split on its level-2 headings ("Verbatim text", "Mechanism", "Core provisions"...). I didn't use fixed-size windows because they'd cut the text of an amendment in half and the citation would point at a fragment. A section has a name, so an answer can say "13th Amendment, Mechanism". Every passage carries the citation id of the document it came from. A file that nothing in `citations.json` points at doesn't get indexed at all.

**Index.** `tools/build_index.py` writes `retrieval_index.json` and it's byte-deterministic: no timestamps, sorted keys, stable order. In the product the index is part of the pack's content hash, so a rebuild that changed even one byte would break the pack's signature. There's a test that rebuilds five times and compares bytes, and a `--check` mode that fails if the index on disk doesn't match the sources.

**Scoring.** Plain lexical retrieval, no embeddings. There's no embedding model on the drive, it has to be instant on a CPU with a 4.5 GB model already in memory, and I can see exactly why a passage matched. The scorer:

- weights each matched query term by idf (rare words carry the question, common ones don't)
- doubles the weight of a term that's in the document title or section heading
- needs at least 2 distinct query terms to match, or it refuses
- marks a match as "thin" if under half the query was found
- returns one passage per document, so three sections of one source don't look like three sources agreeing
- breaks ties on chunk id so the same question cites the same document every time

Every one of those rules came from a measured failure, and the comments in `tools/retrieval.py` say which one. The first version ranked on coverage alone and got 5/10 on the eval below. The diagnosis was that every word counted the same, which is why idf went in.

**Cross-pack merge.** idf is computed per pack, so "law" is worth 1.19 in the history pack and 3.81 in a small AI pack. Ranking a merged list on raw weight let a prompt-injection document from the AI pack show up as a source for a voting rights question. The merge now ranks on coverage (fraction of the question matched) first, which means the same thing in every pack, and drops weak cross-pack hits when there's a confident one.

**Into the model.** The top 3 passages go to the model as their own system message with strict rules: answer from these, say which numbered passage you used, never cite anything not listed. When nothing matched, the model gets told that directly, and that note rides on the user's turn. I found by testing against the real model that as a separate system message it lost to the long system prompt and the model just answered confidently anyway.

**The source card.** Every answer gets one of four labeled states, and the label is text, not just a color, so it survives greyscale and screen readers:

| State | Label | Meaning |
|---|---|---|
| cited | SOURCED | a passage backed this answer |
| thin | WEAK MATCH | something matched loosely, read the source first |
| refused | NO PACK MATCH | nothing matched, answered from training only |
| unavailable | RETRIEVAL OFF | retrieval itself failed |

## Two implementations, one answer

The drive runs the browser version (`ui/retrieval.js`). The Python version (`tools/retrieval.py`) is the reference. A scorer fails quietly: a threshold that's off by one, a tokenizer that splits differently, a tie broken the other way. None of those throw an error. They just put the wrong citation on a confident answer.

So `tests/test_retrieval_parity.py` runs both over the real pack with node and asserts they agree on every query: same ranking, same answer state, same match counts, weights within 1e-9, same constants, same tokenizer output on awkward input (hyphens, accents, empty strings, all-stopword queries). Both sides sort matched terms before summing so floating point doesn't flip a tie.

## Evaluation

`tests/eval_retrieval.py` has 10 questions I wrote the way a person would actually ask them, not in the documents' own words ("why are prisoners allowed to work for almost nothing" should find the 13th Amendment). Plus 3 questions the pack can't answer, where the right behavior is refusing.

The bar was set before I wrote the scorer: at least 7 of 10 right at rank one.

| Corpus | Passages | Right doc first | Right doc in top 3 | Refused correctly |
|---|---|---|---|---|
| Product history pack when the scorer shipped | 158 | **7/10** | **9/10** | 3/3 |
| Product history pack today (more documents added) | 218 | 7/10 | 8/10 | 3/3 |
| This repo's sample pack | 84 | 8/10 | 9/10 | 3/3 |

All three rows are from running the script, not from memory. The sample scores a little higher because it's smaller: in the full pack a book summary outranks Brown v. Board for "which supreme court decision desegregated schools", and that summary isn't in this repo. The full pack also shows that adding documents can cost you a top-3 hit. The one miss everywhere is the prisoners question, which matches Plessy on 2 weak terms instead of the 13th Amendment.

Being honest about it: I wrote the questions and then tuned the scorer, so there's overfitting risk. The fixes were general (idf, title boost, per-document dedup), nothing keyed on a specific question, but the real test is questions somebody else writes. Until then 7/10 is a floor against regressions, not proof the scorer is great. `test_retrieval_quality.py` locks that floor in.

**End to end.** `tests/e2e_grounding.py` sends real retrievals to a real llama-server and checks that cited answers contain the fact from the passage, that refusals say nothing in the packs covers it, and that the model never names a file it wasn't given. On 2026-12-09 it went 5/5 against Llama 3.1 8B Q4_K_M on my laptop (log in `docs/`). The check is loose, though. One answer passed while garbling which numbered passage it used.

## The CUDA fix

Not retrieval, but it's the bug that taught me the most. The drive ran at about 60 tokens/sec on my build laptop and silently fell back to CPU everywhere else. `ggml-cuda.dll` links against `cudart64_12`, `cublas64_12` and `cublasLt64_12`, which aren't in llama.cpp's CUDA zip. My laptop has the CUDA toolkit installed, so they resolved from the system PATH and everything looked fine.

On a second machine (a desktop with an RTX 3060) it went from **3.10 tok/s to 60.47 tok/s** once the three DLLs shipped on the drive next to `ggml-cuda.dll`. That's the median of three 256-token runs after warmup (60.54, 60.47, 60.36). I confirmed it three ways: the `loaded CUDA backend` log line, the model buffer moving to `CUDA0`, and nvidia-smi showing the VRAM in use. The build now pulls the runtime zip from the same llama.cpp release, and the drive verifier fails if any of those DLLs is missing, naming the one that is.

The lesson I keep coming back to: every check passed because every check tested something that worked.

## Screenshots

These are from the real UI, served by a real llama-server running the model on my laptop with this repo's sample packs. The product's system primer is private, so the chat used its built-in fallback prompt.

| | |
|---|---|
| ![Sourced answer](docs/screenshots/03_chat_sourced_answer.png) | **SOURCED.** "What law banned literacy tests for voting?" The answer comes from the Voting Rights Act passage and the card lists both documents that were handed to the model. |
| ![No pack match](docs/screenshots/04_chat_no_pack_match.png) | **NO PACK MATCH.** "What is the capital of Portugal?" Nothing in the packs matched. The model flags that it's answering from general knowledge, but its wording is off this run (it says "training data" where it means the packs). That's the reason the card comes from retrieval and not from whatever the model says. |
| ![Demo, retrieval only](docs/screenshots/05_demo_retrieval_only.png) | **`ui/demo.html` with no model.** The top passage's own text plus the card. Nothing generated. |
| ![Demo, grounded](docs/screenshots/06_demo_grounded_answer.png) | **`ui/demo.html` with the model.** Right document, but notice the winning section is the file's "Cross-references" list. Those sections are packed with document names, so they sometimes outscore the section that actually explains the answer. Known weakness. |

While taking these I found a real bug in the product chat: the empty-state logo never hides once a conversation starts, because a `display: flex` rule beats the `hidden` attribute, so it overlaps the first answer. Shots 03 and 04 were taken with a one-line CSS fix applied to my local copy. The fix isn't in the product yet.

## Run it

Needs Python 3.10+ and pytest. Node 18+ for the parity tests (they skip without it).

```
pip install -r requirements.txt
python -m pytest -q
python tests/eval_retrieval.py
```

Search from Python:

```python
import sys; sys.path.insert(0, "tools")
from retrieval import load_index, search, answer_state

index = load_index("packs/Pack_01_History_Sample")
results = search(index, "what law banned literacy tests for voting", top_k=3)
print(answer_state(results), [r["citation_id"] for r in results])
# cited ['voting_rights_act_1965', '15th_amendment', 'compromise_of_1877']
```

Browser demo, from the repo root:

```
python -m http.server 8000
# open http://localhost:8000/ui/demo.html
```

With no model running, the demo shows the top passage and the source card. If you have llama.cpp's `llama-server` running on port 8080 with any chat model, it streams a grounded answer instead (`?server=http://host:port` to point it somewhere else). The end-to-end check needs that server too:

```
llama-server -m <model.gguf> --port 8080 -c 4096 -ngl 99
python tests/e2e_grounding.py --port 8080
```

## What's in here

```
tools/build_index.py      chunker, writes retrieval_index.json, --check for staleness
tools/retrieval.py        reference scorer, cross-pack merge, answer states
tools/pack_lint.py        content checks (bad file types, broken citations, stale index)
ui/retrieval.js           browser port of retrieval.py, the one that runs on the drive
ui/grounding.js/.css      source card + prompt building, taken from the product chat client
ui/demo.html              standalone demo page
tests/                    determinism, parity, quality, answer states, eval, e2e
packs/                    two small public-domain sample packs (see packs/README.md)
docs/                     screenshots and run logs
```

## What's not in this repo

The full product is private and I'm still building on it: the launcher and chat app, the rest of the content library (including summaries of in-copyright books), and the build and packaging tooling. Happy to walk through it on a call.

## License

Code is MIT, see `LICENSE`. The sample documents are built on US public-domain sources, with my own notes on top.
