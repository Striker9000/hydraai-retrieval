# Sample packs

Two small packs so the code has something real to index. Every file here is built around a US public-domain primary source: constitutional amendments, federal statutes, Supreme Court opinions, and federal agency records. They're study notes on those sources, not clean reprints (see below).

| Pack | Documents | Passages |
|---|---|---|
| `Pack_01_History_Sample` | 13th, 14th, 15th Amendments; Freedmen's Bureau Act (1865); Compromise of 1877 timeline; Mississippi Black Codes (1865); Plessy v. Ferguson (1896); Brown v. Board (1954); Voting Rights Act (1965); HOLC grading codes (1937) | 84 |
| `Pack_02_Housing_Sample` | Fair Housing Act (1968); FHA Underwriting Manual (1936) excerpts | 18 |

The 10 documents in Pack 01 are exactly the ones the evaluation questions in `tests/eval_retrieval.py` point at, so the eval runs end to end. Pack 02 is there so the cross-pack merge has a second pack to merge with.

A few things to know about these files:

- Some sections quote the source word for word (the amendments' "Verbatim text" sections, the HOLC grading-code language). Most of each file is my own write-up of what the document says and what it did, under headings like "Mechanism" and "Why this matters as system design". The government text is public domain; the write-ups are mine. Every file ends with where to read the original. The write-ups are also what lets a passage answer a plain-English question like "why are prisoners allowed to work for almost nothing".
- The Compromise of 1877 file is a timeline I put together from the record, since there's no single signed document called "the Compromise".
- "Cross-references in this pack" sections point at files that are in the full product pack but not here (including summaries of in-copyright books, which I left out on purpose). They're kept as-is so the index matches what the eval was run against.
- `citations.json` maps every file to a citation id. A source file with no citation doesn't get indexed; `build_index.py` reports it instead.

Rebuild an index:

```
python tools/build_index.py packs/Pack_01_History_Sample
python tools/build_index.py packs/Pack_01_History_Sample --check   # exit 1 if stale
```
