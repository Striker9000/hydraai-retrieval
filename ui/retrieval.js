/*
 * Lexical retrieval over a pack's chunk index. Runs on the drive.
 *
 * Block 3 of v1.1. This is a PORT of tools/retrieval.py, which is the
 * reference implementation. The two are checked against each other by
 * tests/test_retrieval_parity.py, which runs both over the real pack and
 * asserts identical rankings.
 *
 * WHY A PORT AND NOT JUST THIS FILE
 * ---------------------------------
 * A scorer fails quietly. An off-by-one in a threshold, a tokenizer that
 * splits differently, a tie broken the other way: none of those throw, and all
 * of them produce a confident answer with the wrong citation attached. That is
 * the exact failure this product exists to avoid, so the JS gets an oracle to
 * be wrong against rather than only intuition.
 *
 * KEEP THE TWO IN STEP. If you change scoring here, change tools/retrieval.py
 * in the same commit and run the parity test. It will fail loudly otherwise,
 * which is the point.
 *
 * No embeddings, deliberately. There is no embedding model on the drive,
 * retrieval has to be instant next to a resident 4.5 GB model, and a lexical
 * scorer is auditable: you can see exactly why a chunk matched.
 */
(function (global) {
  "use strict";

  // Below this many distinct query terms matched, refuse rather than guess.
  var MIN_TERMS_MATCHED = 2;

  // Below this fraction of the query found, a match is thin rather than cited.
  var THIN_COVERAGE = 0.5;

  // A term in the document title or section heading counts for more than the
  // same term buried in the body.
  var TITLE_BOOST = 2.0;

  // A summarized work is our own prose about someone else's in-copyright book.
  // A primary source is the record itself. Discounted for both product and
  // rights reasons. See tools/retrieval.py for the full note.
  var SUMMARY_PENALTY = 0.6;

  var NO_ANSWER = "I don't have that in my pack yet.";

  // MUST match STOPWORDS in tools/retrieval.py exactly.
  var STOPWORDS = (
    "a an and are as at be been but by can did do does for from had has have how " +
    "i if in into is it its of on or that the their them then there these they " +
    "this to was were what when where which who why will with would you your"
  ).split(/\s+/);

  var STOP = Object.create(null);
  for (var i = 0; i < STOPWORDS.length; i++) STOP[STOPWORDS[i]] = true;

  // MUST match _WORD in tools/retrieval.py: [a-z0-9]+ over lowercased text.
  var WORD = /[a-z0-9]+/g;

  function normalize(text) {
    if (!text) return [];
    var out = [];
    var m;
    WORD.lastIndex = 0;
    while ((m = WORD.exec(String(text).toLowerCase())) !== null) {
      if (!STOP[m[0]]) out.push(m[0]);
    }
    return out;
  }

  function termSet(text) {
    var s = Object.create(null);
    var terms = normalize(text);
    for (var i = 0; i < terms.length; i++) s[terms[i]] = true;
    return s;
  }

  function mergeSets(a, b) {
    var out = Object.create(null);
    var k;
    for (k in a) out[k] = true;
    for (k in b) out[k] = true;
    return out;
  }

  /*
   * Inverse document frequency per term, over the chunks of one pack.
   * log(N / df). A term in every chunk contributes nothing; a term in one
   * chunk dominates. Computed from the pack itself rather than from a
   * hardcoded assumption about English.
   */
  function buildIdf(chunks) {
    var df = Object.create(null);
    for (var i = 0; i < chunks.length; i++) {
      for (var t in chunks[i]._terms) {
        df[t] = (df[t] || 0) + 1;
      }
    }
    var idf = Object.create(null);
    var n = chunks.length;
    for (var term in df) idf[term] = Math.log(n / df[term]);
    return idf;
  }

  /*
   * Prepare a raw retrieval_index.json object for querying. Tokenizes every
   * chunk once, so query cost scales with chunk count rather than corpus size.
   */
  function prepareIndex(data) {
    var chunks = data.chunks || [];
    for (var i = 0; i < chunks.length; i++) {
      var c = chunks[i];
      var titleBlob = (c.section || "") + " " + (c.doc_title || "");
      c._titleTerms = termSet(titleBlob);
      c._terms = mergeSets(termSet(c.text), c._titleTerms);
    }
    data._idf = buildIdf(chunks);
    return data;
  }

  function scoreChunk(queryTerms, chunkTerms, titleTerms, idf, group) {
    var qKeys = Object.keys(queryTerms);
    if (qKeys.length === 0) return { matched: 0, coverage: 0, weight: 0 };

    var hits = [];
    for (var i = 0; i < qKeys.length; i++) {
      if (chunkTerms[qKeys[i]]) hits.push(qKeys[i]);
    }
    // Sorted before summing so the floating point addition order matches the
    // Python reference. Different addition order gives a different last bit,
    // which is enough to flip a tie and diverge the two implementations.
    hits.sort();

    var weight = 0;
    for (var j = 0; j < hits.length; j++) {
      var w = idf[hits[j]] || 0;
      weight += titleTerms[hits[j]] ? w * TITLE_BOOST : w;
    }
    if (group === "summarized_works") weight *= SUMMARY_PENALTY;

    return {
      matched: hits.length,
      coverage: hits.length / qKeys.length,
      weight: weight
    };
  }

  function search(index, query, topK) {
    topK = topK || 5;
    var q = termSet(query);
    var idf = index._idf;
    var results = [];

    for (var i = 0; i < index.chunks.length; i++) {
      var c = index.chunks[i];
      var group = c.group || "primary_sources";
      var s = scoreChunk(q, c._terms, c._titleTerms, idf, group);
      if (s.matched >= MIN_TERMS_MATCHED) {
        results.push({
          chunk_id: c.chunk_id,
          citation_id: c.citation_id,
          doc_title: c.doc_title,
          section: c.section,
          file: c.file,
          group: group,
          text: c.text,
          matched: s.matched,
          coverage: s.coverage,
          weight: s.weight
        });
      }
    }

    // Ranking order MUST match tools/retrieval.py: weight desc, primary before
    // summarized, then chunk_id. Fully determined, so the same question cites
    // the same document on every run and in both implementations.
    results.sort(function (a, b) {
      if (b.weight !== a.weight) return b.weight - a.weight;
      var ga = a.group === "primary_sources" ? 0 : 1;
      var gb = b.group === "primary_sources" ? 0 : 1;
      if (ga !== gb) return ga - gb;
      return a.chunk_id < b.chunk_id ? -1 : (a.chunk_id > b.chunk_id ? 1 : 0);
    });

    // One result per DOCUMENT, keeping its best section. Three sections of one
    // book are three restatements of one source, and showing them as three
    // results makes a single document look like corroboration.
    var seen = Object.create(null);
    var deduped = [];
    for (var k = 0; k < results.length; k++) {
      if (seen[results[k].citation_id]) continue;
      seen[results[k].citation_id] = true;
      deduped.push(results[k]);
      if (deduped.length >= topK) break;
    }
    return deduped;
  }

  /*
   * Search several packs and merge. `indexes` is [{name, index}, ...].
   *
   * NOT search() run twice and concatenated. idf is computed PER PACK, so a
   * weight from one pack is not comparable to a weight from another. Measured
   * on the real packs:
   *
   *   "law" idf in Pack_01_History_Core = 1.19   (common there)
   *   "law" idf in Pack_09_AI_Literacy  = 3.81   (rare there)
   *
   * Ranking a merged list on raw weight rewards a chunk for living in a pack
   * where the query's words happen to be unusual, which has nothing to do with
   * answering the question. Observed before this fix: "what law banned literacy
   * tests for voting" returned a prompt-injection document from the AI Literacy
   * pack as a source, on two matched terms.
   *
   * So the merge ranks on COVERAGE first, which is pack-independent, and uses
   * weight only to break ties inside a coverage band. Weak cross-pack results
   * are dropped when the best result is confident, because padding a good
   * answer with a barely-related passage gives the model material to blend in.
   *
   * MUST match search_all in tools/retrieval.py.
   */
  function searchAll(indexes, query, topK) {
    topK = topK || 3;
    var merged = [];
    for (var i = 0; i < indexes.length; i++) {
      var hits = search(indexes[i].index, query, topK);
      for (var j = 0; j < hits.length; j++) {
        hits[j].pack = indexes[i].name;
        merged.push(hits[j]);
      }
    }

    merged.sort(function (a, b) {
      if (b.coverage !== a.coverage) return b.coverage - a.coverage;
      if (b.weight !== a.weight) return b.weight - a.weight;
      var ga = a.group === "primary_sources" ? 0 : 1;
      var gb = b.group === "primary_sources" ? 0 : 1;
      if (ga !== gb) return ga - gb;
      return a.chunk_id < b.chunk_id ? -1 : (a.chunk_id > b.chunk_id ? 1 : 0);
    });

    if (merged.length > 0 && merged[0].coverage >= THIN_COVERAGE) {
      merged = merged.filter(function (r) { return r.coverage >= THIN_COVERAGE; });
    }

    var seen = Object.create(null);
    var out = [];
    for (var k = 0; k < merged.length; k++) {
      if (seen[merged[k].citation_id]) continue;
      seen[merged[k].citation_id] = true;
      out.push(merged[k]);
      if (out.length >= topK) break;
    }
    return out;
  }

  /*
   * cited   a confident match, rendered with its source
   * thin    something matched weakly, rendered with a caveat
   * refused nothing cleared the floor, rendered as a refusal
   *
   * The third state is the one that matters. Retrieval with no refusal always
   * returns its best guess, and its best guess for an unanswerable question is
   * a confident citation of an unrelated document.
   */
  function answerState(results) {
    if (!results || results.length === 0) return "refused";
    return results[0].coverage >= THIN_COVERAGE ? "cited" : "thin";
  }

  var API = {
    MIN_TERMS_MATCHED: MIN_TERMS_MATCHED,
    THIN_COVERAGE: THIN_COVERAGE,
    TITLE_BOOST: TITLE_BOOST,
    SUMMARY_PENALTY: SUMMARY_PENALTY,
    NO_ANSWER: NO_ANSWER,
    normalize: normalize,
    prepareIndex: prepareIndex,
    buildIdf: buildIdf,
    scoreChunk: scoreChunk,
    search: search,
    searchAll: searchAll,
    answerState: answerState
  };

  if (typeof module !== "undefined" && module.exports) {
    module.exports = API;          // node, for the parity test
  } else {
    global.HydraRetrieval = API;   // the drive
  }
})(typeof globalThis !== "undefined" ? globalThis : this);
