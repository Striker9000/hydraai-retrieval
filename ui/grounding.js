// Grounding demo for the HydraAI retrieval layer.
//
// This is the retrieval half of the real chat UI, pulled out so it runs on its
// own. The functions marked "from chat.js" are copied from the product's chat
// client with only the product-specific parts removed (presets, the system
// primer, branding). Scoring is NOT done here. It lives in
// retrieval.js, which is a port of tools/retrieval.py held to it by
// tests/test_retrieval_parity.py.
//
// Two modes:
//   retrieval only  no model server running. You still get the ranked
//                   passages and the source card, which is the part under test.
//   grounded answer a llama.cpp server (or any OpenAI-compatible endpoint) is
//                   listening at SERVER_URL. The passages go to the model as
//                   context and the answer streams in above the source card.
(function () {
  'use strict';

  const params = new URLSearchParams(location.search);
  const SERVER_URL = params.get('server') || 'http://127.0.0.1:8080';
  const CHAT_ENDPOINT = `${SERVER_URL}/v1/chat/completions`;
  const HEALTH_ENDPOINT = `${SERVER_URL}/health`;

  // Pack folders, relative to this page. Serve the repo root over HTTP
  // (python -m http.server) so these resolve; file:// blocks fetch.
  const PACKS = [
    { name: '01_History_Sample', path: '../packs/Pack_01_History_Sample/retrieval_index.json' },
    { name: '02_Housing_Sample', path: '../packs/Pack_02_Housing_Sample/retrieval_index.json' },
  ];

  const SYSTEM_PROMPT = [
    'You are an offline research assistant. You answer from the source passages',
    'you are given and you say so plainly when they do not cover a question.',
  ].join(' ');

  const STORAGE_KEY = 'hydraai_grounding_demo_history';

  const els = {};
  const state = { history: [], streaming: false, modelReady: false };

  // ============================================================
  // The answer states (from chat.js)
  // ============================================================
  // cited      a passage backed this answer, shown with its source
  // thin       something matched weakly, shown with a caution
  // refused    nothing matched, answered from training only
  // unavailable retrieval itself failed, answered from training only
  //
  // The states are never signalled by colour alone: each carries a text label,
  // so the distinction survives greyscale, colour blindness and a screen reader.
  //
  // Paths are shown as text rather than links. On the drive the pack folders
  // sit outside the web root, so a link would 404.

  const SOURCE_STATE_COPY = {
    cited: {
      label: 'SOURCED',
      head: 'From the packs on this drive',
    },
    thin: {
      label: 'WEAK MATCH',
      head: 'Only a loose match. Read the source before relying on this.',
    },
    refused: {
      label: 'NO PACK MATCH',
      head: 'Nothing in the packs matched this question. Answered from training only.',
    },
    unavailable: {
      label: 'RETRIEVAL OFF',
      head: 'Pack retrieval is not running. Answered from training only.',
    },
  };

  function renderSources(msgEl, info) {
    if (!msgEl || !info) return;
    const body = msgEl.querySelector('.msg-body');
    if (!body) return;

    const existing = body.querySelector('.srcs');
    if (existing) existing.remove();

    const state = SOURCE_STATE_COPY[info.state] ? info.state : 'refused';
    const copy = SOURCE_STATE_COPY[state];
    const hasSources = Array.isArray(info.sources) && info.sources.length > 0;

    const box = document.createElement('div');
    box.className = `srcs srcs-${state}`;
    // Announced politely so a screen reader reports the provenance after the
    // answer finishes rather than interrupting it mid-stream.
    box.setAttribute('role', 'note');
    box.setAttribute('aria-live', 'polite');

    const head = document.createElement('div');
    head.className = 'srcs-head';

    const badge = document.createElement('span');
    badge.className = 'srcs-badge';
    badge.textContent = copy.label;
    head.appendChild(badge);

    const headText = document.createElement('span');
    headText.className = 'srcs-headtext';
    headText.textContent = (state === 'unavailable' && info.error)
      ? `${copy.head} (${info.error})`
      : copy.head;
    head.appendChild(headText);
    box.appendChild(head);

    if (hasSources) {
      const list = document.createElement('ol');
      list.className = 'srcs-list';

      info.sources.forEach((s) => {
        const li = document.createElement('li');
        li.className = 'srcs-item';

        const title = document.createElement('div');
        title.className = 'srcs-title';
        title.textContent = s.doc_title || s.citation_id;
        li.appendChild(title);

        if (s.section) {
          const sec = document.createElement('div');
          sec.className = 'srcs-section';
          sec.textContent = s.section;
          li.appendChild(sec);
        }

        const path = document.createElement('div');
        path.className = 'srcs-path';
        path.textContent = `${s.pack}/${s.file}`;
        path.setAttribute('title', 'Open this file to read the original');
        li.appendChild(path);

        // A summary is our own prose about someone else's book, not the record.
        // The user is entitled to know which one they are being handed. (The
        // sample packs here are primary sources only, but the card still
        // handles both.)
        if (s.group === 'summarized_works') {
          const kind = document.createElement('span');
          kind.className = 'srcs-kind';
          kind.textContent = 'our summary, not the original work';
          li.appendChild(kind);
        }

        list.appendChild(li);
      });

      box.appendChild(list);

      const foot = document.createElement('div');
      foot.className = 'srcs-foot';
      foot.textContent = 'Open these files to read the originals.';
      box.appendChild(foot);
    }

    body.appendChild(box);
  }

  function appendMsgEl(msg) {
    const wrap = document.createElement('article');
    wrap.className = `msg ${msg.role}`;
    if (msg.thinking) wrap.classList.add('thinking');
    const avatarText = msg.role === 'user' ? 'YOU' : 'AI';
    wrap.innerHTML = `
      <div class="msg-inner">
        <div class="msg-avatar">${avatarText}</div>
        <div class="msg-body"><div class="msg-text"></div></div>
      </div>
    `;
    wrap.querySelector('.msg-text').textContent = msg.content || '';
    // Stored assistant turns carry their retrieval result, so sources survive a
    // reload. Re-querying on render would be worse than wrong: the packs or the
    // scorer could have changed since, and the card would then describe an
    // answer that was never given.
    if (msg.role === 'assistant' && msg.retrieval) renderSources(wrap, msg.retrieval);
    els.messages.appendChild(wrap);
    return wrap;
  }

  // ============================================================
  // Retrieval (from chat.js, pack paths changed)
  // ============================================================
  const retrieval = { ready: false, packs: [], error: null };

  async function loadRetrievalIndexes() {
    const R = window.HydraRetrieval;
    if (!R) { retrieval.error = 'retrieval.js did not load'; return; }
    try {
      for (const p of PACKS) {
        const res = await fetch(p.path, { cache: 'no-store' });
        if (!res.ok) throw new Error(`${p.name} HTTP ${res.status}`);
        retrieval.packs.push({ name: p.name, index: R.prepareIndex(await res.json()) });
      }
      retrieval.ready = retrieval.packs.length > 0;
    } catch (err) {
      // Retrieval failing must not take the assistant down with it, and the UI
      // says so rather than silently giving uncited answers that look cited.
      retrieval.error = err.message || String(err);
      retrieval.ready = false;
    }
  }

  function retrieveFor(query) {
    const R = window.HydraRetrieval;
    if (!retrieval.ready || !R) return { state: 'unavailable', results: [] };
    const merged = R.searchAll(retrieval.packs, query, 3);
    return { state: R.answerState(merged), results: merged };
  }

  // When nothing matched, SAY SO to the model. Silence is not an instruction.
  // Found by end-to-end testing against the real model: with no context message
  // it answered unanswerable questions confidently while the card underneath
  // said NO PACK MATCH.
  function buildNoMatchMessage() {
    return [
      'NO PACK PASSAGES MATCHED THIS QUESTION.',
      '',
      'The drive searched its content packs and found nothing relevant, so you',
      'have no pack material for this one.',
      '',
      'You may still answer from your training. You MUST begin by saying that',
      'nothing in the packs covers this and that you are answering from',
      'training rather than from a source on this drive.',
      '',
      'Do not cite any document. Do not name any file. There is nothing to cite.',
    ].join('\n');
  }

  function buildContextMessage(retrieved) {
    const parts = retrieved.results.map((r, i) => {
      const where = r.section ? `${r.doc_title} — ${r.section}` : r.doc_title;
      return `[${i + 1}] ${where}\n(source id: ${r.citation_id}, file: ${r.file})\n${r.text}`;
    });
    return [
      'RETRIEVED PACK PASSAGES.',
      '',
      'The passages below were retrieved from content packs on this',
      'drive by keyword match. They are the ONLY pack material you have.',
      '',
      'Rules for using them:',
      '- Answer from these passages where they cover the question, and say',
      '  which numbered passage you used.',
      '- Do not claim a passage says something it does not say.',
      '- Where they do not cover the question, answer from training and say',
      '  plainly that you are doing so.',
      '- Never cite a document that is not listed below. You cannot see any',
      '  other file on this drive.',
      '',
      parts.join('\n\n'),
    ].join('\n');
  }

  // Single-turn on purpose: the demo is about one question and its sources.
  function buildApiMessages(question, retrieved) {
    const msgs = [{ role: 'system', content: SYSTEM_PROMPT }];
    if (retrieved.results.length > 0) {
      msgs.push({ role: 'system', content: buildContextMessage(retrieved) });
      msgs.push({ role: 'user', content: question });
    } else if (retrieved.state !== 'unavailable') {
      // The no-match note rides on the user turn. Measured against the real
      // model: as a separate system message it lost to the system prompt.
      msgs.push({ role: 'user', content: `${question}\n\n[${buildNoMatchMessage()}]` });
    } else {
      msgs.push({ role: 'user', content: question });
    }
    return msgs;
  }

  // Without a model, show what retrieval would hand it. Nothing here is
  // generated: it is the top passage's own text, trimmed.
  function retrievalOnlyText(retrieved) {
    if (retrieved.results.length === 0) {
      return 'No model server running, and no passage cleared the match floor, ' +
        'so there is nothing to show. With a model attached, it would be told ' +
        'that nothing in the packs covers this.';
    }
    const top = retrieved.results[0];
    const where = top.section ? `${top.doc_title}, "${top.section}"` : top.doc_title;
    const excerpt = top.text.length > 600 ? top.text.slice(0, 600).trimEnd() + ' ...' : top.text;
    return `Retrieval only (no model server running). Top passage, from ${where}:\n\n${excerpt}`;
  }

  async function streamCompletion(messages, onChunk) {
    const resp = await fetch(CHAT_ENDPOINT, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ model: 'local', messages, stream: true, temperature: 0.7 }),
    });
    if (!resp.ok || !resp.body) throw new Error(`the server returned HTTP ${resp.status}`);
    const reader = resp.body.getReader();
    const decoder = new TextDecoder('utf-8');
    let buffer = '';
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      let idx;
      while ((idx = buffer.indexOf('\n')) >= 0) {
        const line = buffer.slice(0, idx).trim();
        buffer = buffer.slice(idx + 1);
        if (!line.startsWith('data:')) continue;
        const payload = line.slice(5).trim();
        if (payload === '[DONE]') return;
        try {
          const obj = JSON.parse(payload);
          const delta = obj.choices?.[0]?.delta?.content || '';
          if (delta) onChunk(delta);
        } catch { /* keepalive */ }
      }
    }
  }

  async function probeModel() {
    try {
      const r = await fetch(HEALTH_ENDPOINT, { cache: 'no-store' });
      state.modelReady = r.ok;
    } catch {
      state.modelReady = false;
    }
    els.mode.textContent = state.modelReady
      ? `model server: ${SERVER_URL}`
      : 'retrieval only (no model server)';
    els.mode.className = state.modelReady ? 'mode on' : 'mode';
  }

  function save() {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(state.history.slice(-20)));
  }

  async function ask(question) {
    if (!question || state.streaming) return;
    state.streaming = true;
    const userMsg = { role: 'user', content: question };
    state.history.push(userMsg);
    appendMsgEl(userMsg);

    // Retrieval runs BEFORE the model is called, so the passages are in the
    // prompt rather than bolted onto an answer the model already produced.
    const retrieved = retrieveFor(question);
    const assistantMsg = {
      role: 'assistant',
      content: '',
      thinking: true,
      retrieval: {
        state: retrieved.state,
        sources: retrieved.results.map(r => ({
          citation_id: r.citation_id,
          doc_title: r.doc_title,
          section: r.section,
          file: r.file,
          pack: r.pack,
          group: r.group,
          coverage: r.coverage,
          matched: r.matched,
        })),
        error: retrieval.error || null,
      },
    };
    state.history.push(assistantMsg);
    const el = appendMsgEl(assistantMsg);
    const textEl = el.querySelector('.msg-text');

    try {
      if (state.modelReady) {
        await streamCompletion(buildApiMessages(question, retrieved), (chunk) => {
          assistantMsg.content += chunk;
          textEl.textContent = assistantMsg.content;
        });
      } else {
        assistantMsg.content = retrievalOnlyText(retrieved);
        textEl.textContent = assistantMsg.content;
      }
    } catch (err) {
      assistantMsg.content += `\n\n[error: ${err.message || err}]`;
      textEl.textContent = assistantMsg.content;
    } finally {
      assistantMsg.thinking = false;
      el.classList.remove('thinking');
      renderSources(el, assistantMsg.retrieval);
      state.streaming = false;
      save();
      el.scrollIntoView({ block: 'nearest' });
    }
  }

  async function init() {
    els.messages = document.getElementById('messages');
    els.form = document.getElementById('ask-form');
    els.input = document.getElementById('ask-input');
    els.mode = document.getElementById('mode');
    els.clear = document.getElementById('clear');

    await loadRetrievalIndexes();
    await probeModel();

    if (!params.has('fresh')) {
      try { state.history = JSON.parse(localStorage.getItem(STORAGE_KEY) || '[]'); } catch { state.history = []; }
      state.history.forEach(appendMsgEl);
    }

    els.form.addEventListener('submit', (ev) => {
      ev.preventDefault();
      const q = els.input.value.trim();
      els.input.value = '';
      ask(q);
    });
    els.clear.addEventListener('click', () => {
      state.history = [];
      save();
      els.messages.innerHTML = '';
    });

    // ?q=... asks on load, so a run can be reproduced from a URL.
    if (params.get('q')) ask(params.get('q'));
  }

  window.HydraSources = { renderSources, STATES: SOURCE_STATE_COPY };
  window.HydraDemo = { ask, retrieveFor };
  document.addEventListener('DOMContentLoaded', init);
})();
