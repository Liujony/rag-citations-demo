/* Minimal frontend: no framework, no build step. */
const state = { doc: null, busy: false };

const $ = (sel) => document.querySelector(sel);
const messages = $('#messages');
const emptyState = $('#empty-state');
const askForm = $('#ask-form');
const questionInput = $('#question');
const askBtn = $('#ask-btn');
const modeBadge = $('#mode-badge');
const docMeta = $('#doc-meta');
const docName = $('#doc-name');
const docStats = $('#doc-stats');
const sampleBtn = $('#sample-btn');
const fileInput = $('#file-input');
const dropzone = $('#dropzone');
const suggestions = $('#suggestions');
const evalStatus = $('#eval-status');
const evalSummary = $('#eval-summary');
const evalRows = $('#eval-rows');

const SUGGESTED = [
  'What BM25 parameters does the retriever use?',
  'How many sentences are in each chunk?',
  'What is the most common failure mode?',
];

function setBusy(value) {
  state.busy = value;
  askBtn.disabled = value;
  askBtn.textContent = value ? '…' : 'Ask';
}

function escapeHtml(text) {
  return text.replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
}

/** Turn "sentence [p.3]" into markup with clickable citation pills. */
function renderAnswerText(text) {
  const parts = text.split(/(\[p\.?\s*\d+\])/gi);
  return parts.map((part) => {
    const match = part.match(/\[p\.?\s*(\d+)\]/i);
    if (!match) return escapeHtml(part);
    return `<button class="cite" data-page="${match[1]}" type="button">p.${match[1]}</button>`;
  }).join('');
}

function showDocument(doc) {
  state.doc = doc;
  docMeta.classList.remove('hidden');
  docName.textContent = doc.filename;
  docStats.textContent = `${doc.pages} pages · ${doc.chunks} chunks · indexed in memory`;
  emptyState.classList.add('hidden');
  questionInput.focus();
}

function renderSources(retrieved) {
  return `<div class="sources">${retrieved.map((hit) => `
    <div class="source" data-page="${hit.page}">
      <div class="source-head"><span class="page">p.${hit.page}</span><span class="score">score ${hit.score.toFixed(2)}</span></div>
      <div>${escapeHtml(hit.text.length > 260 ? hit.text.slice(0, 257) + '…' : hit.text)}</div>
    </div>`).join('')}</div>`;
}

// Mode labels. `mode` is the answerer (extractive | openai | anthropic | llm); `retrieval`
// is bm25 | pgvector. Every non-extractive answerer has its citations validated server-side.
const ANSWERER_LABEL = {
  llm: 'LLM answer · citations checked',
  openai: 'OpenAI answer · citations validated',
  anthropic: 'Claude answer · citations validated',
  extractive: 'extractive answer · no model call',
};

function answerLabel(data) {
  const retrieval = data.retrieval && data.retrieval !== 'bm25' ? ` · ${data.retrieval} retrieval` : '';
  return (ANSWERER_LABEL[data.mode] || ANSWERER_LABEL.extractive) + retrieval;
}

function healthLabel(health) {
  const retrieval = health.retrieval === 'pgvector' ? 'pgvector retrieval · ' : '';
  const answerer = { llm: 'LLM mode · citations validated', openai: 'OpenAI mode · citations validated',
    anthropic: 'Claude mode · citations validated' }[health.answerer || health.mode];
  return retrieval + (answerer || 'extractive · no key needed');
}

function renderTurn(question, data) {
  const turn = document.createElement('div');
  turn.className = 'turn';
  turn.innerHTML = `
    <div class="q"><span>${escapeHtml(question)}</span></div>
    <div class="answer">
      <div class="answer-head">
        <span class="dot"></span>${answerLabel(data)}
        ${data.supported ? '' : '<span class="badge unsupported">not supported by the document</span>'}
      </div>
      <div class="answer-text">${renderAnswerText(data.answer)}</div>
      <div class="meta-row">${data.latency_ms.toFixed(1)} ms · ${data.citations.length} citations ·
        retrieved ${data.retrieved.length} chunks${data.invalid_citations.length ? ` · dropped ${data.invalid_citations.length} bad page(s)` : ''}</div>
      ${renderSources(data.retrieved)}
    </div>`;
  messages.appendChild(turn);
  messages.scrollTop = messages.scrollHeight;

  turn.querySelectorAll('.cite').forEach((pill) => {
    pill.addEventListener('click', () => {
      turn.querySelectorAll('.cite').forEach((p) => p.classList.remove('active'));
      pill.classList.add('active');
      turn.querySelectorAll('.source').forEach((s) => {
        s.classList.toggle('active', s.dataset.page === pill.dataset.page);
      });
      turn.querySelector(`.source[data-page="${pill.dataset.page}"]`)?.scrollIntoView({ block: 'nearest' });
    });
  });
}

function renderError(message) {
  const box = document.createElement('div');
  box.className = 'answer';
  box.innerHTML = `<div class="answer-head"><span class="dot" style="background:#dc2626"></span>request failed</div>
    <div class="answer-text">${escapeHtml(message)}</div>`;
  messages.appendChild(box);
}

async function loadDemo() {
  const response = await fetch('/api/demo');
  if (!response.ok) throw new Error('Sample document is unavailable.');
  const doc = await response.json();
  showDocument(doc);
  return doc;
}

/** "3, 3, 4" is noisy; show "p.3 ×2, p.4" and keep the count visible. */
function formatPages(pages) {
  if (!Array.isArray(pages) || pages.length === 0) return 'none';
  const counts = new Map();
  pages.forEach((page) => counts.set(page, (counts.get(page) || 0) + 1));
  return [...counts.entries()]
    .map(([page, count]) => `p.${page}${count > 1 ? ` ×${count}` : ''}`)
    .join(', ');
}

/** Read-only eval panel: the same artifact `make eval` writes. */
async function loadEval() {
  try {
    const response = await fetch('/api/eval');
    const body = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(body.detail || 'Eval artifact is unavailable.');
    evalStatus.textContent = `cited ${body.cited_page_hit}`;
    evalStatus.classList.add('ok');
    evalSummary.innerHTML = `${body.questions} questions · ${body.pages} pages · ${body.chunks} chunks ·
      page hit@3 <b>${escapeHtml(body.page_hit_at_3)}</b>`;
    evalRows.innerHTML = body.rows.map((row) => `
      <div class="eval-row ${row.cited_page_hit ? '' : 'miss'}"
           title="page hit@3: ${row.page_hit_at_3 ? 'yes' : 'no'} · cited: ${row.cited_page_hit ? 'yes' : 'no'}">
        <div class="eval-q"><span class="eval-dot" aria-hidden="true"></span><span>${escapeHtml(row.question)}</span></div>
        <div class="eval-pages">
          <span>retrieved <b>${escapeHtml(formatPages(row.retrieved))}</b></span>
          <span>cited <b>${escapeHtml(formatPages(row.cited))}</b></span>
          <span class="${row.page_hit_at_3 ? '' : 'eval-no'}">hit@3 <b>${row.page_hit_at_3 ? 'yes' : 'no'}</b></span>
        </div>
        ${row.cited_page_hit ? '' : `<div class="eval-miss">expected ${escapeHtml(formatPages(row.expected))} · retrieval hit@3 ${row.page_hit_at_3 ? 'yes' : 'no'}</div>`}
      </div>`).join('');
  } catch (error) {
    evalStatus.textContent = 'n/a';
    evalStatus.classList.add('warn');
    evalSummary.textContent = error.message;
    evalRows.innerHTML = '';
  }
}

async function upload(file) {
  const form = new FormData();
  form.append('file', file);
  const response = await fetch('/api/documents', { method: 'POST', body: form });
  const body = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(body.detail || 'Upload failed.');
  showDocument(body);
  messages.querySelectorAll('.turn').forEach((node) => node.remove());
}

async function ask(question) {
  if (!state.doc) {
    renderError('Load a document first.');
    return;
  }
  setBusy(true);
  const loader = document.createElement('div');
  loader.className = 'loading';
  loader.innerHTML = '<i></i><i></i><i></i><span>retrieving, then citing…</span>';
  messages.appendChild(loader);
  try {
    const response = await fetch('/api/ask', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ document_id: state.doc.document_id, question }),
    });
    const body = await response.json();
    if (!response.ok) throw new Error(body.detail || 'Ask failed.');
    loader.remove();
    renderTurn(question, body);
  } catch (error) {
    loader.remove();
    renderError(error.message);
  } finally {
    setBusy(false);
  }
}

askForm.addEventListener('submit', (event) => {
  event.preventDefault();
  const question = questionInput.value.trim();
  if (!question || state.busy) return;
  questionInput.value = '';
  ask(question);
});

fileInput.addEventListener('change', async () => {
  const file = fileInput.files?.[0];
  if (!file) return;
  try {
    await upload(file);
  } catch (error) {
    renderError(error.message);
  }
});

['dragenter', 'dragover'].forEach((name) => dropzone.addEventListener(name, (event) => {
  event.preventDefault();
  dropzone.classList.add('drag');
}));
['dragleave', 'drop'].forEach((name) => dropzone.addEventListener(name, (event) => {
  event.preventDefault();
  dropzone.classList.remove('drag');
}));
dropzone.addEventListener('drop', async (event) => {
  const file = event.dataTransfer?.files?.[0];
  if (!file) return;
  try { await upload(file); } catch (error) { renderError(error.message); }
});

sampleBtn.addEventListener('click', async () => {
  try {
    const doc = await loadDemo();
    questionInput.value = SUGGESTED[0];
    await ask(SUGGESTED[0]);
    return doc;
  } catch (error) { renderError(error.message); }
});

SUGGESTED.forEach((text) => {
  const chip = document.createElement('button');
  chip.type = 'button';
  chip.className = 'chip';
  chip.textContent = text;
  chip.addEventListener('click', () => { questionInput.value = text; questionInput.focus(); });
  suggestions.appendChild(chip);
});

(async function start() {
  loadEval();
  try {
    const health = await fetch('/api/health').then((r) => r.json());
    modeBadge.textContent = healthLabel(health);
  } catch { /* the badge is cosmetic */ }

  if (new URLSearchParams(location.search).get('demo') === '1') {
    try {
      await loadDemo();
      await ask(SUGGESTED[0]);
      await ask('What is the most common failure mode?');
      questionInput.value = '';
      messages.scrollTop = 0;
    } catch (error) { renderError(error.message); }
  }
})();
