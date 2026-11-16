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

function renderTurn(question, data) {
  const turn = document.createElement('div');
  turn.className = 'turn';
  turn.innerHTML = `
    <div class="q"><span>${escapeHtml(question)}</span></div>
    <div class="answer">
      <div class="answer-head">
        <span class="dot"></span>${data.mode === 'llm' ? 'LLM answer · citations checked' : 'extractive answer · no model call'}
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
  try {
    const health = await fetch('/api/health').then((r) => r.json());
    modeBadge.textContent = health.mode === 'llm'
      ? 'LLM mode · citations validated'
      : 'extractive · no key needed';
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
