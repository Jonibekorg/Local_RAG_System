{
const $ = id => document.getElementById(id);
const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; };
const SAMPLES = [
  'How many days per week can I work from home?',
  'Сколько дней отпуска положено сотруднику?',
  'Tushlik tanaffusi soat nechada?',
  'What is the budget for a laptop?',
  'What is the tyre pressure of a Boeing 747?'
];
const BATCH = 6;
let doc = null, job = 0, busy = false, log = [], open = null;   // doc = {name, blocks, chunks, vectors}

const say = (text, bad) => { $('status').textContent = text; $('status').classList.toggle('bad', !!bad); };
async function api(path, body) {
  let r;
  try { r = await fetch('/api/' + path, body === undefined ? {} : body instanceof Blob ? { method: 'POST', body } :
    { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(body) }); }
  catch { throw new Error('The server could not be reached. Check your connection and try again.'); }
  if (r.ok) return r.json();
  let d; try { d = (await r.json()).detail; } catch { }
  throw new Error(typeof d === 'string' ? d : r.status === 413 ? 'This file is larger than 4 MB. Remove some pictures and try again.' : 'Something went wrong on the server. Try again in a moment.');
}
const pick = c => ({ id: c.id, text: c.text, heading: c.heading, file: c.file });

/* ---------- the document ---------- */
function drawPaper() {
  const paper = $('paper'); paper.textContent = '';
  let shown = [];
  doc.blocks.forEach((b, i) => {
    const path = b.heading ? b.heading.split(' > ') : [];
    path.forEach((h, d) => { if (shown[d] !== h) { paper.append(el(d === 0 ? 'h2' : d === 1 ? 'h3' : 'h4', '', h)); shown = shown.slice(0, d); shown[d] = h; } });
    shown = shown.slice(0, path.length);
    const p = el('p', b.kind === 'table' ? 'table' : b.kind === 'para' ? '' : 'aside'); p.dataset.i = i;
    p.append(el('span', 'x', b.text)); paper.append(p);
  });
  paper.scrollTop = 0;
  // Which blocks belong to which passage. A long paragraph can be split over several passages.
  doc.map = doc.chunks.map(c => {
    const lines = c.text.split('\n');
    return doc.blocks.flatMap((b, i) => (!c.heading || b.heading.startsWith(c.heading)) &&
      (c.text.includes(b.text) || lines.some(l => l.length > 20 && b.text.includes(l))) ? [i] : []);
  });
  $('docname').textContent = doc.sample ? 'the sample handbook' : doc.name;
  $('size').textContent = doc.chunks.length + (doc.chunks.length === 1 ? ' passage' : ' passages');
  $('back').hidden = !!doc.sample; $('samples').hidden = !doc.sample;
}
function mark(qa, focus) {
  for (const p of $('paper').querySelectorAll('p')) p.classList.remove('cited', 'now');
  for (const n of $('paper').querySelectorAll('.no')) n.remove();
  if (!qa) return;
  const at = i => $('paper').querySelector(`p[data-i="${i}"]`);
  for (const s of [...qa.sources].sort((a, b) => a.cited - b.cited)) {
    const ps = (doc.map[s.id] || []).map(at).filter(Boolean);
    for (const p of ps) p.classList.toggle('cited', s.cited);
    if (s.cited && ps[0]) ps[0].prepend(el('b', 'no', s.rank));
    if (s.rank === focus) {
      for (const p of ps) p.classList.add('now');
      ps[0]?.scrollIntoView({ block: 'center' });
    }
  }
}

/* ---------- answers ---------- */
const NOT_FOUND = /couldn['’]t find this in the documents/i;
function answerNodes(qa, box) {
  const known = new Set(qa.sources.map(s => s.rank));
  for (const line of qa.answer.split(/\n+/).filter(Boolean)) {
    const p = el('p', 'a');
    for (const part of line.replace(/^\s*[-*]\s+/, '• ').split(/(\[\d+\]|\*\*[^*]+\*\*)/)) {
      const n = part.match(/^\[(\d+)\]$/);
      if (n && known.has(+n[1])) {
        const b = el('button', 'cite', n[1]); b.type = 'button'; b.setAttribute('aria-label', 'Show passage ' + n[1]);
        b.onclick = () => { open = qa; mark(qa, +n[1]); }; p.append(b);
      } else p.append(/^\*\*/.test(part) ? el('b', '', part.slice(2, -2)) : part);
    }
    box.append(p);
  }
}
function drawAnswers() {
  const root = $('answers'); root.textContent = '';
  log.forEach((qa, i) => {
    const box = el('div', 'qa' + (i ? ' old' : '')); box.append(el('h2', '', qa.question));
    if (qa.answer) answerNodes(qa, box);
    else box.append(el('p', 'a', 'The answer model is not connected yet. These are the closest passages.'));
    const none = qa.answer && NOT_FOUND.test(qa.answer);
    if (!i) {
      const list = el('div', 'found');
      list.append(el('p', '', none ? 'Closest passages, none of which answers this' : 'Passages the search found, with their similarity to the question'));
      for (const s of qa.sources) {
        const c = doc.chunks.find(c => c.id === s.id), b = el('button', s.cited ? 'cited' : ''); b.type = 'button';
        const bar = el('span', 'b'), fill = el('i'); fill.style.width = Math.max(0, Math.min(1, s.score)) * 100 + '%'; bar.append(fill);
        b.append(el('span', 'n', s.rank), el('span', 't', c.heading.includes(' > ') ? c.heading.split(' > ').pop() : c.text), bar, el('span', 's', s.score.toFixed(2)));
        b.onclick = () => { open = qa; mark(qa, s.rank); }; list.append(b);
      }
      box.append(list);
    }
    box.append(el('p', 'note', qa.saved ? 'Saved answer from an earlier run of this app.' : `Answered live in ${qa.seconds.toFixed(1)} s.`));
    root.append(box);
  });
}
function show(qa, quiet) { log = [qa, ...log.filter(x => x.question !== qa.question)].slice(0, 8); open = qa; drawAnswers(); mark(qa, quiet || !matchMedia('(min-width:901px)').matches ? null : qa.sources.find(s => s.cited)?.rank); }

async function ask(question) {
  question = question.trim();
  if (!question) { $('q').focus(); return say('Type a question first.'); }
  if (busy || !doc?.vectors) return;
  const id = job, saved = doc.sample && (window.DEMO?.answers || []).find(a => a.question === question);
  if (saved) { say(''); return show({ ...saved, saved: true }); }
  lock(true); say('Searching the document and writing an answer.');
  const slow = setTimeout(() => say('Still working. The first question after a quiet period takes longer, because the server has to start.'), 6000);
  try {
    const r = await api('ask', { question, chunks: doc.chunks.map(pick), vectors: doc.vectors });
    if (id === job) { say(''); show({ question, ...r }); }
  } catch (e) { if (id === job) say(e.message, true); }
  clearTimeout(slow); if (id === job) lock(false);
}
function lock(on) { busy = on; $('go').disabled = on; for (const b of $('samples').children) b.disabled = on; }

/* ---------- opening a document ---------- */
async function use(next, vectors) {
  const id = ++job; doc = next; log = []; open = null; drawAnswers(); drawPaper(); lock(true);
  try {
    if (!vectors) {
      vectors = [];
      for (let i = 0; i < doc.chunks.length; i += BATCH) {
        say(i ? `Indexing the document, ${i} of ${doc.chunks.length} passages done.` : 'Indexing the document.');
        vectors.push(...(await api('embed', { chunks: doc.chunks.slice(i, i + BATCH).map(pick) })).vectors);
        if (id !== job) return;
      }
    }
    doc.vectors = vectors; lock(false); say(doc.sample ? '' : 'Ready. Ask anything about this document.');
  } catch (e) { if (id === job) say(e.message, true); }
}
async function sample() {
  const D = window.DEMO;
  await use({ ...D.doc, sample: true }, D.vectors);
  if (D.answers?.[0]) show({ ...D.answers[0], saved: true }, true);
}
async function upload(f) {
  if (!/\.docx$/i.test(f.name)) return say('Only .docx files work here. Open the file in Word and save it as .docx first.', true);
  if (f.size > 4e6) return say('This file is larger than 4 MB. Remove some pictures and try again.', true);
  const id = ++job; lock(true); say('Reading the document.');
  try { const d = await api('parse?name=' + encodeURIComponent(f.name), f); if (id === job) await use(d); }
  catch (e) { if (id === job) { say(e.message, true); lock(!doc?.vectors); } }
}

$('samples').append(...SAMPLES.map(q => { const b = el('button', '', q); b.type = 'button'; b.onclick = () => ask(q); return b; }));
$('form').onsubmit = e => { e.preventDefault(); ask($('q').value); };
$('q').onkeydown = e => { if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) { e.preventDefault(); ask($('q').value); } };
$('file').onchange = e => { if (e.target.files[0]) upload(e.target.files[0]); e.target.value = ''; };
$('back').onclick = sample;
addEventListener('dragover', e => { e.preventDefault(); $('reader').classList.add('drop'); });
addEventListener('dragleave', e => { if (!e.relatedTarget) $('reader').classList.remove('drop'); });
addEventListener('drop', e => { e.preventDefault(); $('reader').classList.remove('drop'); if (e.dataTransfer.files[0]) upload(e.dataTransfer.files[0]); });
sample();
fetch('/api/health?warm=1').catch(() => { });      // wakes the server while the visitor reads
}
