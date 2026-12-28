// What every part of the page shares: element and table helpers, browser storage, the page's state,
// and the buttons that copy, download, submit and delete result cards. It imports no other module
// in this folder.

import { submissionText } from '../community.js';
import { textLongEnough } from '../signals.js';
import { MAX_UNIT } from '../workunits.js';

export const REPO = 'https://github.com/davidmdrpi/EIatHome';
export const BACKEND_NAMES = { webgpu: 'WebGPU', webgl: 'WebGL', wasm: 'WebAssembly', cpu: 'plain JS' };
export const $ = (id) => document.getElementById(id);

// In the private claude.ai preview the viewer owns the theme and file downloads are blocked.
export const PREVIEW = document.querySelector('meta[name="eiathome-host"]')?.content === 'claude-artifact';

// Tables are built with textContent, so text from slice manifests or browser storage is
// always shown literally and never parsed as HTML.
export function makeRow(cells, tag = 'td') {
  const tr = document.createElement('tr');
  for (const value of cells) {
    const cell = document.createElement(tag);
    if (tag === 'th') cell.scope = 'col';
    cell.textContent = String(value ?? '');
    tr.append(cell);
  }
  return tr;
}

export function fillTable(table, header, rows) {
  const head = document.createElement('thead');
  head.append(makeRow(header, 'th'));
  const body = document.createElement('tbody');
  body.append(...rows.map((cells) => makeRow(cells)));
  table.replaceChildren(head, body);
}

export function element(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
}

// Browser storage is a convenience only: everything works without it.
export const store = {
  get(key, fallback) {
    try {
      const value = localStorage.getItem(`eiathome.${key}`);
      return value === null ? fallback : JSON.parse(value);
    } catch {
      return fallback;
    }
  },
  set(key, value) {
    try {
      localStorage.setItem(`eiathome.${key}`, JSON.stringify(value));
    } catch {
      // storage unavailable: ignore
    }
  },
};

// The visitor's own Rosetta text, or '' for the default one. Earlier versions kept texts too short
// to use.
function savedText() {
  const text = store.get('rosettaText', '');
  return typeof text === 'string' && textLongEnough(text) ? text : '';
}

export const state = {
  family: 'tone',
  sample: null, // the random sky sample's slice, while its family is selected
  pendingTokens: null, // the family whose token model the sample trains once Track A is done
  runFocus: null, // the sample Track A's last run showed, as { id, title } (see sampleCaption)
  slices: [],
  sliceSource: null, // 'site' | 'files' | null
  running: null, // 'lab' | 'unit' | 'tokens' | 'merge' | null
  losses: [],
  lastEpoch: null,
  lastProbe: null,
  trainedFamily: null,
  trackb: null,
  card: null,
  issue: null, // the card's GitHub issue link: { url, prefilled }
  stopLoop: false,
  text: savedText(),
  results: store.get('results', []),
  theme: store.get('theme', 'auto'),
};

// Lets the keyboard scroll a wide table in its .table-wrap: it takes focus only while it overflows.
const wrapSizes = new ResizeObserver((entries) => {
  for (const { target } of entries) {
    const wrap = target.closest('.table-wrap');
    if (!wrap) continue;
    if (wrap.scrollWidth > wrap.clientWidth) wrap.tabIndex = 0;
    else wrap.removeAttribute('tabindex');
  }
});
export function scrollable(wrap) {
  wrapSizes.observe(wrap);
  for (const table of wrap.querySelectorAll('table')) wrapSizes.observe(table);
}

export function legend(beforeCanvas, series) {
  let el = beforeCanvas.previousElementSibling;
  if (!el?.classList.contains('legend')) {
    el = document.createElement('div');
    el.className = 'legend';
    beforeCanvas.before(el);
  }
  el.innerHTML = series.map((s) => `<span><span class="key" style="background:var(${s.color})"></span>${s.name}</span>`).join('');
}

export const randomUnit = () => Math.floor(Math.random() * (MAX_UNIT + 1));

export function download(name, data) {
  const url = URL.createObjectURL(new Blob([JSON.stringify(data, null, 2)], { type: 'application/json' }));
  const a = Object.assign(document.createElement('a'), { href: url, download: name });
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

// The submit link opens the issue in a new tab. The card also goes on the clipboard: a card too
// long for a link is pasted from there, and so is any card GitHub drops while the volunteer signs
// in. Compact, like the link: pretty-printed, a card ingestion accepts can exceed its size limit.
export function onSubmit(current, boxId, say) {
  return () => {
    const { card, issue } = current();
    const text = submissionText(card);
    const copied = navigator.clipboard ? navigator.clipboard.writeText(text) : Promise.reject(new Error('no clipboard'));
    copied.then(
      () => say(issue.prefilled
        ? 'Opened a GitHub issue with the card filled in. The card is also on your clipboard, in case GitHub asks you to sign in first.'
        : 'This card is too long to fill in automatically, so it’s on your clipboard: paste it into the empty json block of the GitHub issue.'),
      () => {
        if (issue.prefilled) return say('Opened a GitHub issue with the card filled in.');
        const box = $(boxId);
        box.value = text;
        box.hidden = false;
        box.select();
        say('This card is too long to fill in automatically, and your browser blocked copying, so the text to paste is selected below: press Ctrl+C or ⌘C and paste it into the empty json block of the GitHub issue.', true);
      },
    );
  };
}

export function onCopy(current, preId, say) {
  return () => {
    navigator.clipboard.writeText(JSON.stringify(current(), null, 2)).then(
      () => say('Result card copied.'),
      () => {
        getSelection().selectAllChildren($(preId));
        say('Your browser blocked copying, so the card is selected: press Ctrl+C or ⌘C.');
      },
    );
  };
}

// Two-step confirmation on the page itself (some hosts block confirm() dialogs).
export function onConfirmedClick(button, action) {
  let timer;
  const label = button.textContent;
  return () => {
    if (!button.dataset.armed) {
      button.dataset.armed = 'yes';
      button.textContent = 'Click again to delete all';
      timer = setTimeout(() => {
        delete button.dataset.armed;
        button.textContent = label;
      }, 4000);
      return;
    }
    clearTimeout(timer);
    delete button.dataset.armed;
    button.textContent = label;
    action();
  };
}

export const plural = (n, word) => `${n.toLocaleString()} ${word}${n === 1 ? '' : 's'}`;
export const pct = (v, digits = 0) => `${(100 * v).toFixed(digits)}%`;

export function link(text, href) {
  const a = element('a', text);
  a.href = href;
  a.target = '_blank';
  a.rel = 'noopener';
  return a;
}
