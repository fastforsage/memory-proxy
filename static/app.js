/* memory-proxy web chat.
 * Без зависимостей и сборки: чат ходит в тот же прокси по OpenAI-совместимому API (/v1/chat/completions).
 * Вся история отправляется целиком, а сжатие старых ходов (эпохи, саммари, память) делает прокси.
 */
'use strict';

// ─────────────────────────── настройки в браузере ───────────────────────────
const CFG_KEY = 'memory-proxy.chat.v1';
const CHATS_KEY = 'memory-proxy.chats.v1';

/** Ответ без max_tokens некоторые бэкенды (llama.cpp с маленьким predict) обрывают на первых токенах. */
const DEFAULT_MAX_TOKENS = 2048;

const DEFAULTS = {
  proxy: '',          // '' → тот же origin, с которого открыт /chat
  apiKey: '',
  backend: '',        // '' → значение из LLAMA_URL на сервере
  model: '',
  temperature: 0.7,
  maxTokens: 0,
  system: '',
  infinite: true,
  autoContinue: true,
  window: 40,
  theme: 'auto',
};

function loadConfig() {
  try {
    const saved = JSON.parse(localStorage.getItem(CFG_KEY) || '{}');
    return { ...DEFAULTS, ...(saved && typeof saved === 'object' ? saved : {}) };
  } catch { return { ...DEFAULTS }; }
}
let CFG = loadConfig();

function saveConfig() {
  try { localStorage.setItem(CFG_KEY, JSON.stringify(CFG)); } catch { /* приватный режим */ }
}

// ─────────────────────────── состояние чатов ───────────────────────────
/** Чат: {id, title, createdAt, updatedAt, messages: [{role, content, ts, tag?}]} */
let chats = [];
let activeId = null;
let server = { reachable: null, models: [], version: '', authRequired: false, editable: true, backend: '' };
let abortCtrl = null;
let busy = false;

const $ = (sel) => document.querySelector(sel);
const el = (tag, cls, text) => {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (text != null) n.textContent = text;
  return n;
};

function loadChats() {
  try {
    const raw = JSON.parse(localStorage.getItem(CHATS_KEY) || '[]');
    chats = Array.isArray(raw) ? raw.filter(c => c && c.id && Array.isArray(c.messages)) : [];
  } catch { chats = []; }
  activeId = chats.length ? chats[0].id : null;
}
function saveChats() {
  try { localStorage.setItem(CHATS_KEY, JSON.stringify(chats)); } catch (e) { toast('Не удалось сохранить чат: localStorage переполнен', true); }
}
const activeChat = () => chats.find(c => c.id === activeId) || null;
const newId = () => 'c' + Date.now().toString(36) + Math.random().toString(36).slice(2, 7);

function createChat() {
  const chat = { id: newId(), title: 'Новый чат', createdAt: Date.now(), updatedAt: Date.now(), messages: [] };
  chats.unshift(chat);
  activeId = chat.id;
  saveChats();
  return chat;
}

function ensureChat() {
  return activeChat() || createChat();
}

function titleFrom(text) {
  const t = text.replace(/\s+/g, ' ').trim();
  return t.length > 48 ? t.slice(0, 47) + '…' : (t || 'Новый чат');
}

// ─────────────────────────── сеть ───────────────────────────
function proxyBase() {
  const p = (CFG.proxy || '').trim().replace(/\/+$/, '');
  return p || location.origin;
}
function headers() {
  const h = { 'Content-Type': 'application/json' };
  if (CFG.apiKey) h['Authorization'] = 'Bearer ' + CFG.apiKey;
  return h;
}

async function api(path, opts = {}) {
  const res = await fetch(proxyBase() + path, {
    ...opts,
    headers: { ...headers(), ...(opts.headers || {}) },
  });
  let data = null;
  try { data = await res.json(); } catch { /* не JSON */ }
  if (!res.ok) {
    const msg = (data && (data.error?.message || data.detail)) || `HTTP ${res.status}`;
    const err = new Error(msg);
    err.status = res.status;
    throw err;
  }
  return data;
}

async function refreshServer() {
  setStatus('wait', 'проверяю…');
  try {
    const cfg = await api('/api/web/config');
    server.reachable = cfg.backend?.reachable !== false;
    server.models = cfg.models || [];
    server.version = cfg.version || '';
    server.authRequired = !!cfg.auth_required;
    server.editable = cfg.backend?.editable !== false;
    server.backend = cfg.backend?.url || '';
    const n = server.reachable
      ? (server.models.length ? `подключено · ${server.models.length} модел.` : 'подключено')
      : 'модель недоступна';
    setStatus(server.reachable ? 'ok' : 'bad', n);
    $('#brand-sub').textContent = `чат с долгой памятью · v${server.version || '?'}`;
    if (!CFG.model && server.models.length) {
      CFG.model = server.models[0];
      saveConfig();
    }
    renderBadges();
    fillModelList();
    fillSettingsInputs();
  } catch (e) {
    setStatus('bad', e.status === 401 ? 'нужен API-ключ' : 'прокси недоступен');
    renderBadges();
    showBanner(e.status === 401
      ? 'Прокси требует API-ключ. Откройте «Настройки» и вставьте его.'
      : `Не удалось связаться с прокси: ${e.message}`, e.status === 401 ? 'settings' : 'retry');
  }
}

function setStatus(kind, text) {
  $('#status-dot').className = 'dot ' + kind;
  $('#status-text').textContent = text;
}

// ─────────────────────────── минимальный markdown ───────────────────────────
function escapeHtml(s) {
  return s.replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
}

/** Инлайн-разметка. Вход — сырой текст: сначала экранируем, потом расставляем теги. */
function inlineMd(raw) {
  let s = escapeHtml(String(raw ?? ''));
  // код `x` — содержимое уже экранировано
  s = s.replace(/`([^`]+)`/g, (_, c) => `<code>${c}</code>`);
  // жирный и курсив
  s = s.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');
  s = s.replace(/(^|[^*\w])\*([^*\n]+)\*(?!\*)/g, '$1<em>$2</em>');
  s = s.replace(/(^|[^_\w])_([^_\n]+)_(?!_)/g, '$1<em>$2</em>');
  // ссылки (только http/https); &amp; в адресе возвращаем к &
  const href = (u) => u.replace(/&amp;/g, '&');
  s = s.replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g,
                (_, text, url) => `<a href="${href(url)}" target="_blank" rel="noopener noreferrer">${text}</a>`);
  s = s.replace(/(^|[\s(])(https?:\/\/[^\s<)]+)/g,
                (_, pre, url) => `${pre}<a href="${href(url)}" target="_blank" rel="noopener noreferrer">${url}</a>`);
  return s;
}

function renderMarkdown(text) {
  const out = [];
  const lines = String(text ?? '').replace(/\r\n/g, '\n').split('\n');
  let i = 0;

  const flushParagraph = (buf) => {
    if (!buf.length) return;
    out.push('<p>' + buf.map(inlineMd).join('<br>') + '</p>');
    buf.length = 0;
  };
  const para = [];

  while (i < lines.length) {
    const line = lines[i];

    // блок кода ```
    const fence = line.match(/^```(\w*)\s*$/);
    if (fence) {
      flushParagraph(para);
      const lang = fence[1] || '';
      const body = [];
      i++;
      while (i < lines.length && !/^```\s*$/.test(lines[i])) body.push(lines[i++]);
      i++; // закрывающий ```
      out.push(`<pre><code${lang ? ` class="language-${escapeHtml(lang)}"` : ''}>${escapeHtml(body.join('\n'))}</code></pre>`);
      continue;
    }

    // заголовок
    const h = line.match(/^(#{1,4})\s+(.*)$/);
    if (h) {
      flushParagraph(para);
      const lvl = h[1].length;
      out.push(`<h${lvl}>${inlineMd(h[2])}</h${lvl}>`);
      i++;
      continue;
    }

    // разделитель
    if (/^\s*([-*_])\1{2,}\s*$/.test(line)) {
      flushParagraph(para);
      out.push('<hr>');
      i++;
      continue;
    }

    // списки
    const ul = line.match(/^\s*[-*+]\s+(.*)$/);
    const ol = line.match(/^\s*\d+[.)]\s+(.*)$/);
    if (ul || ol) {
      flushParagraph(para);
      const ordered = !!ol;
      out.push(ordered ? '<ol>' : '<ul>');
      while (i < lines.length) {
        const m = lines[i].match(ordered ? /^\s*\d+[.)]\s+(.*)$/ : /^\s*[-*+]\s+(.*)$/);
        if (!m) break;
        out.push('<li>' + inlineMd(m[1]) + '</li>');
        i++;
      }
      out.push(ordered ? '</ol>' : '</ul>');
      continue;
    }

    // цитата
    if (/^\s*>\s?/.test(line)) {
      flushParagraph(para);
      const body = [];
      while (i < lines.length && /^\s*>\s?/.test(lines[i])) body.push(lines[i++].replace(/^\s*>\s?/, ''));
      out.push('<blockquote>' + body.map(inlineMd).join('<br>') + '</blockquote>');
      continue;
    }

    // пустая строка — конец абзаца
    if (!line.trim()) { flushParagraph(para); i++; continue; }

    para.push(line);
    i++;
  }
  flushParagraph(para);
  return out.join('');
}

/** Убирает из показа рассуждения  модели. */
function stripThink(text) {
  return String(text || '').replace(/<think\b[^>]*>[\s\S]*?<\/think>/gi, '').trim();
}

// ─────────────────────────── отрисовка ───────────────────────────
const tplMsg = $('#tpl-msg');

function renderChatList() {
  const box = $('#chats');
  box.innerHTML = '';
  if (!chats.length) {
    box.append(el('div', 'chats-empty', 'Пока пусто. Начните разговор.'));
    return;
  }
  for (const c of chats) {
    const item = el('button', 'chat-item' + (c.id === activeId ? ' active' : ''));
    item.type = 'button';
    item.title = c.title;
    const t = el('span', 't', c.title);
    const n = el('span', 'n', c.messages.length ? String(c.messages.length) : '');
    const del = el('button', 'del', '🗑');
    del.type = 'button';
    del.title = 'Удалить чат';
    del.addEventListener('click', (e) => { e.stopPropagation(); deleteChat(c.id); });
    item.append(t, n, del);
    item.addEventListener('click', () => selectChat(c.id));
    box.append(item);
  }
}

function renderBadges() {
  const bm = $('#badge-model');
  bm.textContent = CFG.model || 'модель не выбрана';
  bm.title = 'Модель: ' + (CFG.model || '—');
  const bmem = $('#badge-mem');
  bmem.textContent = CFG.infinite ? '∞ память' : `окно ${CFG.window}`;
  bmem.title = CFG.infinite
    ? 'Бесконечный чат: вся история уходит в прокси, старые ходы он сжимает в саммари'
    : 'Бесконечный чат выключен: в модель уходят только последние ходы';
  bmem.classList.toggle('off', !CFG.infinite);
}

function emptyState() {
  const wrap = el('div', 'empty-state');
  wrap.append(el('div', 'big', '🧠'));
  wrap.append(el('h2', 'h', 'Чат с долгой памятью'));
  wrap.append(el('p', '', 'Задайте вопрос — прокси запомнит факты о вас и подставит их в следующие ответы. Режим «∞ память» держит разговор сколь угодно долгим.'));
  const chips = el('div', 'chips');
  for (const [label, text] of [
    ['/facts — что ты обо мне помнишь?', '/facts'],
    ['Как подключить Open WebUI?', 'Как подключить memory-proxy к Open WebUI?'],
    ['Расскажи о себе', 'Привет! Расскажи, что ты умеешь и чем отличаешься от обычного чата.'],
  ]) {
    const chip = el('button', 'chip', label);
    chip.type = 'button';
    chip.addEventListener('click', () => { $('#input').value = text; autosize(); $('#input').focus(); });
    chips.append(chip);
  }
  wrap.append(chips);
  return wrap;
}

function messageNode(msg, index) {
  const node = tplMsg.content.firstElementChild.cloneNode(true);
  const isUser = msg.role === 'user';
  node.classList.add(isUser ? 'user' : 'assistant');
  if (msg.error) node.classList.add('error');
  node.querySelector('.avatar').textContent = isUser ? '🙂' : '🧠';
  node.querySelector('.who').textContent = isUser ? 'Вы' : (CFG.model || 'Модель');
  node.querySelector('.time').textContent = msg.ts ? new Date(msg.ts).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }) : '';
  const tag = node.querySelector('.tag');
  tag.textContent = msg.tag || (msg.continued ? 'продолжение' : '');

  const bubble = node.querySelector('.bubble');
  const content = msg.error ? msg.content : stripThink(msg.content);
  if (isUser) bubble.textContent = content;
  else { bubble.classList.toggle('typing', !!msg.streaming); bubble.innerHTML = renderMarkdown(content); }

  const actions = node.querySelector('.msg-actions');
  const regen = actions.querySelector('[data-act="regenerate"]');
  if (isUser) regen.remove();
  if (msg.streaming || busy) actions.remove();
  actions.querySelector('[data-act="copy"]').addEventListener('click', () => copyText(msg.content));
  if (regen) regen.addEventListener('click', () => regenerate(index));
  actions.querySelector('[data-act="delete"]').addEventListener('click', () => {
    const chat = activeChat();
    if (!chat) return;
    chat.messages.splice(index, 1);
    chat.updatedAt = Date.now();
    saveChats(); renderChatList(); renderMessages();
  });
  return node;
}

function renderMessages({ keepScroll = false } = {}) {
  const box = $('#messages');
  const prevScroll = box.scrollTop;
  box.innerHTML = '';
  const chat = activeChat();
  $('#chat-title').textContent = chat ? chat.title : 'Новый чат';

  if (!chat || !chat.messages.length) {
    box.append(emptyState());
    return;
  }
  const thread = el('div', 'thread');
  chat.messages.forEach((m, i) => thread.append(messageNode(m, i)));
  box.append(thread);
  if (keepScroll) box.scrollTop = prevScroll; else scrollToBottom(false);
}

function scrollToBottom(smooth = true) {
  const box = $('#messages');
  requestAnimationFrame(() => {
    box.scrollTo({ top: box.scrollHeight, behavior: smooth ? 'smooth' : 'auto' });
  });
}

function nearBottom() {
  const box = $('#messages');
  return box.scrollHeight - box.scrollTop - box.clientHeight < 120;
}

function updateStreamingNode() {
  const chat = activeChat();
  if (!chat) return;
  const box = $('#messages');
  const thread = box.querySelector('.thread');
  if (!thread) return;
  const last = chat.messages[chat.messages.length - 1];
  if (!last) return;
  const follow = nearBottom();
  const node = thread.lastElementChild;
  if (!node) return;
  node.querySelector('.avatar').textContent = last.role === 'user' ? '🙂' : '🧠';
  node.querySelector('.who').textContent = last.role === 'user' ? 'Вы' : (CFG.model || 'Модель');
  const bubble = node.querySelector('.bubble');
  const content = stripThink(last.content);
  bubble.classList.toggle('typing', !!last.streaming);
  bubble.innerHTML = renderMarkdown(content);
  node.querySelector('.tag').textContent = last.tag || (last.continued ? 'продолжение' : '');
  if (follow) scrollToBottom(false);
}

function selectChat(id) {
  if (busy) { toast('Дождитесь конца ответа или остановите его', true); return; }
  activeId = id;
  document.body.classList.remove('sidebar-open');
  renderChatList();
  renderMessages();
}

function deleteChat(id) {
  const chat = chats.find(c => c.id === id);
  if (!chat) return;
  if (chat.messages.length && !confirm(`Удалить «${chat.title}»? Сообщения в базе прокси останутся (/forget удаляет только факты).`)) return;
  chats = chats.filter(c => c.id !== id);
  if (activeId === id) activeId = chats.length ? chats[0].id : null;
  saveChats(); renderChatList(); renderMessages();
}

// ─────────────────────────── отправка ───────────────────────────
function buildRequestMessages(chat) {
  let history = chat.messages.filter(m => !m.error);
  if (!CFG.infinite && CFG.window > 0) {
    // только последние ходы: по границе хода пользователя, чтобы не разрывать пару
    const keep = Math.max(2, CFG.window);
    let start = Math.max(0, history.length - keep);
    while (start > 0 && history[start].role !== 'user') start--;
    history = history.slice(start);
  }
  const msgs = [];
  if (CFG.system.trim()) msgs.push({ role: 'system', content: CFG.system.trim() });
  for (const m of history) msgs.push({ role: m.role, content: m.content });
  return msgs;
}

function setBusy(v) {
  busy = v;
  const btn = $('#btn-send');
  btn.classList.toggle('stop', v);
  btn.disabled = false;
  btn.textContent = v ? '■' : '➤';
  btn.title = v ? 'Остановить' : 'Отправить';
  $('#input').disabled = v && false;
}

function chatIdHeader(chat) {
  // прокси привязывает историю к чату по заголовку — необязательно, но ускоряет привязку
  return { 'X-OpenWebUI-Chat-Id': 'web-' + chat.id };
}

async function postCompletion(chat, messages, { signal } = {}) {
  const body = {
    model: CFG.model || undefined,
    messages,
    stream: true,
  };
  if (CFG.temperature != null) body.temperature = Number(CFG.temperature);
  body.max_tokens = CFG.maxTokens > 0 ? Number(CFG.maxTokens) : DEFAULT_MAX_TOKENS;

  const res = await fetch(proxyBase() + '/v1/chat/completions', {
    method: 'POST',
    headers: { ...headers(), ...chatIdHeader(chat) },
    body: JSON.stringify(body),
    signal,
  });

  if (!res.ok) {
    let msg = `HTTP ${res.status}`;
    try {
      const j = await res.json();
      msg = j.error?.message || j.detail || msg;
    } catch { /* ignore */ }
    if (res.status === 401) msg = 'Прокси требует API-ключ (настройки → API-ключ). ' + msg;
    const err = new Error(msg);
    err.status = res.status;
    throw err;
  }
  return res;
}

/** Читает SSE-поток и отдаёт (delta, finish_reason) через onChunk. */
async function readStream(res, onChunk) {
  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buf = '';
  let finish = null;
  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buf += decoder.decode(value, { stream: true });
    let idx;
    while ((idx = buf.indexOf('\n')) >= 0) {
      const line = buf.slice(0, idx).replace(/\r$/, '');
      buf = buf.slice(idx + 1);
      if (!line.startsWith('data:')) continue;
      const data = line.slice(5).trim();
      if (!data || data === '[DONE]') continue;
      let json;
      try { json = JSON.parse(data); } catch { continue; }
      if (json.error) {
        const err = new Error(json.error.message || 'Ошибка бэкенда');
        err.stream = true;
        throw err;
      }
      const choice = json.choices?.[0] || {};
      const delta = choice.delta || {};
      finish = choice.finish_reason || finish;
      const text = delta.content || '';
      if (text) onChunk(text);
    }
  }
  return finish;
}

async function runTurn(chat, { signal }) {
  const assistant = { role: 'assistant', content: '', ts: Date.now(), streaming: true };
  chat.messages.push(assistant);
  renderMessages();
  updateStreamingNode();

  const append = (text) => {
    assistant.content += text;
    chat.updatedAt = Date.now();
    updateStreamingNode();
  };

  let rounds = 0;
  let finish = null;
  while (rounds < 8) {
    rounds++;
    const messages = buildRequestMessages(chat);
    let res;
    try {
      res = await postCompletion(chat, messages, { signal });
    } catch (e) {
      if (rounds > 1 && assistant.content) break;   // бэкенд не умеет продолжать — оставляем что есть
      throw e;
    }
    finish = await readStream(res, append);
    // автопродолжение: модель упёрлась в лимит токенов. История заканчивается ответом ассистента —
    // бэкенд продолжает его с того места, где оборвался.
    if (finish === 'length' && CFG.autoContinue) {
      assistant.continued = true;
      if (!assistant.content.endsWith('\n')) assistant.content += '\n';
      saveChats();
      continue;
    }
    break;
  }
  assistant.streaming = false;
  if (finish === 'length') {
    assistant.tag = rounds >= 8 ? 'лимит автопродолжений' : 'обрезано, лимит токенов';
  }
  saveChats();
  updateStreamingNode();
  return finish;
}

async function send(text) {
  if (busy) { stopGeneration(); return; }
  const content = (text ?? $('#input').value).trim();
  if (!content) return;
  if (!CFG.model && server.models.length) {
    CFG.model = server.models[0];       // бэкенд сам подсказал модель — не заставляем идти в настройки
    saveConfig();
  }
  const chat = ensureChat();
  if (chat.messages.length === 0) chat.title = titleFrom(content);
  chat.messages.push({ role: 'user', content, ts: Date.now() });
  chat.updatedAt = Date.now();
  $('#input').value = '';
  autosize();
  saveChats(); renderChatList(); renderMessages();
  await generate(chat);
}

async function generate(chat) {
  abortCtrl = new AbortController();
  setBusy(true);
  try {
    await runTurn(chat, { signal: abortCtrl.signal });
    clearBanner();
  } catch (e) {
    const last = chat.messages[chat.messages.length - 1];
    const partial = last && last.role === 'assistant' ? last : null;
    if (partial) partial.streaming = false;
    if (e.name === 'AbortError') {
      if (partial) { partial.tag = 'остановлено'; if (!partial.content) chat.messages.pop(); }
      toast('Остановлено');
    } else {
      // пустой незавершённый ответ заменяем сообщением об ошибке; начатый — оставляем как есть
      if (partial && !partial.content) chat.messages.pop();
      chat.messages.push({ role: 'assistant', content: '⚠️ ' + e.message, error: true, ts: Date.now() });
      if (e.status === 401) showBanner('Прокси требует API-ключ.', 'settings');
      else if (e.status === 502 || e.status === 504) showBanner('Модель недоступна. Проверьте адрес бэкенда в настройках.', 'settings');
    }
    saveChats();
  } finally {
    abortCtrl = null;
    setBusy(false);
    if (activeChat() === chat) renderMessages();
    renderChatList();
  }
}

function stopGeneration() {
  if (abortCtrl) abortCtrl.abort();
}

async function regenerate(index) {
  if (busy) return;
  const chat = activeChat();
  if (!chat) return;
  // ищем ближайший вопрос пользователя перед ответом
  let q = index - 1;
  while (q >= 0 && chat.messages[q].role !== 'user') q--;
  if (q < 0) return;
  chat.messages = chat.messages.slice(0, q + 1);
  saveChats(); renderMessages();
  await generate(chat);
}

// ─────────────────────────── баннеры и тосты ───────────────────────────
function showBanner(text, action) {
  clearBanner();
  const b = el('div', 'banner');
  b.id = 'banner';
  b.textContent = text;
  if (action === 'settings') {
    const btn = el('button', 'link', 'Настройки');
    btn.addEventListener('click', openSettings);
    b.append(btn);
  } else if (action === 'retry') {
    const btn = el('button', 'link', 'Повторить');
    btn.addEventListener('click', () => { clearBanner(); refreshServer(); });
    b.append(btn);
  }
  $('#messages').prepend(b);
}
function clearBanner() { const b = $('#banner'); if (b) b.remove(); }

let toastTimer = null;
function toast(text, bad = false) {
  const t = $('#toast');
  t.textContent = text;
  t.classList.toggle('bad', !!bad);
  t.classList.add('show');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => t.classList.remove('show'), 2600);
}

async function copyText(text) {
  try {
    await navigator.clipboard.writeText(text);
    toast('Скопировано');
  } catch {
    toast('Не удалось скопировать — выделите текст вручную', true);
  }
}

// ─────────────────────────── ввод ───────────────────────────
function autosize() {
  const t = $('#input');
  t.style.height = 'auto';
  t.style.height = Math.min(t.scrollHeight, 220) + 'px';
  $('#counter').textContent = t.value ? `${t.value.length} симв.` : '';
}

$('#input').addEventListener('input', autosize);
$('#input').addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) {
    e.preventDefault();
    send();
  }
});
$('#btn-send').addEventListener('click', () => (busy ? stopGeneration() : send()));
$('#btn-new-chat').addEventListener('click', () => {
  if (busy) { toast('Дождитесь конца ответа', true); return; }
  createChat();
  document.body.classList.remove('sidebar-open');
  renderChatList(); renderMessages(); $('#input').focus();
});
$('#btn-menu').addEventListener('click', () => document.body.classList.toggle('sidebar-open'));
$('#btn-close-sidebar').addEventListener('click', () => document.body.classList.remove('sidebar-open'));
$('#scrim').addEventListener('click', () => document.body.classList.remove('sidebar-open'));

$('#btn-export').addEventListener('click', () => {
  const chat = activeChat();
  if (!chat || !chat.messages.length) { toast('Чат пуст'); return; }
  const md = [`# ${chat.title}`, ''].concat(chat.messages.map(m =>
    `**${m.role === 'user' ? 'Вы' : 'Ассистент'}** (${new Date(m.ts || Date.now()).toLocaleString()}):\n\n${m.content}\n`)).join('\n---\n\n');
  const blob = new Blob([md], { type: 'text/markdown;charset=utf-8' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = (chat.title.replace(/[^\wа-яА-ЯёЁ -]/g, '').trim() || 'chat') + '.md';
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 4000);
});

// ─────────────────────────── диалоги ───────────────────────────
const dlgSettings = $('#dlg-settings');

function fillModelList() {
  const dl = $('#model-list');
  dl.innerHTML = '';
  for (const m of server.models) {
    const o = document.createElement('option');
    o.value = m;
    dl.append(o);
  }
}

function updateHint() {
  $('#hint').textContent = CFG.infinite
    ? 'Enter — отправить · /help — команды · ∞ вся история, сжатие на прокси'
    : `Enter — отправить · /help — команды · в модель уходят последние ${CFG.window} ходов`;
}

function fillSettingsInputs() {
  $('#set-proxy').value = CFG.proxy;
  $('#set-key').value = CFG.apiKey;
  $('#set-backend').value = CFG.backend;
  $('#set-model').value = CFG.model;
  $('#set-temp').value = CFG.temperature;
  $('#out-temp').textContent = Number(CFG.temperature).toFixed(2);
  $('#set-maxtok').value = CFG.maxTokens || '';
  $('#set-maxtok').placeholder = String(DEFAULT_MAX_TOKENS);
  $('#set-system').value = CFG.system;
  updateHint();
  $('#set-infinite').checked = !!CFG.infinite;
  $('#set-autocontinue').checked = !!CFG.autoContinue;
  $('#set-window').value = CFG.window;
  $('#set-theme').value = CFG.theme;
  $('#set-backend').disabled = !server.editable;
  $('#btn-apply-backend').disabled = !server.editable;
  $('#backend-state').textContent = server.editable
    ? (server.backend ? 'действует: ' + server.backend : '')
    : 'изменение на сервере выключено';
  $('#backend-hint').textContent = server.editable
    ? 'Запросы прокси отправляет на этот адрес. Пусто — взять из LLAMA_URL.'
    : 'Адрес задан в .env; менять из веб-чата запрещено (WEB_UI_ALLOW_BACKEND=0).';
}

function openSettings() {
  fillSettingsInputs();
  $('#dlg-note').textContent = server.authRequired ? 'Прокси требует ключ' : '';
  dlgSettings.showModal();
}

// изменения применяются сразу — так видно эффект, не закрывая диалог
$('#set-proxy').addEventListener('change', (e) => { CFG.proxy = e.target.value.trim(); saveConfig(); refreshServer(); });
$('#set-key').addEventListener('change', (e) => { CFG.apiKey = e.target.value.trim(); saveConfig(); refreshServer(); });
$('#set-backend').addEventListener('change', (e) => { CFG.backend = e.target.value.trim(); saveConfig(); });
$('#set-model').addEventListener('change', (e) => { CFG.model = e.target.value.trim(); saveConfig(); renderBadges(); renderMessages(); });
$('#set-temp').addEventListener('input', (e) => { CFG.temperature = Number(e.target.value); $('#out-temp').textContent = CFG.temperature.toFixed(2); saveConfig(); });
$('#set-maxtok').addEventListener('change', (e) => { CFG.maxTokens = Math.max(0, parseInt(e.target.value, 10) || 0); saveConfig(); });
$('#set-system').addEventListener('change', (e) => { CFG.system = e.target.value; saveConfig(); });
$('#set-infinite').addEventListener('change', (e) => { CFG.infinite = e.target.checked; saveConfig(); renderBadges(); updateHint(); });
$('#set-autocontinue').addEventListener('change', (e) => { CFG.autoContinue = e.target.checked; saveConfig(); });
$('#set-window').addEventListener('change', (e) => {
  CFG.window = Math.min(200, Math.max(2, parseInt(e.target.value, 10) || 40));
  saveConfig(); renderBadges(); updateHint();
});
$('#set-theme').addEventListener('change', (e) => { CFG.theme = e.target.value; saveConfig(); applyTheme(); });
$('#btn-reset-settings').addEventListener('click', () => {
  if (!confirm('Сбросить все настройки чата в этом браузере?')) return;
  CFG = { ...DEFAULTS };
  saveConfig(); applyTheme(); fillSettingsInputs(); renderBadges();
  toast('Настройки сброшены');
  refreshServer();
});

$('#btn-refresh-models').addEventListener('click', async () => {
  const btn = $('#btn-refresh-models');
  btn.disabled = true;
  try {
    const r = await api('/api/web/models');
    server.models = r.models || [];
    fillModelList();
    toast(server.models.length ? `Моделей: ${server.models.length}` : 'Модели не найдены');
  } catch (e) { toast('Не удалось получить модели: ' + e.message, true); }
  finally { btn.disabled = false; }
});

$('#btn-apply-backend').addEventListener('click', async () => {
  const url = $('#set-backend').value.trim();
  const btn = $('#btn-apply-backend');
  btn.disabled = true;
  $('#backend-state').textContent = 'проверяю…';
  try {
    const cfg = await api('/api/web/backend', { method: 'PUT', body: JSON.stringify({ url }) });
    server.reachable = cfg.backend?.reachable !== false;
    server.models = cfg.models || [];
    server.backend = cfg.backend?.url || '';
    fillModelList();
    $('#backend-state').textContent = 'сохранено, ' + (server.reachable ? 'модель отвечает' : 'модель пока не отвечает');
    setStatus(server.reachable ? 'ok' : 'bad', server.reachable ? 'подключено' : 'модель недоступна');
    if (!CFG.model && server.models.length) { CFG.model = server.models[0]; saveConfig(); $('#set-model').value = CFG.model; }
    renderBadges();
    toast('Бэкенд обновлён');
  } catch (e) {
    $('#backend-state').textContent = '';
    toast('Ошибка: ' + e.message, true);
  } finally { btn.disabled = false; }
});

$('#btn-settings').addEventListener('click', openSettings);
$('#btn-settings-2').addEventListener('click', openSettings);
$('#btn-help').addEventListener('click', () => $('#dlg-help').showModal());

function applyTheme() {
  document.documentElement.dataset.theme = CFG.theme || 'auto';
}

// ─────────────────────────── установка как приложение (PWA) ───────────────────────────
let installPrompt = null;

window.addEventListener('beforeinstallprompt', (e) => {
  e.preventDefault();                       // не показываем мини-баннер Chrome, предлагаем своё
  installPrompt = e;
  $('#btn-install').hidden = false;
});

window.addEventListener('appinstalled', () => {
  installPrompt = null;
  $('#btn-install').hidden = true;
  toast('Приложение установлено');
});

$('#btn-install').addEventListener('click', async () => {
  if (!installPrompt) { toast('Откройте меню браузера → «Установить приложение»', true); return; }
  installPrompt.prompt();
  const { outcome } = await installPrompt.userChoice;
  if (outcome === 'accepted') { $('#btn-install').hidden = true; }
  installPrompt = null;
});

if ('serviceWorker' in navigator && window.isSecureContext) {
  window.addEventListener('load', () => {
    navigator.serviceWorker.register('/chat/sw.js', { scope: '/chat' })
      .then((reg) => {
        // новая версия оболочки — не перезагружаем страницу под пользователем, просто сообщаем
        reg.addEventListener('updatefound', () => {
          const sw = reg.installing;
          if (!sw) return;
          sw.addEventListener('statechange', () => {
            if (sw.state === 'installed' && navigator.serviceWorker.controller) toast('Обновление готово — перезагрузите страницу');
          });
        });
      })
      .catch(() => { /* без service worker чат работает как обычная страница */ });
  });
}

// ─────────────────────────── старт ───────────────────────────
function handleLaunchParams() {
  const p = new URLSearchParams(location.search);
  if (p.has('new')) createChat();
  const say = p.get('say');
  if (say) { $('#input').value = say; autosize(); }
  if (p.has('new') || say) history.replaceState(null, '', '/chat');
}

function init() {
  applyTheme();
  loadChats();
  if (chats.length) {
    chats.sort((a, b) => (b.updatedAt || 0) - (a.updatedAt || 0));
    activeId = chats[0].id;
  }
  handleLaunchParams();
  renderChatList();
  renderMessages();
  renderBadges();
  updateHint();
  autosize();
  refreshServer();
  setInterval(() => { if (!document.hidden && !busy) refreshServer(); }, 60000);
  $('#input').focus();
}

init();
