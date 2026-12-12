/**
 * Тесты чистой логики веб-чата: markdown (с экранированием), рассуждения модели, сборка истории.
 * Запуск: node tests/web_ui.test.js   (node есть в CI-образе не всегда — это отдельная, необязательная проверка)
 *
 * app.js — браузерный скрипт без экспортов; здесь он исполняется в песочнице с заглушками DOM,
 * а наружу отдаются только чистые функции.
 */
'use strict';
const fs = require('fs');
const path = require('path');
const Module = require('module');

const appPath = path.join(__dirname, '..', 'static', 'app.js');
const src = fs.readFileSync(appPath, 'utf8');

const stubs = `
const noop = () => {};
const stub = () => new Proxy(function () {}, {
  get: (t, k) => k === 'classList' ? { toggle: noop, add: noop, remove: noop, contains: () => false }
        : k === 'style' ? {} : k === 'value' ? '' : (k === 'textContent' ? '' : stub()),
  apply: () => stub(), set: () => true,
});
const localStorage = { _v: {}, getItem(k) { return this._v[k] ?? null; }, setItem(k, v) { this._v[k] = String(v); } };
const location = { origin: 'http://localhost:8081' };
const document = {
  documentElement: { dataset: {} },
  querySelector: () => stub(),
  createElement: () => stub(),
  body: { classList: { toggle: noop, remove: noop, add: noop } },
};
const setInterval = () => 0;
const confirm = () => true;
const navigator = { clipboard: { writeText: async () => {} } };
const window = {
  isSecureContext: false,
  addEventListener: noop,
  matchMedia: () => ({ matches: false, addEventListener: noop }),
};
const URLSearchParams = Map;
`;
const sandbox = stubs + src.replace(/\ninit\(\);\s*$/, '\n') +
  '\nmodule.exports = { renderMarkdown, stripThink, buildRequestMessages, titleFrom, inlineMd };\n';

const m = new Module('app-sandbox');
m._compile(sandbox, appPath);
const { renderMarkdown, stripThink, buildRequestMessages, titleFrom, inlineMd } = m.exports;

let fails = 0;
function eq(name, got, want) {
  if (JSON.stringify(got) === JSON.stringify(want)) return;
  fails++;
  console.error(`FAIL ${name}\n  got:  ${JSON.stringify(got)}\n  want: ${JSON.stringify(want)}`);
}

// markdown
eq('жирный и код', renderMarkdown('**жирный** и `код`'), '<p><strong>жирный</strong> и <code>код</code></p>');
eq('блок кода', renderMarkdown('```python\nprint(1)\n```'),
  '<pre><code class="language-python">print(1)</code></pre>');
eq('блок кода без языка', renderMarkdown('```\nx\n```'), '<pre><code>x</code></pre>');
eq('список', renderMarkdown('- a\n- b'), '<ul><li>a</li><li>b</li></ul>');
eq('нумерованный', renderMarkdown('1. a\n2. b'), '<ol><li>a</li><li>b</li></ol>');
eq('заголовок', renderMarkdown('## Заголовок'), '<h2>Заголовок</h2>');
eq('цитата', renderMarkdown('> раз'), '<blockquote>раз</blockquote>');
eq('абзац с переносом', renderMarkdown('a\nb'), '<p>a<br>b</p>');
eq('ссылка', renderMarkdown('см. https://example.com'),
  '<p>см. <a href="https://example.com" target="_blank" rel="noopener noreferrer">https://example.com</a></p>');
eq('markdown-ссылка с &', inlineMd('[x](https://a.b/?p=1&q=2)'),
  '<a href="https://a.b/?p=1&q=2" target="_blank" rel="noopener noreferrer">x</a>');

// экранирование (главное: чужой текст не должен стать разметкой)
eq('html экранируется', renderMarkdown('<script>alert(1)</script>'),
  '<p>&lt;script&gt;alert(1)&lt;/script&gt;</p>');
eq('html в коде экранируется ровно один раз', renderMarkdown('`<img src=x onerror=alert(1)>`'),
  '<p><code>&lt;img src=x onerror=alert(1)&gt;</code></p>');
eq('javascript: ссылкой не становится', renderMarkdown('[x](javascript:alert(1))'),
  '<p>[x](javascript:alert(1))</p>');
// кавычка в адресе не закрывает атрибут: href остаётся одним атрибутом
eq('кавычка в адресе экранируется', inlineMd('[x](https://a.b/"onmouseover=alert(1))'),
  '<a href="https://a.b/&quot;onmouseover=alert(1" target="_blank" rel="noopener noreferrer">x</a>)');

// рассуждения модели
eq('think вырезан', stripThink('<think>секрет</think>Ответ'), 'Ответ');
eq('think с атрибутами', stripThink('<think\nclass="x">a\nb</think>Ответ'), 'Ответ');

// история
const mk = (n) => ({ messages: Array.from({ length: n }, (_, i) =>
  ({ role: i % 2 ? 'assistant' : 'user', content: 'm' + i })) });
eq('вся история', buildRequestMessages(mk(5)).length, 5);
eq('роли сохраняются', buildRequestMessages(mk(3)).map(m => m.role), ['user', 'assistant', 'user']);

eq('заголовок из вопроса', titleFrom('  привет   мир  '), 'привет мир');
eq('длинный заголовок обрезается', titleFrom('x'.repeat(80)).length, 48);

if (fails) { console.error(`\n${fails} FAILED`); process.exit(1); }
console.log('web_ui: all passed');
