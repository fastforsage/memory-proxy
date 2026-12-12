/* Service worker веб-чата: оболочка из кэша, API — всегда сеть.
 *
 * Приложение установлено на телефон и живёт в standalone-режиме. Без сети показываем
 * оболочку и понятное сообщение вместо страницы ошибки Chrome. Запросы к прокси
 * (/v1/*, /api/*) никогда не кэшируются: это данные, а не ассеты, и устаревший ответ
 * модели или конфиг выглядели бы как зависший чат.
 */
'use strict';

const VERSION = 'v1';
const SHELL = `mpp-chat-${VERSION}`;
const SHELL_FILES = [
  '/chat',
  '/chat/style.css',
  '/chat/app.js',
  '/chat/manifest.webmanifest',
  '/chat/icons/icon-192.png',
  '/chat/icons/icon-512.png',
  '/chat/icons/apple-touch-icon.png',
];

self.addEventListener('install', (event) => {
  event.waitUntil((async () => {
    const cache = await caches.open(SHELL);
    // по одному: отсутствие иконки не должно ломать установку
    await Promise.all(SHELL_FILES.map((url) => cache.add(url).catch(() => {})));
    await self.skipWaiting();
  })());
});

self.addEventListener('activate', (event) => {
  event.waitUntil((async () => {
    const names = await caches.keys();
    await Promise.all(names.filter((n) => n.startsWith('mpp-chat-') && n !== SHELL).map((n) => caches.delete(n)));
    await self.clients.claim();
  })());
});

self.addEventListener('message', (event) => {
  if (event.data === 'skip-waiting') self.skipWaiting();
});

self.addEventListener('fetch', (event) => {
  const req = event.request;
  if (req.method !== 'GET') return;

  const url = new URL(req.url);
  if (url.origin !== self.location.origin) return;          // чужие origin не трогаем
  if (url.pathname.startsWith('/v1/') || url.pathname.startsWith('/api/') || url.pathname === '/health') return;

  // навигация: сеть → кэш → встроенная заглушка
  if (req.mode === 'navigate') {
    event.respondWith((async () => {
      try {
        const res = await fetch(req);
        const cache = await caches.open(SHELL);
        cache.put('/chat', res.clone()).catch(() => {});
        return res;
      } catch {
        const cached = await caches.match('/chat');
        return cached || offlinePage();
      }
    })());
    return;
  }

  // статика: сначала кэш, в фоне обновляем (stale-while-revalidate)
  if (url.pathname.startsWith('/chat/')) {
    event.respondWith((async () => {
      const cache = await caches.open(SHELL);
      const cached = await cache.match(req);
      const network = fetch(req).then((res) => {
        if (res && res.ok) cache.put(req, res.clone()).catch(() => {});
        return res;
      }).catch(() => null);
      return cached || (await network) || new Response('', { status: 504, statusText: 'offline' });
    })());
  }
});

function offlinePage() {
  const html = `<!DOCTYPE html><html lang="ru"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Нет связи</title>
<style>
  :root { color-scheme: dark; }
  body { margin: 0; min-height: 100dvh; display: grid; place-items: center; background: #0f1115;
         color: #e6e9ef; font: 15px/1.55 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; padding: 24px; }
  .box { max-width: 420px; text-align: center; }
  h1 { font-size: 18px; margin: 12px 0 6px; }
  p { color: #9aa4b6; margin: 0 0 18px; }
  button { background: #6ea8fe; color: #0b1220; border: 0; border-radius: 10px; padding: 11px 16px;
           font: inherit; font-weight: 600; cursor: pointer; }
  .icon { width: 96px; height: 96px; border-radius: 24px; margin: 0 auto;
          background: linear-gradient(#20283a, #0f1115); display: grid; place-items: center; font-size: 42px; }
</style>
<div class="box">
  <div class="icon">🧠</div>
  <h1>Прокси недоступен</h1>
  <p>Телефон не видит сервер memory-proxy. Проверьте, что он включён и адрес в настройках верный,
     затем повторите попытку.</p>
  <button onclick="location.reload()">Повторить</button>
</div>`;
  return new Response(html, { status: 200, headers: { 'Content-Type': 'text/html; charset=utf-8' } });
}
