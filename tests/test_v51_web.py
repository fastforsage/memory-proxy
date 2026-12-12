"""v5.1: веб-чат (/chat) и настройки подключения к модели.

Проверяем то, что легко сломать: отдачу статики и защиту от выхода за её пределы, CSRF для /api/web/*,
переключение бэкенда без перезапуска (с сохранением в БД), нормализацию URL и отключение веб-чата.
"""
import os
import pytest


# ─── нормализация адреса ───
@pytest.mark.parametrize("given,expected", [
    ("http://h:8080/v1", "http://h:8080/v1/chat/completions"),
    ("http://h:8080/v1/", "http://h:8080/v1/chat/completions"),
    ("http://h:8080/v1/chat/completions", "http://h:8080/v1/chat/completions"),
    ("http://h:8080/", "http://h:8080/chat/completions"),
])
def test_chat_url_is_normalized(make_ctx, given, expected):
    c = make_ctx(LLAMA_URL=given)
    assert c.proxy.LLAMA_URL == expected
    assert c.proxy.BACKEND["url"] == expected


def test_short_backend_url_is_switchable(make_ctx):
    c = make_ctx()
    assert c.proxy.backend_base("http://h:1234/v1/chat/completions") == "http://h:1234"
    assert c.proxy.backend_base("http://h:1234/v1") == "http://h:1234/v1"
    # «…/v1» дополняется до полного пути запроса, корень API остаётся один
    c.proxy.set_backend("http://h:1234/v1")
    assert c.proxy.backend_url() == "http://h:1234/v1/chat/completions"
    assert c.proxy.backend_api_base() == "http://h:1234/v1"
    with pytest.raises(ValueError):
        c.proxy.set_backend("ftp://h")


# ─── статика ───
def test_chat_page_and_assets(ctx):
    r = ctx.client.get("/chat")
    assert r.status_code == 200 and "text/html" in r.headers["content-type"]
    assert "/chat/app.js" in r.text and "memory-proxy" in r.text
    for asset, ctype in [("/chat/app.js", "javascript"), ("/chat/style.css", "css"),
                         ("/chat/manifest.webmanifest", "manifest")]:
        a = ctx.client.get(asset)
        assert a.status_code == 200 and ctype in a.headers["content-type"], asset


def test_chat_assets_cannot_escape_static_dir(ctx):
    for bad in ("/chat/%2e%2e/proxy.py", "/chat/../../proxy.py", "/chat/nope.js", "/chat/../proxy.py"):
        assert ctx.client.get(bad).status_code == 404, bad


def test_root_mentions_web_chat(ctx):
    j = ctx.client.get("/").json()
    assert "/chat" in j["endpoints"]


def test_web_ui_can_be_disabled(make_ctx):
    c = make_ctx(WEB_UI="0")
    assert c.client.get("/chat").status_code == 404
    assert c.client.get("/chat/app.js").status_code == 404
    assert c.client.get("/api/web/config").status_code == 404
    assert "/chat" not in c.client.get("/").json()["endpoints"]


# ─── конфиг для клиента ───
def test_web_config_shape(ctx):
    j = ctx.client.get("/api/web/config").json()
    assert j["web_ui"] is True and j["version"] == ctx.proxy.VERSION
    assert j["backend"]["reachable"] is True and j["backend"]["editable"] is True
    assert "mock" not in j["models"] and len(j["models"]) == 1      # models берутся у бэкенда
    assert j["models"] == ["test-model"]
    assert j["context"]["compress_at"] == ctx.proxy.COMPRESS_AT
    assert j["auth_required"] is False


def test_web_config_reports_auth(make_ctx):
    c = make_ctx(API_KEY="secret")
    j = c.client.get("/api/web/config").json()          # конфиг доступен без ключа: клиенту нужно знать про 401
    assert j["auth_required"] is True


def test_web_models_requires_key(make_ctx):
    c = make_ctx(API_KEY="secret")
    assert c.client.get("/api/web/models").status_code == 401
    r = c.client.get("/api/web/models", headers={"Authorization": "Bearer secret"})
    assert r.status_code == 200 and r.json()["models"] == ["test-model"]


def test_web_api_rejects_cross_site(ctx):
    for path in ("/api/web/config", "/api/web/models"):
        r = ctx.client.get(path, headers={"Sec-Fetch-Site": "cross-site", "Origin": "https://evil.example"})
        assert r.status_code == 403, path
    r = ctx.client.get("/api/web/config", headers={"Sec-Fetch-Site": "same-origin",
                                                  "Origin": "http://localhost"})
    assert r.status_code == 200


def test_web_config_survives_dead_backend(ctx):
    import httpx

    def boom(req): raise httpx.ConnectError("refused")
    ctx.proxy.app.state.http = httpx.AsyncClient(transport=httpx.MockTransport(boom))
    j = ctx.client.get("/api/web/config").json()          # страница настроек должна открываться и без модели
    assert j["web_ui"] is True and j["backend"]["reachable"] is False
    assert "refused" in j["backend"]["error"] and j["models"] == []


# ─── переключение бэкенда из веб-чата ───
def test_backend_switch_is_saved_and_used(ctx):
    import httpx
    old = ctx.proxy.BACKEND["url"]
    probe = []

    def handler(req):
        probe.append(str(req.url))
        return httpx.Response(200, json={"object": "list", "data": [{"id": "new-model"}]})
    ctx.proxy.app.state.http = httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url="http://llm")
    j = ctx.client.put("/api/web/backend", json={"url": "http://127.0.0.1:8199/v1"}).json()
    assert j["changed"] is True and j["backend"]["url"] == "http://127.0.0.1:8199/v1/chat/completions"
    assert j["backend"]["reachable"] is True and j["models"] == ["new-model"]
    assert probe and "8199" in probe[-1] and probe[-1].endswith("/v1/models")   # проба идёт на новый адрес
    rows = ctx.db("SELECT value FROM settings WHERE key='backend_url'")
    assert rows and rows[0][0] == "http://127.0.0.1:8199/v1/chat/completions"

    # запросы теперь идут на новый адрес
    seen = []

    def handler2(req):
        seen.append(str(req.url))
        return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": "ок"}}]})
    ctx.proxy.app.state.http = httpx.AsyncClient(transport=httpx.MockTransport(handler2), base_url="http://llm")
    r = ctx.chat("привет")
    assert r.status_code == 200
    assert seen and seen[-1].endswith("/v1/chat/completions") and "8199" in seen[-1]

    # пустой URL — вернуть значение из окружения
    j = ctx.client.put("/api/web/backend", json={"url": ""}).json()
    assert j["backend"]["url"] == old and j["changed"] is True
    assert ctx.db("SELECT value FROM settings WHERE key='backend_url'")[0][0] == ""


def test_backend_switch_resets_learned_limits(ctx):
    ctx.proxy.BACKENDS["m"] = {"n_ctx": 4096}
    ctx.client.put("/api/web/backend", json={"url": "http://127.0.0.1:8199/v1"})
    assert ctx.proxy.BACKENDS == {}


def test_backend_switch_validates_url(ctx):
    r = ctx.client.put("/api/web/backend", json={"url": "not a url"})
    assert r.status_code == 400 and "http" in r.json()["error"]["message"]
    assert ctx.client.put("/api/web/backend", data="oops",
                          headers={"Content-Type": "application/json"}).status_code == 400


def test_backend_switch_can_be_locked(make_ctx):
    c = make_ctx(WEB_UI_ALLOW_BACKEND="0")
    assert c.client.get("/api/web/config").json()["backend"]["editable"] is False
    r = c.client.put("/api/web/backend", json={"url": "http://127.0.0.1:8199/v1"})
    assert r.status_code == 403 and c.proxy.BACKEND["url"] == c.proxy.ENV_LLAMA_URL


def test_saved_backend_is_restored_on_start(make_ctx, tmp_path):
    """Смена адреса переживает перезапуск: таблица settings, а не только память процесса."""
    import importlib, sys
    c = make_ctx()
    c.client.put("/api/web/backend", json={"url": "http://127.0.0.1:8199/v1"})
    c.proxy._DB.submit(lambda: None).result(timeout=5)
    c.client.__exit__(None, None, None)
    sys.modules.pop("proxy", None)
    os.environ["DB_PATH"] = str(tmp_path / "memory.db")
    proxy = importlib.import_module("proxy")
    from fastapi.testclient import TestClient
    with TestClient(proxy.app, base_url="http://localhost"):
        assert proxy.BACKEND["url"] == "http://127.0.0.1:8199/v1/chat/completions"


# ─── фон идёт за тем же бэкендом ───
async def _ready():
    return None


def test_background_follows_switched_backend(make_ctx):
    c = make_ctx()
    urls = []
    base = c.proxy.app.state.http

    async def send(req, **kw):
        urls.append(str(req.url))
        return await base.send(req, **kw)          # настоящий мок-LLM, но с записью адресов
    c.proxy.app.state.http = type("Rec", (), {"send": staticmethod(send), "build_request": base.build_request,
                                              "post": base.post, "get": base.get,
                                              "aclose": staticmethod(lambda: _ready())})()

    c.client.put("/api/web/backend", json={"url": "http://127.0.0.1:8199/v1"})
    c.chat("я программист, пишу на Python")
    c.drain()
    cold = [u for u in urls if u.endswith("/chat/completions")]
    assert len(c.llm.cold_requests) >= 1               # извлечение фактов выполнилось
    assert all(u.startswith("http://127.0.0.1:8199") for u in cold), cold


def test_explicit_extract_url_is_not_replaced(make_ctx):
    c = make_ctx(EXTRACT_URL="http://extractor:9000/v1/chat/completions",
                 SUMMARY_URL="http://summarizer:9000/v1/chat/completions")
    c.proxy.set_backend("http://127.0.0.1:8199/v1")
    assert c.proxy.extract_url() == "http://extractor:9000/v1/chat/completions"
    assert c.proxy.summary_url() == "http://summarizer:9000/v1/chat/completions"


def test_root_redirects_browser_to_chat(ctx):
    r = ctx.client.get("/", headers={"Accept": "text/html,application/xhtml+xml"}, follow_redirects=False)
    assert r.status_code in (302, 307) and r.headers["location"] == "/chat"
    # curl и клиенты API по-прежнему получают JSON
    assert ctx.client.get("/").json()["name"] == "memory-proxy"


# ─── содержимое страницы ───
def test_chat_page_has_settings_and_infinite_mode(ctx):
    page = ctx.client.get("/chat").text
    for expected in ('id="dlg-settings"', 'id="set-backend"', 'id="set-model"', 'id="set-infinite"',
                     'id="set-autocontinue"', 'id="input"', 'id="messages"'):
        assert expected in page, expected
    assert 'id="btn-install"' in page
    js = ctx.client.get("/chat/app.js").text
    # режим бесконечного чата отправляет всю историю, без «окна последних ходов»
    assert "CFG.infinite" in js and "buildRequestMessages" in js
    # рассуждения модели не показываются и не портят разметку
    assert "stripThink" in js


# ─── PWA: установка на Android ───
def test_pwa_manifest_and_icons(ctx):
    m = ctx.client.get("/chat/manifest.webmanifest").json()
    assert m["start_url"] == "/chat" and m["display"] == "standalone" and m["scope"] == "/chat"
    purposes = {i["purpose"] for i in m["icons"]}
    assert purposes == {"any", "maskable"}
    for icon in m["icons"]:
        r = ctx.client.get(icon["src"])
        assert r.status_code == 200 and r.headers["content-type"] == "image/png", icon["src"]
        assert len(r.content) > 500
    assert ctx.client.get("/chat/icons/apple-touch-icon.png").status_code == 200
    assert ctx.client.get("/chat/icons/favicon-32.png").status_code == 200


def test_service_worker_is_served_for_chat_scope(ctx):
    r = ctx.client.get("/chat/sw.js")
    assert r.status_code == 200 and "javascript" in r.headers["content-type"]
    assert r.headers["service-worker-allowed"] == "/chat"
    assert "no-cache" in r.headers["cache-control"]
    assert "/v1/" in r.text and "skipWaiting" in r.text      # API не кэшируется, обновление управляемое


def test_chat_page_references_pwa(ctx):
    page = ctx.client.get("/chat").text
    assert 'rel="manifest"' in page and "apple-touch-icon" in page and 'name="theme-color"' in page
    assert "/chat/icons/icon-192.png" in ctx.client.get("/chat/manifest.webmanifest").text


def test_pwa_disabled_with_web_ui(make_ctx):
    c = make_ctx(WEB_UI="0")
    assert c.client.get("/chat/sw.js").status_code == 404
    assert c.client.get("/chat/manifest.webmanifest").status_code == 404


def test_launch_shortcut_params_do_not_break_page(ctx):
    """Манифест открывает /chat?new=1 и /chat?say=/facts — страница отдаётся как обычно."""
    for q in ("?new=1", "?say=%2Ffacts"):
        r = ctx.client.get("/chat" + q)
        assert r.status_code == 200 and 'id="input"' in r.text
