# Android-приложение memory-proxy

Нативный клиент к прокси на Kotlin + Jetpack Compose. Тот же протокол, что у веб-чата:
`/v1/chat/completions` со стримом, настройки подключения, бесконечная история (сжатие на прокси),
автопродолжение ответа и слэш-команды памяти.

## Что нужно

- JDK 17
- Android SDK (platform 35, build-tools 35.0.0) — Android Studio либо `sdkmanager`
- интернет при первой сборке (Gradle скачает зависимости)

## Сборка

```bash
cd android

# debug-APK: app/build/outputs/apk/debug/app-debug.apk
./gradlew assembleDebug

# адрес прокси по умолчанию (его всё равно можно изменить в настройках приложения)
./gradlew assembleDebug -PmpBaseUrl=http://192.168.1.10:8081

# release (нужен keystore.properties, см. ниже)
./gradlew assembleRelease
```

Установка на телефон:

```bash
adb install -r app/build/outputs/apk/debug/app-debug.apk
```

APK также собирается в GitHub Actions (`.github/workflows/android.yml`) — готовый файл лежит
в артефактах запуска (`app-debug.apk`, для тега `v*` — ещё и подписанный release).

### Подпись release

`android/keystore.properties` (в git не попадает):

```properties
storeFile=release.jks
storePassword=…
keyAlias=release
keyPassword=…
```

```bash
keytool -genkeypair -v -keystore android/release.jks -alias release \
  -keyalg RSA -keysize 2048 -validity 10000
```

В CI ключ берётся из секретов `ANDROID_KEYSTORE_BASE64`, `ANDROID_KEYSTORE_PASSWORD`,
`ANDROID_KEY_ALIAS`, `ANDROID_KEY_PASSWORD`; без них собирается только debug-APK.

## Как подключиться

1. Телефон и сервер в одной сети; прокси слушает не только `127.0.0.1`.
   Из `docker-compose.yml` по умолчанию порт опубликован как `127.0.0.1:8081` — для телефона
   поменяйте на `8081:8081` и добавьте имя/IP хоста в `MEMORY_PROXY_ALLOWED_HOSTS`.
2. В приложении: ⚙️ → «Адрес прокси» = `http://<IP сервера>:8081` (можно без `/v1` — допишется),
   API-ключ = `MEMORY_PROXY_API_KEY`, модель выберите из списка (обновляется кнопкой ↻).
3. Ответ модели идёт стримом; «бесконечный чат» отправляет всю историю, сжатие — на прокси.

## Устройство

```
app/src/main/java/ru/memoryproxy/chat/
  MainActivity.kt        один экран Compose
  ChatApplication.kt
  data/Store.kt          DataStore: подключение, параметры генерации, чаты (JSON)
  net/Protocol.kt        модель сообщений, сборка запроса, разбор SSE, настройки
  net/MemoryProxyClient.kt  HttpURLConnection: /v1/models и стрим /v1/chat/completions
  ui/ChatViewModel.kt    состояние, отправка, автопродолжение, отмена
  ui/ChatScreen.kt       чат, список чатов, поле ввода, справка
  ui/SettingsDialog.kt   подключение, модель, параметры, тема
  ui/Markdown.kt         минимальный markdown для ответов (код, списки, выделение)
  ui/Theme.kt            палитра как у веб-чата (static/style.css)
```

Модульных тестов пока нет: логика протокола (сборка запроса, разбор SSE, окно истории) чистая
и легко покрывается JVM-тестами — это следующий шаг.

## Ограничения

- История хранится на телефоне (DataStore). Удалили приложение — пропала переписка на экране;
  факты и память остаются в базе прокси.
- Cleartext HTTP разрешён намеренно (домашний сервер без TLS). Для доступа из интернета — HTTPS
  через reverse-proxy.
- Экрана настроек бэкенда (смена `LLAMA_URL` на сервере) нет: это делает веб-чат `/chat`.
