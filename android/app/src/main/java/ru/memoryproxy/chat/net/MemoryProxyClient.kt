package ru.memoryproxy.chat.net

import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.flow.flowOn
import kotlinx.coroutines.withContext
import org.json.JSONObject
import java.io.BufferedReader
import java.io.InputStreamReader
import java.net.HttpURLConnection
import java.net.URL
import java.util.concurrent.TimeUnit

/**
 * Клиент memory-proxy на HttpURLConnection: без okhttp/retrofit, чтобы APK собирался из
 * одного репозитория и не тянул лишние зависимости.
 *
 * Стрим читается построчно в фоновом потоке и отдаётся как Flow; отмена Flow закрывает соединение,
 * поэтому кнопка «Остановить» действительно прекращает генерацию.
 */
class MemoryProxyClient {

    /** Статус прокси для шапки: доступна ли модель и какие модели есть. */
    data class BackendStatus(val reachable: Boolean, val models: List<String>, val error: String? = null)

    suspend fun models(settings: ConnectionSettings): BackendStatus = withContext(Dispatchers.IO) {
        if (settings.apiRoot.isEmpty()) return@withContext BackendStatus(false, emptyList(), "адрес не задан")
        val conn = open(settings.modelsUrl, settings.apiKey, "GET")
        try {
            val code = conn.responseCode
            if (code !in 200..299) {
                val body = conn.errorStream?.bufferedReader()?.use { it.readText() }.orEmpty()
                val err = ApiErrors.parse(code, body)
                return@withContext BackendStatus(false, emptyList(), err.message)
            }
            val body = conn.inputStream.bufferedReader().use { it.readText() }
            val data = JSONObject(body).optJSONArray("data")
            val ids = buildList {
                for (i in 0 until (data?.length() ?: 0)) {
                    data?.optJSONObject(i)?.optString("id")
                        ?.takeIf { it.isNotBlank() }
                        ?.let { add(it) }
                }
            }
            BackendStatus(true, ids)
        } catch (e: Exception) {
            BackendStatus(false, emptyList(), e.message ?: e.javaClass.simpleName)
        } finally {
            conn.disconnect()
        }
    }

    /**
     * Один запрос к /v1/chat/completions со стримом.
     * Текст ответа приходит в [onDelta]; Flow отдаёт причину завершения ("stop", "length", …).
     * Ошибки — исключением [ApiException] (HTTP/стрим) или IOException (сеть).
     */
    fun stream(
        settings: ConnectionSettings,
        messages: List<ChatMessage>,
        model: String,
        system: String,
        temperature: Double,
        maxTokens: Int,
        onDelta: (String) -> Unit,
    ): Flow<String> = flow {
        emit(streamBlocking(settings, messages, model, system, temperature, maxTokens, onDelta))
    }.flowOn(Dispatchers.IO)

    private suspend fun streamBlocking(
        settings: ConnectionSettings,
        messages: List<ChatMessage>,
        model: String,
        system: String,
        temperature: Double,
        maxTokens: Int,
        onDelta: (String) -> Unit,
    ): String {
        val conn = open(settings.chatUrl, settings.apiKey, "POST")
        var finish = "stop"
        try {
            val payload = ChatRequest.body(messages, model, system, temperature, maxTokens, stream = true)
            conn.outputStream.use { it.write(payload.toByteArray(Charsets.UTF_8)) }

            val code = conn.responseCode
            if (code !in 200..299) {
                val body = conn.errorStream?.bufferedReader()?.use { it.readText() }.orEmpty()
                throw ApiErrors.parse(code, body)
            }
            BufferedReader(InputStreamReader(conn.inputStream, Charsets.UTF_8)).use { reader ->
                while (true) {
                    val line = reader.readLine() ?: break
                    // Кнопка «Остановить» отменяет корутину, но блокирующее чтение сокета само не прерывается:
                    // проверяем отмену на каждой строке — тогда finally закроет соединение и ViewModel
                    // пометит ответ как остановленный.
                    currentCoroutineContext().ensureActive()
                    when (val ev = SseParser.parseLine(line)) {
                        is SseParser.Event.Delta -> onDelta(ev.text)
                        is SseParser.Event.Finished -> finish = ev.reason
                        is SseParser.Event.Failure -> throw ApiException(502, "backend_stream_error", ev.message)
                        null -> {}
                    }
                }
            }
        } finally {
            conn.disconnect()          // отмена корутины рвёт поток: Flow отменяется, finally закрывает соединение
        }
        return finish
    }

    private fun open(url: String, apiKey: String, method: String): HttpURLConnection {
        val conn = URL(url).openConnection() as HttpURLConnection
        conn.requestMethod = method
        conn.connectTimeout = TimeUnit.SECONDS.toMillis(10).toInt()
        conn.readTimeout = TimeUnit.MINUTES.toMillis(15).toInt()      // долгие ответы локальной модели
        conn.doInput = true
        conn.setRequestProperty("Accept", "text/event-stream, application/json")
        if (apiKey.isNotBlank()) conn.setRequestProperty("Authorization", "Bearer $apiKey")
        if (method == "POST") {
            conn.doOutput = true
            conn.setRequestProperty("Content-Type", "application/json; charset=utf-8")
        }
        return conn
    }
}
