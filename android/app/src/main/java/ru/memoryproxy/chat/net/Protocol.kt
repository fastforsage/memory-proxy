package ru.memoryproxy.chat.net

import org.json.JSONArray
import org.json.JSONObject

/** Роль сообщения в истории. */
enum class Role { USER, ASSISTANT }

/**
 * Сообщение чата. `text` — то, что видит пользователь; `streaming` — ответ ещё печатается;
 * `note` — служебная метка («продолжение», «остановлено»).
 */
data class ChatMessage(
    val role: Role,
    val text: String,
    val ts: Long = System.currentTimeMillis(),
    val streaming: Boolean = false,
    val note: String? = null,
    val error: Boolean = false,
) {
    fun toJson(): JSONObject = JSONObject().apply {
        put("role", if (role == Role.USER) "user" else "assistant")
        put("content", text)
        put("ts", ts)
        if (streaming) put("streaming", true)
        note?.let { put("note", it) }
        if (error) put("error", true)
    }

    companion object {
        fun fromJson(o: JSONObject): ChatMessage = ChatMessage(
            role = if (o.optString("role") == "user") Role.USER else Role.ASSISTANT,
            text = o.optString("content", ""),
            ts = o.optLong("ts", System.currentTimeMillis()),
            streaming = false,                       // состояние генерации не переживает убийство процесса
            note = o.optString("note", "").ifEmpty { null },
            error = o.optBoolean("error", false),
        )
    }
}

/**
 * Тело запроса к /v1/chat/completions — тот же контракт, что у веб-чата и любых клиентов:
 * прокси сам добавляет память и сжимает историю, поэтому в «бесконечном» режиме уходит вся история.
 */
object ChatRequest {

    /** Сколько последних сообщений оставить, когда бесконечный режим выключен (по границе хода). */
    fun windowed(messages: List<ChatMessage>, window: Int): List<ChatMessage> {
        if (window <= 0 || messages.size <= window) return messages
        var start = messages.size - window
        while (start > 0 && messages[start].role != Role.USER) start--   // не рвать пару вопрос-ответ
        return messages.subList(start, messages.size)
    }

    fun body(
        messages: List<ChatMessage>,
        model: String,
        system: String,
        temperature: Double,
        maxTokens: Int,
        stream: Boolean = true,
    ): String {
        val arr = JSONArray()
        val sys = system.trim()
        if (sys.isNotEmpty()) arr.put(JSONObject().put("role", "system").put("content", sys))
        for (m in messages) {
            if (m.error) continue                                  // прошлые ошибки модели не показываем
            arr.put(JSONObject().put("role", if (m.role == Role.USER) "user" else "assistant").put("content", m.text))
        }
        val o = JSONObject().apply {
            put("messages", arr)
            if (model.isNotBlank()) put("model", model)
            put("stream", stream)
            put("temperature", temperature)
            if (maxTokens > 0) put("max_tokens", maxTokens)
        }
        return o.toString()
    }
}

/** Разбор SSE-потока OpenAI-совместимого API. */
object SseParser {

    sealed interface Event {
        /** Кусок текста ответа. */
        data class Delta(val text: String) : Event
        /** Причина завершения: "stop", "length", … */
        data class Finished(val reason: String) : Event
        /** Ошибка внутри потока (прокси присылает её как data: {"error": …}). */
        data class Failure(val message: String) : Event
    }

    /** Разбирает одну строку `data: …`; null — строка без полезной нагрузки. */
    fun parseLine(line: String): Event? {
        if (!line.startsWith("data:")) return null
        val payload = line.substring(5).trim()
        if (payload.isEmpty() || payload == "[DONE]") return null
        val obj = runCatching { JSONObject(payload) }.getOrNull() ?: return null
        obj.optJSONObject("error")?.let { err ->
            return Event.Failure(err.optString("message", "Ошибка бэкенда"))
        }
        val choice = obj.optJSONArray("choices")?.optJSONObject(0) ?: return null
        val reason = choice.optString("finish_reason", "")
        val delta = choice.optJSONObject("delta")?.optString("content", "") ?: ""
        return when {
            delta.isNotEmpty() -> Event.Delta(delta)
            reason.isNotEmpty() && reason != "null" -> Event.Finished(reason)
            else -> null
        }
    }
}

/** Ошибка HTTP-ответа прокси в формате OpenAI: {"error": {"message", "code"}}. */
class ApiException(val status: Int, val code: String?, message: String) : Exception(message)

object ApiErrors {
    fun parse(status: Int, body: String): ApiException {
        val obj = runCatching { JSONObject(body) }.getOrNull()
        val err = obj?.optJSONObject("error")
        val message = err?.optString("message")?.takeIf { it.isNotBlank() }
            ?: obj?.optString("detail")?.takeIf { it.isNotBlank() }
            ?: "HTTP $status"
        return ApiException(status, err?.optString("code"), message)
    }
}

/** Параметры подключения, изменяемые в настройках приложения. */
data class ConnectionSettings(
    val baseUrl: String,
    val apiKey: String,
    val model: String,
) {
    /** Прокси принимает и `…/v1`, и полный путь; нормализуем к корню API. */
    val apiRoot: String
        get() {
            var u = baseUrl.trim().trimEnd('/')
            if (u.isEmpty()) return ""
            if (!u.startsWith("http://") && !u.startsWith("https://")) u = "http://$u"
            if (u.endsWith("/v1/chat/completions")) u = u.removeSuffix("/chat/completions")
            if (!u.endsWith("/v1")) u += "/v1"
            return u
        }

    val chatUrl: String get() = "$apiRoot/chat/completions"
    val modelsUrl: String get() = "$apiRoot/models"

    companion object {
        /** Пользователь мог ввести только «192.168.1.10:8081» — дополняем схемой и /v1. */
        fun normalize(input: String): String {
            var u = input.trim().trimEnd('/')
            if (u.isEmpty()) return ""
            if (!u.startsWith("http://") && !u.startsWith("https://")) u = "http://$u"
            return u
        }
    }
}

/** Генерация в приложении: параметры, не относящиеся к подключению. */
data class GenerationSettings(
    val temperature: Double = 0.7,
    val maxTokens: Int = 2048,
    val system: String = "",
    val infinite: Boolean = true,
    val autoContinue: Boolean = true,
    val window: Int = 40,
    val theme: String = "auto",
)
