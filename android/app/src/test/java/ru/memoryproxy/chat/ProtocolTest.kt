package ru.memoryproxy.chat

import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import ru.memoryproxy.chat.net.ChatMessage
import ru.memoryproxy.chat.net.ChatRequest
import ru.memoryproxy.chat.net.ConnectionSettings
import ru.memoryproxy.chat.net.Role
import ru.memoryproxy.chat.net.SseParser

/**
 * Чистая логика протокола: нормализация адреса, окно истории, сборка запроса, разбор SSE.
 * Те же проверки, что у веб-чата (tests/web_ui.test.js), но для нативного клиента.
 */
class ProtocolTest {

    // ─── адрес прокси ───
    @Test
    fun `base url without scheme gets http`() {
        assertEquals("http://192.168.1.10:8081", ConnectionSettings.normalize("192.168.1.10:8081"))
    }

    @Test
    fun `api root from short and full urls`() {
        assertEquals("http://h:8081/v1", ConnectionSettings("http://h:8081", "", "").apiRoot)
        assertEquals("http://h:8081/v1", ConnectionSettings("http://h:8081/", "", "").apiRoot)
        assertEquals("http://h:8081/v1", ConnectionSettings("http://h:8081/v1", "", "").apiRoot)
        assertEquals("http://h:8081/v1", ConnectionSettings("http://h:8081/v1/chat/completions", "", "").apiRoot)
        assertEquals("", ConnectionSettings("", "", "").apiRoot)
    }

    @Test
    fun `chat and models urls`() {
        val s = ConnectionSettings("192.168.0.2:8081/v1/", "k", "m")
        assertEquals("http://192.168.0.2:8081/v1/chat/completions", s.chatUrl)
        assertEquals("http://192.168.0.2:8081/v1/models", s.modelsUrl)
    }

    // ─── сборка запроса ───
    @Test
    fun `request body keeps roles and skips errors`() {
        val msgs = listOf(
            ChatMessage(Role.USER, "привет"),
            ChatMessage(Role.ASSISTANT, "⚠️ ошибка", error = true),
        )
        val body = JSONObject(ChatRequest.body(msgs, "m", "", 0.5, 100))
        val arr = body.getJSONArray("messages")
        assertEquals(1, arr.length())
        assertEquals("user", arr.getJSONObject(0).getString("role"))
        assertEquals("привет", arr.getJSONObject(0).getString("content"))
        assertEquals("m", body.getString("model"))
        assertEquals(0.5, body.getDouble("temperature"), 0.0001)
        assertEquals(100, body.getInt("max_tokens"))
        assertTrue(body.getBoolean("stream"))
    }

    @Test
    fun `system prompt goes first`() {
        val body = JSONObject(
            ChatRequest.body(listOf(ChatMessage(Role.USER, "hi")), "m", "ты ассистент", 0.7, 0)
        )
        val arr = body.getJSONArray("messages")
        assertEquals("system", arr.getJSONObject(0).getString("role"))
        assertEquals("ты ассистент", arr.getJSONObject(0).getString("content"))
        assertEquals("hi", arr.getJSONObject(1).getString("content"))
        // max_tokens=0 — не отправляем, лимит решает бэкенд
        assertEquals(false, body.has("max_tokens"))
    }

    @Test
    fun `empty model is omitted`() {
        val body = JSONObject(ChatRequest.body(emptyList(), "", "", 0.7, 0))
        assertEquals(false, body.has("model"))
    }

    // ─── окно истории ───
    private fun history(n: Int) = (0 until n).map {
        ChatMessage(if (it % 2 == 0) Role.USER else Role.ASSISTANT, "m$it")
    }

    @Test
    fun `window keeps last turns on user boundary`() {
        val w = ChatRequest.windowed(history(10), 4)
        assertTrue(w.size <= 5)                       // не больше запрошенного + возможный хвост пары
        assertEquals(Role.USER, w.first().role)       // окно не начинается с ответа
        assertEquals("m9", w.last().text)
    }

    @Test
    fun `window disabled returns everything`() {
        assertEquals(10, ChatRequest.windowed(history(10), 0).size)
        assertEquals(10, ChatRequest.windowed(history(10), 50).size)
    }

    // ─── разбор SSE ───
    @Test
    fun `parse delta`() {
        val ev = SseParser.parseLine("""data: {"choices":[{"delta":{"content":"при"}}]}""")
        assertEquals("при", (ev as SseParser.Event.Delta).text)
    }

    @Test
    fun `parse finish reason`() {
        val ev = SseParser.parseLine("""data: {"choices":[{"delta":{},"finish_reason":"length"}]}""")
        assertEquals("length", (ev as SseParser.Event.Finished).reason)
    }

    @Test
    fun `parse stream error`() {
        val ev = SseParser.parseLine("""data: {"error":{"message":"backend broke the stream"}}""")
        assertTrue(ev is SseParser.Event.Failure)
        assertEquals("backend broke the stream", (ev as SseParser.Event.Failure).message)
    }

    @Test
    fun `ignore noise lines`() {
        assertNull(SseParser.parseLine(": keep-alive"))
        assertNull(SseParser.parseLine("data: [DONE]"))
        assertNull(SseParser.parseLine("data: not json"))
        assertNull(SseParser.parseLine("""data: {"choices":[{"delta":{}}]}"""))
    }

    // ─── сериализация истории ───
    @Test
    fun `message round trip`() {
        val m = ChatMessage(Role.ASSISTANT, "ответ", 1234L, note = "продолжение")
        val back = ChatMessage.fromJson(JSONObject(m.toJson().toString()))
        assertEquals("ответ", back.text)
        assertEquals(Role.ASSISTANT, back.role)
        assertEquals(1234L, back.ts)
        assertEquals("продолжение", back.note)
        assertEquals(false, back.streaming)           // незавершённая генерация не восстанавливается
    }
}
