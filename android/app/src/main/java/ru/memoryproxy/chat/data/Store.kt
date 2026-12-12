package ru.memoryproxy.chat.data

import android.content.Context
import androidx.datastore.preferences.core.booleanPreferencesKey
import androidx.datastore.preferences.core.doublePreferencesKey
import androidx.datastore.preferences.core.edit
import androidx.datastore.preferences.core.intPreferencesKey
import androidx.datastore.preferences.core.stringPreferencesKey
import androidx.datastore.preferences.preferencesDataStore
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.flow.map
import org.json.JSONArray
import org.json.JSONObject
import ru.memoryproxy.chat.net.ChatMessage
import ru.memoryproxy.chat.net.ConnectionSettings
import ru.memoryproxy.chat.net.GenerationSettings


private val Context.dataStore by preferencesDataStore(name = "memory_proxy")

/**
 * Всё состояние приложения в DataStore: подключение, параметры генерации и список чатов.
 * История хранится на телефоне (как localStorage у веб-чата); факты и память — в базе прокси.
 */
class Store(private val context: Context) {

    private object Keys {
        val baseUrl = stringPreferencesKey("base_url")
        val apiKey = stringPreferencesKey("api_key")
        val model = stringPreferencesKey("model")
        val temperature = doublePreferencesKey("temperature")
        val maxTokens = intPreferencesKey("max_tokens")
        val system = stringPreferencesKey("system")
        val infinite = booleanPreferencesKey("infinite")
        val autoContinue = booleanPreferencesKey("auto_continue")
        val window = intPreferencesKey("window")
        val theme = stringPreferencesKey("theme")
        val chats = stringPreferencesKey("chats_json")
        val activeId = stringPreferencesKey("active_chat_id")
    }

    /** Чат: заголовок, время и сообщения. */
    data class Chat(
        val id: String,
        val title: String,
        val updatedAt: Long,
        val messages: List<ChatMessage>,
    ) {
        fun toJson(): JSONObject = JSONObject().apply {
            put("id", id)
            put("title", title)
            put("updatedAt", updatedAt)
            put("messages", JSONArray().also { arr -> messages.forEach { arr.put(it.toJson()) } })
        }

        companion object {
            fun fromJson(o: JSONObject): Chat {
                val arr = o.optJSONArray("messages") ?: JSONArray()
                val msgs = buildList {
                    for (i in 0 until arr.length()) {
                        arr.optJSONObject(i)?.let { add(ChatMessage.fromJson(it)) }
                    }
                }
                return Chat(
                    id = o.optString("id"),
                    title = o.optString("title", "Новый чат"),
                    updatedAt = o.optLong("updatedAt", 0L),
                    messages = msgs,
                )
            }
        }
    }

    // ─── подключение ───
    val connection: Flow<ConnectionSettings> = context.dataStore.data.map { p ->
        ConnectionSettings(
            baseUrl = p[Keys.baseUrl] ?: BuildDefaults.BASE_URL,
            apiKey = p[Keys.apiKey].orEmpty(),
            model = p[Keys.model].orEmpty(),
        )
    }

    suspend fun connectionOnce(): ConnectionSettings = connection.first()

    suspend fun saveConnection(baseUrl: String, apiKey: String, model: String) {
        context.dataStore.edit {
            it[Keys.baseUrl] = ConnectionSettings.normalize(baseUrl)
            it[Keys.apiKey] = apiKey.trim()
            it[Keys.model] = model.trim()
        }
    }

    suspend fun saveModel(model: String) {
        context.dataStore.edit { it[Keys.model] = model.trim() }
    }

    // ─── генерация ───
    val generation: Flow<GenerationSettings> = context.dataStore.data.map { p ->
        GenerationSettings(
            temperature = p[Keys.temperature] ?: Defaults.TEMPERATURE,
            maxTokens = p[Keys.maxTokens] ?: Defaults.MAX_TOKENS,
            system = p[Keys.system].orEmpty(),
            infinite = p[Keys.infinite] ?: true,
            autoContinue = p[Keys.autoContinue] ?: true,
            window = p[Keys.window] ?: Defaults.WINDOW,
            theme = p[Keys.theme] ?: "auto",
        )
    }

    suspend fun saveGeneration(g: GenerationSettings) {
        context.dataStore.edit {
            it[Keys.temperature] = g.temperature
            it[Keys.maxTokens] = g.maxTokens
            it[Keys.system] = g.system
            it[Keys.infinite] = g.infinite
            it[Keys.autoContinue] = g.autoContinue
            it[Keys.window] = g.window.coerceIn(2, 200)
            it[Keys.theme] = g.theme
        }
    }

    // ─── чаты ───
    val chats: Flow<List<Chat>> = context.dataStore.data.map { p -> decodeChats(p[Keys.chats]) }
    val activeChatId: Flow<String> = context.dataStore.data.map { it[Keys.activeId].orEmpty() }

    suspend fun saveChats(chats: List<Chat>) {
        context.dataStore.edit { it[Keys.chats] = encodeChats(chats) }
    }

    suspend fun saveActive(id: String) {
        context.dataStore.edit { it[Keys.activeId] = id }
    }

    suspend fun resetAll() {
        context.dataStore.edit { it.clear() }
    }

    private fun encodeChats(chats: List<Chat>): String =
        JSONArray().also { arr -> chats.forEach { arr.put(it.toJson()) } }.toString()

    private fun decodeChats(raw: String?): List<Chat> {
        if (raw.isNullOrBlank()) return emptyList()
        return runCatching {
            val arr = JSONArray(raw)
            buildList {
                for (i in 0 until arr.length()) arr.optJSONObject(i)?.let { add(Chat.fromJson(it)) }
            }
        }.getOrDefault(emptyList())
    }

    object BuildDefaults {
        /** Из build.gradle.kts: -PmpBaseUrl=… или http://127.0.0.1:8081. */
        val BASE_URL: String = ru.memoryproxy.chat.BuildConfig.DEFAULT_BASE_URL
    }

    object Defaults {
        const val TEMPERATURE = 0.7
        const val MAX_TOKENS = 2048
        const val WINDOW = 40
    }
}
