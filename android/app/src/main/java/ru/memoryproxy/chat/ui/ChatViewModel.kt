package ru.memoryproxy.chat.ui

import android.app.Application
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import kotlinx.coroutines.Job
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.collectLatest
import kotlinx.coroutines.flow.combine
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import ru.memoryproxy.chat.data.Store
import ru.memoryproxy.chat.net.ApiException
import ru.memoryproxy.chat.net.ChatMessage
import ru.memoryproxy.chat.net.ChatRequest
import ru.memoryproxy.chat.net.ConnectionSettings
import ru.memoryproxy.chat.net.GenerationSettings
import ru.memoryproxy.chat.net.MemoryProxyClient
import ru.memoryproxy.chat.net.Role
import java.util.UUID

/**
 * Состояние экрана. Чаты и настройки хранятся в DataStore; здесь — проекция для Compose.
 */
data class UiState(
    val chats: List<Store.Chat> = emptyList(),
    val activeId: String = "",
    val connection: ConnectionSettings = ConnectionSettings("", "", ""),
    val generation: GenerationSettings = GenerationSettings(),
    val models: List<String> = emptyList(),
    val backendReachable: Boolean? = null,
    val backendError: String? = null,
    val busy: Boolean = false,
    val banner: Banner? = null,
) {
    val activeChat: Store.Chat? get() = chats.firstOrNull { it.id == activeId }

    data class Banner(val text: String, val needsSettings: Boolean = false)
}

class ChatViewModel(app: Application) : AndroidViewModel(app) {

    private val store = Store(app)
    private val client = MemoryProxyClient()
    private val _state = MutableStateFlow(UiState())
    val state: StateFlow<UiState> = _state.asStateFlow()

    private var streamJob: Job? = null
    private var saveJob: Job? = null

    private data class Stored(
        val chats: List<Store.Chat>,
        val activeId: String,
        val connection: ConnectionSettings,
        val generation: GenerationSettings,
    )

    init {
        viewModelScope.launch {
            combine(store.chats, store.activeChatId, store.connection, store.generation, ::Stored)
                .collectLatest { stored ->
                    _state.update {
                        it.copy(
                            chats = stored.chats,
                            activeId = stored.activeId.ifEmpty { stored.chats.firstOrNull()?.id ?: "" },
                            connection = stored.connection,
                            generation = stored.generation,
                        )
                    }
                    if (stored.activeId.isEmpty() && stored.chats.isNotEmpty()) {
                        store.saveActive(stored.chats.first().id)
                    }
                }
        }
        refreshBackend()
    }

    // ─────────── прокси и модели ───────────
    fun refreshBackend() {
        viewModelScope.launch {
            val conn = store.connectionOnce()
            val status = client.models(conn)
            _state.update {
                val auto = it.copy(
                    models = status.models,
                    backendReachable = status.reachable,
                    backendError = status.error,
                )
                // если модель не выбрана, а бэкенд её подсказал — берём первую
                if (it.connection.model.isBlank() && status.models.isNotEmpty()) {
                    auto.copy(connection = it.connection.copy(model = status.models.first()))
                } else auto
            }
            if (store.connectionOnce().model.isBlank() && status.models.isNotEmpty()) {
                store.saveModel(status.models.first())
            }
            if (status.reachable) _state.update { it.copy(banner = null) }
        }
    }

    // ─────────── чаты ───────────
    fun newChat() {
        if (_state.value.busy) return
        val chat = Store.Chat(UUID.randomUUID().toString(), "Новый чат", System.currentTimeMillis(), emptyList())
        viewModelScope.launch {
            store.saveChats(listOf(chat) + _state.value.chats)
            store.saveActive(chat.id)
        }
    }

    fun selectChat(id: String) {
        if (_state.value.busy) return
        viewModelScope.launch { store.saveActive(id) }
    }

    fun deleteChat(id: String) {
        if (_state.value.busy) return
        viewModelScope.launch {
            val left = _state.value.chats.filterNot { it.id == id }
            store.saveChats(left)
            if (_state.value.activeId == id) store.saveActive(left.firstOrNull()?.id.orEmpty())
        }
    }

    fun deleteMessage(index: Int) = mutateActive { chat, msgs ->
        if (index in msgs.indices) msgs.removeAt(index)
        chat.copy(messages = msgs)
    }

    fun clearBanner() = _state.update { it.copy(banner = null) }

    // ─────────── отправка ───────────
    fun send(text: String) {
        val body = text.trim()
        if (body.isEmpty()) return
        if (_state.value.busy) { stop(); return }
        viewModelScope.launch {
            val current = _state.value
            val chat = current.activeChat ?: run {
                val fresh = Store.Chat(UUID.randomUUID().toString(), titleOf(body), System.currentTimeMillis(), emptyList())
                store.saveChats(listOf(fresh) + current.chats)
                store.saveActive(fresh.id)
                fresh
            }
            val user = ChatMessage(Role.USER, body)
            val msgs = chat.messages + user
            val titled = if (chat.messages.isEmpty()) chat.copy(title = titleOf(body)) else chat
            persist(titled.copy(messages = msgs, updatedAt = System.currentTimeMillis()))
            generate(titled.id)
        }
    }

    fun regenerate(messageIndex: Int) {
        if (_state.value.busy) return
        val chat = _state.value.activeChat ?: return
        var q = messageIndex - 1
        while (q >= 0 && chat.messages[q].role != Role.USER) q--
        if (q < 0) return
        viewModelScope.launch {
            persist(chat.copy(messages = chat.messages.take(q + 1), updatedAt = System.currentTimeMillis()))
            generate(chat.id)
        }
    }

    fun stop() {
        streamJob?.cancel()
        streamJob = null
        mutateActive { chat, msgs ->
            val last = msgs.lastOrNull()
            if (last != null && last.role == Role.ASSISTANT) {
                if (last.text.isBlank()) msgs.removeAt(msgs.lastIndex)
                else msgs[msgs.lastIndex] = last.copy(streaming = false, note = "остановлено")
            }
            chat.copy(messages = msgs)
        }
        _state.update { it.copy(busy = false) }
    }

    /**
     * Генерация с автопродолжением: если модель упёрлась в лимит токенов (finish_reason=length),
     * история заканчивается ответом ассистента — просим продолжить (до 8 раз), как в веб-чате.
     */
    private fun generate(chatId: String) {
        val st = _state.value
        val conn = st.connection
        val gen = st.generation
        if (conn.apiRoot.isEmpty()) {
            _state.update { it.copy(banner = UiState.Banner("Укажите адрес прокси в настройках.", needsSettings = true)) }
            return
        }
        _state.update { it.copy(busy = true, banner = null) }

        streamJob = viewModelScope.launch {
            val assistant = ChatMessage(Role.ASSISTANT, "", streaming = true)
            mutateActive { chat, msgs -> chat.copy(messages = msgs + assistant) }

            var rounds = 0
            var finish = "stop"
            try {
                while (rounds < 8) {
                    rounds++
                    val chat = _state.value.activeChat ?: return@launch
                    // последний элемент — этот самый ответ (пустой или уже частично напечатанный):
                    // в запрос он не идёт, иначе модель получит пустое сообщение ассистента
                    val history = chat.messages.dropLast(1)
                    val windowed = if (gen.infinite) history else ChatRequest.windowed(history, gen.window)
                    client.stream(
                        settings = conn,
                        messages = windowed,
                        model = conn.model,
                        system = gen.system,
                        temperature = gen.temperature,
                        maxTokens = gen.maxTokens,
                    ) { delta ->
                        mutateActive { c, msgs ->
                            val i = msgs.lastIndex
                            if (i >= 0 && msgs[i].role == Role.ASSISTANT) {
                                msgs[i] = msgs[i].copy(text = msgs[i].text + delta)
                            }
                            c.copy(messages = msgs)
                        }
                    }.collect { reason -> finish = reason }

                    if (finish == "length" && gen.autoContinue) {
                        mutateActive { c, msgs ->
                            val i = msgs.lastIndex
                            if (i >= 0 && msgs[i].role == Role.ASSISTANT) {
                                msgs[i] = msgs[i].copy(note = "продолжение")
                            }
                            c.copy(messages = msgs)
                        }
                        continue
                    }
                    break
                }
            } catch (e: kotlinx.coroutines.CancellationException) {
                throw e
            } catch (e: ApiException) {
                onFailure(e.status, e.message ?: "Ошибка")
            } catch (e: Exception) {
                onFailure(0, e.message ?: e.javaClass.simpleName)
            } finally {
                mutateActive { c, msgs ->
                    val i = msgs.lastIndex
                    if (i >= 0 && msgs[i].role == Role.ASSISTANT) {
                        val m = msgs[i]
                        msgs[i] = m.copy(
                            streaming = false,
                            note = when {
                                finish == "length" -> if (rounds >= 8) "лимит автопродолжений" else "обрезано, лимит токенов"
                                else -> m.note
                            },
                        )
                    }
                    c.copy(messages = msgs, updatedAt = System.currentTimeMillis())
                }
                _state.update { it.copy(busy = false) }
                streamJob = null
            }
        }
    }

    private fun onFailure(status: Int, message: String) {
        val needsSettings = status == 401 || status == 502 || status == 504 || status == 0
        val text = when (status) {
            401 -> "Прокси требует API-ключ."
            502, 504 -> "Модель недоступна. Проверьте адрес бэкенда."
            0 -> "Нет связи с прокси. Проверьте адрес и сеть."
            else -> message
        }
        mutateActive { chat, msgs ->
            val last = msgs.lastOrNull()
            if (last != null && last.role == Role.ASSISTANT && last.text.isBlank()) msgs.removeAt(msgs.lastIndex)
            msgs.add(ChatMessage(Role.ASSISTANT, "⚠️ $message", error = true))
            chat.copy(messages = msgs)
        }
        _state.update { it.copy(banner = UiState.Banner(text, needsSettings)) }
    }

    // ─────────── настройки ───────────
    fun saveConnection(baseUrl: String, apiKey: String, model: String) {
        viewModelScope.launch {
            store.saveConnection(baseUrl, apiKey, model)
            refreshBackend()
        }
    }

    fun saveGeneration(g: GenerationSettings) {
        viewModelScope.launch { store.saveGeneration(g) }
    }

    fun resetAll() {
        viewModelScope.launch {
            store.resetAll()
            refreshBackend()
            // соседние экраны (в т.ч. веб-чат на том же телефоне) не должны остаться со старыми настройками
            getApplication<Application>().run {
                android.widget.Toast.makeText(
                    this,
                    "Настройки сброшены: проверьте адрес прокси и модель",
                    android.widget.Toast.LENGTH_LONG,
                ).show()
            }
        }
    }

    // ─────────── служебное ───────────
    private fun titleOf(text: String): String {
        val t = text.replace(Regex("\\s+"), " ").trim()
        return if (t.length > 48) t.take(47) + "…" else t.ifEmpty { "Новый чат" }
    }

    /** Записать чат целиком (новое сообщение пользователя и т.п.) и сразу сохранить на диск. */
    private fun persist(chat: Store.Chat) {
        _state.update { st -> st.copy(chats = st.chats.map { if (it.id == chat.id) chat else it }) }
        saveJob?.cancel()
        saveJob = viewModelScope.launch { store.saveChats(_state.value.chats) }
    }

    /** Изменить активный чат и сохранить (с дебаунсом: стрим приходит кусками). */
    private fun mutateActive(block: (Store.Chat, MutableList<ChatMessage>) -> Store.Chat) {
        val current = _state.value
        val chat = current.activeChat ?: return
        val msgs = chat.messages.toMutableList()
        val updated = block(chat, msgs)
        _state.update { st ->
            st.copy(chats = st.chats.map { if (it.id == updated.id) updated else it })
        }
        scheduleSave()
    }

    /** Стрим обновляет состояние часто — в DataStore пишем не чаще раза в 400 мс. */
    private fun scheduleSave() {
        if (saveJob?.isActive == true) return
        saveJob = viewModelScope.launch {
            kotlinx.coroutines.delay(400)
            store.saveChats(_state.value.chats)
        }
    }

    override fun onCleared() {
        streamJob?.cancel()
        // последняя порция текста не должна потеряться, если процесс уходит в фон сразу после ответа
        val snapshot = _state.value.chats
        kotlinx.coroutines.runBlocking { runCatching { store.saveChats(snapshot) } }
        super.onCleared()
    }
}
