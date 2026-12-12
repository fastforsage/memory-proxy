package ru.memoryproxy.chat.ui

import androidx.activity.compose.BackHandler
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.imePadding
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.itemsIndexed
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.selection.SelectionContainer
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.Send
import androidx.compose.material.icons.filled.Close
import androidx.compose.material.icons.filled.ContentCopy
import androidx.compose.material.icons.filled.Delete
import androidx.compose.material.icons.filled.Menu
import androidx.compose.material.icons.filled.Refresh
import androidx.compose.material.icons.filled.Settings
import androidx.compose.material.icons.filled.Stop
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.DrawerValue
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.FilledIconButton
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.ModalDrawerSheet
import androidx.compose.material3.ModalNavigationDrawer
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.TopAppBar
import androidx.compose.material3.TopAppBarDefaults
import androidx.compose.material3.rememberDrawerState
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalClipboardManager
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.AnnotatedString
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import kotlinx.coroutines.launch
import ru.memoryproxy.chat.R
import ru.memoryproxy.chat.data.Store
import ru.memoryproxy.chat.net.ChatMessage
import ru.memoryproxy.chat.net.GenerationSettings
import ru.memoryproxy.chat.net.Role
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/** Команды памяти — те же, что у веб-чата; их выполняет прокси, в память они не пишутся. */
private val COMMANDS = listOf(
    "/facts" to "что прокси помнит о вас",
    "/help" to "список команд",
    "/search " to "поиск по памяти",
    "/chats" to "последние чаты",
    "/stats" to "статистика памяти",
    "/forget " to "удалить факт из памяти",
)

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun ChatScreen(
    state: UiState,
    onSend: (String) -> Unit,
    onStop: () -> Unit,
    onNewChat: () -> Unit,
    onSelectChat: (String) -> Unit,
    onDeleteChat: (String) -> Unit,
    onDeleteMessage: (Int) -> Unit,
    onRegenerate: (Int) -> Unit,
    onSaveConnection: (String, String, String) -> Unit,
    onSaveGeneration: (GenerationSettings) -> Unit,
    onRefresh: () -> Unit,
    onClearBanner: () -> Unit,
    onResetAll: () -> Unit,
) {
    val drawerState = rememberDrawerState(DrawerValue.Closed)
    val scope = rememberCoroutineScope()
    var settingsOpen by rememberSaveable { mutableStateOf(false) }
    var helpOpen by rememberSaveable { mutableStateOf(false) }
    var input by rememberSaveable { mutableStateOf("") }
    val listState = rememberLazyListState()
    val chat = state.activeChat
    val messages = chat?.messages.orEmpty()

    BackHandler(enabled = settingsOpen) { settingsOpen = false }

    // Следим за хвостом переписки, но не выдёргиваем пользователя из чтения истории.
    val tailSignal = messages.size to (messages.lastOrNull()?.text?.length ?: 0)
    LaunchedEffect(tailSignal) {
        val lastIndex = messages.lastIndex
        if (lastIndex < 0) return@LaunchedEffect
        val visible = listState.layoutInfo.visibleItemsInfo.lastOrNull()?.index ?: 0
        if (visible >= lastIndex - 2) listState.animateScrollToItem(lastIndex)
    }
    LaunchedEffect(state.activeId) { listState.scrollToItem(0) }

    ModalNavigationDrawer(
        drawerState = drawerState,
        gesturesEnabled = state.chats.isNotEmpty(),
        drawerContent = {
            ChatsDrawer(
                chats = state.chats,
                activeId = state.activeId,
                busy = state.busy,
                onNewChat = { scope.launch { drawerState.close() }; onNewChat() },
                onSelect = { id -> scope.launch { drawerState.close() }; onSelectChat(id) },
                onDelete = onDeleteChat,
            )
        },
    ) {
        Scaffold(
            modifier = Modifier.fillMaxSize(),
            containerColor = MaterialTheme.colorScheme.background,
            topBar = {
                TopAppBar(
                    colors = TopAppBarDefaults.topAppBarColors(containerColor = MaterialTheme.colorScheme.surface),
                    navigationIcon = {
                        IconButton(onClick = { scope.launch { drawerState.open() } }) {
                            Icon(Icons.Filled.Menu, contentDescription = stringResource(R.string.chats))
                        }
                    },
                    title = {
                        Column {
                            Text(
                                chat?.title ?: stringResource(R.string.blank_title),
                                maxLines = 1,
                                style = MaterialTheme.typography.titleMedium,
                            )
                            Text(
                                text = state.connection.model.ifBlank { "—" } + " · " +
                                    if (state.generation.infinite) "∞ память" else "окно ${state.generation.window}",
                                style = MaterialTheme.typography.labelSmall,
                                color = MaterialTheme.colorScheme.onSurfaceVariant,
                                maxLines = 1,
                            )
                        }
                    },
                    actions = {
                        StatusDot(state.backendReachable)
                        IconButton(onClick = { settingsOpen = true }) {
                            Icon(Icons.Filled.Settings, contentDescription = stringResource(R.string.settings))
                        }
                    },
                )
            },
            bottomBar = {
                Composer(
                    value = input,
                    onValueChange = { input = it },
                    busy = state.busy,
                    onSend = { val t = input; input = ""; onSend(t) },
                    onStop = onStop,
                    onCommands = { helpOpen = true },
                    generation = state.generation,
                )
            },
        ) { padding ->
            Column(
                Modifier
                    .padding(padding)
                    .fillMaxSize()
                    .imePadding(),
            ) {
                state.banner?.let { banner ->
                    BannerCard(banner, onSettings = { settingsOpen = true }, onRetry = onRefresh, onClose = onClearBanner)
                }
                if (messages.isEmpty()) {
                    EmptyState(onPick = { input = it })
                } else {
                    LazyColumn(
                        state = listState,
                        modifier = Modifier
                            .weight(1f)
                            .fillMaxWidth(),
                        contentPadding = PaddingValues(horizontal = 12.dp, vertical = 12.dp),
                        verticalArrangement = Arrangement.spacedBy(10.dp),
                    ) {
                        itemsIndexed(messages) { index, msg ->
                            MessageBubble(
                                message = msg,
                                model = state.connection.model,
                                canRegenerate = msg.role == Role.ASSISTANT && !state.busy && index > 0,
                                onRegenerate = { onRegenerate(index) },
                                onDelete = { onDeleteMessage(index) },
                            )
                        }
                    }
                }
            }
        }
    }

    if (settingsOpen) {
        SettingsDialog(
            connection = state.connection,
            generation = state.generation,
            models = state.models,
            backendError = state.backendError,
            onRefreshModels = onRefresh,
            onSaveConnection = onSaveConnection,
            onSaveGeneration = onSaveGeneration,
            onReset = onResetAll,
            onClose = { settingsOpen = false },
        )
    }

    if (helpOpen) HelpDialog(onClose = { helpOpen = false })
}

// ─────────── боковое меню с чатами ───────────
@Composable
private fun ChatsDrawer(
    chats: List<Store.Chat>,
    activeId: String,
    busy: Boolean,
    onNewChat: () -> Unit,
    onSelect: (String) -> Unit,
    onDelete: (String) -> Unit,
) {
    var pendingDelete by remember { mutableStateOf<String?>(null) }
    ModalDrawerSheet(drawerContainerColor = MaterialTheme.colorScheme.surface) {
        Column(
            Modifier
                .fillMaxSize()
                .padding(top = 18.dp),
        ) {
            Row(
                Modifier
                    .fillMaxWidth()
                    .padding(horizontal = 16.dp),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Text("🧠", fontSize = 22.sp)
                Spacer(Modifier.width(10.dp))
                Column(Modifier.weight(1f)) {
                    Text("memory-proxy", fontWeight = FontWeight.SemiBold)
                    Text(
                        stringResource(R.string.chats_count, chats.size),
                        style = MaterialTheme.typography.labelSmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                }
            }
            TextButton(
                onClick = onNewChat,
                enabled = !busy,
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(horizontal = 10.dp, vertical = 6.dp),
            ) {
                Text("＋ " + stringResource(R.string.new_chat), fontWeight = FontWeight.SemiBold)
            }
            Text(
                stringResource(R.string.chats).uppercase(),
                style = MaterialTheme.typography.labelSmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
                modifier = Modifier.padding(start = 18.dp, top = 10.dp, bottom = 6.dp),
            )
            if (chats.isEmpty()) {
                Text(
                    stringResource(R.string.no_chats),
                    style = MaterialTheme.typography.bodyMedium,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                    modifier = Modifier.padding(horizontal = 18.dp, vertical = 8.dp),
                )
            }
            LazyColumn(Modifier.weight(1f)) {
                itemsIndexed(chats, key = { _, c -> c.id }) { _, c ->
                    val active = c.id == activeId
                    Row(
                        Modifier
                            .fillMaxWidth()
                            .padding(horizontal = 8.dp, vertical = 2.dp)
                            .clip(RoundedCornerShape(10.dp))
                            .background(if (active) MaterialTheme.colorScheme.surfaceVariant else Color.Transparent)
                            .clickable(enabled = !busy) { onSelect(c.id) }
                            .padding(start = 12.dp, end = 4.dp, top = 10.dp, bottom = 10.dp),
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        Text(
                            c.title,
                            maxLines = 1,
                            modifier = Modifier.weight(1f),
                            style = MaterialTheme.typography.bodyMedium,
                        )
                        Text(
                            "${c.messages.size}",
                            style = MaterialTheme.typography.labelSmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                            modifier = Modifier.padding(horizontal = 6.dp),
                        )
                        IconButton(onClick = { pendingDelete = c.id }, enabled = !busy) {
                            Icon(
                                Icons.Filled.Delete,
                                contentDescription = stringResource(R.string.delete_chat),
                                tint = MaterialTheme.colorScheme.onSurfaceVariant,
                                modifier = Modifier.size(18.dp),
                            )
                        }
                    }
                }
            }
        }
    }
    pendingDelete?.let { id ->
        val title = chats.firstOrNull { it.id == id }?.title ?: ""
        AlertDialog(
            onDismissRequest = { pendingDelete = null },
            title = { Text(stringResource(R.string.delete_chat)) },
            text = { Text(title) },
            confirmButton = {
                TextButton(onClick = { onDelete(id); pendingDelete = null }) { Text(stringResource(R.string.delete_chat)) }
            },
            dismissButton = { TextButton(onClick = { pendingDelete = null }) { Text(stringResource(R.string.cancel)) } },
        )
    }
}

// ─────────── индикатор бэкенда ───────────
@Composable
private fun StatusDot(reachable: Boolean?) {
    val color = when (reachable) {
        null -> MaterialTheme.colorScheme.onSurfaceVariant
        true -> Color(0xFF3DDC97)
        false -> MaterialTheme.colorScheme.error
    }
    Box(
        Modifier
            .padding(end = 2.dp)
            .size(9.dp)
            .clip(RoundedCornerShape(50))
            .background(color)
    )
}

// ─────────── баннер ошибки ───────────
@Composable
private fun BannerCard(banner: UiState.Banner, onSettings: () -> Unit, onRetry: () -> Unit, onClose: () -> Unit) {
    Card(
        modifier = Modifier
            .fillMaxWidth()
            .padding(horizontal = 12.dp, vertical = 8.dp),
        colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.errorContainer),
    ) {
        Row(Modifier.padding(start = 12.dp, top = 4.dp, bottom = 4.dp, end = 4.dp), verticalAlignment = Alignment.CenterVertically) {
            Text(
                banner.text,
                style = MaterialTheme.typography.bodyMedium,
                color = MaterialTheme.colorScheme.onErrorContainer,
                modifier = Modifier.weight(1f),
            )
            if (banner.needsSettings) {
                TextButton(onClick = onSettings) { Text(stringResource(R.string.settings)) }
            } else {
                TextButton(onClick = onRetry) { Text(stringResource(R.string.retry)) }
            }
            IconButton(onClick = onClose) {
                Icon(Icons.Filled.Close, contentDescription = stringResource(R.string.close), modifier = Modifier.size(18.dp))
            }
        }
    }
}

// ─────────── пустой чат ───────────
@Composable
private fun EmptyState(onPick: (String) -> Unit) {
    Column(
        Modifier
            .fillMaxSize()
            .padding(28.dp),
        verticalArrangement = Arrangement.Center,
        horizontalAlignment = Alignment.CenterHorizontally,
    ) {
        Text("🧠", fontSize = 44.sp)
        Text(
            stringResource(R.string.empty_title),
            style = MaterialTheme.typography.titleMedium,
            modifier = Modifier.padding(top = 12.dp, bottom = 6.dp),
        )
        Text(
            stringResource(R.string.empty_text),
            style = MaterialTheme.typography.bodyMedium,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
            textAlign = TextAlign.Center,
        )
        Spacer(Modifier.height(18.dp))
        listOf(
            "/facts" to stringResource(R.string.suggestion_facts),
            "" to stringResource(R.string.suggestion_help),
        ).forEach { (command, label) ->
            Text(
                label,
                style = MaterialTheme.typography.bodyMedium,
                color = MaterialTheme.colorScheme.primary,
                modifier = Modifier
                    .padding(vertical = 6.dp)
                    .clip(RoundedCornerShape(20.dp))
                    .background(MaterialTheme.colorScheme.surfaceVariant)
                    .clickable { onPick(command) }
                    .padding(horizontal = 14.dp, vertical = 9.dp),
            )
        }
    }
}

// ─────────── сообщение ───────────
@Composable
private fun MessageBubble(
    message: ChatMessage,
    model: String,
    canRegenerate: Boolean,
    onRegenerate: () -> Unit,
    onDelete: () -> Unit,
) {
    val clipboard = LocalClipboardManager.current
    val isUser = message.role == Role.USER
    var menu by remember { mutableStateOf(false) }
    val bubbleColor = when {
        message.error -> MaterialTheme.colorScheme.errorContainer
        isUser -> MaterialTheme.colorScheme.primaryContainer
        else -> MaterialTheme.colorScheme.surfaceVariant
    }
    val time = remember(message.ts) { SimpleDateFormat("HH:mm", Locale.getDefault()).format(Date(message.ts)) }

    Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.Top) {
        if (!isUser) {
            Box(
                Modifier
                    .size(30.dp)
                    .clip(RoundedCornerShape(9.dp))
                    .background(MaterialTheme.colorScheme.surface),
                contentAlignment = Alignment.Center,
            ) { Text("🧠", fontSize = 15.sp) }
            Spacer(Modifier.width(8.dp))
        } else {
            Spacer(Modifier.width(38.dp))
        }
        Box {
            Column(
                Modifier
                    .fillMaxWidth()
                    .clip(RoundedCornerShape(14.dp))
                    .background(bubbleColor)
                    .clickable { menu = true }
                    .padding(horizontal = 13.dp, vertical = 10.dp),
            ) {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Text(
                        text = if (isUser) stringResource(R.string.msg_you) else model.ifBlank { stringResource(R.string.msg_model) },
                        style = MaterialTheme.typography.labelSmall.copy(fontWeight = FontWeight.SemiBold),
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                    Spacer(Modifier.width(8.dp))
                    Text(time, style = MaterialTheme.typography.labelSmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
                    message.note?.let {
                        Spacer(Modifier.width(8.dp))
                        Text(it, style = MaterialTheme.typography.labelSmall, color = MaterialTheme.colorScheme.primary)
                    }
                    if (message.streaming) {
                        Spacer(Modifier.width(8.dp))
                        CircularProgressIndicator(Modifier.size(10.dp), strokeWidth = 1.5.dp)
                    }
                }
                Spacer(Modifier.height(4.dp))
                if (isUser) {
                    Text(message.text, style = MaterialTheme.typography.bodyLarge)
                } else {
                    SelectionContainer { MarkdownText(text = stripThink(message.text)) }
                }
            }
            DropdownMenu(expanded = menu, onDismissRequest = { menu = false }) {
                DropdownMenuItem(
                    text = { Text(stringResource(R.string.copy)) },
                    leadingIcon = { Icon(Icons.Filled.ContentCopy, null) },
                    onClick = {
                        clipboard.setText(AnnotatedString(message.text))
                        menu = false
                    },
                )
                if (canRegenerate) {
                    DropdownMenuItem(
                        text = { Text(stringResource(R.string.regenerate)) },
                        leadingIcon = { Icon(Icons.Filled.Refresh, null) },
                        onClick = { menu = false; onRegenerate() },
                    )
                }
                DropdownMenuItem(
                    text = { Text(stringResource(R.string.delete_message)) },
                    leadingIcon = { Icon(Icons.Filled.Delete, null) },
                    onClick = { menu = false; onDelete() },
                )
            }
        }
    }
}

/** Рассуждения модели не показываем — как в веб-чате. */
internal fun stripThink(text: String): String =
    text.replace(Regex("<think\\b[^>]*>[\\s\\S]*?</think>", RegexOption.IGNORE_CASE), "").trim()

// ─────────── поле ввода ───────────
@Composable
private fun Composer(
    value: String,
    onValueChange: (String) -> Unit,
    busy: Boolean,
    onSend: () -> Unit,
    onStop: () -> Unit,
    onCommands: () -> Unit,
    generation: GenerationSettings,
) {
    Surface(color = MaterialTheme.colorScheme.background, tonalElevation = 2.dp) {
        Column(
            Modifier
                .fillMaxWidth()
                .navigationBarsPadding()
                .padding(horizontal = 12.dp, vertical = 8.dp),
        ) {
            Row(verticalAlignment = Alignment.Bottom) {
                OutlinedTextField(
                    value = value,
                    onValueChange = onValueChange,
                    modifier = Modifier
                        .weight(1f)
                        .heightIn(min = 52.dp, max = 160.dp),
                    placeholder = { Text(stringResource(R.string.input_hint), fontSize = 14.sp) },
                    shape = RoundedCornerShape(16.dp),
                    maxLines = 6,
                )
                Spacer(Modifier.width(8.dp))
                FilledIconButton(
                    onClick = { if (busy) onStop() else onSend() },
                    enabled = busy || value.isNotBlank(),
                    modifier = Modifier.size(52.dp),
                ) {
                    Icon(
                        imageVector = if (busy) Icons.Filled.Stop else Icons.AutoMirrored.Filled.Send,
                        contentDescription = stringResource(if (busy) R.string.stop else R.string.send),
                    )
                }
            }
            Row(
                Modifier
                    .fillMaxWidth()
                    .padding(top = 6.dp),
                horizontalArrangement = Arrangement.SpaceBetween,
            ) {
                Text(
                    text = if (generation.infinite) stringResource(R.string.hint_infinite)
                    else stringResource(R.string.hint_window, generation.window),
                    style = MaterialTheme.typography.labelSmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
                Text(
                    text = "/",
                    style = MaterialTheme.typography.labelSmall.copy(fontWeight = FontWeight.SemiBold),
                    color = MaterialTheme.colorScheme.primary,
                    modifier = Modifier
                        .clip(RoundedCornerShape(6.dp))
                        .background(MaterialTheme.colorScheme.surfaceVariant)
                        .clickable { onCommands() }
                        .padding(horizontal = 10.dp, vertical = 2.dp),
                )
            }
        }
    }
}

// ─────────── справка по командам ───────────
@Composable
private fun HelpDialog(onClose: () -> Unit) {
    AlertDialog(
        onDismissRequest = onClose,
        title = { Text(stringResource(R.string.help_title)) },
        text = {
            Column(Modifier.verticalScrollMax()) {
                Text(stringResource(R.string.help_text), style = MaterialTheme.typography.bodyMedium)
                Spacer(Modifier.height(10.dp))
                COMMANDS.forEach { (cmd, what) ->
                    Row(Modifier.padding(vertical = 3.dp)) {
                        Text(
                            cmd.trim(),
                            fontWeight = FontWeight.SemiBold,
                            modifier = Modifier.width(88.dp),
                            style = MaterialTheme.typography.bodyMedium,
                        )
                        Text(
                            what,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                            style = MaterialTheme.typography.bodyMedium,
                        )
                    }
                }
            }
        },
        confirmButton = { TextButton(onClick = onClose) { Text(stringResource(R.string.done)) } },
    )
}

/** диалог команд не должен обрезаться на маленьких экранах */
private fun Modifier.verticalScrollMax(): Modifier = this.heightIn(max = 420.dp)
