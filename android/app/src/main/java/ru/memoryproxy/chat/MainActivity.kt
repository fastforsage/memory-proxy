package ru.memoryproxy.chat

import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.material3.Surface
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.ui.Modifier
import androidx.lifecycle.viewmodel.compose.viewModel
import ru.memoryproxy.chat.ui.ChatScreen
import ru.memoryproxy.chat.ui.ChatViewModel
import ru.memoryproxy.chat.ui.MemoryProxyTheme

/**
 * Один экран: чат. Настройки, список чатов и справка — диалоги поверх него,
 * чтобы не терять позицию в переписке при переключении.
 */
class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        setContent {
            val vm: ChatViewModel = viewModel()
            val state by vm.state.collectAsState()
            MemoryProxyTheme(theme = state.generation.theme) {
                Surface(Modifier.fillMaxSize()) {
                    ChatScreen(
                        state = state,
                        onSend = vm::send,
                        onStop = vm::stop,
                        onNewChat = vm::newChat,
                        onSelectChat = vm::selectChat,
                        onDeleteChat = vm::deleteChat,
                        onDeleteMessage = vm::deleteMessage,
                        onRegenerate = vm::regenerate,
                        onSaveConnection = vm::saveConnection,
                        onSaveGeneration = vm::saveGeneration,
                        onRefresh = vm::refreshBackend,
                        onClearBanner = vm::clearBanner,
                        onResetAll = vm::resetAll,
                    )
                }
            }
        }
    }
}
