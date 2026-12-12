package ru.memoryproxy.chat.ui

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.ArrowDropDown
import androidx.compose.material.icons.filled.Refresh
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.AssistChip
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Slider
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.input.ImeAction
import androidx.compose.ui.text.input.KeyboardCapitalization
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.text.input.PasswordVisualTransformation
import androidx.compose.ui.unit.dp
import ru.memoryproxy.chat.R
import ru.memoryproxy.chat.data.Store
import ru.memoryproxy.chat.net.ConnectionSettings
import ru.memoryproxy.chat.net.GenerationSettings
import java.util.Locale

/**
 * Настройки: подключение к прокси, модель, параметры генерации и режим бесконечного чата.
 * Изменения применяются по «Сохранить»; модель подставляется из списка /v1/models.
 */
@Composable
fun SettingsDialog(
    connection: ConnectionSettings,
    generation: GenerationSettings,
    models: List<String>,
    backendError: String?,
    onRefreshModels: () -> Unit,
    onSaveConnection: (String, String, String) -> Unit,
    onSaveGeneration: (GenerationSettings) -> Unit,
    onReset: () -> Unit,
    onClose: () -> Unit,
) {
    var proxy by rememberSaveable(connection.baseUrl) { mutableStateOf(connection.baseUrl) }
    var key by rememberSaveable(connection.apiKey) { mutableStateOf(connection.apiKey) }
    var model by rememberSaveable(connection.model) { mutableStateOf(connection.model) }
    var temp by rememberSaveable(generation.temperature) { mutableStateOf(generation.temperature.toFloat()) }
    var maxTokens by rememberSaveable(generation.maxTokens) { mutableStateOf(generation.maxTokens.toString()) }
    var system by rememberSaveable(generation.system) { mutableStateOf(generation.system) }
    var infinite by rememberSaveable(generation.infinite) { mutableStateOf(generation.infinite) }
    var autoContinue by rememberSaveable(generation.autoContinue) { mutableStateOf(generation.autoContinue) }
    var window by rememberSaveable(generation.window) { mutableStateOf(generation.window.toString()) }
    var theme by rememberSaveable(generation.theme) { mutableStateOf(generation.theme) }
    var modelMenu by remember { mutableStateOf(false) }

    fun save() {
        onSaveConnection(proxy, key, model)
        onSaveGeneration(
            GenerationSettings(
                temperature = temp.toDouble(),
                maxTokens = maxTokens.toIntOrNull()?.coerceAtLeast(0) ?: 2048,
                system = system,
                infinite = infinite,
                autoContinue = autoContinue,
                window = window.toIntOrNull()?.coerceIn(2, 200) ?: 40,
                theme = theme,
            )
        )
        onClose()
    }

    AlertDialog(
        onDismissRequest = onClose,
        title = { Text(stringResource(R.string.settings)) },
        text = {
            Column(
                Modifier
                    .heightIn(max = 460.dp)
                    .verticalScroll(rememberScrollState()),
            ) {
                // ─── подключение ───
                SectionTitle(stringResource(R.string.settings_connection))
                Text(
                    stringResource(R.string.settings_connection_hint),
                    style = MaterialTheme.typography.labelSmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
                OutlinedTextField(
                    value = proxy,
                    onValueChange = { proxy = it },
                    label = { Text(stringResource(R.string.settings_proxy)) },
                    placeholder = { Text("http://192.168.1.10:8081") },
                    singleLine = true,
                    keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Uri, imeAction = ImeAction.Next),
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(top = 8.dp),
                )
                OutlinedTextField(
                    value = key,
                    onValueChange = { key = it },
                    label = { Text(stringResource(R.string.settings_key)) },
                    singleLine = true,
                    visualTransformation = PasswordVisualTransformation(),
                    keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Password, imeAction = ImeAction.Next),
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(top = 8.dp),
                )
                Row(
                    Modifier
                        .fillMaxWidth()
                        .padding(top = 2.dp),
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    Text(
                        backendError ?: stringResource(R.string.status_ok),
                        style = MaterialTheme.typography.labelSmall,
                        color = if (backendError != null) MaterialTheme.colorScheme.error
                        else MaterialTheme.colorScheme.onSurfaceVariant,
                        modifier = Modifier.weight(1f),
                    )
                    IconButton(onClick = onRefreshModels) {
                        Icon(Icons.Filled.Refresh, contentDescription = stringResource(R.string.settings_refresh_models))
                    }
                }

                HorizontalDivider(Modifier.padding(vertical = 8.dp))

                // ─── модель ───
                SectionTitle(stringResource(R.string.settings_model))
                Row(verticalAlignment = Alignment.CenterVertically) {
                    OutlinedTextField(
                        value = model,
                        onValueChange = { model = it },
                        singleLine = true,
                        modifier = Modifier.weight(1f),
                        trailingIcon = {
                            IconButton(onClick = { modelMenu = true }) {
                                Icon(Icons.Filled.ArrowDropDown, contentDescription = null)
                            }
                        },
                    )
                    DropdownMenu(expanded = modelMenu, onDismissRequest = { modelMenu = false }) {
                        if (models.isEmpty()) {
                            DropdownMenuItem(
                                text = { Text(stringResource(R.string.settings_model_empty)) },
                                onClick = { modelMenu = false },
                            )
                        }
                        models.forEach { id ->
                            DropdownMenuItem(
                                text = { Text(id) },
                                onClick = { model = id; modelMenu = false },
                            )
                        }
                    }
                }

                LabeledRow(stringResource(R.string.settings_temperature), String.format(Locale.US, "%.2f", temp))
                Slider(
                    value = temp,
                    onValueChange = { temp = it },
                    valueRange = 0f..2f,
                    steps = 39,
                )
                OutlinedTextField(
                    value = maxTokens,
                    onValueChange = { maxTokens = it.filter { c -> c.isDigit() }.take(6) },
                    label = { Text(stringResource(R.string.settings_max_tokens)) },
                    singleLine = true,
                    keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Number, imeAction = ImeAction.Next),
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(top = 4.dp),
                )
                OutlinedTextField(
                    value = system,
                    onValueChange = { system = it },
                    label = { Text(stringResource(R.string.settings_system)) },
                    minLines = 2,
                    maxLines = 4,
                    keyboardOptions = KeyboardOptions(capitalization = KeyboardCapitalization.Sentences),
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(top = 8.dp),
                )

                HorizontalDivider(Modifier.padding(vertical = 8.dp))

                // ─── бесконечный чат ───
                SectionTitle(stringResource(R.string.settings_infinite))
                SwitchRow(
                    title = stringResource(R.string.settings_infinite),
                    subtitle = stringResource(R.string.settings_infinite_hint),
                    checked = infinite,
                    onChange = { infinite = it },
                )
                SwitchRow(
                    title = stringResource(R.string.settings_autocontinue),
                    subtitle = stringResource(R.string.settings_autocontinue_hint),
                    checked = autoContinue,
                    onChange = { autoContinue = it },
                )
                OutlinedTextField(
                    value = window,
                    onValueChange = { window = it.filter { c -> c.isDigit() }.take(3) },
                    label = { Text(stringResource(R.string.settings_window)) },
                    supportingText = { Text(stringResource(R.string.settings_window_hint)) },
                    singleLine = true,
                    enabled = !infinite,
                    keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Number),
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(top = 8.dp),
                )

                HorizontalDivider(Modifier.padding(vertical = 8.dp))

                // ─── тема ───
                SectionTitle(stringResource(R.string.settings_theme))
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    listOf("auto" to R.string.theme_auto, "dark" to R.string.theme_dark, "light" to R.string.theme_light)
                        .forEach { (value, labelRes) ->
                            val selected = theme == value
                            AssistChip(
                                onClick = { theme = value },
                                label = { Text(stringResource(labelRes)) },
                                leadingIcon = if (selected) {
                                    { Text("✓") }
                                } else null,
                            )
                        }
                }

                Spacer(Modifier.height(12.dp))
                OutlinedButton(
                    onClick = {
                        onReset()
                        proxy = Store.BuildDefaults.BASE_URL
                        key = ""
                        model = ""
                    },
                    modifier = Modifier.fillMaxWidth(),
                ) { Text(stringResource(R.string.settings_reset)) }
            }
        },
        confirmButton = { TextButton(onClick = { save() }) { Text(stringResource(R.string.save)) } },
        dismissButton = { TextButton(onClick = onClose) { Text(stringResource(R.string.cancel)) } },
    )
}

@Composable
private fun SectionTitle(text: String) {
    Text(
        text,
        style = MaterialTheme.typography.titleMedium,
        modifier = Modifier.padding(top = 6.dp, bottom = 2.dp),
    )
}

@Composable
private fun LabeledRow(left: String, right: String) {
    Row(
        Modifier
            .fillMaxWidth()
            .padding(top = 10.dp),
        horizontalArrangement = Arrangement.SpaceBetween,
    ) {
        Text(left, style = MaterialTheme.typography.bodyMedium)
        Text(right, style = MaterialTheme.typography.bodyMedium, color = MaterialTheme.colorScheme.onSurfaceVariant)
    }
}

@Composable
private fun SwitchRow(title: String, subtitle: String, checked: Boolean, onChange: (Boolean) -> Unit) {
    Row(
        Modifier
            .fillMaxWidth()
            .padding(top = 10.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Column(Modifier.weight(1f)) {
            Text(title, style = MaterialTheme.typography.bodyMedium)
            Text(
                subtitle,
                style = MaterialTheme.typography.labelSmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
        }
        Spacer(Modifier.width(10.dp))
        Switch(checked = checked, onCheckedChange = onChange)
    }
}
