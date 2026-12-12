package ru.memoryproxy.chat.ui

import androidx.compose.foundation.background
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.selection.SelectionContainer
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.remember
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.text.AnnotatedString
import androidx.compose.ui.text.SpanStyle
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.buildAnnotatedString
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.withStyle
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp

/**
 * Минимальный markdown для ответов модели: блоки кода, заголовки, списки, цитаты, жирный/курсив,
 * инлайн-код. Полноценный парсер здесь не нужен, но текст должен читаться, а код — не ломать вёрстку.
 */
object Markdown {

    sealed interface Block {
        data class Para(val text: String) : Block
        data class Heading(val level: Int, val text: String) : Block
        data class Code(val lang: String, val body: String) : Block
        data class Bullets(val items: List<String>, val ordered: Boolean) : Block
        data class Quote(val text: String) : Block
    }

    private val fence = Regex("^```(\\w*)\\s*$")
    private val heading = Regex("^(#{1,4})\\s+(.*)$")
    private val bullet = Regex("^\\s*[-*+]\\s+(.*)$")
    private val ordered = Regex("^\\s*\\d+[.)]\\s+(.*)$")

    fun blocks(text: String): List<Block> {
        val out = mutableListOf<Block>()
        val lines = text.replace("\r\n", "\n").split('\n')
        var i = 0
        val para = mutableListOf<String>()

        fun flush() {
            if (para.isNotEmpty()) {
                out += Block.Para(para.joinToString("\n"))
                para.clear()
            }
        }

        while (i < lines.size) {
            val line = lines[i]
            val f = fence.find(line)
            if (f != null) {
                flush()
                val lang = f.groupValues[1]
                val body = mutableListOf<String>()
                i++
                while (i < lines.size && !lines[i].trim().matches(Regex("^```\\s*$"))) body += lines[i++]
                i++
                out += Block.Code(lang, body.joinToString("\n"))
                continue
            }
            val h = heading.find(line)
            if (h != null) {
                flush()
                out += Block.Heading(h.groupValues[1].length, h.groupValues[2])
                i++
                continue
            }
            val b = bullet.find(line)
            val o = ordered.find(line)
            if (b != null || o != null) {
                flush()
                val isOrdered = o != null
                val items = mutableListOf<String>()
                while (i < lines.size) {
                    val m = (if (isOrdered) ordered else bullet).find(lines[i]) ?: break
                    items += m.groupValues[1]
                    i++
                }
                out += Block.Bullets(items, isOrdered)
                continue
            }
            if (line.trimStart().startsWith(">")) {
                flush()
                val q = mutableListOf<String>()
                while (i < lines.size && lines[i].trimStart().startsWith(">")) {
                    q += lines[i].trimStart().removePrefix(">").trimStart()
                    i++
                }
                out += Block.Quote(q.joinToString("\n"))
                continue
            }
            if (line.isBlank()) {
                flush()
                i++
                continue
            }
            para += line
            i++
        }
        flush()
        return out
    }

    /** Инлайн-стили: **жирный**, *курсив*, `код`. Возвращает AnnotatedString и текст без разметки. */
    fun inline(text: String): AnnotatedString = buildAnnotatedString {
        var i = 0
        while (i < text.length) {
            when {
                text.startsWith("**", i) -> {
                    val end = text.indexOf("**", i + 2)
                    if (end > 0) { withStyle(SpanStyle(fontWeight = FontWeight.SemiBold)) { append(text.substring(i + 2, end)) }; i = end + 2 }
                    else { append("**"); i += 2 }
                }
                text[i] == '`' -> {
                    val end = text.indexOf('`', i + 1)
                    if (end > 0) {
                        withStyle(SpanStyle(fontFamily = FontFamily.Monospace, background = androidx.compose.ui.graphics.Color(0x22505050))) {
                            append(text.substring(i + 1, end))
                        }
                        i = end + 1
                    } else { append('`'); i++ }
                }
                text[i] == '*' && i + 1 < text.length -> {
                    val end = text.indexOf('*', i + 1)
                    if (end > 0) { withStyle(SpanStyle(fontStyle = FontStyle.Italic)) { append(text.substring(i + 1, end)) }; i = end + 1 }
                    else { append('*'); i++ }
                }
                else -> { append(text[i]); i++ }
            }
        }
    }
}

/** Отрисовка одного ответа ассистента. */
@Composable
fun MarkdownText(text: String, modifier: Modifier = Modifier) {
    val blocks = remember(text) { Markdown.blocks(text) }
    Column(modifier) {
        if (blocks.isEmpty() && text.isBlank()) {
            Text("", style = MaterialTheme.typography.bodyLarge)
        }
        for (block in blocks) {
            when (block) {
                is Markdown.Block.Para -> Text(
                    text = Markdown.inline(block.text),
                    style = MaterialTheme.typography.bodyLarge,
                    modifier = Modifier.padding(bottom = 8.dp),
                )
                is Markdown.Block.Heading -> Text(
                    text = Markdown.inline(block.text),
                    style = MaterialTheme.typography.titleMedium.copy(
                        fontSize = (20 - block.level).coerceAtLeast(15).sp,
                        fontWeight = FontWeight.SemiBold,
                    ),
                    modifier = Modifier.padding(top = 6.dp, bottom = 6.dp),
                )
                is Markdown.Block.Code -> CodeBlock(block.lang, block.body)
                is Markdown.Block.Bullets -> Column(Modifier.padding(bottom = 8.dp)) {
                    block.items.forEachIndexed { idx, item ->
                        Row {
                            Text(
                                text = if (block.ordered) "${idx + 1}." else "•",
                                style = MaterialTheme.typography.bodyLarge,
                                modifier = Modifier.padding(end = 8.dp, start = 4.dp),
                            )
                            Text(Markdown.inline(item), style = MaterialTheme.typography.bodyLarge)
                        }
                    }
                }
                is Markdown.Block.Quote -> Row(Modifier.padding(bottom = 8.dp)) {
                    // полоска слева: Box с шириной 3.dp на всю высоту строки
                    Box(
                        Modifier
                            .width(3.dp)
                            .heightIn(min = 20.dp)
                            .clip(RoundedCornerShape(2.dp))
                            .background(MaterialTheme.colorScheme.outline)
                    )
                    Text(
                        text = Markdown.inline(block.text),
                        style = MaterialTheme.typography.bodyLarge.copy(color = MaterialTheme.colorScheme.onSurfaceVariant),
                        modifier = Modifier.padding(start = 10.dp),
                    )
                }
            }
        }
    }
}

@Composable
private fun CodeBlock(lang: String, body: String) {
    Column(
        Modifier
            .fillMaxWidth()
            .padding(bottom = 8.dp)
            .clip(RoundedCornerShape(10.dp))
            .background(MaterialTheme.colorScheme.surfaceVariant)
            .padding(12.dp)
    ) {
        if (lang.isNotBlank()) {
            Text(
                lang,
                style = MaterialTheme.typography.labelSmall.copy(color = MaterialTheme.colorScheme.onSurfaceVariant),
                modifier = Modifier.padding(bottom = 6.dp),
            )
        }
        // SelectionContainer + горизонтальный скролл: длинные строки кода не переносятся
        SelectionContainer {
            Text(
                text = body,
                style = TextStyle(fontFamily = FontFamily.Monospace, fontSize = 13.sp, lineHeight = 19.sp),
                modifier = Modifier.horizontalScroll(rememberScrollState()),
            )
        }
    }
}
