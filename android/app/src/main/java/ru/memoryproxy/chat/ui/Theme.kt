package ru.memoryproxy.chat.ui

import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Typography
import androidx.compose.material3.darkColorScheme
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.sp

// Палитра совпадает с веб-чатом (static/style.css): тёмный фон #0f1115, акцент #6EA8FE.
private val Dark = darkColorScheme(
    primary = Color(0xFF6EA8FE),
    onPrimary = Color(0xFF0B1220),
    primaryContainer = Color(0xFF26303F),
    onPrimaryContainer = Color(0xFFE6E9EF),
    background = Color(0xFF0F1115),
    onBackground = Color(0xFFE6E9EF),
    surface = Color(0xFF151922),
    onSurface = Color(0xFFE6E9EF),
    surfaceVariant = Color(0xFF1B202B),
    onSurfaceVariant = Color(0xFF9AA4B6),
    outline = Color(0xFF262D3A),
    outlineVariant = Color(0xFF1E2430),
    error = Color(0xFFFF6B6B),
    errorContainer = Color(0xFF3A1F22),
    onErrorContainer = Color(0xFFFFD9D9),
)

private val Light = lightColorScheme(
    primary = Color(0xFF2563EB),
    onPrimary = Color.White,
    primaryContainer = Color(0xFFE8EFFC),
    onPrimaryContainer = Color(0xFF18202C),
    background = Color(0xFFF6F7F9),
    onBackground = Color(0xFF18202C),
    surface = Color(0xFFFFFFFF),
    onSurface = Color(0xFF18202C),
    surfaceVariant = Color(0xFFF0F2F6),
    onSurfaceVariant = Color(0xFF5A667A),
    outline = Color(0xFFDFE3EA),
    outlineVariant = Color(0xFFE9EDF3),
    error = Color(0xFFB3261E),
    errorContainer = Color(0xFFF9DEDC),
    onErrorContainer = Color(0xFF410E0B),
)

private val AppTypography = Typography(
    bodyLarge = TextStyle(fontFamily = FontFamily.Default, fontSize = 15.sp, lineHeight = 22.sp),
    bodyMedium = TextStyle(fontFamily = FontFamily.Default, fontSize = 14.sp, lineHeight = 20.sp),
    titleMedium = TextStyle(fontFamily = FontFamily.Default, fontSize = 16.sp, fontWeight = FontWeight.SemiBold),
    labelSmall = TextStyle(fontFamily = FontFamily.Default, fontSize = 11.sp),
)

/** theme: "auto" | "dark" | "light" — как в настройках веб-чата. */
@Composable
fun MemoryProxyTheme(theme: String, content: @Composable () -> Unit) {
    val dark = when (theme) {
        "dark" -> true
        "light" -> false
        else -> isSystemInDarkTheme()
    }
    MaterialTheme(
        colorScheme = if (dark) Dark else Light,
        typography = AppTypography,
        content = content,
    )
}
