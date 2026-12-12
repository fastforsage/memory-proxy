# org.json — часть платформы Android: при minify её нельзя переименовывать/удалять.
-keep class org.json.** { *; }

# Kotlin-сериализация не используется; data-классы оставляем как есть для читаемых стектрейсов.
-keepnames class ru.memoryproxy.chat.** { *; }
