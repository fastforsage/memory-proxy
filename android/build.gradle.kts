// Корневой build-файл: только плагины, версии — в gradle/libs.versions.toml.
// Android SDK ищется в ANDROID_HOME / ANDROID_SDK_ROOT или в local.properties (sdk.dir=…).
plugins {
    alias(libs.plugins.android.application) apply false
    alias(libs.plugins.kotlin.android) apply false
    alias(libs.plugins.kotlin.compose) apply false
}
