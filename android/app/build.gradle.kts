import java.util.Properties

plugins {
    alias(libs.plugins.android.application)
    alias(libs.plugins.kotlin.android)
    alias(libs.plugins.kotlin.compose)
}

// ─── подпись ───
// Для CI-сборки APK или локального release создайте android/keystore.properties:
//   storeFile=release.jks
//   storePassword=…
//   keyAlias=…
//   keyPassword=…
// Без него release собирается неподписанным (assembleRelease), а debug — отладочным ключом.
val keystorePropsFile = rootProject.file("keystore.properties")
val keystoreProps = Properties().apply {
    if (keystorePropsFile.exists()) keystorePropsFile.inputStream().use { load(it) }
}

// Базовый адрес прокси по умолчанию: можно переопределить при сборке
//   ./gradlew assembleDebug -PmpBaseUrl=http://192.168.1.10:8081
// В приложении адрес всё равно меняется в настройках.
val defaultBaseUrl: String = (findProperty("mpBaseUrl") as String?) ?: "http://127.0.0.1:8081"

android {
    namespace = "ru.memoryproxy.chat"
    compileSdk = 35

    defaultConfig {
        applicationId = "ru.memoryproxy.chat"
        minSdk = 26                    // Android 8.0+: java.time, okhttp-подобный TLS
        targetSdk = 35
        versionCode = 1
        versionName = "5.1.0"

        buildConfigField("String", "DEFAULT_BASE_URL", "\"$defaultBaseUrl\"")
        resourceConfigurations += listOf("ru", "en")
    }

    signingConfigs {
        if (keystoreProps.isNotEmpty()) {
            create("release") {
                storeFile = rootProject.file(keystoreProps.getProperty("storeFile"))
                storePassword = keystoreProps.getProperty("storePassword")
                keyAlias = keystoreProps.getProperty("keyAlias")
                keyPassword = keystoreProps.getProperty("keyPassword")
            }
        }
    }

    // Сборочные поля (версия, адрес) видны в BuildConfig
    buildTypes {
        debug {
            applicationIdSuffix = ".debug"
            versionNameSuffix = "-debug"
        }
        release {
            isMinifyEnabled = true
            isShrinkResources = true
            proguardFiles(getDefaultProguardFile("proguard-android-optimize.txt"), "proguard-rules.pro")
            if (keystoreProps.isNotEmpty()) {
                signingConfig = signingConfigs.getByName("release")
            }
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlinOptions {
        jvmTarget = "17"
    }
    buildFeatures {
        compose = true
        buildConfig = true
    }
    testOptions {
        unitTests.isReturnDefaultValues = true
    }
    packaging {
        resources.excludes += setOf("/META-INF/{AL2.0,LGPL2.1}")
    }
}

dependencies {
    implementation(libs.androidx.core.ktx)
    implementation(libs.androidx.lifecycle.runtime.compose)
    implementation(libs.androidx.lifecycle.viewmodel.compose)
    implementation(libs.androidx.activity.compose)
    implementation(libs.kotlinx.coroutines.android)

    implementation(platform(libs.androidx.compose.bom))
    implementation(libs.androidx.compose.ui)
    implementation(libs.androidx.compose.ui.graphics)
    implementation(libs.androidx.compose.ui.tooling.preview)
    implementation(libs.androidx.compose.material3)
    implementation(libs.androidx.compose.material.icons.extended)
    debugImplementation(libs.androidx.compose.ui.tooling)

    implementation(libs.androidx.datastore.preferences)

    // JVM-тесты протокола (org.json в unit-тестах Android подменён заглушкой «returnDefaultValues» не будет:
    // добавляем реальную реализацию JSON, как в тестах на JVM).
    testImplementation(libs.junit)
    testImplementation(libs.json)
}
