plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

android {
    namespace = "com.ondevice.vqa"
    compileSdk = 35
    ndkVersion = "27.2.12479018"

    defaultConfig {
        applicationId = "com.ondevice.vqa"
        minSdk = 28
        targetSdk = 35
        versionCode = 1
        versionName = "0.1"
        buildConfigField("String", "ENGINE_URL", "\"http://127.0.0.1:8080\"")

        ndk {
            abiFilters += "arm64-v8a"
        }
        externalNativeBuild {
            cmake {
                arguments += listOf(
                    "-DLLAMA_BUILD_COMMON=OFF",
                    "-DLLAMA_BUILD_TESTS=OFF",
                    "-DLLAMA_BUILD_TOOLS=OFF",
                    "-DLLAMA_BUILD_EXAMPLES=OFF",
                    "-DLLAMA_BUILD_SERVER=OFF",
                    "-DLLAMA_BUILD_MTMD=ON",
                    "-DGGML_OPENMP=OFF",
                    // Adreno 老驱动需 Turnip：gradle ... -PvqaBundledLoader=ON；Mali 默认系统 Vulkan
                    "-DVQA_BUNDLED_VULKAN_LOADER=${project.findProperty("vqaBundledLoader") ?: "OFF"}",
                    // 实验开关，默认关（实测无收益，见 docs/实测记录-vivo-x80.md）
                    "-DVQA_KLEIDIAI=${project.findProperty("vqaKleidiai") ?: "OFF"}",
                    "-DVQA_SVE=${project.findProperty("vqaSve") ?: "OFF"}",
                )
            }
        }
    }

    externalNativeBuild {
        cmake {
            path = file("src/main/cpp/CMakeLists.txt")
            version = "3.22.1"
        }
    }

    buildFeatures {
        buildConfig = true
        viewBinding = true
    }

    // Turnip 及其依赖必须解压到 nativeLibraryDir，Vulkan loader 才能按绝对路径加载 ICD，
    // 动态链接器也才能解析 DT_NEEDED（libdrm / libzstd / libc++_shared）。
    packaging {
        jniLibs {
            useLegacyPackaging = true
            keepDebugSymbols += listOf(
                "**/libvqa_vulkan.so",
                "**/libvulkan_freedreno.so",
                "**/libdrm.so",
                "**/libandroid-shmem.so",
                "**/libzstd.so",
                "**/libc++_shared.so",
            )
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlinOptions {
        jvmTarget = "17"
    }
    buildTypes {
        release {
            isMinifyEnabled = false
        }
    }
}

dependencies {
    implementation("androidx.core:core-ktx:1.15.0")
    implementation("androidx.activity:activity-ktx:1.9.3")
    implementation("androidx.lifecycle:lifecycle-runtime-ktx:2.8.7")
    implementation("androidx.camera:camera-core:1.4.1")
    implementation("androidx.camera:camera-camera2:1.4.1")
    implementation("androidx.camera:camera-lifecycle:1.4.1")
    implementation("androidx.camera:camera-view:1.4.1")
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.9.0")
    implementation("com.squareup.okhttp3:okhttp:4.12.0")
}
