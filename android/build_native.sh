#!/usr/bin/env bash
# Builds libsuffering_android.so for arm64-v8a with the Android NDK and stages it for Gradle.
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"
SDK_ROOT="${ANDROID_HOME:-${ANDROID_SDK_ROOT:-$HOME/Android/Sdk}}"
NDK_VERSION="${NDK_VERSION:-27.2.12479018}"
CMAKE="${SDK_ROOT}/cmake/3.22.1/bin/cmake.exe"
NINJA="${SDK_ROOT}/cmake/3.22.1/bin/ninja.exe"
JOBS="${JOBS:-2}"

export ANDROID_NDK_HOME="${SDK_ROOT}/ndk/${NDK_VERSION}"

if [ ! -f build-native/build.ninja ]; then
    "${CMAKE}" -G Ninja -B build-native \
        -DCMAKE_MAKE_PROGRAM="${NINJA}" \
        -DCMAKE_TOOLCHAIN_FILE="${ANDROID_NDK_HOME}/build/cmake/android.toolchain.cmake" \
        -DANDROID_ABI=arm64-v8a \
        -DANDROID_PLATFORM=android-26 \
        -DANDROID_STL=c++_static \
        -DCMAKE_BUILD_TYPE=Release
fi

"${NINJA}" -C build-native -j"${JOBS}"
mkdir -p native-libs/arm64-v8a
cp -f build-native/libsuffering_android.so native-libs/arm64-v8a/libsuffering_android.so
ls -lh native-libs/arm64-v8a/libsuffering_android.so
