#!/usr/bin/env bash
# Fetches the exact third-party dependency revisions used by the Android port.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
mkdir -p deps

fetch() {
    local dir="$1" url="$2" commit="$3"
    if [ ! -d "deps/$dir/.git" ]; then
        git clone "$url" "deps/$dir"
    fi
    git -C "deps/$dir" fetch --tags origin
    git -C "deps/$dir" checkout --detach "$commit"
}

fetch sdl3           https://github.com/libsdl-org/SDL.git            fa2c02bb6e21974a89ea9824bc53c9932abe5f9c
fetch glslang        https://github.com/KhronosGroup/glslang.git      c34bb3b6c55f6ab084124ad964be95a699700d34
fetch imgui          https://github.com/ocornut/imgui.git             8199457a7d9e453f8d3d9cadc14683fb54a858b5
fetch vulkan-headers https://github.com/KhronosGroup/Vulkan-Headers.git d4a196d8c84e032d27f999adcea3075517c1c97f
fetch tomlplusplus   https://github.com/marzer/tomlplusplus.git       30172438cee64926dc41fdd9c11fb3ba5b2ba9de

echo "Dependencies ready in deps/."
