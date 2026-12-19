cmake_minimum_required(VERSION 3.22.1)
project(SufferingAndroid LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# The generated game code is heavy on RAM; cap concurrent ninja compile jobs.
set(CMAKE_JOB_POOLS "compile=2;link=1" CACHE STRING "" FORCE)
set(CMAKE_JOB_POOL_COMPILE compile)
set(CMAKE_JOB_POOL_LINK link)

set(REPO_DIR "${CMAKE_CURRENT_LIST_DIR}/..")
set(SDK "${REPO_DIR}/XboxXBERecomp")
set(DEPS "${REPO_DIR}/deps")
set(GEN "${REPO_DIR}/generated/game")

if(NOT EXISTS "${GEN}/x86_recomp.0.cpp")
    message(FATAL_ERROR "Missing generated game code in ${GEN}. Run xbe_recomp on your own default.xbe first.")
endif()

# ---------------------------------------------------------------- third party
set(SDL_SHARED OFF CACHE BOOL "" FORCE)
set(SDL_STATIC ON CACHE BOOL "" FORCE)
set(SDL_TEST_LIBRARY OFF CACHE BOOL "" FORCE)
set(SDL_TESTS OFF CACHE BOOL "" FORCE)
set(SDL_EXAMPLES OFF CACHE BOOL "" FORCE)
set(SDL_INSTALL OFF CACHE BOOL "" FORCE)
set(SDL_GPU OFF CACHE BOOL "" FORCE)
set(SDL_CAMERA OFF CACHE BOOL "" FORCE)
set(SDL_RENDER ON CACHE BOOL "" FORCE)
set(SDL_VIDEO ON CACHE BOOL "" FORCE)
set(SDL_AUDIO ON CACHE BOOL "" FORCE)
set(SDL_VULKAN ON CACHE BOOL "" FORCE)
set(SDL_ANDROID_JAR OFF CACHE BOOL "" FORCE)
set(SDL_ASSERTIONS release CACHE STRING "" FORCE)
add_subdirectory("${DEPS}/sdl3" "${CMAKE_BINARY_DIR}/sdl3" EXCLUDE_FROM_ALL)

set(ENABLE_GLSLANG_BINARIES OFF CACHE BOOL "" FORCE)
set(ENABLE_HLSL ON CACHE BOOL "" FORCE)
set(ENABLE_OPT OFF CACHE BOOL "" FORCE)
set(ENABLE_SPVREMAPPER OFF CACHE BOOL "" FORCE)
set(BUILD_EXTERNAL OFF CACHE BOOL "" FORCE)
set(ENABLE_CTEST OFF CACHE BOOL "" FORCE)
set(BUILD_TESTING OFF CACHE BOOL "" FORCE)
set(SKIP_GLSLANG_INSTALL ON CACHE BOOL "" FORCE)
set(GLSLANG_TESTS OFF CACHE BOOL "" FORCE)
add_subdirectory("${DEPS}/glslang" "${CMAKE_BINARY_DIR}/glslang" EXCLUDE_FROM_ALL)

# ---------------------------------------------------------------- sources
file(GLOB SDK_RUNTIME CONFIGURE_DEPENDS "${SDK}/runtime/*/*.cpp")
list(FILTER SDK_RUNTIME EXCLUDE REGEX "runtime/(app/main|audio/xaudio2|gpu/d3d12)\\.cpp$")

file(GLOB HOST_SOURCES CONFIGURE_DEPENDS "${REPO_DIR}/src/*/*.cpp")
list(FILTER HOST_SOURCES EXCLUDE REGEX "/src/game/")
list(FILTER HOST_SOURCES EXCLUDE REGEX "/src/upscale/upscaler_(manager|spatial|dlss|fsr3|xess)\\.cpp$")

file(GLOB GAME_HOOKS CONFIGURE_DEPENDS "${REPO_DIR}/src/game/*.cpp")

file(GLOB GEN_SOURCES CONFIGURE_DEPENDS "${GEN}/x86_func_mapping.cpp" "${GEN}/x86_recomp.*.cpp")

set(IMGUI_DIR "${DEPS}/imgui")
set(IMGUI_SOURCES
    "${IMGUI_DIR}/imgui.cpp"
    "${IMGUI_DIR}/imgui_draw.cpp"
    "${IMGUI_DIR}/imgui_tables.cpp"
    "${IMGUI_DIR}/imgui_widgets.cpp"
    "${IMGUI_DIR}/backends/imgui_impl_sdl3.cpp"
    "${IMGUI_DIR}/backends/imgui_impl_vulkan.cpp"
    "${IMGUI_DIR}/backends/imgui_impl_sdlrenderer3.cpp")
set_source_files_properties(
    "${IMGUI_DIR}/backends/imgui_impl_sdl3.cpp"
    "${IMGUI_DIR}/backends/imgui_impl_sdlrenderer3.cpp"
    PROPERTIES COMPILE_DEFINITIONS "SDL_ENABLE_OLD_NAMES")

set(GEN_OPT_LEVEL "1" CACHE STRING "Optimization level for generated game code translation units")
set_source_files_properties(${GEN_SOURCES} PROPERTIES
    COMPILE_DEFINITIONS "X86_GAME_CODE"
    COMPILE_OPTIONS "-O${GEN_OPT_LEVEL};-w")

# The XBE SHA-1 the recompiled code was generated from (used by the runtime's release check).
set(XBE_EXPECTED_SHA1 "59313a712cbc6e5983c5b085ec772c15ce1fefda")
if(EXISTS "${REPO_DIR}/.local/xbe/default.xbe")
    file(SHA1 "${REPO_DIR}/.local/xbe/default.xbe" XBE_LOCAL_SHA1)
    if(XBE_LOCAL_SHA1)
        set(XBE_EXPECTED_SHA1 "${XBE_LOCAL_SHA1}")
    endif()
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/xbe_sha.cpp"
     "extern const char kImageSha1[] = \"${XBE_EXPECTED_SHA1}\";\n")

add_library(suffering_android SHARED
    ${SDK_RUNTIME}
    ${HOST_SOURCES}
    ${GAME_HOOKS}
    ${GEN_SOURCES}
    ${IMGUI_SOURCES}
    "${CMAKE_CURRENT_BINARY_DIR}/xbe_sha.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/suffering_android.cpp")

target_include_directories(suffering_android PRIVATE
    "${REPO_DIR}/src"
    "${SDK}/runtime"
    "${GEN}"
    "${DEPS}/sdl3/include"
    "${IMGUI_DIR}"
    "${IMGUI_DIR}/backends"
    "${DEPS}/vulkan-headers/include"
    "${DEPS}/tomlplusplus/include"
    "${CMAKE_CURRENT_LIST_DIR}/glslang_inc"
    "${CMAKE_BINARY_DIR}/glslang" "${DEPS}/glslang")

target_compile_definitions(suffering_android PRIVATE
    ENABLE_HLSL
    IMGUI_IMPL_VULKAN_NO_PROTOTYPES
    _FILE_OFFSET_BITS=64)
target_compile_options(suffering_android PRIVATE -fno-strict-aliasing -Wno-deprecated-declarations)

target_link_libraries(suffering_android PRIVATE
    SDL3::SDL3-static
    glslang SPIRV MachineIndependent GenericCodeGen OSDependent OGLCompiler HLSL
    android log EGL GLESv3 m dl z)
# SDL's Java glue (JNI_OnLoad + native methods called from org.libsdl.app.SDLActivity) lives in the static archive.
target_link_options(suffering_android PRIVATE "-u" "JNI_OnLoad" "-Wl,-z,max-page-size=16384")
