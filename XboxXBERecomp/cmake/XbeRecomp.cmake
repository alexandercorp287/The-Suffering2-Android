# Original Xbox static recompilation: xbe_recomp, the host runtime and add_xbe_image()
include_guard(GLOBAL)

get_filename_component(XBE_SDK_DIR ${CMAKE_CURRENT_LIST_DIR}/.. ABSOLUTE)
# build scripts find the SDK's xdk folder and THIRD_PARTY.txt through this
file(TO_NATIVE_PATH "${XBE_SDK_DIR}" XBE_SDK_DIR_NATIVE)
file(WRITE ${CMAKE_BINARY_DIR}/sdk_dir.txt "${XBE_SDK_DIR_NATIVE}\n")

include(FetchContent)
set(ZYDIS_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
set(ZYDIS_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(ZYDIS_BUILD_DOXYGEN OFF CACHE BOOL "" FORCE)
FetchContent_Declare(zydis GIT_REPOSITORY https://github.com/zyantific/zydis.git GIT_TAG v4.1.1 GIT_SHALLOW TRUE)
FetchContent_Declare(tomlplusplus GIT_REPOSITORY https://github.com/marzer/tomlplusplus.git GIT_TAG v3.4.0 GIT_SHALLOW TRUE)
FetchContent_Declare(imgui GIT_REPOSITORY https://github.com/ocornut/imgui.git GIT_TAG v1.91.0 GIT_SHALLOW TRUE)
# SDL3 for controllers (and video/vulkan/audio/renderer on Linux), static so it links into the exe
set(SDL_SHARED OFF CACHE BOOL "" FORCE)
set(SDL_STATIC ON CACHE BOOL "" FORCE)
set(SDL_TEST_LIBRARY OFF CACHE BOOL "" FORCE)
set(SDL_GPU OFF CACHE BOOL "" FORCE)
set(SDL_CAMERA OFF CACHE BOOL "" FORCE)
if(WIN32)
    set(SDL_RENDER OFF CACHE BOOL "" FORCE)
else()
    set(SDL_VIDEO ON CACHE BOOL "" FORCE)
    set(SDL_VULKAN ON CACHE BOOL "" FORCE)
    set(SDL_AUDIO ON CACHE BOOL "" FORCE)
    set(SDL_RENDER ON CACHE BOOL "" FORCE)
    set(SDL_X11 ON CACHE BOOL "" FORCE)
    set(SDL_X11_XTEST OFF CACHE BOOL "" FORCE)
    set(SDL_WAYLAND ON CACHE BOOL "" FORCE)
    set(SDL_PIPEWIRE ON CACHE BOOL "" FORCE)
    set(SDL_PULSEAUDIO ON CACHE BOOL "" FORCE)
    set(SDL_ALSA ON CACHE BOOL "" FORCE)
    set(SDL_DBUS ON CACHE BOOL "" FORCE)
    set(SDL_UDEV ON CACHE BOOL "" FORCE)
endif()
# guest threads read the pads, which SDL's debug-only main thread checks reject
set(SDL_ASSERTIONS release CACHE STRING "" FORCE)
FetchContent_Declare(SDL3 GIT_REPOSITORY https://github.com/libsdl-org/SDL.git GIT_TAG release-3.4.16 GIT_SHALLOW TRUE)
FetchContent_MakeAvailable(zydis tomlplusplus imgui SDL3)

# What the game needs to build its code on the player's PC (runtime/app/game_code.cpp), beside the executables: the
# recompiler, clang and lld from the toolchain building this, the game's configs, the XDK layouts they include and the
# headers the generated code includes
set(XBE_COMPILER_DIR ${CMAKE_BINARY_DIR}/compiler)
get_filename_component(XBE_LLVM_BIN ${CMAKE_CXX_COMPILER} DIRECTORY)
file(GLOB XBE_GAME_CONFIGS CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/config/*.toml)
set(XBE_COMPILER_HEADERS ${XBE_SDK_DIR}/runtime/cpu/x86_ops.h ${XBE_SDK_DIR}/runtime/cpu/x86_context.h)
file(GLOB XBE_FREESTANDING_HEADERS CONFIGURE_DEPENDS ${XBE_SDK_DIR}/runtime/cpu/freestanding/*)
file(GLOB XBE_LAYOUTS CONFIGURE_DEPENDS ${XBE_SDK_DIR}/xdk/*/layout.toml)
set(XBE_COPY_LAYOUTS)
foreach(layout ${XBE_LAYOUTS})
    get_filename_component(build_dir ${layout} DIRECTORY)
    get_filename_component(build ${build_dir} NAME)
    list(APPEND XBE_COPY_LAYOUTS COMMAND ${CMAKE_COMMAND} -E make_directory ${XBE_COMPILER_DIR}/xdk/${build}
         COMMAND ${CMAKE_COMMAND} -E copy_if_different ${layout} ${XBE_COMPILER_DIR}/xdk/${build})
endforeach()

set(XBE_COPY_TOOLS)
if(WIN32)
    list(APPEND XBE_COPY_TOOLS
        COMMAND ${CMAKE_COMMAND} -E copy_if_different ${XBE_LLVM_BIN}/clang.exe ${XBE_LLVM_BIN}/lld-link.exe
                ${XBE_SDK_DIR}/tools/LLVM-LICENSE.txt ${XBE_COMPILER_DIR})
else()
    list(APPEND XBE_COPY_TOOLS
        COMMAND ${CMAKE_COMMAND} -E copy_if_different ${XBE_SDK_DIR}/tools/LLVM-LICENSE.txt ${XBE_COMPILER_DIR})
    if(NOT CMAKE_CROSSCOMPILING)
        find_program(XBE_LINUX_CLANG NAMES clang clang-18 clang-17 clang-16 clang-15 clang-14 HINTS "${XBE_LLVM_BIN}")
        find_program(XBE_LINUX_LLD NAMES ld.lld ld.lld-18 ld.lld-17 ld.lld-16 ld.lld-15 ld.lld-14 HINTS "${XBE_LLVM_BIN}")
        if(XBE_LINUX_CLANG)
            get_filename_component(XBE_LINUX_CLANG_REAL "${XBE_LINUX_CLANG}" REALPATH)
            list(APPEND XBE_COPY_TOOLS COMMAND ${CMAKE_COMMAND} -E copy_if_different "${XBE_LINUX_CLANG_REAL}" ${XBE_COMPILER_DIR}/clang)
        endif()
        if(XBE_LINUX_LLD)
            get_filename_component(XBE_LINUX_LLD_REAL "${XBE_LINUX_LLD}" REALPATH)
            list(APPEND XBE_COPY_TOOLS COMMAND ${CMAKE_COMMAND} -E copy_if_different "${XBE_LINUX_LLD_REAL}" ${XBE_COMPILER_DIR}/ld.lld)
        endif()
    endif()
endif()

add_custom_target(compiler_files ALL
    COMMAND ${CMAKE_COMMAND} -E make_directory ${XBE_COMPILER_DIR}/config ${XBE_COMPILER_DIR}/include/cpu
            ${XBE_COMPILER_DIR}/include/freestanding
    ${XBE_COPY_TOOLS}
    COMMAND ${CMAKE_COMMAND} -E copy_if_different ${XBE_GAME_CONFIGS} ${XBE_COMPILER_DIR}/config
    COMMAND ${CMAKE_COMMAND} -E copy_if_different ${XBE_COMPILER_HEADERS} ${XBE_COMPILER_DIR}/include/cpu
    COMMAND ${CMAKE_COMMAND} -E copy_if_different ${XBE_FREESTANDING_HEADERS} ${XBE_COMPILER_DIR}/include/freestanding
    ${XBE_COPY_LAYOUTS}
    VERBATIM)

# x86 to C++ recompiler
file(GLOB XBE_RECOMP_SOURCES CONFIGURE_DEPENDS ${XBE_SDK_DIR}/tools/recomp/*.cpp)
add_executable(xbe_recomp ${XBE_RECOMP_SOURCES})
set_target_properties(xbe_recomp PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${XBE_COMPILER_DIR})
target_include_directories(xbe_recomp PRIVATE ${XBE_SDK_DIR}/runtime ${XBE_SDK_DIR}/tools/recomp)
target_compile_definitions(xbe_recomp PRIVATE _CRT_SECURE_NO_WARNINGS)
target_link_libraries(xbe_recomp PRIVATE Zydis tomlplusplus::tomlplusplus)
if(WIN32 AND CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    target_link_options(xbe_recomp PRIVATE -fuse-ld=lld -Wl,/Brepro,/pdbaltpath:%_PDB%)
endif()

# XDK signature scanner that writes a new title's config
add_executable(xbe_symbols ${XBE_SDK_DIR}/tools/symbols/main.cpp)
target_include_directories(xbe_symbols PRIVATE ${XBE_SDK_DIR}/runtime)
target_compile_definitions(xbe_symbols PRIVATE _CRT_SECURE_NO_WARNINGS)
target_link_libraries(xbe_symbols PRIVATE Zydis tomlplusplus::tomlplusplus)
if(WIN32 AND CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    target_link_options(xbe_symbols PRIVATE -fuse-ld=lld -Wl,/Brepro,/pdbaltpath:%_PDB%)
endif()

if(WIN32)
    set(XBE_IMGUI_SOURCES
        ${imgui_SOURCE_DIR}/imgui.cpp
        ${imgui_SOURCE_DIR}/imgui_draw.cpp
        ${imgui_SOURCE_DIR}/imgui_tables.cpp
        ${imgui_SOURCE_DIR}/imgui_widgets.cpp
        ${imgui_SOURCE_DIR}/backends/imgui_impl_win32.cpp
        ${imgui_SOURCE_DIR}/backends/imgui_impl_dx12.cpp)
    set_source_files_properties(${imgui_SOURCE_DIR}/backends/imgui_impl_win32.cpp PROPERTIES COMPILE_DEFINITIONS IMGUI_IMPL_WIN32_DISABLE_GAMEPAD)
else()
    set(XBE_IMGUI_SOURCES
        ${imgui_SOURCE_DIR}/imgui.cpp
        ${imgui_SOURCE_DIR}/imgui_draw.cpp
        ${imgui_SOURCE_DIR}/imgui_tables.cpp
        ${imgui_SOURCE_DIR}/imgui_widgets.cpp
        ${imgui_SOURCE_DIR}/backends/imgui_impl_sdl3.cpp
        ${imgui_SOURCE_DIR}/backends/imgui_impl_vulkan.cpp
        ${imgui_SOURCE_DIR}/backends/imgui_impl_sdlrenderer3.cpp)
    set_source_files_properties(${imgui_SOURCE_DIR}/backends/imgui_impl_sdl3.cpp PROPERTIES
        INCLUDE_DIRECTORIES "${sdl3_SOURCE_DIR}/include"
        COMPILE_DEFINITIONS SDL_ENABLE_OLD_NAMES)
    set_source_files_properties(${imgui_SOURCE_DIR}/backends/imgui_impl_sdlrenderer3.cpp PROPERTIES
        INCLUDE_DIRECTORIES "${sdl3_SOURCE_DIR}/include"
        COMPILE_DEFINITIONS SDL_ENABLE_OLD_NAMES)
    set_source_files_properties(${imgui_SOURCE_DIR}/backends/imgui_impl_vulkan.cpp PROPERTIES COMPILE_DEFINITIONS IMGUI_IMPL_VULKAN_NO_PROTOTYPES)
endif()

file(GLOB XBE_RUNTIME_SOURCES CONFIGURE_DEPENDS ${XBE_SDK_DIR}/runtime/*/*.cpp)
if(WIN32)
    list(FILTER XBE_RUNTIME_SOURCES EXCLUDE REGEX "runtime/(app/main_linux|audio/sdl_audio|gpu/vulkan)\\.cpp$")
    # SDL's headers go to the input code alone (it is linked LINK_ONLY)
    set_source_files_properties(${XBE_SDK_DIR}/runtime/core/input.cpp PROPERTIES INCLUDE_DIRECTORIES "${sdl3_SOURCE_DIR}/include")
else()
    list(FILTER XBE_RUNTIME_SOURCES EXCLUDE REGEX "runtime/(app/main|audio/xaudio2|gpu/d3d12)\\.cpp$")
    # Resolve static glslang / SPIRV / SPIRV-Tools / zlib archives for Linux ELF64
    set(XBE_LINUX_SHADER_LIBS)
    foreach(_lib IN ITEMS SPIRV SPIRV-Tools-opt SPIRV-Tools SPIRV-Tools-link glslang MachineIndependent GenericCodeGen OGLCompiler OSDependent HLSL glslang-default-resource-limits z)
        set(_var "XBE_LINUX_LIB_${_lib}")
        string(REPLACE "-" "_" _var "${_var}")
        find_library(${_var} NAMES "lib${_lib}.a" ${_lib})
        if(${_var})
            list(APPEND XBE_LINUX_SHADER_LIBS "${${_var}}")
        elseif(_lib MATCHES "^(SPIRV|glslang|MachineIndependent|OSDependent|z)$")
            message(FATAL_ERROR "Required Linux static library lib${_lib}.a not found.")
        endif()
    endforeach()
endif()

# One executable per recompiled image: the SDK runtime, XBE_HOST_SOURCES shared by every image of the game, and
# src/<game_dir> hooks only this image has. The image's code goes to <target>.dll (Win64) or lib<target>.so (Linux)
# beside it, while a release leaves it out and the executable builds it from the player's xbe (runtime/app/game_code.cpp).
function(add_xbe_image target xbe config partitions game_dir)
    set(GEN ${CMAKE_CURRENT_SOURCE_DIR}/generated/${game_dir})
    set(GEN_SOURCES ${GEN}/x86_func_mapping.cpp)
    math(EXPR last "${partitions} - 1")
    foreach(i RANGE ${last})
        list(APPEND GEN_SOURCES ${GEN}/x86_recomp.${i}.cpp)
    endforeach()
    file(GLOB configs CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/config/*.toml ${XBE_SDK_DIR}/xdk/*/*.toml)

    # Host xbe_recomp binary (when cross-compiling from Windows -> Linux, invoke host xbe_recomp.exe)
    set(_recomp_cmd xbe_recomp)
    set(_recomp_dep xbe_recomp)
    if(CMAKE_CROSSCOMPILING)
        if(DEFINED XBE_RECOMP_HOST AND EXISTS "${XBE_RECOMP_HOST}")
            set(_recomp_cmd "${XBE_RECOMP_HOST}")
            set(_recomp_dep "")
        elseif(CMAKE_HOST_WIN32 AND EXISTS "${CMAKE_SOURCE_DIR}/out/build/release/compiler/xbe_recomp.exe")
            set(_recomp_cmd "${CMAKE_SOURCE_DIR}/out/build/release/compiler/xbe_recomp.exe")
            set(_recomp_dep "")
        elseif(CMAKE_HOST_WIN32 AND EXISTS "${CMAKE_SOURCE_DIR}/out/build/debug/compiler/xbe_recomp.exe")
            set(_recomp_cmd "${CMAKE_SOURCE_DIR}/out/build/debug/compiler/xbe_recomp.exe")
            set(_recomp_dep "")
        endif()
    endif()

    if(XBE_NO_IMAGE)
        if(WIN32)
            add_custom_command(
                OUTPUT ${GEN}/codegen.stamp
                BYPRODUCTS ${GEN}/image_symbols.h ${GEN}/hook_exports.h ${GEN}/imports.def ${GEN}/code.lib
                COMMAND ${_recomp_cmd} --headers-only config/${config} ${GEN} --xdk ${XBE_SDK_DIR}/xdk
                COMMAND ${XBE_LLVM_BIN}/lld-link.exe /lib /Brepro /machine:x64 /def:${GEN}/imports.def /out:${GEN}/code.lib
                COMMAND ${CMAKE_COMMAND} -E touch ${GEN}/codegen.stamp
                DEPENDS ${_recomp_dep} ${configs}
                WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
                COMMENT "Generating headers only for ${target}"
                VERBATIM)
        else()
            add_custom_command(
                OUTPUT ${GEN}/codegen.stamp
                BYPRODUCTS ${GEN}/image_symbols.h ${GEN}/hook_exports.h ${GEN}/imports.def
                COMMAND ${_recomp_cmd} --headers-only config/${config} ${GEN} --xdk ${XBE_SDK_DIR}/xdk
                COMMAND ${CMAKE_COMMAND} -E touch ${GEN}/codegen.stamp
                DEPENDS ${_recomp_dep} ${configs}
                WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
                COMMENT "Generating headers only for ${target}"
                VERBATIM)
        endif()
        set(xbe_sha1 "${XBE_EXPECTED_SHA1}")
    else()
        if(IS_ABSOLUTE "${xbe}")
            set(xbe_file "${xbe}")
        elseif(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${xbe}" OR "${xbe}" MATCHES "[/\\\\]")
            set(xbe_file "${CMAKE_CURRENT_SOURCE_DIR}/${xbe}")
        else()
            set(xbe_file "${CMAKE_CURRENT_SOURCE_DIR}/assets/${xbe}")
        endif()
        if(WIN32)
            add_custom_command(
                OUTPUT ${GEN}/codegen.stamp
                BYPRODUCTS ${GEN_SOURCES} ${GEN}/x86_recomp_shared.h ${GEN}/image_symbols.h ${GEN}/hook_exports.h
                           ${GEN}/exports.def ${GEN}/imports.def ${GEN}/code.lib
                COMMAND ${_recomp_cmd} config/${config} "${xbe_file}" --xdk ${XBE_SDK_DIR}/xdk
                COMMAND ${XBE_LLVM_BIN}/lld-link.exe /lib /Brepro /machine:x64 /def:${GEN}/imports.def /out:${GEN}/code.lib
                COMMAND ${CMAKE_COMMAND} -E touch ${GEN}/codegen.stamp
                DEPENDS ${_recomp_dep} ${configs} "${xbe_file}"
                WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
                COMMENT "Recompiling ${xbe}"
                VERBATIM)
        else()
            add_custom_command(
                OUTPUT ${GEN}/codegen.stamp
                BYPRODUCTS ${GEN_SOURCES} ${GEN}/x86_recomp_shared.h ${GEN}/image_symbols.h ${GEN}/hook_exports.h
                           ${GEN}/exports.def ${GEN}/imports.def
                COMMAND ${_recomp_cmd} config/${config} "${xbe_file}" --xdk ${XBE_SDK_DIR}/xdk
                COMMAND ${CMAKE_COMMAND} -E touch ${GEN}/codegen.stamp
                DEPENDS ${_recomp_dep} ${configs} "${xbe_file}"
                WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
                COMMENT "Recompiling ${xbe}"
                VERBATIM)
        endif()
        # the xbe's SHA-1: the executable checks the game it finds is the release it was made from
        set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${xbe_file}")
        file(SHA1 "${xbe_file}" xbe_sha1)
    endif()

    add_custom_target(recompile_${target} DEPENDS ${GEN}/codegen.stamp)
    file(GLOB GAME_SOURCES CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/src/${game_dir}/*.cpp)
    set(XBE_HASH ${CMAKE_CURRENT_BINARY_DIR}/${target}_xbe.cpp)
    file(CONFIGURE OUTPUT ${XBE_HASH} CONTENT "extern const char kImageSha1[] = \"${xbe_sha1}\";\n")

    set(_xbe_gnu_win OFF)
    if(WIN32 AND CMAKE_CXX_COMPILER_ID MATCHES "Clang" AND NOT "x${CMAKE_CXX_COMPILER_FRONTEND_VARIANT}" STREQUAL "xMSVC")
        set(_xbe_gnu_win ON)
    endif()
    if(WIN32)
        add_executable(${target} WIN32 ${XBE_RUNTIME_SOURCES} ${XBE_HOST_SOURCES} ${GAME_SOURCES} ${XBE_IMGUI_SOURCES} ${XBE_HASH})
        add_dependencies(${target} recompile_${target} compiler_files)
        # the import library of what the executable exports to its DLL goes to the compiler folder
        set_target_properties(${target} PROPERTIES ENABLE_EXPORTS ON ARCHIVE_OUTPUT_DIRECTORY ${XBE_COMPILER_DIR})
        target_include_directories(${target} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${XBE_SDK_DIR}/runtime ${GEN})
        target_include_directories(${target} SYSTEM PRIVATE ${imgui_SOURCE_DIR})
        target_compile_options(${target} PRIVATE -fno-strict-aliasing)
        target_compile_definitions(${target} PRIVATE UNICODE _UNICODE _CRT_SECURE_NO_WARNINGS)
        target_link_libraries(${target} PRIVATE tomlplusplus::tomlplusplus $<LINK_ONLY:SDL3::SDL3-static> d3d12 dxgi dxguid d3dcompiler xaudio2_8 ole32 shell32 uuid windowscodecs dbghelp winmm dwmapi ws2_32)
        if(_xbe_gnu_win)
            # MinGW/clang GNU build: link the recompiled game code straight into the executable
            target_sources(${target} PRIVATE ${GEN_SOURCES})
            set_source_files_properties(${GEN_SOURCES} PROPERTIES GENERATED TRUE
                COMPILE_DEFINITIONS "X86_GAME_CODE;X86_STATIC_CODE"
                COMPILE_OPTIONS "-O2;-w;-fno-strict-aliasing;-nostdinc;-nostdinc++;-isystem;${XBE_SDK_DIR}/runtime/cpu/freestanding")
            target_compile_definitions(${target} PRIVATE X86_STATIC_CODE)
            target_link_options(${target} PRIVATE -fuse-ld=lld)
        else()
            target_link_libraries(${target} PRIVATE ${GEN}/code.lib delayimp)
            target_link_options(${target} PRIVATE -fuse-ld=lld $<$<CONFIG:Debug,RelWithDebInfo>:-g> -Wl,/Brepro,/pdbaltpath:%_PDB%,/delayload:${target}.dll)
        endif()
    else()
        add_executable(${target} ${XBE_RUNTIME_SOURCES} ${XBE_HOST_SOURCES} ${GAME_SOURCES} ${XBE_IMGUI_SOURCES} ${XBE_HASH})
        add_dependencies(${target} recompile_${target} compiler_files)
        set_target_properties(${target} PROPERTIES ENABLE_EXPORTS ON)
        target_include_directories(${target} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${XBE_SDK_DIR}/runtime ${GEN} ${sdl3_SOURCE_DIR}/include)
        target_include_directories(${target} SYSTEM PRIVATE ${imgui_SOURCE_DIR} ${imgui_SOURCE_DIR}/backends)
        target_compile_options(${target} PRIVATE -fno-strict-aliasing)
        target_compile_definitions(${target} PRIVATE ENABLE_HLSL IMGUI_IMPL_VULKAN_NO_PROTOTYPES _FILE_OFFSET_BITS=64)
        target_link_libraries(${target} PRIVATE
            tomlplusplus::tomlplusplus
            SDL3::SDL3-static
            -Wl,--start-group ${XBE_LINUX_SHADER_LIBS} -Wl,--end-group)
        target_link_options(${target} PRIVATE
            -fuse-ld=lld -rdynamic -shared-libgcc
            -Wl,--no-as-needed -lm -lgcc_s -lstdc++ -Wl,--as-needed
            -ldl -lpthread)
    endif()

    if(NOT XBE_NO_IMAGE AND NOT _xbe_gnu_win)
        # without a C runtime: the executable passes on what the code calls
        add_library(${target}_code SHARED ${GEN_SOURCES})
        set_source_files_properties(${GEN_SOURCES} PROPERTIES GENERATED TRUE)
        add_dependencies(${target}_code recompile_${target})
        target_include_directories(${target}_code PRIVATE ${XBE_SDK_DIR}/runtime ${GEN})
        target_include_directories(${target}_code SYSTEM PRIVATE ${XBE_SDK_DIR}/runtime/cpu/freestanding)
        target_compile_definitions(${target}_code PRIVATE X86_GAME_CODE)
        if(WIN32)
            set_target_properties(${target}_code PROPERTIES OUTPUT_NAME ${target} CXX_EXTENSIONS OFF)
            if(WIN32 AND NOT MSVC)
                set_target_properties(${target}_code PROPERTIES PREFIX "" SUFFIX ".dll")
            endif()
            if(CMAKE_CXX_COMPILER_ID MATCHES "Clang" AND NOT "x${CMAKE_CXX_COMPILER_FRONTEND_VARIANT}" STREQUAL "xMSVC")
                target_compile_options(${target}_code PRIVATE -O2 -fno-strict-aliasing -nostdinc -nostdinc++ -w)
                target_link_libraries(${target}_code PRIVATE ${target})
                target_link_options(${target}_code PRIVATE -fuse-ld=lld -shared -Wl,--export-all-symbols
                    -Wl,--enable-auto-import)
            else()
            target_compile_options(${target}_code PRIVATE -fms-compatibility-version=19.40 -O2 -fno-strict-aliasing -nostdinc
                -nostdinc++ -w)
            target_link_libraries(${target}_code PRIVATE ${target})
            target_link_options(${target}_code PRIVATE -fuse-ld=lld -Wl,/Brepro,/pdbaltpath:%_PDB%,/noentry,/nodefaultlib,/opt:noicf
                -Wl,/def:${GEN}/exports.def)
            endif()
        else()
            set_target_properties(${target}_code PROPERTIES OUTPUT_NAME ${target} PREFIX "lib" SUFFIX ".so" CXX_EXTENSIONS OFF)
            target_compile_options(${target}_code PRIVATE -fPIC -fsemantic-interposition -O2 -march=x86-64-v2 -fno-strict-aliasing
                -nostdinc -nostdinc++ -w)
            target_link_options(${target}_code PRIVATE -fuse-ld=lld -nostdlib -shared
                -Wl,--eh-frame-hdr -Wl,--allow-shlib-undefined -Wl,--icf=none)
        endif()
        # a stamp from an earlier build on the executable's first start would outrank this DLL/.so
        add_custom_command(TARGET ${target}_code POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E rm -f ${XBE_COMPILER_DIR}/work/${target}/built.txt)
    endif()
endfunction()
