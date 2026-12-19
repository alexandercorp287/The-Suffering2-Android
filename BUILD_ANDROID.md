# Building The Suffering: Ties That Bind — Android (arm64)

This repository contains the Android port source code of **The Suffering: Ties That Bind** (Xbox, Title ID `0x4D57002C`, XDK `5849`, USA/Europe release).

- **Base project / original static recompilation:** [Anthonyp85/TheSuffering-Recomp](https://github.com/Anthonyp85/TheSuffering-Recomp) (Xbox -> native Windows D3D12 / Linux Vulkan + SDL3).
- **Ties That Bind recompilation config, Android arm64 adaptation and fixes:** [alexandercorp287](https://github.com/alexandercorp287).

This repository contains **no game data**: no Xbox ISO, no `default.xbe`, and no recompiled game code (`generated/`). You must own the original Xbox disc and generate the game code locally from your own `default.xbe`.

## Repository layout

| Path | Contents |
|---|---|
| `src/` | Host/common code, TTB game fixes (`src/game/ttb_fixes.cpp`), touch-control related UI helpers, settings/launcher logic |
| `XboxXBERecomp/` | XboxXBERecomp SDK/runtime with the Android arm64 Vulkan/SDL3 adaptation and TTB fixes (`runtime/gpu/texture.cpp` DXT CPU decode fix, `Note3DDraw` gameplay detection) |
| `android/` | Android Gradle project, Java UI (`MainActivity`, `GameActivity`, `TouchControlsView`), JNI bridge (`src/suffering_android.cpp`), CMake build, pinned `glslang_inc` |
| `config/game.toml` | Recompiler configuration/symbols for The Suffering: Ties That Bind (Title ID `0x4D57002C`) |
| `patches/`, `docs/`, `tools/` | Upstream tooling, notes and patches |
| `tiesthatbind/` | Placeholder folder (`PUT_ISO_HERE.txt`) for the ISO on the phone |

## Requirements

- Linux or Windows with Git Bash / MSYS2
- JDK 17
- Android SDK (build-tools 34.0.0, platform 34)
- Android NDK `27.2.12479018`
- CMake `3.22.1` and Ninja
- Git
- Your own Xbox ISO and extracted `default.xbe` (SHA-1 `59313a712cbc6e5983c5b085ec772c15ce1fefda`)

## 1. Fetch third-party dependencies

The Android CMake build expects pinned dependency sources in `deps/`:

```bash
bash android/fetch_deps.sh
```

This clones the exact revisions used by the port:

| Dependency | Revision |
|---|---|
| SDL3 | `fa2c02bb6e21974a89ea9824bc53c9932abe5f9c` (release-3.4.16) |
| glslang | `c34bb3b6c55f6ab084124ad964be95a699700d34` (11.8.0) |
| Dear ImGui | `8199457a7d9e453f8d3d9cadc14683fb54a858b5` (v1.91.0) |
| Vulkan-Headers | `d4a196d8c84e032d27f999adcea3075517c1c97f` (v1.4.304) |
| toml++ | `30172438cee64926dc41fdd9c11fb3ba5b2ba9de` (v3.4.0) |

## 2. Extract your XBE and generate the recompiled game code

`generated/game/` is not committed because it is derived from the copyrighted Xbox executable. Generate it locally from your own `default.xbe`:

1. Extract `default.xbe` from your ISO (read-only). For example with Python:

   ```bash
   python tools/extract_xbe.py --iso "<path-to-iso>" --out .local/xbe/default.xbe
   ```

   The app accepts the Xbox USA/Europe release whose `default.xbe` SHA-1 is
   `59313a712cbc6e5983c5b085ec772c15ce1fefda`.

2. Build the host recompiler tools (`xbe_recomp`, `xbe_symbols`) from `XboxXBERecomp` / this project's CMake, or copy prebuilt tools matching XboxXBERecomp. On Windows/Linux the project's CMake target is `xbe_recomp`.

3. Generate the game translation units into `generated/game/`:

   ```bash
   xbe_recomp config/game.toml .local/xbe/default.xbe --xdk XboxXBERecomp/xdk
   ```

   The config already contains the TTB symbol addresses, including manually located
   `D3DDevice_CreatePixelShader`, `D3DDevice_DeleteVertexShader`, `D3DDevice_SetPalette` and
   `D3D_BlockOnNonSurfaceResource`. The generated folder must contain `x86_func_mapping.cpp`
   and `x86_recomp.0.cpp` … `x86_recomp.63.cpp`.

## 3. Build the native Android library (`libsuffering_android.so`)

```bash
export ANDROID_HOME=/path/to/android-sdk
export NDK_VERSION=27.2.12479018
bash android/build_native.sh
```

The script configures CMake with the NDK toolchain (`arm64-v8a`, API 26, static libc++) and copies the result to `android/native-libs/arm64-v8a/libsuffering_android.so`.

## 4. Build the APK

```bash
cd android
gradle assembleRuDebug assembleEnDebug
# Debug APKs: app/build/outputs/apk/{ru,en}/debug/app-*-debug.apk
```

Release APKs are unsigned unless configured with your own signing keystore

## Android-specific fixes included in this tree

- **DXT texture CPU decode fix** (`XboxXBERecomp/runtime/gpu/texture.cpp`): on mobile GPUs without BCn support (e.g. Mali) textures are decoded on CPU; the block stride used `f.bits / 8` instead of `f.bits` (8 bytes for DXT1, 16 for DXT3/5), which garbled all DXT textures/fonts. Fixed.
- **Xbox Live service enumeration bypass** (`src/game/ttb_fixes.cpp`): the HLE `XOnlineStartup` stub leaves the guest XONLINE singleton null, so the next service query fails with `0x80150005` and the game hits an `int3` assert. `sub_002FD676` is hooked to return success with an empty service list.
- **Gameplay-only touch pad**: D3D draw hooks call `gpu::Note3DDraw()` for depth-tested 3D draws; `gpu::Is3DGameplayActive()` drives the Android touch overlay so menus show only the Edit/Back pills while the full pad appears once the 3D world is playable.
- **TTB touch layout** (`TouchControlsView`): labels/keys match the Xbox TTB default controls (A Jump, B Melee, X Use, Y Swap weapon (hold to pick up), RT Fire, LT Throw, D-pad Up View, Down Reload, Right Thrown weapon, R3 Flashlight, Start Menu, Back Archives, Black Heal, L3 Crouch, LT Throw); menu gestures; menu gestures: tap = A, swipe = D-pad, Back pill = B.
- **App data folder**: `--appdir=/storage/emulated/0/tiesthatbind` — logs/settings/hdd are in the same user-accessible folder as the ISO.

## Notes

- The runtime is a single shared library (`libsuffering_android.so`) containing SDL3 static, glslang, the patched XboxXBERecomp runtime, the recompiled game code and the Android/touch bridge.
- The APK loads the game image from `/storage/emulated/0/tiesthatbind/` (automatically or via the launcher file picker) and requires the "All files access" permission on Android 11+.
- Game-specific hooks from the first game (mouse-style touch menus, settings sync, 60 Hz cloth, stair fixes, cheats/aim assist, aspect hooks) are not yet ported to the TTB XBE.
- All game code and assets remain the property of their respective rights holders. This is a non-commercial fan project.
