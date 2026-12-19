# The Suffering: Ties That Bind — Android port notes

Source media: `Suffering, The - Ties That Bind (USA, Europe) (En,Fr).iso` (XDVDFS, read-only).
Extracted `default.xbe`: 3,739,648 bytes, SHA-1 `59313a712cbc6e5983c5b085ec772c15ce1fefda`.

| Field | Value |
| --- | --- |
| Title ID | `0x4D57002C` (alt `0x4D570015`) |
| Title name | The Suffering: Ties That Bind |
| XDK | 5849 |
| Entry point | `0x2227D0` |
| Kernel thunk | `0x337700` |
| Debug path | `Suffering2_Gold.exe` |
| Sections | 16 (adds XONLINE, XNET, .XTLID vs. game 1) |
| Recompiled | 23,046 functions / 962,625 instructions / 64 partitions |

## What was done

- `xbe_symbols` (xdk/5849) generated `config/game.toml`: 152/243 functions and 10/12 data
  symbols resolved; all kernel imports resolved (0 missing).
- `xbe_recomp` generated `generated/game/` (x86_func_mapping + x86_recomp.0..63.cpp).
- Four D3D8 symbols present in the TTB XBE but missed by the byte signatures were located by
  masked-code comparison against the game-1 XBE and added to `config/game.toml` +
  `generated/game/image_symbols.h`:
  - `D3DDevice_CreatePixelShader = 0x27A820`
  - `D3DDevice_DeleteVertexShader = 0x27A5A0`
  - `D3DDevice_SetPalette = 0x2786D0`
  - `D3D_BlockOnNonSurfaceResource = 0x27BEF0`
- `D3DDevice_SetMaterial`, `D3DDevice_SetLight`, `D3DDevice_LightEnable` and `D3D_FvfShader`
  appear to be dead-stripped from the TTB XBE (no match in its D3D section); they keep
  placeholder addresses in `image_symbols.h`.
- Android project (`android/`) ported from the game-1 Android shell:
  - app label `The Suffering: Ties That Bind`, applicationId `com.suffering2.recomp`,
    default ISO folder `/storage/emulated/0/tiesthatbind`, version `1.0.0-ttb-android`.
  - native library target unchanged: `libsuffering_android.so` (arm64-v8a, API 26).
- `src/common/game_info.cpp` updated: title, name `TheSuffering2`, expected title ID
  `0x4D57002C`, `releases = {}`, `cs_aliases = {}` (game-1 critical-section aliases removed).

## Game-specific hooks status

All game-1 `X86_FUNC` hooks in `src/game/hooks.cpp`, `src/game/cheats.cpp`,
`src/game/stairs_fix.cpp`, `src/game/ui_aspect_hooks.cpp` are wrapped in `#if 0` — their guest
addresses and object layouts belong to game 1 and would corrupt game 2. The game itself runs
with the generic runtime (kernel/D3D/DirectSound/XMV HLE, pad input, touch virtual pad).

To re-enable features they must be re-addressed for the TTB XBE:
menu mouse (`CUIMgr::Update`), CUserSettings sync, Main Menu Quit, 60 Hz cloth, XMV/SRSC
yields, cellblock guards, stair fix, UI aspect hooks, cheats/aim-assist.

## Build (Windows host -> Android arm64)

```bash
cd android
JOBS=2 bash build_native.sh
export JAVA_HOME=<jdk17>
gradle assembleEnDebug assembleRuDebug
# APKs: app/build/outputs/apk/{en,ru}/debug/app-*-debug.apk
```

JDK 17, Android SDK 34, NDK 27.2.12479018, CMake 3.22.1, Ninja.

## Android bring-up fixes (after first device run)

- **DXT1/DXT3/DXT5 textures were corrupted on Android** (BCn unsupported on Mali -> CPU decode):
  `gpu::DecodeLevel` used `bsize = f.bits / 8` (1 byte per DXT1 block) instead of `f.bits`
  (8/16 bytes per block). Fixed in `XboxXBERecomp/runtime/gpu/texture.cpp`; menu/font and all
  DXT textures now decode correctly.
- **Xbox Live service enumeration assert** (`Failed (error 0x80150005)` at startup): the HLE
  `XOnlineStartup` stub returns 0 without creating the XONLINE singleton (`0x4BD2BC`), so the
  next XOnline call fails and the game executes `int3`. `src/game/ttb_fixes.cpp` hooks
  `sub_002FD676` to return an empty service list (success). The rest of the game boots normally.
- **Touch controls (firmware TTB layout)**:
  - `TouchControlsView` labels/keys now match the Xbox TTB defaults: A=Jump, B=Melee, X=Use,
    Y=Weapon cycle, RT=Fire, LT=Throw/Impale, D-pad Up=View toggle, D-pad Down=Reload,
    D-pad Right=Change thrown weapon, R3=Flashlight, Start=Menu, Back=Archives, Black=Heal.
  - In menus/front-end only the gear + "Назад" pills are shown (as in the game-1 shell).
  - Full pad is drawn only during active 3D gameplay: D3D draw hooks call `gpu::Note3DDraw()`
    for depth-tested draws; `gpu::Is3DGameplayActive()` (800 ms window) drives
    `GameActivity`'s `nativeIsGameplay()` -> `TouchControlsView.setMenuMode()`.
