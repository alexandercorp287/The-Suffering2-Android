# The Suffering: Ties That Bind — Android (Xbox static recompilation)

Unofficial Android **arm64** port of **The Suffering: Ties That Bind** (Xbox, 2005, USA/Europe). **Source code is published in this repository.** The base runtime comes from the static-recompilation project [Anthonyp85/TheSuffering-Recomp](https://github.com/Anthonyp85/TheSuffering-Recomp) (The Suffering), adapted for *Ties That Bind* and Android by [alexandercorp287](https://github.com/alexandercorp287). No game ISO, Xbox executable or generated game code is included.

> **See also / См. также:** the first part is also ported to Android — **[The Suffering — Android](https://github.com/alexandercorp287/The-Suffering-Android)**.

---

## English

### What is this

- Native Android build of the recompiled Xbox title **The Suffering: Ties That Bind** (Title ID `0x4D57002C`, XDK 5849, `default.xbe` SHA-1 `59313a712cbc6e5983c5b085ec772c15ce1fefda`).
- Runs the original Xbox game code recompiled to C++ and linked into `libsuffering_android.so` with Vulkan rendering, SDL3 and touch controls.
- RU and EN app interfaces are separate APKs; both run the same original English game video/audio.

### Download

Open the **[Releases](../../releases)** page and download:

| Build | Description |
|---|---|
| `TheSuffering2-Android-1.0.3-EN.apk` | English app interface |
| `TheSuffering2-Android-1.0.3-RU.apk` | Русский интерфейс приложения |

### Requirements

- Android **8.0+** (API 26), **arm64-v8a** phone or tablet.
- GPU with **Vulkan 1.2** (tested on Mali-G57 MC2 / Android 16).
- About **6–8 GB** of free storage for the Xbox disc image.
- Your own copy of the Xbox disc image of **The Suffering: Ties That Bind (USA, Europe)**. The ISO is not included in this repository or in the releases.
- Touchscreen; a Bluetooth/USB gamepad can also be used.

### Where to get the disc image

The port is built for the Xbox USA/Europe release (`default.xbe` SHA-1 `59313a712cbc6e5983c5b085ec772c15ce1fefda`). Download the ISO from Google Drive (thanks to the uploader):

- **Suffering, The - Ties That Bind (USA, Europe) (En,Fr).7z**:
  https://drive.google.com/file/d/11uAR3Ul0X5ZZ3ISDFCHMiQ3FCVSQtUo_/view?usp=sharing

Unpack the `.7z` archive (it contains `Suffering, The - Ties That Bind (USA, Europe) (En,Fr).iso`) and copy the `.iso` into the `tiesthatbind` folder on the phone.

### Installation

1. **Install the APK**
   Download the EN or RU APK from **Releases**, open it on the phone and allow installing from unknown sources.

2. **Put the ISO into the right folder**
   On the phone's internal storage, create the folder `tiesthatbind` in the storage root and put the ISO inside:

   ```
   Internal storage/
   └── tiesthatbind/
       └── Suffering, The - Ties That Bind (USA, Europe) (En,Fr).iso
   ```

   Full path: `/storage/emulated/0/tiesthatbind/` (also shown as `/sdcard/tiesthatbind/`). Subfolders one level deep are also scanned. Copy over USB (MTP) or with any file manager. The repository includes `tiesthatbind/PUT_ISO_HERE.txt` as a reminder.

3. **Grant "All files access"**
   Launch **The Suffering: Ties That Bind**. The app asks for file access — allow **All files access** (Android 11+: *Settings → Apps → The Suffering: Ties That Bind → Permissions → Files and media / All files access*). This is required to read the ISO from phone storage. Nothing is uploaded anywhere.

4. **Select the disc image (if needed)**
   The launcher finds `.iso` files in `/storage/emulated/0/tiesthatbind/` automatically. If not, tap **CHOOSE ISO** and select the ISO manually.

5. **Start the game**
   Tap **START GAME**. The first launch takes 15–40 seconds (loading the image and compiling/caching shaders). Wait for the title screen.

### Controls

**Menus and front-end:** only the `⚙ EDIT` and `◄ Back` pills are visible (no button cluster).

- **Tap the screen** = **A** (confirm / select)
- **Swipe left / right / up / down** = **D-pad left / right / up / down** (navigate menu items)
- **◄ Back** pill = **B** (back / cancel)
- **Physical gamepad** works in menus and gameplay.
- `⚙ EDIT` always opens the touch-layout editor.

**Active 3D gameplay:** the full touch pad appears automatically once the world is loaded and the player can move, and hides again in loading screens/FMVs/menus.

- **Move / look:** touch the left half of the screen for the floating left stick; touch the right half (not on a button) for the floating right stick.
- **On-screen buttons** (can be moved and resized in the layout editor):

  | Button | Xbox control | Action |
  |---|---|---|
  | **FIRE** | RT | Fire weapon / attack |
  | **JUMP** | A | Jump / climb / dismount |
  | **USE** | X | Interact / use |
  | **MELEE** | B | Melee attack |
  | **SWAP WEAPON** | Y | Switch carried weapon / cycle weapon-item |
  | **TAKE** | X | Hold to pick up another weapon / item |
  | **CROUCH** | L3 | Crouch (press and hold left stick click) |
  | **THROW** | LT | Throw weapon / impale attack |
  | **VIEW** | D-pad Up | Toggle 1st / 3rd person view |
  | **RELOAD** | D-pad Down | Reload weapon |
  | **GRENADE** | D-pad Right | Change thrown weapon |
  | **HEAL** | Black | Use Xombium / heal |
  | **FLASH** | R3 | Flashlight |
  | **ARCHIVE** | Back | Archives / map / objectives / morality |
  | **MENU** | Start | Pause / menu |
  | **BRIGHT** | toggle | Gamma: 100% / 130% / 160% / 195% / 235% |

### Moving and resizing buttons

- Tap **⚙ EDIT** in the top-left corner (available in gameplay and in menus) to open the layout editor.
- **Drag** any button to move it; tap a button to select it, then drag the round corner handle to resize it.
- Use **− / +** for fine size steps; **DONE** saves, **RESET** restores defaults.
- The layout is saved on the device (`touch_layout_ttb` preferences).

### Notes & known limitations

- **Touch-menu mouse emulation** from the first game's Android port is not ported yet; menus use pad gestures as described above (tap = A, swipes = D-pad, Back = B).
- **Game-specific hooks** from the first game (settings sync, 60 Hz cloth fix, stair fix, cellblock guards, aim assist, cheats, UI aspect hooks) are not yet re-addressed for the *Ties That Bind* XBE. Brightness control works.
- App data (logs, settings, virtual HDD) is stored in `/storage/emulated/0/tiesthatbind/`: `logs/suffering.log`, `hdd/`.
- **Black screen / Vulkan error:** the device needs Vulkan 1.2. Wait for the first shader prewarm; close background apps if the phone throttles.

### Source code & credits

- **Base project (original static recompilation of The Suffering):** [Anthonyp85/TheSuffering-Recomp](https://github.com/Anthonyp85/TheSuffering-Recomp) — many thanks to its author.
- **Ties That Bind recompilation config, Android arm64 adaptation and fixes:** [alexandercorp287](https://github.com/alexandercorp287) — TTB XBE config/symbols, DXT CPU decode fix for Mali GPUs, Xbox Live startup bypass, touch controls/layout editor, gameplay-only pad visibility, RU/EN launcher and build scripts.
- **Build instructions and source layout:** [BUILD_ANDROID.md](BUILD_ANDROID.md).
- The repository contains the port's own source code and **no game data**: no ISO, no `default.xbe` and no generated game translation units (`generated/`). Generate the game code locally from your own Xbox disc as described in `BUILD_ANDROID.md`.

---

## Русский

> **Первая часть также портирована на Android:** [The Suffering — Android](https://github.com/alexandercorp287/The-Suffering-Android).

### Что это

- Нативный Android-порт перекомпилированной Xbox-игры **The Suffering: Ties That Bind** (Title ID `0x4D57002C`, XDK 5849, `default.xbe` SHA-1 `59313a712cbc6e5983c5b085ec772c15ce1fefda`).
- Оригинальный код Xbox-игры статически рекомпилирован в C++ и собран в `libsuffering_android.so` вместе с Vulkan-рендером, SDL3 и сенсорным управлением.
- RU и EN интерфейсы приложения — отдельные APK; сама игра, видео и звук оригинальные (английские).

### Скачать

Откройте раздел **[Releases](../../releases)** и скачайте:

| Сборка | Описание |
|---|---|
| `TheSuffering2-Android-1.0.3-RU.apk` | Русский интерфейс приложения |
| `TheSuffering2-Android-1.0.3-EN.apk` | English app interface |

### Требования

- Android **8.0+** (API 26), телефон или планшет **arm64-v8a**.
- GPU с поддержкой **Vulkan 1.2** (проверено на Mali-G57 MC2 / Android 16).
- Около **6–8 ГБ** свободного места под образ диска Xbox.
- Свой образ диска Xbox **The Suffering: Ties That Bind (USA, Europe)**. ISO не входит в репозиторий и релизы.
- Сенсорный экран; при желании можно подключить Bluetooth/USB-геймпад.

### Где взять ISO

Порт собран под Xbox-версию USA/Europe (`default.xbe` SHA-1 `59313a712cbc6e5983c5b085ec772c15ce1fefda`). Скачайте образ с Google Drive (спасибо загрузчику):

- **Suffering, The - Ties That Bind (USA, Europe) (En,Fr).7z**:
  https://drive.google.com/file/d/11uAR3Ul0X5ZZ3ISDFCHMiQ3FCVSQtUo_/view?usp=sharing

Распакуйте архив `.7z` (внутри `Suffering, The - Ties That Bind (USA, Europe) (En,Fr).iso`) и положите `.iso` в папку `tiesthatbind` на телефоне.

### Установка

1. **Установите APK**
   Скачайте RU или EN APK из **Releases**, откройте на телефоне и разрешите установку из неизвестных источников.

2. **Положите ISO в нужную папку**
   Во внутренней памяти телефона создайте папку `tiesthatbind` в корне и положите туда ISO:

   ```
   Internal storage/
   └── tiesthatbind/
       └── Suffering, The - Ties That Bind (USA, Europe) (En,Fr).iso
   ```

   Полный путь: `/storage/emulated/0/tiesthatbind/` (он же `/sdcard/tiesthatbind/`). Подпапки на один уровень тоже сканируются. Можно копировать по USB (MTP) или файловым менеджером. В репозитории лежит напоминание `tiesthatbind/PUT_ISO_HERE.txt`.

3. **Выдайте доступ ко всем файлам**
   Запустите **The Suffering: Ties That Bind**. Приложение попросит доступ к файлам — разрешите **All files access** (Android 11+: *Настройки → Приложения → The Suffering: Ties That Bind → Разрешения → Файлы и медиа / Доступ ко всем файлам*). Это нужно, чтобы читать ISO с памяти телефона. Ничего никуда не отправляется.

4. **Выберите образ (если нужно)**
   Лаунчер сам находит `.iso` в `/storage/emulated/0/tiesthatbind/`. Если не нашёл — нажмите **ВЫБРАТЬ ISO** и укажите файл вручную.

5. **Запустите игру**
   Нажмите **ЗАПУСТИТЬ ИГРУ**. Первый запуск занимает 15–40 секунд (загрузка образа, компиляция и кэширование шейдеров). Дождитесь главного экрана.

### Управление

**Меню и заставка:** видны только кнопки `⚙ РЕД.` и `◄ Назад` (игровой пад скрыт).

- **Тап по экрану** = **A** (подтвердить / выбрать)
- **Свайп влево / вправо / вверх / вниз** = **D-pad** (навигация по меню)
- Кнопка **◄ Назад** = **B** (назад / отмена)
- **Физический геймпад** работает и в меню, и в игре.
- `⚙ РЕД.` всегда открывает редактор раскладки.

**В активном 3D-геймплее:** полный набор сенсорных кнопок появляется автоматически, когда мир прогрузился и игрок может идти; в загрузках, роликах и меню он скрывается.

- **Движение / обзор:** левая половина экрана — плавающий левый стик; правая половина (не на кнопке) — плавающий правый стик.
- **Экранные кнопки** (можно двигать и менять размер в редакторе):

  | Кнопка | Кнопка Xbox | Действие |
  |---|---|---|
  | **ОГОНЬ** | RT | Огонь / атака |
  | **ПРЫЖОК** | A | Прыжок / залезть / спрыгнуть |
  | **ДЕЙСТВИЕ** | X | Взаимодействие / использовать |
  | **УДАР** | B | Ближний бой |
  | **СМЕНА ОРУЖИЯ** | Y | Сменить оружие в руках / переключить оружие-предмет |
  | **ВЗЯТЬ** | X | Удерживать, чтобы поднять другое оружие / предмет |
  | **ПРИСЕСТЬ** | L3 | Присесть (нажать и держать клик левого стика) |
  | **БРОСОК** | LT | Бросок / импейл-атака |
  | **ВИД** | D-pad вверх | Переключить 1-е / 3-е лицо |
  | **ЗАРЯД** | D-pad вниз | Перезарядка |
  | **ГРАНАТЫ** | D-pad вправо | Смена метательного оружия |
  | **ЛЕЧИТЬ** | Black | Использовать Xombium / лечение |
  | **ФОНАРЬ** | R3 | Фонарик |
  | **АРХИВ** | Back | Архивы / карта / цели / мораль |
  | **МЕНЮ** | Start | Пауза / меню |
  | **ЯРК** | переключатель | Гамма: 100% / 130% / 160% / 195% / 235% |

### Перемещение и размер кнопок

- Нажмите **⚙ РЕД.** в левом верхнем углу (доступно в игре и меню) — откроется редактор раскладки.
- **Перетаскивайте** кнопки для перемещения; нажмите кнопку для выбора и тяните круглый уголок для изменения размера.
- Кнопки **− / +** — точная подстройка размера; **ГОТОВО** — сохранить, **СБРОС** — вернуть раскладку по умолчанию.
- Раскладка сохраняется на устройстве (настройки `touch_layout_ttb`).

### Примечания и известные ограничения

- **Эмуляция мыши для сенсорных меню** из порта первой части пока не перенесена; меню управляются жестами (тап = A, свайпы = D-pad, Назад = B).
- **Игровые хуки первой части** (синхронизация настроек, фикс ткани 60 Гц, фикс лестниц, блок-скрипты, автоаим, читы, aspect-хуки) пока не перенесены на адреса XBE *Ties That Bind*. Регулировка яркости работает.
- Данные приложения (логи, настройки, виртуальный HDD) хранятся в `/storage/emulated/0/tiesthatbind/`: `logs/suffering.log`, `hdd/`.
- **Чёрный экран / ошибка Vulkan:** нужен Vulkan 1.2. Дождитесь первого прогрева шейдеров; закройте фоновые приложения при троттлинге.

### Исходный код и благодарности

- **Базовый проект (статическая рекомпиляция The Suffering):** [Anthonyp85/TheSuffering-Recomp](https://github.com/Anthonyp85/TheSuffering-Recomp) — большое спасибо автору.
- **Конфиг рекомпиляции Ties That Bind, адаптация под Android arm64 и исправления:** [alexandercorp287](https://github.com/alexandercorp287) — конфиг/символы XBE TTB, исправление CPU-декода DXT для Mali, обход ассерта Xbox Live при старте, сенсорное управление и редактор раскладки, показ пада только в геймплее, RU/EN лаунчер и скрипты сборки.
- **Сборка и структура исходников:** [BUILD_ANDROID.md](BUILD_ANDROID.md).
- В репозитории только исходный код порта и **нет игровых данных**: ни ISO, ни `default.xbe`, ни сгенерированного кода игры (`generated/`). Сгенерируйте код игры локально из своего образа Xbox по инструкции в `BUILD_ANDROID.md`.
