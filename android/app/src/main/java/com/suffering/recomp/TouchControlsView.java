package com.suffering.recomp;

import android.content.Context;
import android.content.SharedPreferences;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.Paint;
import android.graphics.RectF;
import android.view.MotionEvent;
import android.view.View;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/**
 * On-screen controls for the Android port.
 * - Gameplay: minimal thumb-friendly pad (fire, jump, use, reload, grenade, insanity, heal, weapon/item switch,
 *   category, flashlight, menu) plus floating left/right sticks. Buttons can be dragged and resized in the
 *   built-in layout editor (gear button "РЕД." top-left); the layout is saved in SharedPreferences.
 * - Menus: the pad is hidden; touches act as a mouse pointer for the guest UI and a "Назад" button sends Back.
 */
final class TouchControlsView extends View {

    // XInput digital button bits as the recompiled xapi expects them.
    static final int BTN_DPAD_UP = 0x0001;
    static final int BTN_DPAD_DOWN = 0x0002;
    static final int BTN_DPAD_LEFT = 0x0004;
    static final int BTN_DPAD_RIGHT = 0x0008;
    static final int BTN_START = 0x0010;
    static final int BTN_BACK = 0x0020;
    static final int BTN_L3 = 0x0040;
    static final int BTN_R3 = 0x0080;

    interface Listener {
        void onPadChanged();
        void onMenuTouch(float x, float y, int action);
        void onAimAssistChanged(boolean enabled);
        void onBrightnessChanged(float gamma);
    }

    private static final int SHAPE_CIRCLE = 0;
    private static final int SHAPE_PILL = 1;
    private static final float[] BRIGHTNESS_GAMMA = { 1.0f, 1.30f, 1.60f, 1.95f, 2.35f };

    private static final class Button {
        final String key;          // prefs key + editor name
        final String label;        // text drawn on the button
        final int shape;
        final int buttonBit;       // XInput digital bit, or 0
        final int analogIndex;     // analog[0..7]: A,B,X,Y,black,white,LT,RT, or -1
        final int color;
        final float baseDp1;       // circle radius dp, or pill half-width dp
        final float baseDp2;       // pill half-height dp (unused for circles)
        final float defOffX;       // default offset from right edge, dp
        final float defOffY;       // default offset from bottom (or top) edge, dp
        final boolean defFromTop;

        float nx = 0.5f, ny = 0.5f, scale = 1f;  // normalized center + size multiplier
        float cx, cy, radius;
        final RectF rect = new RectF();
        int pointerId = -1;
        boolean pressed;

        Button(String key, String label, int shape, int buttonBit, int analogIndex, int color,
               float baseDp1, float baseDp2, float defOffX, float defOffY, boolean defFromTop) {
            this.key = key;
            this.label = label;
            this.shape = shape;
            this.buttonBit = buttonBit;
            this.analogIndex = analogIndex;
            this.color = color;
            this.baseDp1 = baseDp1;
            this.baseDp2 = baseDp2;
            this.defOffX = defOffX;
            this.defOffY = defOffY;
            this.defFromTop = defFromTop;
        }

        boolean hit(float x, float y) {
            if (shape == SHAPE_CIRCLE) {
                float dx = x - cx, dy = y - cy;
                float rr = radius * 1.16f;
                return dx * dx + dy * dy <= rr * rr;
            }
            return x >= rect.left && x <= rect.right && y >= rect.top && y <= rect.bottom;
        }
    }

    private final List<Button> buttons = new ArrayList<>();
    private final Map<Integer, Button> pointerButton = new HashMap<>();
    private final Map<Integer, Boolean> pointerLeftStick = new HashMap<>();
    private final Map<Integer, Boolean> pointerRightStick = new HashMap<>();

    private final Paint paint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint textPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final float density;
    private final SharedPreferences prefs;
    private boolean layoutReady;

    private float leftStickBaseX, leftStickBaseY, leftStickX, leftStickY;
    private float rightStickBaseX, rightStickBaseY, rightStickX, rightStickY;
    private boolean leftStickActive, rightStickActive;
    private int leftStickPointer = -1, rightStickPointer = -1;
    private final float stickRadius;
    private final float stickDeadZone = 0.12f;

    private int buttonsMask;
    private final int[] analog = new int[8];
    private int lx, ly, rx, ry;

    private boolean hidden;
    private Listener listener;

    // Menu mode: the pad is not drawn; touches become mouse pointer/click events for the game's menus.
    private boolean menuMode = true;
    private int menuPointerId = -1;
    private boolean menuDown;
    private float menuX, menuY;
    private final RectF menuBackRect = new RectF();
    private int menuBackPointer = -1;
    private boolean menuBackPressed;
    // Short pad taps synthesized by menu touch gestures (tap = A, swipe = D-pad, Back pill = B).
    private int pulseMask;
    private final int[] pulseAnalog = new int[8];
    private int pulseSeq;
    private final RectF gearRect = new RectF();
    private int gearPointer = -1;
    private final RectF aimRect = new RectF();
    private int aimPointer = -1;
    private boolean aimAssist = true;
    private final RectF brightRect = new RectF();
    private int brightPointer = -1;
    private int brightnessLevel = 1;

    // Layout editor.
    private boolean editorMode;
    private int editorSelected = -1;
    private int editorDrag = -1;
    private int editorResize = -1;
    private float dragOffX, dragOffY;
    private final RectF tbDone = new RectF();
    private final RectF tbReset = new RectF();
    private final RectF tbMinus = new RectF();
    private final RectF tbPlus = new RectF();

    TouchControlsView(Context context) {
        super(context);
        density = context.getResources().getDisplayMetrics().density;
        stickRadius = 78f * density;
        prefs = context.getSharedPreferences("touch_layout_ttb", Context.MODE_PRIVATE);
        aimAssist = prefs.getBoolean("aim_on", true);
        brightnessLevel = Math.max(0, Math.min(BRIGHTNESS_GAMMA.length - 1, prefs.getInt("brightness_level", 1)));
        textPaint.setTextAlign(Paint.Align.CENTER);
        textPaint.setFakeBoldText(true);
        setFocusable(false);
        buildButtons();
    }

    void setListener(Listener l) {
        listener = l;
    }

    void setHidden(boolean hide) {
        hidden = hide;
        if (hide) releaseAll();
        invalidate();
    }

    boolean isMenuMode() {
        return menuMode;
    }

    boolean isEditing() {
        return editorMode;
    }

    boolean isAimAssistEnabled() {
        return aimAssist;
    }

    private void toggleAimAssist() {
        aimAssist = !aimAssist;
        prefs.edit().putBoolean("aim_on", aimAssist).apply();
        if (listener != null) listener.onAimAssistChanged(aimAssist);
        invalidate();
    }

    float getBrightnessGamma() {
        return BRIGHTNESS_GAMMA[brightnessLevel];
    }

    private void cycleBrightness() {
        brightnessLevel = (brightnessLevel + 1) % BRIGHTNESS_GAMMA.length;
        prefs.edit().putInt("brightness_level", brightnessLevel).apply();
        if (listener != null) listener.onBrightnessChanged(getBrightnessGamma());
        invalidate();
    }

    void setMenuMode(boolean menu) {
        if (menuMode == menu) return;
        menuMode = menu;
        if (!editorMode) {
            if (menu) releaseAll();
            invalidate();
            if (!menu && listener != null) listener.onPadChanged();
        }
    }

    private void buildButtons() {
        buttons.clear();
        // key, label, shape, bit, analog, color, baseDp1, baseDp2, offX, offY, fromTop
        // The Suffering: Ties That Bind default Xbox layout (labels match what each button does in game)
        buttons.add(new Button("fire", Lang.t("ОГОНЬ", "FIRE"), SHAPE_CIRCLE, 0, 7, 0xFFFF7043, 46f, 0f, 76f, 76f, false));
        buttons.add(new Button("jump", Lang.t("ПРЫЖОК", "JUMP"), SHAPE_CIRCLE, 0, 0, 0xFF4CD68A, 34f, 0f, 178f, 68f, false));
        buttons.add(new Button("use", Lang.t("ДЕЙСТВИЕ", "USE"), SHAPE_CIRCLE, 0, 2, 0xFF5FA8FF, 32f, 0f, 78f, 174f, false));
        buttons.add(new Button("melee", Lang.t("УДАР", "MELEE"), SHAPE_CIRCLE, 0, 1, 0xFFFF6B6B, 32f, 0f, 174f, 158f, false));
        buttons.add(new Button("throw", Lang.t("БРОСОК", "THROW"), SHAPE_CIRCLE, 0, 6, 0xFFFFC857, 32f, 0f, 272f, 110f, false));
        buttons.add(new Button("crouch", Lang.t("ПРИСЕСТЬ", "CROUCH"), SHAPE_CIRCLE, BTN_L3, -1, 0xFF7BD88F, 32f, 0f, 430f, 180f, false));
        buttons.add(new Button("weapon", Lang.t("СМЕНА ОРУЖИЯ", "SWAP WEAPON"), SHAPE_CIRCLE, 0, 3, 0xFFC68CFF, 32f, 0f, 264f, 200f, false));
        buttons.add(new Button("pickup", Lang.t("ВЗЯТЬ", "TAKE"), SHAPE_CIRCLE, 0, 2, 0xFF66BBFF, 30f, 0f, 430f, 100f, false));
        buttons.add(new Button("heal", Lang.t("ЛЕЧИТЬ", "HEAL"), SHAPE_CIRCLE, 0, 4, 0xFF4FD1C5, 28f, 0f, 354f, 166f, false));
        buttons.add(new Button("thrown", Lang.t("ГРАНАТЫ", "GRENADE"), SHAPE_CIRCLE, BTN_DPAD_RIGHT, -1, 0xFFE0E0E0, 30f, 0f, 360f, 74f, false));
        buttons.add(new Button("view", Lang.t("ВИД", "VIEW"), SHAPE_PILL, BTN_DPAD_UP, -1, 0xFFB8C4D0, 34f, 17f, 316f, 30f, false));
        buttons.add(new Button("reload", Lang.t("ЗАРЯД", "RELOAD"), SHAPE_PILL, BTN_DPAD_DOWN, -1, 0xFFD0A060, 34f, 17f, 190f, 30f, true));
        buttons.add(new Button("archive", Lang.t("АРХИВ", "ARCHIVE"), SHAPE_PILL, BTN_BACK, -1, 0xFF9FB4C8, 34f, 17f, 190f, 74f, true));
        buttons.add(new Button("flashlight", Lang.t("ФОНАРЬ", "FLASH"), SHAPE_PILL, BTN_R3, -1, 0xFFFFE08A, 52f, 20f, 62f, 28f, true));
        buttons.add(new Button("menu", Lang.t("МЕНЮ", "MENU"), SHAPE_PILL, BTN_START, -1, 0xFFE8E8E8, 52f, 20f, 62f, 74f, true));
    }

    // In non-gameplay (title/menus) show only the controls needed to navigate Riot menus with the pad:
    // left stick, A (confirm), B (back), Start (pause/menu), Back (archives) and D-pad Up/Down.
    private boolean isVisible(Button b) {
        if (!menuMode) return true;
        return b.key.equals("jump") || b.key.equals("melee") || b.key.equals("menu") || b.key.equals("archive")
                || b.key.equals("view") || b.key.equals("reload");
    }

    private void computeDefaults(float wdp, float hdp) {
        float k = Math.min(1f, hdp / 400f);
        for (Button b : buttons) {
            b.nx = clamp((wdp - b.defOffX * k) / wdp, 0.02f, 0.98f);
            b.ny = b.defFromTop ? clamp((b.defOffY * k) / hdp, 0.02f, 0.98f)
                                : clamp((hdp - b.defOffY * k) / hdp, 0.02f, 0.98f);
            b.scale = 1f;
        }
    }

    private void applySavedLayout() {
        for (int i = 0; i < buttons.size(); i++) {
            String p = buttons.get(i).key + "_";
            if (!prefs.contains(p + "x")) continue;
            Button b = buttons.get(i);
            b.nx = clamp(prefs.getFloat(p + "x", b.nx), 0.02f, 0.98f);
            b.ny = clamp(prefs.getFloat(p + "y", b.ny), 0.02f, 0.98f);
            b.scale = clamp(prefs.getFloat(p + "s", b.scale), 0.4f, 2.6f);
        }
    }

    private void saveLayout() {
        SharedPreferences.Editor e = prefs.edit();
        for (Button b : buttons) {
            String p = b.key + "_";
            e.putFloat(p + "x", b.nx);
            e.putFloat(p + "y", b.ny);
            e.putFloat(p + "s", b.scale);
        }
        e.apply();
    }

    private static float clamp(float v, float lo, float hi) {
        return v < lo ? lo : (v > hi ? hi : v);
    }

    private void layoutButtons() {
        if (buttons.isEmpty() || getWidth() <= 0 || getHeight() <= 0) return;
        float d = density;
        float wdp = getWidth() / d, hdp = getHeight() / d;
        float k = Math.min(1f, hdp / 400f);
        for (Button b : buttons) {
            float cx = b.nx * getWidth();
            float cy = b.ny * getHeight();
            b.cx = cx;
            b.cy = cy;
            if (b.shape == SHAPE_CIRCLE) {
                b.radius = b.baseDp1 * k * d * b.scale;
                b.rect.set(cx - b.radius, cy - b.radius, cx + b.radius, cy + b.radius);
            } else {
                float hw = b.baseDp1 * k * d * b.scale;
                float hh = b.baseDp2 * k * d * b.scale;
                b.rect.set(cx - hw, cy - hh, cx + hw, cy + hh);
                b.radius = Math.max(hw, hh);
            }
        }
    }

    @Override
    protected void onSizeChanged(int w, int h, int oldw, int oldh) {
        super.onSizeChanged(w, h, oldw, oldh);
        float d = density;
        float wdp = w / d, hdp = h / d;
        if (!layoutReady) {
            computeDefaults(wdp, hdp);
            applySavedLayout();
            layoutReady = true;
        }
        layoutButtons();
        gearRect.set(12f * d, 12f * d, 92f * d, 46f * d);
        aimRect.set(100f * d, 12f * d, 206f * d, 46f * d);
        brightRect.set(214f * d, 12f * d, 330f * d, 46f * d);
        menuBackRect.set(100f * d, 12f * d, 232f * d, 46f * d);
        // Editor toolbar geometry: compact floating bar at the top center so corner buttons stay visible.
        float top = 6f * d, bh = 32f * d;
        float x0 = w * 0.5f - 136f * d;
        tbDone.set(x0 + 0f * d, top, x0 + 84f * d, top + bh);
        tbReset.set(x0 + 90f * d, top, x0 + 174f * d, top + bh);
        tbMinus.set(x0 + 186f * d, top, x0 + 222f * d, top + bh);
        tbPlus.set(x0 + 228f * d, top, x0 + 264f * d, top + bh);
    }

    private int editorPointer = -1;

    // ---------------------------------------------------------------- layout editor

    private void openEditor() {
        if (editorMode || hidden) return;
        editorMode = true;
        editorSelected = -1;
        editorDrag = -1;
        editorResize = -1;
        gearPointer = -1;
        releaseAll();
        invalidate();
    }

    private void closeEditor() {
        saveLayout();
        editorMode = false;
        editorSelected = -1;
        editorDrag = -1;
        editorResize = -1;
        editorPointer = -1;
        if (listener != null) listener.onPadChanged();
        invalidate();
    }

    private void resetEditorLayout() {
        prefs.edit().clear().apply();
        if (getWidth() > 0 && getHeight() > 0) {
            computeDefaults(getWidth() / density, getHeight() / density);
        }
        editorSelected = -1;
        editorDrag = -1;
        editorResize = -1;
        layoutButtons();
        invalidate();
    }

    private void adjustSelected(float delta) {
        if (editorSelected < 0 || editorSelected >= buttons.size()) return;
        Button b = buttons.get(editorSelected);
        b.scale = clamp(b.scale + delta, 0.4f, 2.6f);
        layoutButtons();
        saveLayout();
        invalidate();
    }

    private float[] handlePoint(Button b) {
        if (b.shape == SHAPE_CIRCLE) {
            return new float[] { b.cx + b.radius * 0.74f, b.cy + b.radius * 0.74f };
        }
        return new float[] { b.rect.right, b.rect.bottom };
    }

    private void resizeButton(Button b, float x, float y) {
        float d = density;
        float hdp = Math.max(getHeight(), 1) / d;
        float k = Math.min(1f, hdp / 400f);
        float dx = x - b.cx, dy = y - b.cy;
        float newScale;
        if (b.shape == SHAPE_CIRCLE) {
            float baseR = b.baseDp1 * k * d * 0.74f;
            newScale = baseR > 0f ? (float) Math.hypot(dx, dy) / baseR : 1f;
        } else {
            float hw = b.baseDp1 * k * d;
            float hh = b.baseDp2 * k * d;
            newScale = Math.max(Math.abs(dx) / Math.max(hw, 1f), Math.abs(dy) / Math.max(hh, 1f));
        }
        b.scale = clamp(newScale, 0.4f, 2.6f);
        layoutButtons();
    }

    private boolean handleEditorTouch(MotionEvent event) {
        int action = event.getActionMasked();
        switch (action) {
            case MotionEvent.ACTION_DOWN: {
                editorPointer = event.getPointerId(0);
                float x = event.getX(0), y = event.getY(0);
                if (tbDone.contains(x, y)) {
                    closeEditor();
                    return true;
                }
                if (tbReset.contains(x, y)) {
                    resetEditorLayout();
                    return true;
                }
                if (tbMinus.contains(x, y)) {
                    adjustSelected(-0.1f);
                    return true;
                }
                if (tbPlus.contains(x, y)) {
                    adjustSelected(0.1f);
                    return true;
                }
                if (editorSelected >= 0 && editorSelected < buttons.size()) {
                    float[] hp = handlePoint(buttons.get(editorSelected));
                    float hx = x - hp[0], hy = y - hp[1];
                    float hr = 28f * density;
                    if (hx * hx + hy * hy <= hr * hr) {
                        editorResize = editorSelected;
                        editorDrag = -1;
                        invalidate();
                        return true;
                    }
                }
                for (int i = buttons.size() - 1; i >= 0; i--) {
                    Button b = buttons.get(i);
                    if (b.hit(x, y)) {
                        editorSelected = i;
                        editorDrag = i;
                        editorResize = -1;
                        dragOffX = b.cx - x;
                        dragOffY = b.cy - y;
                        invalidate();
                        return true;
                    }
                }
                editorSelected = -1;
                editorDrag = -1;
                editorResize = -1;
                invalidate();
                return true;
            }
            case MotionEvent.ACTION_MOVE: {
                int idx = event.findPointerIndex(editorPointer);
                if (idx < 0) idx = 0;
                float x = event.getX(idx), y = event.getY(idx);
                if (editorResize >= 0 && editorResize < buttons.size()) {
                    resizeButton(buttons.get(editorResize), x, y);
                    invalidate();
                } else if (editorDrag >= 0 && editorDrag < buttons.size()) {
                    Button b = buttons.get(editorDrag);
                    int w = Math.max(getWidth(), 1), h = Math.max(getHeight(), 1);
                    b.nx = clamp((x + dragOffX) / w, 0.02f, 0.98f);
                    b.ny = clamp((y + dragOffY) / h, 0.02f, 0.98f);
                    layoutButtons();
                    invalidate();
                }
                return true;
            }
            case MotionEvent.ACTION_UP:
            case MotionEvent.ACTION_POINTER_UP: {
                int idx = event.getActionIndex();
                if (action == MotionEvent.ACTION_POINTER_UP && event.getPointerId(idx) != editorPointer) return true;
                if (editorDrag >= 0 || editorResize >= 0) saveLayout();
                editorDrag = -1;
                editorResize = -1;
                editorPointer = -1;
                invalidate();
                return true;
            }
            case MotionEvent.ACTION_CANCEL: {
                if (editorDrag >= 0 || editorResize >= 0) saveLayout();
                editorDrag = -1;
                editorResize = -1;
                editorPointer = -1;
                invalidate();
                return true;
            }
            default:
                return true;
        }
    }

    // ---------------------------------------------------------------- matching mode

    private void pulseBit(int bit) {
        pulseMask |= bit;
        final int seq = ++pulseSeq;
        if (listener != null) listener.onPadChanged();
        invalidate();
        postDelayed(() -> {
            if (seq != pulseSeq) return;
            pulseMask = 0;
            if (listener != null) listener.onPadChanged();
            invalidate();
        }, 90);
    }

    private void pulseAnalog(int idx) {
        pulseAnalog[idx] = 255;
        final int seq = ++pulseSeq;
        if (listener != null) listener.onPadChanged();
        invalidate();
        postDelayed(() -> {
            if (seq != pulseSeq) return;
            for (int i = 0; i < 8; i++) pulseAnalog[i] = 0;
            if (listener != null) listener.onPadChanged();
            invalidate();
        }, 90);
    }

    private float menuStartX, menuStartY;
    private long menuDownMs;
    private boolean menuSwipeFired;

    private boolean handleMenuTouch(MotionEvent event) {
        int action = event.getActionMasked();
        float d = density;
        switch (action) {
            case MotionEvent.ACTION_DOWN: {
                float x = event.getX(0), y = event.getY(0);
                if (gearRect.contains(x, y)) {
                    openEditor();
                    return true;
                }
                menuX = x;
                menuY = y;
                if (menuBackRect.contains(x, y)) {
                    menuBackPointer = event.getPointerId(0);
                    menuBackPressed = true;
                    pulseAnalog(1);  // B = back/cancel
                    invalidate();
                    return true;
                }
                menuPointerId = event.getPointerId(0);
                menuDown = true;
                menuSwipeFired = false;
                menuStartX = x;
                menuStartY = y;
                menuDownMs = System.currentTimeMillis();
                invalidate();
                return true;
            }
            case MotionEvent.ACTION_MOVE: {
                if (menuBackPointer != -1) return true;
                int idx = event.findPointerIndex(menuPointerId);
                if (idx >= 0) {
                    menuX = event.getX(idx);
                    menuY = event.getY(idx);
                    if (!menuSwipeFired) {
                        float dx = menuX - menuStartX, dy = menuY - menuStartY;
                        float th = 30f * d;
                        if (Math.abs(dx) >= th || Math.abs(dy) >= th) {
                            menuSwipeFired = true;
                            if (Math.abs(dx) >= Math.abs(dy)) pulseBit(dx > 0 ? BTN_DPAD_RIGHT : BTN_DPAD_LEFT);
                            else pulseBit(dy > 0 ? BTN_DPAD_DOWN : BTN_DPAD_UP);
                        }
                    }
                    invalidate();
                }
                return true;
            }
            case MotionEvent.ACTION_UP:
            case MotionEvent.ACTION_POINTER_UP: {
                int idx = event.getActionIndex();
                int id = event.getPointerId(idx);
                if (id == menuBackPointer) {
                    menuBackPressed = false;
                    menuBackPointer = -1;
                    invalidate();
                    return true;
                }
                if (id == menuPointerId) {
                    menuDown = false;
                    menuPointerId = -1;
                    if (!menuSwipeFired && System.currentTimeMillis() - menuDownMs < 700) pulseAnalog(0);  // A = confirm
                    invalidate();
                }
                return true;
            }
            case MotionEvent.ACTION_CANCEL: {
                menuDown = false;
                menuPointerId = -1;
                menuBackPressed = false;
                menuBackPointer = -1;
                invalidate();
                return true;
            }
            default:
                return true;
        }
    }

    // ---------------------------------------------------------------- gameplay touch

    @Override
    public boolean onTouchEvent(MotionEvent event) {
        if (hidden) return false;
        if (editorMode) return handleEditorTouch(event);
        if (menuMode) return handleMenuTouch(event);
        int action = event.getActionMasked();
        switch (action) {
            case MotionEvent.ACTION_DOWN:
            case MotionEvent.ACTION_POINTER_DOWN: {
                int idx = event.getActionIndex();
                int id = event.getPointerId(idx);
                float x = event.getX(idx), y = event.getY(idx);
                if (action == MotionEvent.ACTION_DOWN && gearRect.contains(x, y)) {
                    gearPointer = id;
                    invalidate();
                    return true;
                }
                if (action == MotionEvent.ACTION_DOWN && brightRect.contains(x, y)) {
                    brightPointer = id;
                    cycleBrightness();
                    return true;
                }
                handleDown(id, x, y);
                break;
            }
            case MotionEvent.ACTION_MOVE: {
                for (int h = 0; h < event.getHistorySize(); h++) {
                    for (int p = 0; p < event.getPointerCount(); p++) {
                        handleMove(event.getPointerId(p), event.getHistoricalX(p, h), event.getHistoricalY(p, h));
                    }
                }
                for (int p = 0; p < event.getPointerCount(); p++) {
                    handleMove(event.getPointerId(p), event.getX(p), event.getY(p));
                }
                break;
            }
            case MotionEvent.ACTION_UP:
            case MotionEvent.ACTION_POINTER_UP: {
                int idx = event.getActionIndex();
                int id = event.getPointerId(idx);
                float x = event.getX(idx), y = event.getY(idx);
                if (id == gearPointer) {
                    gearPointer = -1;
                    if (action == MotionEvent.ACTION_UP && gearRect.contains(x, y)) {
                        openEditor();
                        return true;
                    }
                    invalidate();
                    return true;
                }
                if (id == aimPointer) {
                    aimPointer = -1;
                    invalidate();
                    return true;
                }
                if (id == brightPointer) {
                    brightPointer = -1;
                    invalidate();
                    return true;
                }
                handleUp(id);
                break;
            }
            case MotionEvent.ACTION_CANCEL: {
                gearPointer = -1;
                aimPointer = -1;
                brightPointer = -1;
                releaseAll();
                break;
            }
            default:
                break;
        }
        recompute();
        invalidate();
        return true;
    }

    private void handleDown(int id, float x, float y) {
        // Buttons take priority over the floating sticks.
        for (Button b : buttons) {
            if (!isVisible(b)) continue;
            if (b.hit(x, y)) {
                b.pointerId = id;
                b.pressed = true;
                pointerButton.put(id, b);
                return;
            }
        }
        float w = getWidth(), h = getHeight();
        if (x < w * 0.48f && y > h * 0.20f) {
            leftStickActive = true;
            leftStickPointer = id;
            leftStickBaseX = x;
            leftStickBaseY = y;
            leftStickX = x;
            leftStickY = y;
            pointerLeftStick.put(id, true);
        } else if (!menuMode && x >= w * 0.52f && y > h * 0.20f) {
            rightStickActive = true;
            rightStickPointer = id;
            rightStickBaseX = x;
            rightStickBaseY = y;
            rightStickX = x;
            rightStickY = y;
            pointerRightStick.put(id, true);
        }
    }

    private void handleMove(int id, float x, float y) {
        if (pointerLeftStick.containsKey(id)) {
            leftStickX = x;
            leftStickY = y;
        } else if (pointerRightStick.containsKey(id)) {
            rightStickX = x;
            rightStickY = y;
        }
    }

    private void handleUp(int id) {
        Button b = pointerButton.remove(id);
        if (b != null) {
            b.pressed = false;
            b.pointerId = -1;
        }
        if (pointerLeftStick.remove(id) != null) {
            leftStickActive = false;
            leftStickPointer = -1;
            lx = 0;
            ly = 0;
        }
        if (pointerRightStick.remove(id) != null) {
            rightStickActive = false;
            rightStickPointer = -1;
            rx = 0;
            ry = 0;
        }
    }

    void releaseAll() {
        if (menuDown) {
            menuDown = false;
            menuPointerId = -1;
            if (listener != null) listener.onMenuTouch(menuX, menuY, 2);
        }
        menuBackPressed = false;
        menuBackPointer = -1;
        gearPointer = -1;
        aimPointer = -1;
        brightPointer = -1;
        for (Button b : buttons) {
            b.pressed = false;
            b.pointerId = -1;
        }
        pointerButton.clear();
        pointerLeftStick.clear();
        pointerRightStick.clear();
        leftStickActive = rightStickActive = false;
        leftStickPointer = rightStickPointer = -1;
        buttonsMask = 0;
        pulseMask = 0;
        for (int i = 0; i < 8; i++) { analog[i] = 0; pulseAnalog[i] = 0; }
        pulseSeq++;
        lx = ly = rx = ry = 0;
        if (listener != null) listener.onPadChanged();
    }

    private void recompute() {
        int mask = 0;
        int[] an = new int[8];
        for (Button b : buttons) {
            if (!b.pressed) continue;
            if (b.buttonBit != 0) mask |= b.buttonBit;
            if (b.analogIndex >= 0) an[b.analogIndex] = 255;
        }
        buttonsMask = mask;
        System.arraycopy(an, 0, analog, 0, 8);

        if (leftStickActive) {
            float dx = leftStickX - leftStickBaseX, dy = leftStickY - leftStickBaseY;
            float len = (float) Math.sqrt(dx * dx + dy * dy);
            if (len > stickRadius) {
                dx = dx / len * stickRadius;
                dy = dy / len * stickRadius;
                leftStickX = leftStickBaseX + dx;
                leftStickY = leftStickBaseY + dy;
            }
            float nx = dx / stickRadius, ny = dy / stickRadius;
            if (Math.sqrt(nx * nx + ny * ny) < stickDeadZone) {
                lx = 0;
                ly = 0;
            } else {
                lx = Math.round(nx * 32767f);
                ly = Math.round(-ny * 32767f);
            }
        }
        if (rightStickActive) {
            float dx = rightStickX - rightStickBaseX, dy = rightStickY - rightStickBaseY;
            float len = (float) Math.sqrt(dx * dx + dy * dy);
            if (len > stickRadius) {
                dx = dx / len * stickRadius;
                dy = dy / len * stickRadius;
                rightStickX = rightStickBaseX + dx;
                rightStickY = rightStickBaseY + dy;
            }
            float nx = dx / stickRadius, ny = dy / stickRadius;
            if (Math.sqrt(nx * nx + ny * ny) < stickDeadZone) {
                rx = 0;
                ry = 0;
            } else {
                rx = Math.round(nx * 32767f);
                ry = Math.round(-ny * 32767f);
            }
        }
        if (listener != null) listener.onPadChanged();
    }

    int getButtons() { return buttonsMask | pulseMask; }
    int getAnalog(int i) { return Math.max(analog[i], pulseAnalog[i]); }
    int getLx() { return lx; }
    int getLy() { return ly; }
    int getRx() { return rx; }
    int getRy() { return ry; }

    // ---------------------------------------------------------------- drawing

    @Override
    protected void onDraw(Canvas canvas) {
        super.onDraw(canvas);
        if (hidden) return;
        float d = density;
        if (editorMode) {
            drawEditor(canvas, d);
            return;
        }
        if (menuMode) {
            drawGear(canvas, d);
            drawPill(canvas, menuBackRect, Lang.t("◄ Назад", "◄ Back"), 0xFFE8E8E8, menuBackPressed, 15f * d, 8f * d);
            if (menuDown) drawTouchDot(canvas, menuX, menuY, 22f * d, 0x33FFFFFF, 0x99FFFFFF);
            return;
        }
        // Gameplay: sticks + minimal button cluster + layout editor opener.
        drawStick(canvas, leftStickActive, leftStickBaseX, leftStickBaseY, leftStickX, leftStickY, d);
        drawStick(canvas, rightStickActive, rightStickBaseX, rightStickBaseY, rightStickX, rightStickY, d);
        for (Button b : buttons) drawPadButton(canvas, b, b.pressed, d);
        drawGear(canvas, d);
        drawPill(canvas, brightRect,
                Lang.t("ЯРК ", "BRIGHT ") + Math.round(getBrightnessGamma() * 100f) + "%",
                0xFF8A5A18, brightPointer != -1, 11f * d, 8f * d);
    }

    private void drawEditor(Canvas canvas, float d) {
        paint.setStyle(Paint.Style.FILL);
        paint.setColor(0x44000000);
        canvas.drawRect(0, 0, getWidth(), getHeight(), paint);

        for (int i = 0; i < buttons.size(); i++) {
            Button b = buttons.get(i);
            boolean selected = (i == editorSelected);
            boolean active = (i == editorDrag || i == editorResize);
            drawPadButton(canvas, b, active, d);
            paint.setStyle(Paint.Style.STROKE);
            paint.setStrokeWidth((selected ? 3f : 1.8f) * d);
            paint.setColor(active ? 0xFFFFFF00 : (selected ? 0xFF00E6C0 : 0xAA4FC3F7));
            if (b.shape == SHAPE_CIRCLE) {
                canvas.drawCircle(b.cx, b.cy, b.radius + 1f * d, paint);
            } else {
                float rr = b.rect.height() / 2f;
                canvas.drawRoundRect(b.rect, rr, rr, paint);
            }
            if (selected) {
                float[] hp = handlePoint(b);
                float hr = 18f * d;
                paint.setStyle(Paint.Style.FILL);
                paint.setColor(active ? 0xFFFFC800 : 0xFF00E6FF);
                canvas.drawCircle(hp[0], hp[1], hr, paint);
                paint.setStyle(Paint.Style.STROKE);
                paint.setStrokeWidth(2f * d);
                paint.setColor(0xFFFFFFFF);
                canvas.drawCircle(hp[0], hp[1], hr, paint);
                paint.setStyle(Paint.Style.FILL);
                paint.setColor(0xDD202020);
                canvas.drawCircle(hp[0], hp[1], 4f * d, paint);
            }
        }

        // Editor toolbar on top: only a compact panel around the controls, not a full-width bar.
        float panelL = tbDone.left - 6f * d, panelR = tbPlus.right + 6f * d;
        RectF panel = new RectF(panelL, 2f * d, panelR, 42f * d);
        paint.setStyle(Paint.Style.FILL);
        paint.setColor(0xDD12141C);
        canvas.drawRoundRect(panel, 12f * d, 12f * d, paint);
        drawToolbarButton(canvas, tbDone, Lang.t("ГОТОВО", "DONE"), 0xFF2E7D32, d);
        drawToolbarButton(canvas, tbReset, Lang.t("СБРОС", "RESET"), 0xFFB23A3A, d);
        boolean sel = editorSelected >= 0 && editorSelected < buttons.size();
        drawToolbarButton(canvas, tbMinus, "−", sel ? 0xFF455A64 : 0xFF2A2A2E, d);
        drawToolbarButton(canvas, tbPlus, "+", sel ? 0xFF455A64 : 0xFF2A2A2E, d);

        // Hint / selected button scale in a small pill right under the toolbar.
        String msg;
        if (sel) {
            Button sb = buttons.get(editorSelected);
            msg = sb.label + "  " + Math.round(sb.scale * 100f) + "%  •  " + Lang.t("угол — размер", "corner = resize");
        } else {
            msg = Lang.t("Тяните кнопку • угол — размер", "Drag a button • corner = resize");
        }
        textPaint.setTextSize(11f * d);
        float tw = textPaint.measureText(msg);
        float hx = getWidth() * 0.5f, hy = 56f * d;
        RectF hint = new RectF(hx - tw * 0.5f - 10f * d, hy - 15f * d, hx + tw * 0.5f + 10f * d, hy + 15f * d);
        paint.setStyle(Paint.Style.FILL);
        paint.setColor(0xCC12141C);
        canvas.drawRoundRect(hint, 10f * d, 10f * d, paint);
        textPaint.setColor(0xFFE6ECF5);
        canvas.drawText(msg, hx, hy - (textPaint.descent() + textPaint.ascent()) / 2f, textPaint);
    }

    private void drawToolbarButton(Canvas canvas, RectF r, String label, int color, float d) {
        paint.setStyle(Paint.Style.FILL);
        paint.setColor(color);
        float rr = r.height() / 2f;
        canvas.drawRoundRect(r, rr, rr, paint);
        paint.setStyle(Paint.Style.STROKE);
        paint.setStrokeWidth(2f * d);
        paint.setColor(0xCCFFFFFF);
        canvas.drawRoundRect(r, rr, rr, paint);
        textPaint.setColor(Color.WHITE);
        drawFittedText(canvas, label, r.centerX(), r.centerY(), r.width() - 10f * d, 13f * d, 8f * d);
    }

    private void drawPadButton(Canvas canvas, Button b, boolean pressed, float d) {
        int alpha = pressed ? 190 : 84;
        paint.setStyle(Paint.Style.FILL);
        paint.setColor((b.color & 0x00FFFFFF) | (alpha << 24));
        if (b.shape == SHAPE_CIRCLE) {
            canvas.drawCircle(b.cx, b.cy, b.radius, paint);
            paint.setStyle(Paint.Style.STROKE);
            paint.setStrokeWidth(2f * d);
            paint.setColor((b.color & 0x00FFFFFF) | (pressed ? 255 << 24 : 200 << 24));
            canvas.drawCircle(b.cx, b.cy, b.radius, paint);
            textPaint.setColor(Color.WHITE);
            drawFittedText(canvas, b.label, b.cx, b.cy, b.radius * 1.62f, 14f * d, 8f * d);
        } else {
            float rr = b.rect.height() / 2f;
            canvas.drawRoundRect(b.rect, rr, rr, paint);
            paint.setStyle(Paint.Style.STROKE);
            paint.setStrokeWidth(2f * d);
            paint.setColor((b.color & 0x00FFFFFF) | (pressed ? 255 << 24 : 200 << 24));
            canvas.drawRoundRect(b.rect, rr, rr, paint);
            textPaint.setColor(Color.WHITE);
            drawFittedText(canvas, b.label, b.rect.centerX(), b.rect.centerY(), b.rect.width() - 14f * d, 12f * d, 8f * d);
        }
    }

    private void drawGear(Canvas canvas, float d) {
        drawPill(canvas, gearRect, Lang.t("⚙ РЕД.", "⚙ EDIT"), 0xFFD8DCE8, gearPointer != -1, 11f * d, 8f * d);
    }

    private void drawPill(Canvas canvas, RectF r, String label, int color, boolean pressed, float startSize, float minSize) {
        float d = density;
        int alpha = pressed ? 185 : 82;
        paint.setStyle(Paint.Style.FILL);
        paint.setColor((color & 0x00FFFFFF) | (alpha << 24));
        float rr = r.height() / 2f;
        canvas.drawRoundRect(r, rr, rr, paint);
        paint.setStyle(Paint.Style.STROKE);
        paint.setStrokeWidth(2f * d);
        paint.setColor((color & 0x00FFFFFF) | (pressed ? 255 << 24 : 200 << 24));
        canvas.drawRoundRect(r, rr, rr, paint);
        textPaint.setColor(Color.WHITE);
        drawFittedText(canvas, label, r.centerX(), r.centerY(), r.width() - 12f * d, startSize, minSize);
    }

    private void drawTouchDot(Canvas canvas, float x, float y, float r, int fill, int stroke) {
        float d = density;
        paint.setStyle(Paint.Style.FILL);
        paint.setColor(fill);
        canvas.drawCircle(x, y, r, paint);
        paint.setStyle(Paint.Style.STROKE);
        paint.setStrokeWidth(2f * d);
        paint.setColor(stroke);
        canvas.drawCircle(x, y, r, paint);
    }

    private void drawFittedText(Canvas canvas, String text, float cx, float cy, float maxWidth, float startSize, float minSize) {
        float size = startSize;
        textPaint.setTextSize(size);
        while (size > minSize && textPaint.measureText(text) > maxWidth) {
            size -= 0.5f;
            textPaint.setTextSize(size);
        }
        float ty = cy - (textPaint.descent() + textPaint.ascent()) / 2f;
        canvas.drawText(text, cx, ty, textPaint);
    }

    private void drawStick(Canvas canvas, boolean active, float bx, float by, float kx, float ky, float d) {
        if (!active) return;
        paint.setStyle(Paint.Style.FILL);
        paint.setColor(0x33FFFFFF);
        canvas.drawCircle(bx, by, stickRadius, paint);
        paint.setStyle(Paint.Style.STROKE);
        paint.setStrokeWidth(2f * d);
        paint.setColor(0xAAFFFFFF);
        canvas.drawCircle(bx, by, stickRadius, paint);
        paint.setStyle(Paint.Style.FILL);
        paint.setColor(0x66FFFFFF);
        canvas.drawCircle(kx, ky, stickRadius * 0.42f, paint);
    }
}
