package com.suffering.recomp;

import android.content.Intent;
import android.content.pm.ActivityInfo;
import android.os.Build;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.view.KeyEvent;
import android.view.MotionEvent;
import android.view.View;
import android.view.WindowManager;

import org.libsdl.app.SDLActivity;

import java.util.ArrayList;
import java.util.List;

/**
 * SDL3 host activity for The Suffering: loads libsuffering_android.so (which contains SDL3 statically and the
 * recompiled game code), passes the selected Xbox disc image as --iso=..., and overlays the touch pad.
 */
public class GameActivity extends SDLActivity {

    public static native void nativeSetPad(int buttons, int a, int b, int x, int y, int black, int white,
                                           int lx, int ly, int rx, int ry, int lt, int rt);

    public static native void nativeClearPad();

    public static native void nativeSetAimAssist(boolean enabled);

    public static native void nativeSetBrightness(float gamma);

    public static native boolean nativeIsGameplay();

    public static native void nativeTouchMouse(float x, float y, float viewW, float viewH, int action);

    private TouchControlsView touchControls;
    private boolean libReady;
    private String isoPath;
    private boolean touchEnabled = true;
    private boolean menuMode = true;
    private final Handler gameplayHandler = new Handler(Looper.getMainLooper());
    private final Runnable gameplayPoll = new Runnable() {
        @Override
        public void run() {
            boolean gameplay = false;
            if (libReady) {
                try {
                    gameplay = nativeIsGameplay();
                } catch (Throwable ignored) {
                }
            }
            setMenuMode(!gameplay);
            gameplayHandler.postDelayed(this, 120);
        }
    };

    // Physical controller state forwarded by Android's input system.
    private int padButtons;
    private final int[] padAnalog = new int[8];
    private int padLx, padLy, padRx, padRy;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        setRequestedOrientation(ActivityInfo.SCREEN_ORIENTATION_SENSOR_LANDSCAPE);
        isoPath = getIntent().getStringExtra("iso");
        touchEnabled = getIntent().getBooleanExtra("touch", true);
        super.onCreate(savedInstanceState);
        libReady = true;
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        hideSystemBars();

        touchControls = new TouchControlsView(this);
        touchControls.setVisibility(touchEnabled ? View.VISIBLE : View.GONE);
        touchControls.setMenuMode(true);
        touchControls.setListener(new TouchControlsView.Listener() {
            @Override
            public void onPadChanged() {
                pushPad();
            }

            @Override
            public void onMenuTouch(float x, float y, int action) {
                sendMenuTouch(x, y, action);
            }

            @Override
            public void onAimAssistChanged(boolean enabled) {
                setAimAssist(enabled);
            }

            @Override
            public void onBrightnessChanged(float gamma) {
                setBrightness(gamma);
            }
        });
        addContentView(touchControls, new android.view.ViewGroup.LayoutParams(
            android.view.ViewGroup.LayoutParams.MATCH_PARENT,
            android.view.ViewGroup.LayoutParams.MATCH_PARENT));
        setAimAssist(touchControls.isAimAssistEnabled());
        setBrightness(touchControls.getBrightnessGamma());
    }

    @Override
    protected String[] getLibraries() {
        return new String[] { "suffering_android" };
    }

    @Override
    protected String[] getArguments() {
        List<String> args = new ArrayList<>();
        args.add("--appdir=/storage/emulated/0/tiesthatbind");
        if (isoPath != null && !isoPath.isEmpty()) {
            args.add("--iso=" + isoPath);
        }
        return args.toArray(new String[0]);
    }

    private void hideSystemBars() {
        getWindow().getDecorView().setSystemUiVisibility(
            View.SYSTEM_UI_FLAG_FULLSCREEN | View.SYSTEM_UI_FLAG_HIDE_NAVIGATION |
            View.SYSTEM_UI_FLAG_IMMERSIVE_STICKY | View.SYSTEM_UI_FLAG_LAYOUT_STABLE |
            View.SYSTEM_UI_FLAG_LAYOUT_FULLSCREEN | View.SYSTEM_UI_FLAG_LAYOUT_HIDE_NAVIGATION);
    }

    @Override
    public void onWindowFocusChanged(boolean hasFocus) {
        super.onWindowFocusChanged(hasFocus);
        if (hasFocus) hideSystemBars();
    }

    private void setMenuMode(boolean menu) {
        if (menuMode == menu) return;
        menuMode = menu;
        if (touchControls != null) touchControls.setMenuMode(menu);
        if (menu) {
            clearPad();
        } else {
            pushPad();
        }
    }

    private void sendMenuTouch(float x, float y, int action) {
        if (!libReady || touchControls == null) return;
        try {
            nativeTouchMouse(x, y, touchControls.getWidth(), touchControls.getHeight(), action);
        } catch (Throwable ignored) {
        }
    }

    @Override
    protected void onResume() {
        super.onResume();
        hideSystemBars();
        gameplayHandler.removeCallbacks(gameplayPoll);
        gameplayHandler.post(gameplayPoll);
    }

    @Override
    protected void onPause() {
        gameplayHandler.removeCallbacks(gameplayPoll);
        if (touchControls != null) touchControls.releaseAll();
        clearPad();
        super.onPause();
    }

    @Override
    protected void onDestroy() {
        gameplayHandler.removeCallbacks(gameplayPoll);
        if (touchControls != null) touchControls.releaseAll();
        clearPad();
        super.onDestroy();
    }

    @Override
    public void onBackPressed() {
        // Leave the game through the activity stack; SDL gets its quit event when the surface goes away.
        finish();
    }

    private void clearPad() {
        if (!libReady) return;
        try {
            nativeClearPad();
        } catch (Throwable ignored) {
        }
    }

    private void setAimAssist(boolean enabled) {
        if (!libReady) return;
        try {
            nativeSetAimAssist(enabled);
        } catch (Throwable ignored) {
        }
    }

    private void setBrightness(float gamma) {
        if (!libReady) return;
        try {
            nativeSetBrightness(gamma);
        } catch (Throwable ignored) {
        }
    }

    private void pushPad() {
        if (!libReady) return;
        int buttons = padButtons;
        int[] an = padAnalog.clone();
        int lx = padLx, ly = padLy, rx = padRx, ry = padRy;
        if (touchControls != null && touchEnabled) {
            buttons |= touchControls.getButtons();
            for (int i = 0; i < 8; i++) an[i] = Math.max(an[i], touchControls.getAnalog(i));
            if (Math.abs(touchControls.getLx()) > Math.abs(lx)) lx = touchControls.getLx();
            if (Math.abs(touchControls.getLy()) > Math.abs(ly)) ly = touchControls.getLy();
            if (Math.abs(touchControls.getRx()) > Math.abs(rx)) rx = touchControls.getRx();
            if (Math.abs(touchControls.getRy()) > Math.abs(ry)) ry = touchControls.getRy();
        }
        try {
            nativeSetPad(buttons, an[0], an[1], an[2], an[3], an[4], an[5], lx, ly, rx, ry, an[6], an[7]);
        } catch (Throwable ignored) {
        }
    }

    // ---------------------------------------------------------------- physical gamepad forwarding

    private static int axisToStick(float v) {
        float clamped = Math.max(-1f, Math.min(1f, v));
        return Math.round(clamped * 32767f);
    }

    @Override
    public boolean dispatchGenericMotionEvent(MotionEvent event) {
        int src = event.getSource();
        if ((src & android.view.InputDevice.SOURCE_JOYSTICK) == android.view.InputDevice.SOURCE_JOYSTICK ||
            (src & android.view.InputDevice.SOURCE_GAMEPAD) == android.view.InputDevice.SOURCE_GAMEPAD) {
            padLx = axisToStick(event.getAxisValue(MotionEvent.AXIS_X));
            padLy = axisToStick(-event.getAxisValue(MotionEvent.AXIS_Y));
            padRx = axisToStick(event.getAxisValue(MotionEvent.AXIS_Z));
            padRy = axisToStick(-event.getAxisValue(MotionEvent.AXIS_RZ));

            float lt = Math.max(event.getAxisValue(MotionEvent.AXIS_LTRIGGER),
                                event.getAxisValue(MotionEvent.AXIS_BRAKE));
            float rt = Math.max(event.getAxisValue(MotionEvent.AXIS_RTRIGGER),
                                event.getAxisValue(MotionEvent.AXIS_GAS));
            padAnalog[6] = Math.round(Math.max(0f, Math.min(1f, lt)) * 255f);
            padAnalog[7] = Math.round(Math.max(0f, Math.min(1f, rt)) * 255f);

            float hatX = event.getAxisValue(MotionEvent.AXIS_HAT_X);
            float hatY = event.getAxisValue(MotionEvent.AXIS_HAT_Y);
            int clear = TouchControlsView.BTN_DPAD_UP | TouchControlsView.BTN_DPAD_DOWN |
                        TouchControlsView.BTN_DPAD_LEFT | TouchControlsView.BTN_DPAD_RIGHT;
            padButtons &= ~clear;
            if (hatY < -0.5f) padButtons |= TouchControlsView.BTN_DPAD_UP;
            if (hatY > 0.5f) padButtons |= TouchControlsView.BTN_DPAD_DOWN;
            if (hatX < -0.5f) padButtons |= TouchControlsView.BTN_DPAD_LEFT;
            if (hatX > 0.5f) padButtons |= TouchControlsView.BTN_DPAD_RIGHT;
            pushPad();
            return true;
        }
        return super.dispatchGenericMotionEvent(event);
    }

    @Override
    public boolean dispatchKeyEvent(KeyEvent event) {
        int key = event.getKeyCode();
        int bit = 0, analogIdx = -1;
        switch (key) {
            case KeyEvent.KEYCODE_BUTTON_A: bit = 0; analogIdx = 0; break;
            case KeyEvent.KEYCODE_BUTTON_B: bit = 0; analogIdx = 1; break;
            case KeyEvent.KEYCODE_BUTTON_X: bit = 0; analogIdx = 2; break;
            case KeyEvent.KEYCODE_BUTTON_Y: bit = 0; analogIdx = 3; break;
            case KeyEvent.KEYCODE_BUTTON_R1: bit = 0; analogIdx = 4; break;
            case KeyEvent.KEYCODE_BUTTON_L1: bit = 0; analogIdx = 5; break;
            case KeyEvent.KEYCODE_BUTTON_L2: bit = 0; analogIdx = 6; break;
            case KeyEvent.KEYCODE_BUTTON_R2: bit = 0; analogIdx = 7; break;
            case KeyEvent.KEYCODE_BUTTON_START: bit = TouchControlsView.BTN_START; break;
            case KeyEvent.KEYCODE_BUTTON_SELECT:
            case KeyEvent.KEYCODE_BACK: bit = TouchControlsView.BTN_BACK; break;
            case KeyEvent.KEYCODE_DPAD_UP: bit = TouchControlsView.BTN_DPAD_UP; break;
            case KeyEvent.KEYCODE_DPAD_DOWN: bit = TouchControlsView.BTN_DPAD_DOWN; break;
            case KeyEvent.KEYCODE_DPAD_LEFT: bit = TouchControlsView.BTN_DPAD_LEFT; break;
            case KeyEvent.KEYCODE_DPAD_RIGHT: bit = TouchControlsView.BTN_DPAD_RIGHT; break;
            default: return super.dispatchKeyEvent(event);
        }
        boolean down = event.getAction() == KeyEvent.ACTION_DOWN;
        if (analogIdx >= 0) {
            padAnalog[analogIdx] = down ? 255 : 0;
        } else if (bit != 0) {
            if (down) padButtons |= bit; else padButtons &= ~bit;
        }
        pushPad();
        return true;
    }
}
