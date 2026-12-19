package com.suffering.recomp;

import android.Manifest;
import android.app.Activity;
import android.app.AlertDialog;
import android.content.Context;
import android.content.Intent;
import android.content.SharedPreferences;
import android.content.pm.PackageManager;
import android.graphics.Color;
import android.net.Uri;
import android.os.Build;
import android.os.Bundle;
import android.os.Environment;
import android.provider.Settings;
import android.view.Gravity;
import android.view.View;
import android.view.WindowManager;
import android.widget.Button;
import android.widget.LinearLayout;
import android.widget.TextView;
import android.widget.Toast;

import java.io.File;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;

/** Launcher screen: storage permission, Xbox disc image picker and start button. */
public class MainActivity extends Activity {

    private static final int REQ_STORAGE = 1001;

    private TextView status;
    private TextView isoLabel;
    private Button startButton;
    private SharedPreferences prefs;
    private String isoPath;

    @Override
    protected void onCreate(Bundle state) {
        super.onCreate(state);
        prefs = getSharedPreferences("launcher", Context.MODE_PRIVATE);
        isoPath = prefs.getString("iso", null);
        autoFindIso();

        getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        getWindow().getDecorView().setSystemUiVisibility(
            View.SYSTEM_UI_FLAG_FULLSCREEN | View.SYSTEM_UI_FLAG_HIDE_NAVIGATION |
            View.SYSTEM_UI_FLAG_IMMERSIVE_STICKY | View.SYSTEM_UI_FLAG_LAYOUT_STABLE |
            View.SYSTEM_UI_FLAG_LAYOUT_FULLSCREEN | View.SYSTEM_UI_FLAG_LAYOUT_HIDE_NAVIGATION);

        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        root.setBackgroundColor(0xFF0A0B0A);
        root.setPadding(72, 40, 72, 40);
        root.setGravity(Gravity.CENTER_VERTICAL);

        TextView title = new TextView(this);
        title.setText("THE SUFFERING\nTIES THAT BIND");
        title.setTextColor(0xFFE3E8DB);
        title.setTextSize(30);
        title.setGravity(Gravity.CENTER_HORIZONTAL);
        root.addView(title);

        TextView sub = new TextView(this);
        sub.setText(Lang.t("Android-порт (статическая рекомпиляция Xbox)  ·  Ties That Bind", "Android port (Xbox static recompilation)  ·  Ties That Bind"));
        sub.setTextColor(0xFF91998A);
        sub.setTextSize(14);
        sub.setGravity(Gravity.CENTER_HORIZONTAL);
        sub.setPadding(0, 4, 0, 22);
        root.addView(sub);

        isoLabel = new TextView(this);
        isoLabel.setTextColor(0xFFE3E8DB);
        isoLabel.setTextSize(15);
        isoLabel.setPadding(0, 8, 0, 16);
        updateIsoLabel();
        root.addView(isoLabel);

        Button pick = new Button(this);
        pick.setText(Lang.t("Выбрать ISO (The Suffering: Ties That Bind USA/EU, Xbox)", "Choose ISO (The Suffering: Ties That Bind USA/EU, Xbox)"));
        pick.setOnClickListener(v -> ensureStorageThen(this::pickIso));
        root.addView(pick);

        startButton = new Button(this);
        startButton.setText(Lang.t("ЗАПУСТИТЬ ИГРУ", "START GAME"));
        startButton.setTextSize(18);
        startButton.setOnClickListener(v -> startGame());
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        lp.topMargin = 18;
        root.addView(startButton, lp);

        status = new TextView(this);
        status.setTextColor(0xFFB8C0A8);
        status.setTextSize(13);
        status.setPadding(0, 18, 0, 0);
        root.addView(status);

        setContentView(root);
        updateStartEnabled();
        if (!hasStorageAccess()) {
            status.setText(Lang.t("Нужен доступ ко всем файлам, чтобы читать ISO с памяти телефона.", "All files access is required to read the ISO from phone storage."));
        } else if (isoPath != null && new File(isoPath).isFile()) {
            status.setText(Lang.t("Нашёл образ в папке " + DEFAULT_FOLDER + ". Нажмите «Запустить игру».", "Found the disc image in " + DEFAULT_FOLDER + ". Press START GAME."));
        } else {
            status.setText(Lang.t("Положите ISO в папку " + DEFAULT_FOLDER + " — приложение найдёт его само, или выберите файл вручную.", "Put the ISO into " + DEFAULT_FOLDER + " — the app finds it automatically, or choose the file manually."));
        }
    }

    private static final String DEFAULT_FOLDER = "/storage/emulated/0/tiesthatbind";

    /** Looks for an .iso in /storage/emulated/0/thesuffering (and one subfolder deep). */
    private void autoFindIso() {
        File dir = new File(DEFAULT_FOLDER);
        if (!dir.isDirectory()) return;
        List<File> found = new ArrayList<>();
        File[] top = dir.listFiles();
        if (top != null) {
            for (File f : top) {
                if (f.isDirectory()) {
                    File[] sub = f.listFiles();
                    if (sub != null) {
                        for (File s : sub) {
                            if (s.isFile() && s.getName().toLowerCase().endsWith(".iso")) found.add(s);
                        }
                    }
                } else if (f.isFile() && f.getName().toLowerCase().endsWith(".iso")) {
                    found.add(f);
                }
            }
        }
        if (found.isEmpty()) return;
        Collections.sort(found, (a, b) -> a.getName().compareToIgnoreCase(b.getName()));
        // Prefer the one the user picked before if it is still in the folder.
        if (isoPath != null) {
            for (File f : found) {
                if (f.getAbsolutePath().equals(isoPath)) return;
            }
        }
        isoPath = found.get(0).getAbsolutePath();
        prefs.edit().putString("iso", isoPath).apply();
        updateIsoLabel();
    }

    private void updateIsoLabel() {
        if (isoLabel == null) return;
        if (isoPath == null || isoPath.isEmpty()) {
            isoLabel.setText(Lang.t("ISO: не выбран", "ISO: not selected"));
        } else {
            File f = new File(isoPath);
            isoLabel.setText("ISO: " + isoPath + (f.isFile() ? "" : Lang.t("  (файл не найден)", "  (file not found)")));
        }
    }

    private void updateStartEnabled() {
        if (startButton == null) return;
        boolean ok = isoPath != null && new File(isoPath).isFile();
        startButton.setEnabled(ok);
        startButton.setAlpha(ok ? 1f : 0.5f);
    }

    private void startGame() {
        if (isoPath == null || !new File(isoPath).isFile()) {
            Toast.makeText(this, Lang.t("Сначала выберите ISO", "Select the ISO first"), Toast.LENGTH_SHORT).show();
            return;
        }
        if (!hasStorageAccess()) {
            ensureStorageThen(() -> {});
            return;
        }
        Intent i = new Intent(this, GameActivity.class);
        i.putExtra("iso", isoPath);
        i.putExtra("touch", true);
        startActivity(i);
    }

    // ---------------------------------------------------------------- storage permission

    private boolean hasStorageAccess() {
        if (Build.VERSION.SDK_INT >= 30) return Environment.isExternalStorageManager();
        return checkSelfPermission(Manifest.permission.READ_EXTERNAL_STORAGE) == PackageManager.PERMISSION_GRANTED;
    }

    private void ensureStorageThen(Runnable next) {
        if (hasStorageAccess()) {
            next.run();
            return;
        }
        if (Build.VERSION.SDK_INT >= 30) {
            try {
                startActivity(new Intent(Settings.ACTION_MANAGE_APP_ALL_FILES_ACCESS_PERMISSION,
                    Uri.parse("package:" + getPackageName())));
            } catch (Exception e) {
                startActivity(new Intent(Settings.ACTION_MANAGE_ALL_FILES_ACCESS_PERMISSION));
            }
        } else {
            requestPermissions(new String[] { Manifest.permission.READ_EXTERNAL_STORAGE }, REQ_STORAGE);
        }
        pendingAction = next;
    }

    private Runnable pendingAction;

    @Override
    protected void onResume() {
        super.onResume();
        autoFindIso();
        updateIsoLabel();
        updateStartEnabled();
        if (pendingAction != null && hasStorageAccess()) {
            Runnable r = pendingAction;
            pendingAction = null;
            r.run();
        }
    }

    // ---------------------------------------------------------------- ISO picker

    private void pickIso() {
        File start = new File(DEFAULT_FOLDER);
        if (!start.isDirectory()) start = new File(Environment.getExternalStorageDirectory(), "Download");
        if (!start.isDirectory()) start = new File(Environment.getExternalStorageDirectory(), "Downloads");
        if (!start.isDirectory()) start = Environment.getExternalStorageDirectory();
        if (isoPath != null) {
            File parent = new File(isoPath).getParentFile();
            if (parent != null && parent.isDirectory()) start = parent;
        }
        browse(start);
    }

    private void browse(File dir) {
        if (dir == null || !dir.isDirectory()) return;
        final File current = dir;
        List<String> names = new ArrayList<>();
        List<File> entries = new ArrayList<>();
        File parent = current.getParentFile();
        if (parent != null && parent.canRead()) {
            names.add("../ " + parent.getName());
            entries.add(parent);
        }
        File[] children = current.listFiles();
        if (children != null) {
            Arrays.sort(children, (a, b) -> {
                if (a.isDirectory() != b.isDirectory()) return a.isDirectory() ? -1 : 1;
                return a.getName().compareToIgnoreCase(b.getName());
            });
            for (File f : children) {
                if (f.isDirectory()) {
                    names.add("📁 " + f.getName());
                    entries.add(f);
                } else if (f.getName().toLowerCase().endsWith(".iso")) {
                    names.add("💿 " + f.getName() + "  (" + (f.length() / (1024 * 1024)) + Lang.t(" МБ)", " MB)"));
                    entries.add(f);
                }
            }
        }
        if (names.isEmpty()) {
            Toast.makeText(this, Lang.t("В папке нет .iso", "No .iso files in this folder"), Toast.LENGTH_SHORT).show();
            return;
        }
        AlertDialog dlg = new AlertDialog.Builder(this)
            .setTitle(current.getAbsolutePath())
            .setItems(names.toArray(new String[0]), (d, which) -> {
                File chosen = entries.get(which);
                if (chosen.isDirectory()) {
                    browse(chosen);
                } else {
                    isoPath = chosen.getAbsolutePath();
                    prefs.edit().putString("iso", isoPath).apply();
                    updateIsoLabel();
                    updateStartEnabled();
                    status.setText(Lang.t("Образ выбран. Нажмите «Запустить игру».", "Disc image selected. Press START GAME."));
                }
            })
            .setNegativeButton(Lang.t("Закрыть", "Close"), null)
            .create();
        dlg.show();
    }
}
