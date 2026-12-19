package com.suffering.recomp;

/** Tiny localization helper: each build flavor (ru / en) forces one language. */
final class Lang {
    static final boolean EN = "en".equals(BuildConfig.APP_LANG);

    private Lang() {}

    static String t(String ru, String en) {
        return EN ? en : ru;
    }
}
