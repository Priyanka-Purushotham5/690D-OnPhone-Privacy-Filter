package edu.umass.privacyfilter;

import java.util.List;

/** A captured screen plus the user's task (mirrors pf/schema.py Screen). */
public final class Screen {
    public final String task, appPackage, screenTitle;
    public final List<UiItem> items;
    public final int width, height;

    public Screen(String task, String appPackage, String screenTitle, List<UiItem> items, int width, int height) {
        this.task = task == null ? "" : task; this.appPackage = appPackage == null ? "" : appPackage;
        this.screenTitle = screenTitle == null ? "" : screenTitle;
        this.items = items; this.width = width; this.height = height;
    }

    public UiItem item(int idx) {
        for (UiItem it : items) if (it.idx == idx) return it;
        throw new IllegalArgumentException("no item " + idx);
    }
}
