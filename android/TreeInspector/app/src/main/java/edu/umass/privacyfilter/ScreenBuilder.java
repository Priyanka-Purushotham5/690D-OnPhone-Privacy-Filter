package edu.umass.privacyfilter;

import java.util.ArrayList;
import java.util.List;

/**
 * Raw accessibility nodes (in tree pre-order) -> cleaned Screen items.
 * Same rules as pf/data/tree_capture.py capture_to_screen: drop nodes with no text,
 * keep the WebView text as the screen title, drop nodes outside the screen,
 * merge duplicates that overlap with the same text, flag passwords.
 */
public final class ScreenBuilder {
    public static final class RawNode {
        public final String text, contentDesc, hint, className, viewId;
        public final int left, top, right, bottom, depth;
        public final boolean clickable, isPassword;

        public RawNode(String text, String contentDesc, String hint, String className, String viewId,
                       int left, int top, int right, int bottom, int depth, boolean clickable, boolean isPassword) {
            this.text = text == null ? "" : text; this.contentDesc = contentDesc == null ? "" : contentDesc;
            this.hint = hint == null ? "" : hint; this.className = className == null ? "" : className;
            this.viewId = viewId == null ? "" : viewId;
            this.left = left; this.top = top; this.right = right; this.bottom = bottom; this.depth = depth;
            this.clickable = clickable; this.isPassword = isPassword;
        }
    }

    private static final String[] PREFERRED = {"EditText", "TextView", "Button", "CheckBox", "ImageButton"};

    private ScreenBuilder() {}

    static boolean preferred(String role) {
        for (String p : PREFERRED) if (p.equals(role)) return true;
        return false;
    }

    static double overlap(int[] a, int[] b) {
        int ix = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0]));
        int iy = Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
        long inter = (long) ix * iy;
        long area = Math.min((long) (a[2] - a[0]) * (a[3] - a[1]), (long) (b[2] - b[0]) * (b[3] - b[1]));
        return area != 0 ? (double) inter / area : 0.0;
    }

    public static Screen build(List<RawNode> nodes, String task, String appPackage, int width, int height) {
        List<UiItem> kept = new ArrayList<>();
        List<int[]> boxes = new ArrayList<>();
        String title = "";
        for (RawNode n : nodes) {
            String role = Serializer.shortRole(n.className);
            String text = Serializer.clean(n.text), desc = Serializer.clean(n.contentDesc), hint = Serializer.clean(n.hint);
            if (role.equals("WebView")) { if (title.isEmpty()) title = text; continue; }
            if (text.isEmpty() && desc.isEmpty() && hint.isEmpty()) continue;
            int l = clamp(n.left, width), r = clamp(n.right, width), t = clamp(n.top, height), b = clamp(n.bottom, height);
            if (r <= l || b <= t) continue;                       // outside the visible screen
            String rid = n.viewId.contains(":id/") ? n.viewId.substring(n.viewId.lastIndexOf(":id/") + 4) : n.viewId;
            boolean editable = n.className.endsWith("EditText");
            boolean pw = n.isPassword || (editable && rid.toLowerCase(java.util.Locale.ROOT).contains("password"));
            int[] box = {l, t, r, b};
            String vis = !text.isEmpty() ? text : (!desc.isEmpty() ? desc : hint);
            int dup = -1;
            for (int k = 0; k < kept.size(); k++) {
                if (kept.get(k).visibleText().equals(vis) && overlap(boxes.get(k), box) > 0.5) { dup = k; break; }
            }
            if (dup >= 0) {
                UiItem d = kept.get(dup);
                boolean better = (preferred(role) && !preferred(d.role)) || (!rid.isEmpty() && d.resourceId.isEmpty());
                if (better) {
                    kept.set(dup, new UiItem(d.idx, role, text, desc, hint, rid, l, t, r, b, null, n.depth, editable, n.clickable, pw));
                    boxes.set(dup, box);
                }
                continue;
            }
            kept.add(new UiItem(kept.size(), role, text, desc, hint, rid, l, t, r, b, null, n.depth, editable, n.clickable, pw));
            boxes.add(box);
        }
        return new Screen(task, appPackage, title, kept, width, height);
    }

    private static int clamp(int v, int max) { return Math.max(0, Math.min(v, max)); }
}
