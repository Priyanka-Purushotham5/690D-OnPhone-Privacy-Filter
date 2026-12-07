package edu.umass.privacyfilter;

import java.util.ArrayList;
import java.util.List;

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

    private static final String[] preferredRoles = {"EditText", "TextView", "Button", "CheckBox", "ImageButton"};

    private ScreenBuilder() {}

    static boolean Preferred(String role) {
        for (String p : preferredRoles) if (p.equals(role)) return true;
        return false;
    }

    static double Overlap(int[] a, int[] b) {
        int ix = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0]));
        int iy = Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
        long inter = (long) ix * iy;
        long area = Math.min((long) (a[2] - a[0]) * (a[3] - a[1]), (long) (b[2] - b[0]) * (b[3] - b[1]));
        return area != 0 ? (double) inter / area : 0.0;
    }

    public static Screen Build(List<RawNode> nodes, String task, String appPackage, int width, int height) {
        List<UiItem> kept = new ArrayList<>();
        List<int[]> boxes = new ArrayList<>();
        String title = "";
        for (RawNode n : nodes) {
            String role = Serializer.ShortRole(n.className);
            String text = Serializer.Clean(n.text), desc = Serializer.Clean(n.contentDesc), hint = Serializer.Clean(n.hint);
            if (role.equals("WebView")) { if (title.isEmpty()) title = text; continue; }
            if (text.isEmpty() && desc.isEmpty() && hint.isEmpty()) continue;
            int l = Clamp(n.left, width), r = Clamp(n.right, width), t = Clamp(n.top, height), b = Clamp(n.bottom, height);
            if (r <= l || b <= t) continue;
            String rid = n.viewId.contains(":id/") ? n.viewId.substring(n.viewId.lastIndexOf(":id/") + 4) : n.viewId;
            boolean editable = n.className.endsWith("EditText");
            boolean pw = n.isPassword || (editable && rid.toLowerCase(java.util.Locale.ROOT).contains("password"));
            int[] box = {l, t, r, b};
            String vis = !text.isEmpty() ? text : (!desc.isEmpty() ? desc : hint);
            int dup = -1;
            for (int k = 0; k < kept.size(); k++) {
                if (kept.get(k).VisibleText().equals(vis) && Overlap(boxes.get(k), box) > 0.5) { dup = k; break; }
            }
            if (dup >= 0) {
                UiItem d = kept.get(dup);
                boolean better = (Preferred(role) && !Preferred(d.role)) || (!rid.isEmpty() && d.resourceId.isEmpty());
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

    private static int Clamp(int v, int max) { return Math.max(0, Math.min(v, max)); }
}
