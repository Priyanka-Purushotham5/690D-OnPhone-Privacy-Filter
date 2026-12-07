package edu.umass.privacyfilter;

import java.util.ArrayList;
import java.util.List;

public final class Serializer {
    public static final String sep = " | ";
    static final int maxFieldChars = 200;

    private Serializer() {}

    static boolean IsPySpace(int cp) {
        if (cp >= 0x09 && cp <= 0x0D) return true;
        if (cp >= 0x1C && cp <= 0x1F) return true;
        if (cp == 0x20 || cp == 0x85 || cp == 0xA0) return true;
        return Character.getType(cp) == Character.SPACE_SEPARATOR
                || cp == 0x2028 || cp == 0x2029;
    }

    public static String Clean(String text) {
        if (text == null) return "";
        StringBuilder sb = new StringBuilder();
        boolean pendingSpace = false;
        int n = 0;
        int[] cps = text.codePoints().toArray();
        for (int cp : cps) {
            if (IsPySpace(cp)) { pendingSpace = sb.length() > 0; continue; }
            if (pendingSpace) { if (n >= maxFieldChars) break; sb.append(' '); n++; pendingSpace = false; }
            if (n >= maxFieldChars) break;
            sb.appendCodePoint(cp); n++;
        }
        return sb.toString();
    }

    public static String ShortRole(String cls) {
        if (cls == null) return "";
        int i = cls.lastIndexOf('.');
        return i >= 0 ? cls.substring(i + 1) : cls;
    }

    public static String TaskInput(Screen s) { return "task: " + Clean(s.task); }

    public static String ScreenInput(Screen s) {
        return "app: " + Clean(s.appPackage) + " screen: " + Clean(s.screenTitle);
    }

    private static List<UiItem> SiblingGroup(Screen s, UiItem item) {
        boolean flat = true;
        for (UiItem it : s.items) if (it.parentIdx != null) { flat = false; break; }
        if (flat) return s.items;
        List<UiItem> g = new ArrayList<>();
        for (UiItem it : s.items) {
            if (it.parentIdx == null ? item.parentIdx == null : it.parentIdx.equals(item.parentIdx)) g.add(it);
        }
        return g;
    }

    private static String AncestorText(Screen s, UiItem item) {
        java.util.Map<Integer, UiItem> byIdx = new java.util.HashMap<>();
        for (UiItem it : s.items) byIdx.put(it.idx, it);
        java.util.Set<Integer> seen = new java.util.HashSet<>();
        Integer p = item.parentIdx;
        while (p != null && byIdx.containsKey(p) && !seen.contains(p)) {
            seen.add(p);
            String t = Clean(byIdx.get(p).VisibleText());
            if (!t.isEmpty()) return t;
            p = byIdx.get(p).parentIdx;
        }
        return "";
    }

    public static String[] ItemSegments(Screen s, int idx) {
        UiItem item = s.Item(idx);
        String a = ShortRole(item.role) + sep + Clean(item.VisibleText());
        List<UiItem> g = SiblingGroup(s, item);
        int pos = -1;
        for (int i = 0; i < g.size(); i++) if (g.get(i).idx == item.idx) { pos = i; break; }
        String prev = pos > 0 ? Clean(g.get(pos - 1).VisibleText()) : "";
        String next = pos + 1 < g.size() ? Clean(g.get(pos + 1).VisibleText()) : "";
        String b = AncestorText(s, item) + sep + prev + sep + next;
        return new String[]{a, b};
    }
}
