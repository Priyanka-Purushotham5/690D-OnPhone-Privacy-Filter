package edu.umass.privacyfilter;

import java.util.ArrayList;
import java.util.List;

/** Text the model reads for the task, the screen and each item (mirrors pf/data/serialize.py). */
public final class Serializer {
    public static final String SEP = " | ";
    static final int MAX_FIELD_CHARS = 200;

    private Serializer() {}

    /** Python str.isspace() for one code point. */
    static boolean isPySpace(int cp) {
        if (cp >= 0x09 && cp <= 0x0D) return true;
        if (cp >= 0x1C && cp <= 0x1F) return true;
        if (cp == 0x20 || cp == 0x85 || cp == 0xA0) return true;
        return Character.getType(cp) == Character.SPACE_SEPARATOR
                || cp == 0x2028 || cp == 0x2029;
    }

    /** " ".join(text.split())[:200] in Python: collapse whitespace, cap at 200 code points. */
    public static String clean(String text) {
        if (text == null) return "";
        StringBuilder sb = new StringBuilder();
        boolean pendingSpace = false;
        int n = 0;
        int[] cps = text.codePoints().toArray();
        for (int cp : cps) {
            if (isPySpace(cp)) { pendingSpace = sb.length() > 0; continue; }
            if (pendingSpace) { if (n >= MAX_FIELD_CHARS) break; sb.append(' '); n++; pendingSpace = false; }
            if (n >= MAX_FIELD_CHARS) break;
            sb.appendCodePoint(cp); n++;
        }
        return sb.toString();
    }

    /** "android.widget.EditText" -> "EditText". */
    public static String shortRole(String cls) {
        if (cls == null) return "";
        int i = cls.lastIndexOf('.');
        return i >= 0 ? cls.substring(i + 1) : cls;
    }

    public static String taskInput(Screen s) { return "task: " + clean(s.task); }

    public static String screenInput(Screen s) {
        return "app: " + clean(s.appPackage) + " screen: " + clean(s.screenTitle);
    }

    private static List<UiItem> siblingGroup(Screen s, UiItem item) {
        boolean flat = true;
        for (UiItem it : s.items) if (it.parentIdx != null) { flat = false; break; }
        if (flat) return s.items;
        List<UiItem> g = new ArrayList<>();
        for (UiItem it : s.items) {
            if (it.parentIdx == null ? item.parentIdx == null : it.parentIdx.equals(item.parentIdx)) g.add(it);
        }
        return g;
    }

    private static String ancestorText(Screen s, UiItem item) {
        java.util.Map<Integer, UiItem> byIdx = new java.util.HashMap<>();
        for (UiItem it : s.items) byIdx.put(it.idx, it);
        java.util.Set<Integer> seen = new java.util.HashSet<>();
        Integer p = item.parentIdx;
        while (p != null && byIdx.containsKey(p) && !seen.contains(p)) {
            seen.add(p);
            String t = clean(byIdx.get(p).visibleText());
            if (!t.isEmpty()) return t;
            p = byIdx.get(p).parentIdx;
        }
        return "";
    }

    /** {segment A, segment B} for one item: what it is, and the text around it. */
    public static String[] itemSegments(Screen s, int idx) {
        UiItem item = s.item(idx);
        String a = shortRole(item.role) + SEP + clean(item.visibleText());
        List<UiItem> g = siblingGroup(s, item);
        int pos = -1;
        for (int i = 0; i < g.size(); i++) if (g.get(i).idx == item.idx) { pos = i; break; }
        String prev = pos > 0 ? clean(g.get(pos - 1).visibleText()) : "";
        String next = pos + 1 < g.size() ? clean(g.get(pos + 1).visibleText()) : "";
        String b = ancestorText(s, item) + SEP + prev + SEP + next;
        return new String[]{a, b};
    }
}
