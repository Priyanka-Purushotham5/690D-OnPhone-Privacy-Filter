package edu.umass.privacyfilter;

import java.util.ArrayList;
import java.util.List;

/** Fixed-length model inputs (mirrors pf/tokenize.py and pf/model/features.py). */
public final class Encoder {
    public static final int L = 64;          // tokens per input row
    public static final int MAX_A = 40;      // segment A cap
    public static final int MAX_TASK = 32, MAX_SCREEN = 32;
    public static final int MAX_ITEMS = 128, POSITIONS = 130;
    public static final int TYPE_TASK = 0, TYPE_SCREEN = 1, TYPE_ITEM = 2, TYPE_PAD = 3;

    public static final class Row {
        public final int[] inputIds = new int[L], attentionMask = new int[L], tokenTypeIds = new int[L];
        public String key() { return java.util.Arrays.toString(inputIds); }
    }

    private final WordPieceTokenizer tok;

    public Encoder(WordPieceTokenizer tok) { this.tok = tok; }

    public Row encodePair(String a, String b) {
        List<Integer> ta = tok.tokenize(a);
        if (ta.size() > MAX_A) ta = ta.subList(0, MAX_A);
        List<Integer> tb = tok.tokenize(b);
        int keepB = Math.max(0, L - 3 - ta.size());
        if (tb.size() > keepB) tb = tb.subList(0, keepB);
        List<Integer> ids = new ArrayList<>();
        ids.add(tok.clsId); ids.addAll(ta); ids.add(tok.sepId); ids.addAll(tb); ids.add(tok.sepId);
        Row r = new Row();
        int aLen = ta.size() + 2;
        for (int i = 0; i < L; i++) {
            boolean real = i < ids.size();
            r.inputIds[i] = real ? ids.get(i) : tok.padId;
            r.attentionMask[i] = real ? 1 : 0;
            r.tokenTypeIds[i] = real && i >= aLen ? 1 : 0;
        }
        return r;
    }

    public Row encodeSingle(String text, int maxLen) {
        List<Integer> body = tok.tokenize(text);
        if (body.size() > maxLen - 2) body = body.subList(0, maxLen - 2);
        List<Integer> ids = new ArrayList<>();
        ids.add(tok.clsId); ids.addAll(body); ids.add(tok.sepId);
        Row r = new Row();
        for (int i = 0; i < L; i++) {
            boolean real = i < ids.size();
            r.inputIds[i] = real ? ids.get(i) : tok.padId;
            r.attentionMask[i] = real ? 1 : 0;
        }
        return r;
    }

    /** Rows in position order: task, screen, then up to 128 items. itemIdx receives the item indices. */
    public List<Row> screenRows(Screen s, List<Integer> itemIdx) {
        List<Row> rows = new ArrayList<>();
        rows.add(encodeSingle(Serializer.taskInput(s), MAX_TASK));
        rows.add(encodeSingle(Serializer.screenInput(s), MAX_SCREEN));
        int n = Math.min(MAX_ITEMS, s.items.size());
        for (int k = 0; k < n; k++) {
            int idx = s.items.get(k).idx;
            itemIdx.add(idx);
            String[] seg = Serializer.itemSegments(s, idx);
            rows.add(encodePair(seg[0], seg[1]));
        }
        return rows;
    }

    /** Layout rows [130][5]: left, top, right, bottom over screen size, depth/32. */
    public static float[][] layout(Screen s, List<Integer> itemIdx) {
        float[][] out = new float[POSITIONS][5];
        for (int k = 0; k < itemIdx.size(); k++) {
            UiItem it = s.item(itemIdx.get(k));
            float[] r = out[2 + k];
            r[0] = (float) ((double) it.left / s.width); r[1] = (float) ((double) it.top / s.height);
            r[2] = (float) ((double) it.right / s.width); r[3] = (float) ((double) it.bottom / s.height);
            r[4] = Math.min(it.depth, 32) / 32f;
        }
        return out;
    }

    public static int[] typeIds(int nItems) {
        int[] t = new int[POSITIONS];
        java.util.Arrays.fill(t, TYPE_PAD);
        t[0] = TYPE_TASK; t[1] = TYPE_SCREEN;
        for (int k = 0; k < nItems; k++) t[2 + k] = TYPE_ITEM;
        return t;
    }

    public static int[] mask(int nItems) {
        int[] m = new int[POSITIONS];
        for (int k = 0; k < 2 + nItems; k++) m[k] = 1;
        return m;
    }
}
