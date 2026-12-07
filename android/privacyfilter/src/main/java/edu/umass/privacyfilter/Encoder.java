package edu.umass.privacyfilter;

import java.util.ArrayList;
import java.util.List;

public final class Encoder {
    public static final int maxTokens = 64;
    public static final int maxA = 40;
    public static final int maxTask = 32, maxScreen = 32;
    public static final int maxItems = 128, positions = 130;
    public static final int typeTask = 0, typeScreen = 1, typeItem = 2, typePad = 3;

    public static final class Row {
        public final int[] inputIds = new int[maxTokens], attentionMask = new int[maxTokens], tokenTypeIds = new int[maxTokens];
        public String Key() { return java.util.Arrays.toString(inputIds); }
    }

    private final WordPieceTokenizer tok;

    public Encoder(WordPieceTokenizer tok) { this.tok = tok; }

    public Row EncodePair(String a, String b) {
        List<Integer> ta = tok.Tokenize(a);
        if (ta.size() > maxA) ta = ta.subList(0, maxA);
        List<Integer> tb = tok.Tokenize(b);
        int keepB = Math.max(0, maxTokens - 3 - ta.size());
        if (tb.size() > keepB) tb = tb.subList(0, keepB);
        List<Integer> ids = new ArrayList<>();
        ids.add(tok.clsId); ids.addAll(ta); ids.add(tok.sepId); ids.addAll(tb); ids.add(tok.sepId);
        Row r = new Row();
        int aLen = ta.size() + 2;
        for (int i = 0; i < maxTokens; i++) {
            boolean real = i < ids.size();
            r.inputIds[i] = real ? ids.get(i) : tok.padId;
            r.attentionMask[i] = real ? 1 : 0;
            r.tokenTypeIds[i] = real && i >= aLen ? 1 : 0;
        }
        return r;
    }

    public Row EncodeSingle(String text, int maxLen) {
        List<Integer> body = tok.Tokenize(text);
        if (body.size() > maxLen - 2) body = body.subList(0, maxLen - 2);
        List<Integer> ids = new ArrayList<>();
        ids.add(tok.clsId); ids.addAll(body); ids.add(tok.sepId);
        Row r = new Row();
        for (int i = 0; i < maxTokens; i++) {
            boolean real = i < ids.size();
            r.inputIds[i] = real ? ids.get(i) : tok.padId;
            r.attentionMask[i] = real ? 1 : 0;
        }
        return r;
    }

    public List<Row> ScreenRows(Screen s, List<Integer> itemIdx) {
        List<Row> rows = new ArrayList<>();
        rows.add(EncodeSingle(Serializer.TaskInput(s), maxTask));
        rows.add(EncodeSingle(Serializer.ScreenInput(s), maxScreen));
        int n = Math.min(maxItems, s.items.size());
        for (int k = 0; k < n; k++) {
            int idx = s.items.get(k).idx;
            itemIdx.add(idx);
            String[] seg = Serializer.ItemSegments(s, idx);
            rows.add(EncodePair(seg[0], seg[1]));
        }
        return rows;
    }

    public static float[][] Layout(Screen s, List<Integer> itemIdx) {
        float[][] out = new float[positions][5];
        for (int k = 0; k < itemIdx.size(); k++) {
            UiItem it = s.Item(itemIdx.get(k));
            float[] r = out[2 + k];
            r[0] = (float) ((double) it.left / s.width); r[1] = (float) ((double) it.top / s.height);
            r[2] = (float) ((double) it.right / s.width); r[3] = (float) ((double) it.bottom / s.height);
            r[4] = Math.min(it.depth, 32) / 32f;
        }
        return out;
    }

    public static int[] TypeIds(int nItems) {
        int[] t = new int[positions];
        java.util.Arrays.fill(t, typePad);
        t[0] = typeTask; t[1] = typeScreen;
        for (int k = 0; k < nItems; k++) t[2 + k] = typeItem;
        return t;
    }

    public static int[] Mask(int nItems) {
        int[] m = new int[positions];
        for (int k = 0; k < 2 + nItems; k++) m[k] = 1;
        return m;
    }
}
