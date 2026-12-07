package edu.umass.privacyfilter;

import org.tensorflow.lite.Interpreter;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.MappedByteBuffer;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;

public final class PrivacyFilter {
    public static final int batch = 16, hiddenSize = 384, classCount = 6;
    public static final float tauS = 0.5f, tauN = 0.5f;

    public static final class Result {
        public final Set<Integer> redacted = new HashSet<>();
        public final Map<Integer, float[]> probs = new HashMap<>();
        public int encoderBatches; public long encoderMs, screenLayerMs, totalMs;
    }

    private final Interpreter encoder, screenLayer;
    private final Encoder enc;
    private final Map<String, float[]> cache;

    public PrivacyFilter(MappedByteBuffer itemEncoderModel, MappedByteBuffer screenLayerModel,
                         WordPieceTokenizer tok, int threads, int cacheSize) {
        Interpreter.Options o = new Interpreter.Options().setNumThreads(threads);
        encoder = new Interpreter(itemEncoderModel, o);
        screenLayer = new Interpreter(screenLayerModel, new Interpreter.Options().setNumThreads(threads));
        enc = new Encoder(tok);
        cache = new LinkedHashMap<String, float[]>(cacheSize, 0.75f, true) {
            @Override protected boolean removeEldestEntry(Map.Entry<String, float[]> e) { return size() > cacheSize; }
        };
    }

    public void ClearCache() { cache.clear(); }

    public Result Run(Screen s) {
        long t0 = System.nanoTime();
        Result res = new Result();
        List<Integer> idxs = new ArrayList<>();
        List<Encoder.Row> rows = enc.ScreenRows(s, idxs);

        List<Encoder.Row> todo = new ArrayList<>();
        Set<String> queued = new HashSet<>();
        for (Encoder.Row r : rows) {
            String k = r.Key();
            if (!cache.containsKey(k) && queued.add(k)) todo.add(r);
        }
        for (int i = 0; i < todo.size(); i += batch) {
            int n = Math.min(batch, todo.size() - i);
            int[][] ids = new int[batch][], am = new int[batch][], tt = new int[batch][];
            for (int b = 0; b < batch; b++) {
                Encoder.Row r = todo.get(i + Math.min(b, n - 1));
                ids[b] = r.inputIds; am[b] = r.attentionMask; tt[b] = r.tokenTypeIds;
            }
            float[][] vec = new float[batch][hiddenSize];
            Map<String, Object> in = new HashMap<>();
            in.put("args_0", ids); in.put("args_1", am); in.put("args_2", tt);
            Map<String, Object> out = new HashMap<>();
            String ekey = encoder.getSignatureKeys()[0];
            out.put(encoder.getSignatureOutputs(ekey)[0], vec);
            encoder.runSignature(in, out, ekey);
            for (int b = 0; b < n; b++) cache.put(todo.get(i + b).Key(), vec[b]);
            res.encoderBatches++;
        }
        long t1 = System.nanoTime();

        float[][][] vecs = new float[1][Encoder.positions][hiddenSize];
        for (int k = 0; k < rows.size(); k++) vecs[0][k] = cache.get(rows.get(k).Key());
        float[][][] layout = {Encoder.Layout(s, idxs)};
        int[][] types = {Encoder.TypeIds(idxs.size())};
        int[][] mask = {Encoder.Mask(idxs.size())};
        Map<String, Object> in = new HashMap<>();
        in.put("args_0", vecs); in.put("args_1", layout); in.put("args_2", types); in.put("args_3", mask);
        String key = screenLayer.getSignatureKeys()[0];
        String[] outNames = screenLayer.getSignatureOutputs(key);
        float[][][] sens = new float[1][Encoder.positions][classCount];
        float[][][] need = new float[1][Encoder.positions][1];
        Map<String, Object> out = new HashMap<>();
        for (String name : outNames) {
            int[] shape = screenLayer.getOutputTensorFromSignature(name, key).shape();
            out.put(name, shape[shape.length - 1] == classCount ? sens : need);
        }
        screenLayer.runSignature(in, out, key);
        long t2 = System.nanoTime();

        for (int k = 0; k < idxs.size(); k++) {
            float[] logits = sens[0][2 + k];
            float max = Float.NEGATIVE_INFINITY;
            for (float v : logits) max = Math.max(max, v);
            double sum = 0; for (float v : logits) sum += Math.exp(v - max);
            float pSens = (float) (1.0 - Math.exp(logits[0] - max) / sum);
            float pNeed = (float) (1.0 / (1.0 + Math.exp(-need[0][2 + k][0])));
            int idx = idxs.get(k);
            res.probs.put(idx, new float[]{pSens, pNeed});
            if (pSens >= tauS && pNeed < tauN) res.redacted.add(idx);
        }
        for (UiItem it : s.items) if (it.isPassword) res.redacted.add(it.idx);
        res.encoderMs = (t1 - t0) / 1_000_000; res.screenLayerMs = (t2 - t1) / 1_000_000;
        res.totalMs = (t2 - t0) / 1_000_000;
        return res;
    }

    public static List<String> RedactedView(Screen s, Result r) {
        List<String> lines = new ArrayList<>();
        lines.add("[TASK] " + Serializer.Clean(s.task));
        for (UiItem it : s.items) {
            String text = r.redacted.contains(it.idx) ? "[HIDDEN]" : Serializer.Clean(it.VisibleText());
            lines.add("[" + it.idx + "] " + Serializer.ShortRole(it.role) + " | " + text);
        }
        return lines;
    }
}
