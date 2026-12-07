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

/**
 * The on-phone filter: item encoder (cached) + screen layer + redaction rule.
 * Same steps and numbers as pf/runtime/litert_filter.py.
 */
public final class PrivacyFilter {
    public static final int BATCH = 16, H = 384, CLASSES = 6;
    public static final float TAU_S = 0.5f, TAU_N = 0.5f;

    public static final class Result {
        public final Set<Integer> redacted = new HashSet<>();
        public final Map<Integer, float[]> probs = new HashMap<>();   // idx -> {P(sensitive), P(needed)}
        public int encoderBatches; public long encoderMs, screenLayerMs, totalMs;
    }

    private final Interpreter encoder, screenLayer;
    private final Encoder enc;
    private final Map<String, float[]> cache;

    /** Pass the two .tflite files as memory-mapped buffers (e.g. FileUtil.loadMappedFile). */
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

    public void clearCache() { cache.clear(); }

    public void close() {
        encoder.close();
        screenLayer.close();
    }

    public Result run(Screen s) {
        long t0 = System.nanoTime();
        Result res = new Result();
        List<Integer> idxs = new ArrayList<>();
        List<Encoder.Row> rows = enc.screenRows(s, idxs);

        // 1. item encoder on cache misses only, in fixed batches of 16
        List<Encoder.Row> todo = new ArrayList<>();
        Set<String> queued = new HashSet<>();
        for (Encoder.Row r : rows) {
            String k = r.key();
            if (!cache.containsKey(k) && queued.add(k)) todo.add(r);
        }
        for (int i = 0; i < todo.size(); i += BATCH) {
            int n = Math.min(BATCH, todo.size() - i);
            int[][] ids = new int[BATCH][], am = new int[BATCH][], tt = new int[BATCH][];
            for (int b = 0; b < BATCH; b++) {
                Encoder.Row r = todo.get(i + Math.min(b, n - 1));   // pad with the last row
                ids[b] = r.inputIds; am[b] = r.attentionMask; tt[b] = r.tokenTypeIds;
            }
            float[][] vec = new float[BATCH][H];
            Map<String, Object> in = new HashMap<>();
            in.put("args_0", ids); in.put("args_1", am); in.put("args_2", tt);
            Map<String, Object> out = new HashMap<>();
            String ekey = encoder.getSignatureKeys()[0];
            out.put(encoder.getSignatureOutputs(ekey)[0], vec);
            encoder.runSignature(in, out, ekey);
            for (int b = 0; b < n; b++) cache.put(todo.get(i + b).key(), vec[b]);
            res.encoderBatches++;
        }
        long t1 = System.nanoTime();

        // 2. screen layer over task, screen and every item vector
        float[][][] vecs = new float[1][Encoder.POSITIONS][H];
        for (int k = 0; k < rows.size(); k++) vecs[0][k] = cache.get(rows.get(k).key());
        float[][][] layout = {Encoder.layout(s, idxs)};
        int[][] types = {Encoder.typeIds(idxs.size())};
        int[][] mask = {Encoder.mask(idxs.size())};
        Map<String, Object> in = new HashMap<>();
        in.put("args_0", vecs); in.put("args_1", layout); in.put("args_2", types); in.put("args_3", mask);
        String key = screenLayer.getSignatureKeys()[0];
        String[] outNames = screenLayer.getSignatureOutputs(key);
        float[][][] sens = new float[1][Encoder.POSITIONS][CLASSES];
        float[][][] need = new float[1][Encoder.POSITIONS][1];
        Map<String, Object> out = new HashMap<>();
        for (String name : outNames) {
            int[] shape = screenLayer.getOutputTensorFromSignature(name, key).shape();
            out.put(name, shape[shape.length - 1] == CLASSES ? sens : need);
        }
        screenLayer.runSignature(in, out, key);
        long t2 = System.nanoTime();

        // 3. redaction rule
        for (int k = 0; k < idxs.size(); k++) {
            float[] logits = sens[0][2 + k];
            float max = Float.NEGATIVE_INFINITY;
            for (float v : logits) max = Math.max(max, v);
            double sum = 0; for (float v : logits) sum += Math.exp(v - max);
            float pSens = (float) (1.0 - Math.exp(logits[0] - max) / sum);
            float pNeed = (float) (1.0 / (1.0 + Math.exp(-need[0][2 + k][0])));
            int idx = idxs.get(k);
            res.probs.put(idx, new float[]{pSens, pNeed});
            if (pSens >= TAU_S && pNeed < TAU_N) res.redacted.add(idx);
        }
        for (UiItem it : s.items) if (it.isPassword) res.redacted.add(it.idx);
        res.encoderMs = (t1 - t0) / 1_000_000; res.screenLayerMs = (t2 - t1) / 1_000_000;
        res.totalMs = (t2 - t0) / 1_000_000;
        return res;
    }

    /** The screen as the cloud agent would receive it: hidden items replaced by a placeholder. */
    public static List<String> redactedView(Screen s, Result r) {
        List<String> lines = new ArrayList<>();
        lines.add("[TASK] " + Serializer.clean(s.task));
        for (UiItem it : s.items) {
            String text = r.redacted.contains(it.idx) ? "[HIDDEN]" : Serializer.clean(it.visibleText());
            lines.add("[" + it.idx + "] " + Serializer.shortRole(it.role) + " | " + text);
        }
        return lines;
    }
}
