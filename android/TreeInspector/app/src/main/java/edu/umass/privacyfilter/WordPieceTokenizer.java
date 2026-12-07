package edu.umass.privacyfilter;

import java.io.BufferedReader;
import java.io.IOException;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.nio.charset.StandardCharsets;
import java.text.Normalizer;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;

/** BERT uncased WordPiece tokenizer, matching Hugging Face BertTokenizer(do_lower_case=True). */
public final class WordPieceTokenizer {
    private final Map<String, Integer> vocab = new HashMap<>();
    public final int clsId, sepId, padId, unkId;
    private static final int MAX_CHARS_PER_WORD = 100;

    public WordPieceTokenizer(InputStream vocabTxt) throws IOException {
        try (BufferedReader r = new BufferedReader(new InputStreamReader(vocabTxt, StandardCharsets.UTF_8))) {
            String line; int i = 0;
            while ((line = r.readLine()) != null) {
                String tok = line.endsWith("\r") ? line.substring(0, line.length() - 1) : line;
                vocab.put(tok, i);   // later duplicates win, as in Hugging Face
                i++;
            }
        }
        clsId = vocab.get("[CLS]"); sepId = vocab.get("[SEP]");
        padId = vocab.get("[PAD]"); unkId = vocab.get("[UNK]");
    }

    public List<Integer> tokenize(String text) {
        List<Integer> ids = new ArrayList<>();
        for (String word : basicTokenize(text)) wordPiece(word, ids);
        return ids;
    }

    // ---- basic tokenizer -------------------------------------------------
    // Same character classes as the Hugging Face (Rust) BertNormalizer.
    static boolean isControl(int cp) {
        if (cp == '\t' || cp == '\n' || cp == '\r') return false;
        int t = Character.getType(cp);
        return t == Character.CONTROL || t == Character.FORMAT || t == Character.UNASSIGNED || t == Character.PRIVATE_USE;
    }

    /** Unicode White_Space (Rust char::is_whitespace). */
    static boolean isWhitespace(int cp) {
        return (cp >= 0x09 && cp <= 0x0D) || cp == 0x20 || cp == 0x85 || cp == 0xA0 || cp == 0x1680
                || (cp >= 0x2000 && cp <= 0x200A) || cp == 0x2028 || cp == 0x2029 || cp == 0x202F
                || cp == 0x205F || cp == 0x3000;
    }

    static boolean isPunctuation(int cp) {
        if ((cp >= 33 && cp <= 47) || (cp >= 58 && cp <= 64) || (cp >= 91 && cp <= 96) || (cp >= 123 && cp <= 126))
            return true;
        int t = Character.getType(cp);
        return t == Character.CONNECTOR_PUNCTUATION || t == Character.DASH_PUNCTUATION
                || t == Character.START_PUNCTUATION || t == Character.END_PUNCTUATION
                || t == Character.INITIAL_QUOTE_PUNCTUATION || t == Character.FINAL_QUOTE_PUNCTUATION
                || t == Character.OTHER_PUNCTUATION;
    }

    static boolean isChinese(int cp) {
        return (cp >= 0x4E00 && cp <= 0x9FFF) || (cp >= 0x3400 && cp <= 0x4DBF)
                || (cp >= 0x20000 && cp <= 0x2A6DF) || (cp >= 0x2A700 && cp <= 0x2B73F)
                || (cp >= 0x2B740 && cp <= 0x2B81F) || (cp >= 0x2B820 && cp <= 0x2CEAF)
                || (cp >= 0xF900 && cp <= 0xFAFF) || (cp >= 0x2F800 && cp <= 0x2FA1F);
    }

    static List<String> basicTokenize(String text) {
        // 1. clean: drop NUL / U+FFFD / control chars, map whitespace to ' '; pad CJK with spaces
        StringBuilder sb = new StringBuilder();
        text.codePoints().forEach(cp -> {
            if (isWhitespace(cp)) { sb.append(' '); return; }
            if (cp == 0 || cp == 0xFFFD || isControl(cp)) return;
            if (isChinese(cp)) { sb.append(' ').appendCodePoint(cp).append(' '); return; }
            sb.appendCodePoint(cp);
        });
        List<String> out = new ArrayList<>();
        for (String tok : sb.toString().trim().split(" +")) {
            if (tok.isEmpty()) continue;
            // 2. lowercase, then strip accents (NFD, drop combining marks)
            String t = Normalizer.normalize(tok.toLowerCase(Locale.ROOT), Normalizer.Form.NFD);
            StringBuilder noAcc = new StringBuilder();
            t.codePoints().forEach(cp -> {
                if (Character.getType(cp) != Character.NON_SPACING_MARK) noAcc.appendCodePoint(cp);
            });
            // 3. split off punctuation
            StringBuilder cur = new StringBuilder();
            noAcc.toString().codePoints().forEach(cp -> {
                if (isPunctuation(cp)) {
                    if (cur.length() > 0) { out.add(cur.toString()); cur.setLength(0); }
                    out.add(new String(Character.toChars(cp)));
                } else cur.appendCodePoint(cp);
            });
            if (cur.length() > 0) out.add(cur.toString());
        }
        return out;
    }

    // ---- WordPiece -------------------------------------------------------
    private void wordPiece(String word, List<Integer> out) {
        int[] cps = word.codePoints().toArray();
        if (cps.length > MAX_CHARS_PER_WORD) { out.add(unkId); return; }
        List<Integer> pieces = new ArrayList<>();
        int start = 0;
        while (start < cps.length) {
            int end = cps.length;
            Integer found = null;
            while (start < end) {
                String sub = new String(cps, start, end - start);
                if (start > 0) sub = "##" + sub;
                Integer id = vocab.get(sub);
                if (id != null) { found = id; break; }
                end--;
            }
            if (found == null) { out.add(unkId); return; }
            pieces.add(found);
            start = end;
        }
        out.addAll(pieces);
    }
}
