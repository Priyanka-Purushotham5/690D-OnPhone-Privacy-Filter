package edu.umass.privacyfilter;

import java.io.FileInputStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Base64;
import java.util.List;

public final class ParityCheck {
    static String D(String b) { return new String(Base64.getDecoder().decode(b), StandardCharsets.UTF_8); }

    public static void main(String[] args) throws Exception {
        WordPieceTokenizer tok = new WordPieceTokenizer(new FileInputStream(args[0]));
        int ok = 0, bad = 0;
        for (String line : Files.readAllLines(Paths.get(args[1]))) {
            String[] p = line.split("\t", -1);
            String text = D(p[0]);
            String want = p.length > 1 ? p[1] : "";
            StringBuilder got = new StringBuilder();
            for (int id : tok.Tokenize(text)) { if (got.length() > 0) got.append(' '); got.append(id); }
            if (got.toString().equals(want)) ok++;
            else { bad++; if (bad <= 5) System.out.println("TOKEN MISMATCH: " + text + "\n  want " + want + "\n  got  " + got); }
        }
        System.out.println("tokenizer: " + ok + " ok, " + bad + " mismatched");

        Encoder enc = new Encoder(tok);
        List<String> lines = Files.readAllLines(Paths.get(args[2]));
        int si = 0, segOk = 0, segBad = 0, encOk = 0, encBad = 0, layOk = 0, layBad = 0;
        String[] head = null; List<UiItem> items = new ArrayList<>();
        List<String[]> segs = new ArrayList<>(); List<String[]> encs = new ArrayList<>(); List<String> lays = new ArrayList<>();
        for (String line : lines) {
            String[] p = line.split("\t", -1);
            switch (p[0]) {
                case "S": head = p; items = new ArrayList<>(); segs.clear(); encs.clear(); lays.clear(); break;
                case "I": items.add(new UiItem(Integer.parseInt(p[1]), D(p[2]), D(p[3]), D(p[4]), D(p[5]), D(p[6]),
                        Integer.parseInt(p[7]), Integer.parseInt(p[8]), Integer.parseInt(p[9]), Integer.parseInt(p[10]),
                        p[11].isEmpty() ? null : Integer.parseInt(p[11]), Integer.parseInt(p[12]),
                        p[13].equals("1"), p[14].equals("1"), p[15].equals("1"))); break;
                case "G": segs.add(new String[]{D(p[1]), D(p[2])}); break;
                case "E": encs.add(p); break;
                case "L": lays.add(p[1]); break;
                case "END": {
                    Screen s = new Screen(D(head[1]), D(head[2]), D(head[3]), items,
                            Integer.parseInt(head[4]), Integer.parseInt(head[5]));
                    for (int k = 0; k < segs.size(); k++) {
                        String[] g = Serializer.ItemSegments(s, items.get(k).idx);
                        if (g[0].equals(segs.get(k)[0]) && g[1].equals(segs.get(k)[1])) segOk++;
                        else { segBad++; if (segBad <= 3) System.out.println("SEG MISMATCH screen " + si + " item " + k
                                + "\n  want [" + segs.get(k)[0] + "] [" + segs.get(k)[1] + "]\n  got  [" + g[0] + "] [" + g[1] + "]"); }
                    }
                    List<Integer> idx = new ArrayList<>();
                    List<Encoder.Row> rows = enc.ScreenRows(s, idx);
                    for (int k = 0; k < rows.size(); k++) {
                        Encoder.Row r = rows.get(k); String[] w = encs.get(k);
                        boolean same = Join(r.inputIds).equals(w[1]) && Join(r.attentionMask).equals(w[2]) && Join(r.tokenTypeIds).equals(w[3]);
                        if (same) encOk++; else { encBad++; if (encBad <= 3) System.out.println("ENC MISMATCH screen " + si + " row " + k + "\n  want " + w[1] + "\n  got  " + Join(r.inputIds)); }
                    }
                    float[][] lay = Encoder.Layout(s, idx);
                    for (int k = 0; k < lays.size(); k++) {
                        String[] w = lays.get(k).split(" ");
                        boolean same = true;
                        for (int c = 0; c < 5; c++) if (Float.parseFloat(w[c]) != lay[k][c]) same = false;
                        if (same) layOk++; else { layBad++; if (layBad <= 3) System.out.println("LAYOUT MISMATCH screen " + si + " row " + k + " want " + lays.get(k) + " got " + Arrays.toString(lay[k])); }
                    }
                    si++;
                    break;
                }
            }
        }
        System.out.println("screens: " + si + " | segments " + segOk + " ok, " + segBad + " bad | encodings "
                + encOk + " ok, " + encBad + " bad | layout rows " + layOk + " ok, " + layBad + " bad");
        System.exit(bad + segBad + encBad + layBad == 0 ? 0 : 1);
    }

    static String Join(int[] a) {
        StringBuilder sb = new StringBuilder();
        for (int v : a) { if (sb.length() > 0) sb.append(' '); sb.append(v); }
        return sb.toString();
    }
}
