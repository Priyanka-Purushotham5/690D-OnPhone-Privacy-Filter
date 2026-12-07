package edu.umass.privacyfilter;

import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.Base64;
import java.util.List;

public final class BuildCheck {
    static String D(String b) { return new String(Base64.getDecoder().decode(b), StandardCharsets.UTF_8); }

    public static void main(String[] args) throws Exception {
        List<ScreenBuilder.RawNode> nodes = new ArrayList<>(); List<String> want = new ArrayList<>();
        String pkg = "", title = ""; int ok = 0, bad = 0, screens = 0;
        for (String line : Files.readAllLines(Paths.get(args[0]))) {
            String[] p = line.split("\t", -1);
            switch (p[0]) {
                case "C": pkg = D(p[1]); nodes.clear(); want.clear(); break;
                case "N": nodes.add(new ScreenBuilder.RawNode(D(p[1]), D(p[2]), D(p[3]), D(p[4]), D(p[5]),
                        Integer.parseInt(p[6]), Integer.parseInt(p[7]), Integer.parseInt(p[8]), Integer.parseInt(p[9]),
                        Integer.parseInt(p[10]), p[11].equals("1"), p[12].equals("1"))); break;
                case "T": title = D(p[1]); break;
                case "X": want.add(String.join("|", p[1], p[2], D(p[3]), D(p[4]), D(p[5]), p[6], p[7], p[8])); break;
                case "END": {
                    Screen s = ScreenBuilder.Build(nodes, "", pkg, 1080, 2400);
                    List<String> got = new ArrayList<>();
                    for (UiItem it : s.items) got.add(String.join("|", "" + it.idx, it.role, it.text, it.contentDesc, it.resourceId,
                            it.left + "," + it.top + "," + it.right + "," + it.bottom, it.editable ? "1" : "0", it.isPassword ? "1" : "0"));
                    boolean same = got.equals(want) && s.screenTitle.equals(title);
                    if (same) ok++; else {
                        bad++;
                        System.out.println("MISMATCH screen " + screens + " title want [" + title + "] got [" + s.screenTitle + "] items want " + want.size() + " got " + got.size());
                        for (int i = 0; i < Math.max(got.size(), want.size()); i++) {
                            String g = i < got.size() ? got.get(i) : "-", w = i < want.size() ? want.get(i) : "-";
                            if (!g.equals(w)) { System.out.println("  want " + w + "\n  got  " + g); break; }
                        }
                    }
                    screens++; break;
                }
            }
        }
        System.out.println("screen builder: " + ok + " ok, " + bad + " mismatched");
    }
}
