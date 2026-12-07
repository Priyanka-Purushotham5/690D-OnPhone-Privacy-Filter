package edu.umass.privacyfilter;

/** One screen element, as read from the accessibility tree (mirrors pf/schema.py UiItem). */
public final class UiItem {
    public final int idx;
    public final String role;          // simple class name, e.g. "EditText"
    public final String text, contentDesc, hint, resourceId;  // resourceId without "package:id/"
    public final int left, top, right, bottom;
    public final Integer parentIdx;    // null when unknown / flat list
    public final int depth;
    public final boolean editable, clickable, isPassword;

    public UiItem(int idx, String role, String text, String contentDesc, String hint, String resourceId,
                  int left, int top, int right, int bottom, Integer parentIdx, int depth,
                  boolean editable, boolean clickable, boolean isPassword) {
        this.idx = idx; this.role = role == null ? "" : role;
        this.text = text == null ? "" : text; this.contentDesc = contentDesc == null ? "" : contentDesc;
        this.hint = hint == null ? "" : hint; this.resourceId = resourceId == null ? "" : resourceId;
        this.left = left; this.top = top; this.right = right; this.bottom = bottom;
        this.parentIdx = parentIdx; this.depth = depth;
        this.editable = editable; this.clickable = clickable; this.isPassword = isPassword;
    }

    /** The text a reader would see: text, else content description, else hint. */
    public String visibleText() {
        if (!text.isEmpty()) return text;
        if (!contentDesc.isEmpty()) return contentDesc;
        return hint;
    }
}
