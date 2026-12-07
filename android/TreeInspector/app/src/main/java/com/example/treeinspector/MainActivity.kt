package com.example.treeinspector

import android.accessibilityservice.AccessibilityService
import android.graphics.Rect
import android.os.SystemClock
import android.util.Log
import android.view.accessibility.AccessibilityEvent
import android.view.accessibility.AccessibilityNodeInfo
import org.json.JSONArray
import org.json.JSONObject
import edu.umass.privacyfilter.FormLabActivity

class MainActivity : FormLabActivity()


class TreeService : AccessibilityService() {
    private var lastRead = 0L

    override fun onAccessibilityEvent(event: AccessibilityEvent?) {
        val now = SystemClock.elapsedRealtime()
        if (now - lastRead < 1_000) return

        val root = rootInActiveWindow ?: return
        lastRead = now

        val elements = JSONArray()
        collectElements(root, elements)

        val snapshot = JSONObject()
            .put("timestamp", System.currentTimeMillis())
            .put("package", root.packageName?.toString() ?: "")
            .put("elements", elements)

        // Log each line separately to avoid truncating one large log entry.
        Log.d("TreeInspector", "===== JSON START =====")
        snapshot.toString(2).lineSequence().forEach { line ->
            line.chunked(500).forEach { chunk ->
                Log.d("TreeInspector", chunk)
            }
        }
        Log.d("TreeInspector", "===== JSON END =====")
    }

    private fun collectElements(
        node: AccessibilityNodeInfo,
        elements: JSONArray
    ) {
        val rawText = node.text?.toString().orEmpty()
        val rawDescription = node.contentDescription?.toString().orEmpty()

        if (node.isVisibleToUser &&
            (rawText.isNotBlank() || rawDescription.isNotBlank())
        ) {
            val bounds = Rect()
            node.getBoundsInScreen(bounds)

            elements.put(
                JSONObject()
                    .put("text", if (node.isPassword) "[PASSWORD]" else rawText)
                    .put(
                        "description",
                        if (node.isPassword) "[PASSWORD]"
                        else node.contentDescription?.toString() ?: ""
                    )
                    .put("class", node.className?.toString() ?: "")
                    .put("id", node.viewIdResourceName ?: "")
                    .put("clickable", node.isClickable)
                    .put("editable", node.isEditable)
                    .put(
                        "bounds",
                        JSONObject()
                            .put("left", bounds.left)
                            .put("top", bounds.top)
                            .put("right", bounds.right)
                            .put("bottom", bounds.bottom)
                    )
            )
        }

        // Traverse children even when the parent has no text.
        for (i in 0 until node.childCount) {
            node.getChild(i)?.let { collectElements(it, elements) }
        }
    }

    override fun onInterrupt() {}
}
