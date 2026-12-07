package edu.umass.privacyfilter

import android.accessibilityservice.AccessibilityService
import android.content.Context
import android.graphics.Color
import android.graphics.PixelFormat
import android.graphics.Rect
import android.os.Handler
import android.os.HandlerThread
import android.os.Looper
import android.util.Log
import android.view.Gravity
import android.view.WindowManager
import android.view.accessibility.AccessibilityEvent
import android.view.accessibility.AccessibilityNodeInfo
import android.widget.ScrollView
import android.widget.TextView
import java.io.FileInputStream
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel

class PrivacyFilterService : AccessibilityService() {
    private lateinit var filter: PrivacyFilter
    private lateinit var worker: Handler
    private val main = Handler(Looper.getMainLooper())
    private var panel: TextView? = null
    private var lastRun = 0L

    override fun onServiceConnected() {
        val tok = WordPieceTokenizer(assets.open("vocab.txt"))
        filter = PrivacyFilter(MapAsset("item_encoder_v1_int8.tflite"), MapAsset("screen_layer_v1_int8.tflite"), tok, 4, 4096)
        worker = Handler(HandlerThread("privacy-filter").apply { start() }.looper)
        ShowPanel()
    }

    private fun MapAsset(name: String): MappedByteBuffer {
        val fd = assets.openFd(name)
        return FileInputStream(fd.fileDescriptor).channel.map(FileChannel.MapMode.READ_ONLY, fd.startOffset, fd.declaredLength)
    }

    private fun ScreenSize(): Pair<Int, Int> {
        val wm = getSystemService(WINDOW_SERVICE) as WindowManager
        return if (android.os.Build.VERSION.SDK_INT >= 30) {
            val b = wm.currentWindowMetrics.bounds; Pair(b.width(), b.height())
        } else {
            val dm = android.util.DisplayMetrics()
            @Suppress("DEPRECATION") wm.defaultDisplay.getRealMetrics(dm); Pair(dm.widthPixels, dm.heightPixels)
        }
    }

    private fun Task(): String =
        getSharedPreferences("privacy_filter", Context.MODE_PRIVATE).getString("task", null)
            ?: "Update my shipping address"

    override fun onAccessibilityEvent(event: AccessibilityEvent) {
        if (event.packageName?.toString() == packageName) return
        val now = System.currentTimeMillis()
        if (now - lastRun < 700) return
        lastRun = now
        val root = rootInActiveWindow ?: return
        val pkg = root.packageName?.toString() ?: ""
        val nodes = ArrayList<ScreenBuilder.RawNode>()
        Collect(root, 0, nodes)
        val (w, h) = ScreenSize()
        val screen = ScreenBuilder.Build(nodes, Task(), pkg, w, h)
        worker.post {
            val r = filter.Run(screen)
            val text = buildString {
                append("Task: ").append(screen.task).append('\n')
                append("${screen.items.size} items · ${r.redacted.size} hidden · encoder ${r.encoderMs} ms ")
                append("(${r.encoderBatches} batches) · screen layer ${r.screenLayerMs} ms · total ${r.totalMs} ms\n\n")
                PrivacyFilter.RedactedView(screen, r).drop(1).forEach { append(it).append('\n') }
            }
            Log.i(tag, text)
            main.post { panel?.text = text }
        }
    }

    private fun Collect(n: AccessibilityNodeInfo, depth: Int, out: MutableList<ScreenBuilder.RawNode>) {
        val b = Rect()
        n.getBoundsInScreen(b)
        val hint = if (android.os.Build.VERSION.SDK_INT >= 26) n.hintText?.toString() else null
        out.add(ScreenBuilder.RawNode(n.text?.toString(), n.contentDescription?.toString(), hint,
            n.className?.toString(), n.viewIdResourceName, b.left, b.top, b.right, b.bottom, depth,
            n.isClickable, n.isPassword))
        for (i in 0 until n.childCount) n.getChild(i)?.let { Collect(it, depth + 1, out) }
    }

    private fun ShowPanel() {
        val wm = getSystemService(WINDOW_SERVICE) as WindowManager
        val tv = TextView(this).apply {
            setTextColor(Color.WHITE); textSize = 11f; setPadding(24, 16, 24, 16)
            text = "Privacy filter ready"
        }
        val scroll = ScrollView(this).apply { setBackgroundColor(Color.argb(225, 20, 33, 61)); addView(tv) }
        val lp = WindowManager.LayoutParams(
            WindowManager.LayoutParams.MATCH_PARENT, (resources.displayMetrics.heightPixels * 0.42).toInt(),
            WindowManager.LayoutParams.TYPE_ACCESSIBILITY_OVERLAY,
            WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE or WindowManager.LayoutParams.FLAG_NOT_TOUCH_MODAL,
            PixelFormat.TRANSLUCENT).apply { gravity = Gravity.BOTTOM }
        wm.addView(scroll, lp)
        panel = tv
    }

    override fun onInterrupt() {}

    companion object { const val tag = "PrivacyFilter" }
}
