package edu.umass.privacyfilter

import android.accessibilityservice.AccessibilityService
import android.graphics.Color
import android.graphics.PixelFormat
import android.graphics.Rect
import android.os.Build
import android.os.Handler
import android.os.HandlerThread
import android.os.Looper
import android.os.SystemClock
import android.util.Log
import android.view.Gravity
import android.view.View
import android.view.WindowInsets
import android.view.WindowManager
import android.view.accessibility.AccessibilityEvent
import android.view.accessibility.AccessibilityNodeInfo
import android.widget.TextView
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel

/** Reads the screen, runs the on-phone filter, and shows what the cloud agent would receive. */
class PrivacyFilterService : AccessibilityService() {
    private lateinit var filter: PrivacyFilter
    private lateinit var workerThread: HandlerThread
    private lateinit var worker: Handler
    private val main = Handler(Looper.getMainLooper())
    private var panel: TextView? = null
    private var lastCapture = 0L
    private var screenId = 0L
    private var inferenceRunning = false
    private var refreshPending = false
    private var destroyed = false
    private val capture = Runnable { captureScreen() }
    private val taskChanged: () -> Unit = {
        main.post {
            val task = PrivacySession.activeTask
            panel?.text = task?.let { "Task: ${it.goal}\nFiltering…" } ?: "Waiting for a task"
            invalidateAndSchedule(immediate = true)
        }
    }

    override fun onServiceConnected() {
        if (::worker.isInitialized) return
        val tok = WordPieceTokenizer(assets.open("vocab.txt"))
        filter = PrivacyFilter(map("item_encoder_v1_int8.tflite"), map("screen_layer_v1_int8.tflite"), tok, 4, 4096)
        workerThread = HandlerThread("privacy-filter").apply { start() }
        worker = Handler(workerThread.looper)
        showPanel()
        PrivacySession.addTaskListener(taskChanged)
        taskChanged()
    }

    private fun map(name: String): MappedByteBuffer {
        val fd = assets.openFd(name)
        return fd.createInputStream().use { stream ->
            stream.channel.map(FileChannel.MapMode.READ_ONLY, fd.startOffset, fd.declaredLength)
        }
    }

    /** Full physical screen size, the same frame `uiautomator dump` bounds are measured in. */
    private fun screenSize(): Pair<Int, Int> {
        val wm = getSystemService(WINDOW_SERVICE) as WindowManager
        return if (android.os.Build.VERSION.SDK_INT >= 30) {
            val b = wm.currentWindowMetrics.bounds; Pair(b.width(), b.height())
        } else {
            val dm = android.util.DisplayMetrics()
            @Suppress("DEPRECATION") wm.defaultDisplay.getRealMetrics(dm); Pair(dm.widthPixels, dm.heightPixels)
        }
    }

    override fun onAccessibilityEvent(event: AccessibilityEvent) {
        val task = PrivacySession.activeTask ?: return
        if (!::worker.isInitialized || destroyed) return
        if (event.packageName?.toString() == packageName &&
            event.eventType != AccessibilityEvent.TYPE_WINDOW_STATE_CHANGED &&
            (!task.formLab || event.windowId != rootInActiveWindow?.windowId)
        ) return
        invalidateAndSchedule(immediate = event.eventType == AccessibilityEvent.TYPE_WINDOW_STATE_CHANGED)
    }

    private fun invalidateAndSchedule(immediate: Boolean) {
        screenId++
        PrivacySession.invalidateScreen()
        main.removeCallbacks(capture)
        if (!destroyed && PrivacySession.activeTask != null) {
            val delay = if (immediate) 0 else (lastCapture + 700 - SystemClock.uptimeMillis()).coerceAtLeast(0)
            main.postDelayed(capture, delay)
        }
    }

    private fun captureScreen() {
        val task = PrivacySession.activeTask ?: return
        if (inferenceRunning) {
            refreshPending = true
            return
        }
        refreshPending = false
        val root = rootInActiveWindow ?: return
        val pkg = root.packageName?.toString() ?: ""
        if (task.formLab != (pkg == packageName)) return
        val nodes = ArrayList<ScreenBuilder.RawNode>()
        collect(root, 0, nodes)
        val (w, h) = screenSize()
        val screen = ScreenBuilder.build(nodes, task.goal, pkg, w, h)
        val capturedScreenId = screenId
        val capturedWindow = root.windowId
        lastCapture = SystemClock.uptimeMillis()
        inferenceRunning = true
        worker.post {
            val output = runCatching {
                val result = filter.run(screen)
                val items = screen.items.map { item ->
                    val hidden = item.idx in result.redacted || item.idx !in result.probs
                    PrivacySession.Item(
                        item.idx, Serializer.shortRole(item.role),
                        if (hidden) "[HIDDEN]" else Serializer.clean(item.visibleText()),
                        hidden, listOf(item.left, item.top, item.right, item.bottom),
                        item.clickable, item.editable
                    )
                }
                val snapshot = PrivacySession.Snapshot(task, capturedScreenId, pkg, items)
                val text = buildString {
                    append("Task: ").append(screen.task).append('\n')
                    append("${items.size} items · ${items.count { it.hidden }} hidden · encoder ${result.encoderMs} ms ")
                    append("(${result.encoderBatches} batches) · screen layer ${result.screenLayerMs} ms · total ${result.totalMs} ms\n\n")
                    items.forEach { append("[${it.index}] ${it.role} | ${it.text}\n") }
                }
                snapshot to text
            }
            main.post completion@ {
                inferenceRunning = false
                if (destroyed) return@completion
                if (screenId == capturedScreenId && rootInActiveWindow?.windowId == capturedWindow &&
                    PrivacySession.activeTask === task
                ) {
                    output.onSuccess { (snapshot, text) ->
                        if (PrivacySession.publish(snapshot)) {
                            panel?.text = text
                            if (task.formLab) Log.i(TAG, text)
                        }
                    }.onFailure {
                        panel?.text = "Task: ${task.goal}\nFiltering failed"
                        Log.e(TAG, "Filtering failed", it)
                    }
                }
                if (refreshPending) main.post(capture)
            }
        }
    }

    /** Pre-order walk, the same order as `uiautomator dump`. */
    private fun collect(n: AccessibilityNodeInfo, depth: Int, out: MutableList<ScreenBuilder.RawNode>) {
        val b = Rect()
        n.getBoundsInScreen(b)
        val hint = if (android.os.Build.VERSION.SDK_INT >= 26) n.hintText?.toString() else null
        out.add(ScreenBuilder.RawNode(n.text?.toString(), n.contentDescription?.toString(), hint,
            n.className?.toString(), n.viewIdResourceName, b.left, b.top, b.right, b.bottom, depth,
            n.isClickable, n.isPassword))
        for (i in 0 until n.childCount) n.getChild(i)?.let { collect(it, depth + 1, out) }
    }

    private fun showPanel() {
        val wm = getSystemService(WINDOW_SERVICE) as WindowManager
        val tv = TextView(this).apply {
            setTextColor(Color.WHITE); textSize = 11f; setPadding(24, 16, 24, 16)
            setBackgroundColor(Color.argb(225, 20, 33, 61))
            importantForAccessibility = View.IMPORTANT_FOR_ACCESSIBILITY_NO_HIDE_DESCENDANTS
            text = "Waiting for a task"
        }
        val lp = WindowManager.LayoutParams(
            WindowManager.LayoutParams.MATCH_PARENT, (resources.displayMetrics.heightPixels * 0.42).toInt(),
            WindowManager.LayoutParams.TYPE_ACCESSIBILITY_OVERLAY,
            WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE or WindowManager.LayoutParams.FLAG_NOT_TOUCHABLE,
            PixelFormat.TRANSLUCENT
        ).apply {
            gravity = Gravity.BOTTOM
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
                setFitInsetsTypes(WindowInsets.Type.systemBars())
                setFitInsetsIgnoringVisibility(true)
            }
        }
        wm.addView(tv, lp)
        panel = tv
    }

    override fun onInterrupt() {}

    override fun onDestroy() {
        destroyed = true
        PrivacySession.removeTaskListener(taskChanged)
        PrivacySession.invalidateScreen()
        main.removeCallbacksAndMessages(null)
        panel?.let { (getSystemService(WINDOW_SERVICE) as WindowManager).removeView(it) }
        panel = null
        if (::worker.isInitialized) {
            worker.post { filter.close() }
            workerThread.quitSafely()
        }
        super.onDestroy()
    }

    companion object { const val TAG = "PrivacyFilter" }
}
