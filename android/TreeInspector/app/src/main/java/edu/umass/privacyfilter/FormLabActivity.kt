package edu.umass.privacyfilter

import android.app.Activity
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.view.WindowInsets
import android.webkit.WebMessage
import android.webkit.WebMessagePort
import android.webkit.WebResourceRequest
import android.webkit.WebView
import android.webkit.WebViewClient
import android.widget.FrameLayout
import java.util.UUID

/** Hosts the Form Lab page and connects its explicit task control to the local filter. */
open class FormLabActivity : Activity() {
    private lateinit var webView: WebView
    private val taskId = "form-lab-${UUID.randomUUID()}"
    private var port: WebMessagePort? = null
    private var goal: String? = null
    private var started = false

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        webView = WebView(this).apply {
            settings.javaScriptEnabled = true
            settings.allowFileAccess = false
            settings.allowContentAccess = false
            webViewClient = object : WebViewClient() {
                override fun shouldOverrideUrlLoading(view: WebView, request: WebResourceRequest): Boolean =
                    !request.isForMainFrame || !isFormLab(request.url)

                override fun onPageStarted(view: WebView, url: String, favicon: android.graphics.Bitmap?) {
                    port?.close()
                    port = null
                    goal = null
                    PrivacySession.endTask(taskId)
                }

                override fun onPageFinished(view: WebView, url: String) {
                    if (view.url == url && isFormLab(Uri.parse(url))) connectTaskPicker(view, url)
                }
            }
        }
        setContentView(FrameLayout(this).apply {
            addView(webView, FrameLayout.LayoutParams(-1, -1))
            setOnApplyWindowInsetsListener { view, insets ->
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
                    val bars = insets.getInsets(WindowInsets.Type.systemBars())
                    view.setPadding(bars.left, bars.top, bars.right, bars.bottom)
                }
                insets
            }
        })
        webView.loadUrl(FORM_LAB_URL)
    }

    override fun onStart() {
        super.onStart()
        started = true
        goal?.let { PrivacySession.setTask(PrivacySession.Task(taskId, it, formLab = true)) }
    }

    override fun onStop() {
        started = false
        PrivacySession.endTask(taskId)
        super.onStop()
    }

    override fun onDestroy() {
        port?.close()
        (webView.parent as? FrameLayout)?.removeView(webView)
        webView.destroy()
        super.onDestroy()
    }

    private fun connectTaskPicker(view: WebView, url: String) {
        port?.close()
        val (incoming, outgoing) = view.createWebMessageChannel()
        port = incoming
        incoming.setWebMessageCallback(object : WebMessagePort.WebMessageCallback() {
            override fun onMessage(source: WebMessagePort, message: WebMessage) {
                if (port !== source || view.url != url) return
                val task = message.data ?: return
                if (task != SHIPPING_TASK && task != SAVE_BUTTON_TASK) return
                goal = task
                if (started) PrivacySession.setTask(PrivacySession.Task(taskId, task, formLab = true))
            }
        })
        view.evaluateJavascript(TASK_PICKER_LISTENER) {
            if (port === incoming && view.url == url) {
                view.postWebMessage(WebMessage("treeinspector.formlab", arrayOf(outgoing)), FORM_LAB_ORIGIN)
            } else {
                outgoing.close()
            }
        }
    }

    private fun isFormLab(url: Uri): Boolean =
        url.scheme == "https" && url.host == FORM_LAB_ORIGIN.host && url.port in listOf(-1, 443) &&
            (url.path == "/690D_controlled_form/" || url.path == "/690D_controlled_form/index.html")

    companion object {
        private val FORM_LAB_ORIGIN = Uri.parse("https://rohit-b-v.github.io")
        private const val FORM_LAB_URL = "https://rohit-b-v.github.io/690D_controlled_form/"
        private const val SHIPPING_TASK = "Update my shipping address"
        private const val SAVE_BUTTON_TASK = "Find the Save changes button"
        private const val TASK_PICKER_LISTENER = """
            (() => {
                const supportedTasks = new Map([
                    ["$SHIPPING_TASK".toLowerCase(), "$SHIPPING_TASK"],
                    ["change my shipping address", "$SHIPPING_TASK"],
                    ["$SAVE_BUTTON_TASK".toLowerCase(), "$SAVE_BUTTON_TASK"],
                ]);
                function taskFor(option) {
                    return option && supportedTasks.get(option.text.trim().toLowerCase());
                }
                function connect(event) {
                    if (event.data !== "treeinspector.formlab" || !event.ports[0]) return;
                    window.removeEventListener("message", connect);
                    const select = Array.from(document.querySelectorAll("select")).find(element => {
                        const tasks = Array.from(element.options, taskFor);
                        return tasks.includes("$SHIPPING_TASK") && tasks.includes("$SAVE_BUTTON_TASK");
                    });
                    if (!select) return;

                    const selected = select.options[select.selectedIndex];
                    for (const option of Array.from(select.options)) {
                        if (!taskFor(option)) option.remove();
                    }
                    if (!taskFor(selected)) {
                        const shipping = Array.from(select.options).find(option => taskFor(option) === "$SHIPPING_TASK");
                        shipping.selected = true;
                        select.dispatchEvent(new Event("change", { bubbles: true }));
                    }

                    const channel = event.ports[0];
                    function sendTask() {
                        const task = taskFor(select.options[select.selectedIndex]);
                        if (task) channel.postMessage(task);
                    }
                    select.addEventListener("change", sendTask);
                    sendTask();
                }
                window.addEventListener("message", connect);
            })();
        """
    }
}
