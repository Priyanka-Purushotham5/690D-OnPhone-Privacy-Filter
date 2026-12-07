package edu.umass.privacyfilter

import java.util.concurrent.CopyOnWriteArraySet
import org.json.JSONArray
import org.json.JSONObject

/** Shared by the task source, accessibility service, and agent-facing provider. */
internal object PrivacySession {
    data class Task(val id: String, val goal: String, val formLab: Boolean = false)

    data class Item(
        val index: Int,
        val role: String,
        val text: String,
        val hidden: Boolean,
        val bounds: List<Int>,
        val clickable: Boolean,
        val editable: Boolean
    ) {
        fun toJson(): JSONObject = JSONObject()
            .put("idx", index)
            .put("role", role)
            .put("text", text)
            .put("hidden", hidden)
            .put("bounds", JSONArray(bounds))
            .put("clickable", clickable)
            .put("editable", editable)
    }

    data class Snapshot(val task: Task, val screenId: Long, val appPackage: String, val items: List<Item>) {
        fun toJson(): String = JSONObject()
            .put("task_id", task.id)
            .put("screen_id", screenId)
            .put("task", task.goal)
            .put("package", appPackage)
            .put("items", JSONArray(items.map { it.toJson() }))
            .toString()
    }

    private val taskListeners = CopyOnWriteArraySet<() -> Unit>()
    @Volatile var activeTask: Task? = null
        private set
    private var latest: Snapshot? = null

    @Synchronized
    fun setTask(task: Task) {
        require(task.id.isNotBlank() && task.id.length <= 200)
        require(task.goal.isNotBlank() && task.goal.length <= 200)
        if (task == activeTask) return
        activeTask = task
        latest = null
        taskListeners.forEach { it() }
    }

    @Synchronized
    fun endTask(taskId: String) {
        if (activeTask?.id != taskId) return
        activeTask = null
        latest = null
        taskListeners.forEach { it() }
    }

    @Synchronized
    fun invalidateScreen() {
        latest = null
    }

    @Synchronized
    fun publish(snapshot: Snapshot): Boolean {
        if (snapshot.task !== activeTask) return false
        latest = snapshot
        return true
    }

    @Synchronized
    fun filteredScreen(taskId: String): Snapshot? =
        latest?.takeIf { it.task.id == taskId }

    fun addTaskListener(listener: () -> Unit) {
        taskListeners.add(listener)
    }

    fun removeTaskListener(listener: () -> Unit) {
        taskListeners.remove(listener)
    }
}
