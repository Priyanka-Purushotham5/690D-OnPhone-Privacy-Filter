package edu.umass.privacyfilter

import android.content.ContentProvider
import android.content.ContentValues
import android.database.Cursor
import android.net.Uri
import android.os.Bundle

/** A same-signature Android agent can submit goals and request the latest filtered screen. */
class PrivacyAgentProvider : ContentProvider() {
    override fun onCreate(): Boolean = true

    override fun call(method: String, arg: String?, extras: Bundle?): Bundle {
        val app = requireNotNull(context)
        app.enforceCallingOrSelfPermission("${app.packageName}.permission.PRIVACY_AGENT", "Privacy agent access")
        val taskId = requireNotNull(arg) { "Pass the task ID as arg" }
        return when (method) {
            "setTask" -> {
                val goal = requireNotNull(extras?.getString("goal")) { "Pass the goal in extras" }
                PrivacySession.setTask(PrivacySession.Task(taskId, goal.trim()))
                Bundle()
            }
            "getFilteredScreen" -> {
                val screen = PrivacySession.filteredScreen(taskId)
                Bundle().apply {
                    putString("status", if (screen == null) "pending" else "ready")
                    if (screen != null) putString("screen", screen.toJson())
                }
            }
            "endTask" -> {
                PrivacySession.endTask(taskId)
                Bundle()
            }
            else -> throw IllegalArgumentException("Unknown privacy agent method")
        }
    }

    override fun getType(uri: Uri): String? = null

    override fun query(
        uri: Uri, projection: Array<out String>?, selection: String?,
        selectionArgs: Array<out String>?, sortOrder: String?
    ): Cursor? = throw UnsupportedOperationException("Use ContentResolver.call")

    override fun insert(uri: Uri, values: ContentValues?): Uri? =
        throw UnsupportedOperationException("Use ContentResolver.call")

    override fun update(uri: Uri, values: ContentValues?, selection: String?, selectionArgs: Array<out String>?): Int =
        throw UnsupportedOperationException("Use ContentResolver.call")

    override fun delete(uri: Uri, selection: String?, selectionArgs: Array<out String>?): Int =
        throw UnsupportedOperationException("Use ContentResolver.call")
}
