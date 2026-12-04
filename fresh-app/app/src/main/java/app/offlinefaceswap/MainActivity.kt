package app.offlinefaceswap

import android.app.Activity
import android.content.Intent
import android.net.Uri
import android.os.Bundle
import android.view.Gravity
import android.view.ViewGroup
import android.widget.Button
import android.widget.LinearLayout
import android.widget.TextView
import androidx.activity.ComponentActivity
import androidx.activity.result.contract.ActivityResultContracts

class MainActivity : ComponentActivity() {
    private var sourceFace: Uri? = null
    private var targetVideo: Uri? = null
    private lateinit var status: TextView
    private lateinit var sourceLabel: TextView
    private lateinit var videoLabel: TextView
    private lateinit var swapButton: Button

    private val pickSource = registerForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
        if (uri != null) {
            contentResolver.takePersistableUriPermission(uri, Intent.FLAG_GRANT_READ_URI_PERMISSION)
            sourceFace = uri
            sourceLabel.text = "Source face: selected"
            updateReadyState()
        }
    }

    private val pickVideo = registerForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
        if (uri != null) {
            contentResolver.takePersistableUriPermission(uri, Intent.FLAG_GRANT_READ_URI_PERMISSION)
            targetVideo = uri
            videoLabel.text = "Target video: selected"
            updateReadyState()
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        buildScreen()
    }

    private fun buildScreen() {
        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            gravity = Gravity.CENTER_HORIZONTAL
            setPadding(28, 48, 28, 28)
            layoutParams = ViewGroup.LayoutParams(-1, -1)
        }

        val heading = TextView(this).apply {
            text = "OFFLINE\nFACE SWAP"
            textSize = 30f
            gravity = Gravity.CENTER
        }
        root.addView(heading, match(-1, -2))

        val subtitle = TextView(this).apply {
            text = "Private, on-device video processing"
            textSize = 16f
            gravity = Gravity.CENTER
            setPadding(0, 12, 0, 36)
        }
        root.addView(subtitle, match(-1, -2))

        sourceLabel = TextView(this).apply { text = "Source face: not selected"; textSize = 16f }
        root.addView(sourceLabel, match(-1, -2))
        root.addView(Button(this).apply {
            text = "Choose source face"
            setOnClickListener { pickSource.launch(arrayOf("image/*")) }
        }, match(-1, -2))

        videoLabel = TextView(this).apply {
            text = "Target video: not selected"
            textSize = 16f
            setPadding(0, 28, 0, 0)
        }
        root.addView(videoLabel, match(-1, -2))
        root.addView(Button(this).apply {
            text = "Choose target video"
            setOnClickListener { pickVideo.launch(arrayOf("video/*")) }
        }, match(-1, -2))

        status = TextView(this).apply {
            text = "Select both files to prepare a local project."
            textSize = 14f
            setPadding(0, 32, 0, 20)
        }
        root.addView(status, match(-1, -2))

        swapButton = Button(this).apply {
            text = "Face swap engine not installed"
            isEnabled = false
        }
        root.addView(swapButton, match(-1, -2))

        val privacy = TextView(this).apply {
            text = "Your media stays on this device. No cloud upload."
            textSize = 12f
            gravity = Gravity.CENTER
            setPadding(0, 36, 0, 0)
        }
        root.addView(privacy, match(-1, -2))
        setContentView(root)
    }

    private fun updateReadyState() {
        val ready = sourceFace != null && targetVideo != null
        status.text = if (ready) {
            "Files selected. The on-device swap engine is not yet connected; no output will be claimed or created."
        } else {
            "Select both files to prepare a local project."
        }
    }

    private fun match(width: Int, height: Int) =
        LinearLayout.LayoutParams(width, height).apply { bottomMargin = 12 }
}
