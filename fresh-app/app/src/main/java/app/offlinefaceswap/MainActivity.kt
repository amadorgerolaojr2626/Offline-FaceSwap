package app.offlinefaceswap

import android.content.Intent
import android.graphics.Color
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.net.Uri
import android.os.Bundle
import android.view.Gravity
import android.view.View
import android.view.ViewGroup
import android.widget.Button
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import androidx.activity.ComponentActivity
import androidx.activity.result.contract.ActivityResultContracts

class MainActivity : ComponentActivity() {
    private var sourceFace: Uri? = null
    private var targetVideo: Uri? = null
    private lateinit var sourceState: TextView
    private lateinit var videoState: TextView
    private lateinit var status: TextView
    private lateinit var startButton: Button

    private val pickSource = registerForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
        if (uri != null) {
            persist(uri)
            sourceFace = uri
            sourceState.text = "PHOTO SELECTED"
            sourceState.setTextColor(Color.rgb(105, 220, 170))
            updateState()
        }
    }

    private val pickVideo = registerForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
        if (uri != null) {
            persist(uri)
            targetVideo = uri
            videoState.text = "VIDEO SELECTED"
            videoState.setTextColor(Color.rgb(105, 220, 170))
            updateState()
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        window.statusBarColor = Color.rgb(12, 16, 27)
        window.navigationBarColor = Color.rgb(12, 16, 27)
        window.decorView.systemUiVisibility = 0
        buildScreen()
    }

    private fun persist(uri: Uri) {
        try { contentResolver.takePersistableUriPermission(uri, Intent.FLAG_GRANT_READ_URI_PERMISSION) }
        catch (_: SecurityException) { }
    }

    private fun buildScreen() {
        val background = Color.rgb(12, 16, 27)
        val page = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(20), dp(18), dp(20), dp(28))
            setBackgroundColor(background)
        }

        val top = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }
        val brand = TextView(this).apply {
            text = "◈  FACESWAP STUDIO"
            textSize = 17f
            setTextColor(Color.WHITE)
            typeface = Typeface.create("sans-serif-medium", Typeface.BOLD)
            letterSpacing = .04f
        }
        top.addView(brand, LinearLayout.LayoutParams(0, dp(44), 1f))
        top.addView(pill("OFFLINE", Color.rgb(25, 74, 68), Color.rgb(117, 235, 190)))
        page.addView(top)

        val hero = card(Color.rgb(24, 31, 49), 22).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(20), dp(22), dp(20), dp(22))
        }
        hero.addView(label("IMAGE  •  VIDEO  •  ON-DEVICE", 11f, Color.rgb(139, 160, 198), true))
        hero.addView(space(10))
        hero.addView(label("Your face.\nYour creative studio.", 29f, Color.WHITE, true))
        hero.addView(space(10))
        hero.addView(label("Prepare your source photo and target clip. Your media stays on this device.", 14f, Color.rgb(185, 195, 216), false))
        page.addView(hero, marginBottom(18))

        page.addView(sectionTitle("CREATE A FACE SWAP", "Choose the two files to get started."), marginBottom(12))

        val sourceCard = fileCard("01", "SOURCE FACE", "Choose a clear face photo", "CHOOSE PHOTO") {
            pickSource.launch(arrayOf("image/*"))
        }
        sourceState = sourceCard.second
        page.addView(sourceCard.first, marginBottom(12))

        val videoCard = fileCard("02", "TARGET VIDEO", "Choose the video to edit", "CHOOSE VIDEO") {
            pickVideo.launch(arrayOf("video/*"))
        }
        videoState = videoCard.second
        page.addView(videoCard.first, marginBottom(18))

        val statusCard = card(Color.rgb(22, 29, 44), 16).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(16), dp(15), dp(16), dp(15))
        }
        statusCard.addView(label("ENGINE STATUS", 11f, Color.rgb(143, 160, 190), true))
        status = label("Face-swap engine integration is in progress.", 14f, Color.WHITE, false)
        statusCard.addView(status, marginTop(7))
        page.addView(statusCard, marginBottom(14))

        startButton = Button(this).apply {
            text = "ENGINE NOT READY"
            isAllCaps = false
            textSize = 15f
            typeface = Typeface.create("sans-serif-medium", Typeface.BOLD)
            setTextColor(Color.rgb(160, 170, 190))
            background = rounded(Color.rgb(43, 51, 68), 14)
            isEnabled = false
            minHeight = dp(54)
        }
        page.addView(startButton, marginBottom(18))

        val privacy = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER
        }
        privacy.addView(label("▣  PRIVATE BY DESIGN", 11f, Color.rgb(112, 202, 171), true))
        privacy.addView(label("   •   No cloud upload", 11f, Color.rgb(140, 151, 174), false))
        page.addView(privacy)

        val scroll = ScrollView(this).apply {
            isFillViewport = true
            setBackgroundColor(background)
            addView(page, ViewGroup.LayoutParams(-1, -2))
        }
        setContentView(scroll)
    }

    private fun fileCard(number: String, heading: String, description: String, action: String, onPick: () -> Unit): Pair<LinearLayout, TextView> {
        val box = card(Color.rgb(24, 31, 47), 18).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(16), dp(16), dp(16), dp(15))
        }
        val top = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL; gravity = Gravity.CENTER_VERTICAL }
        top.addView(label(number, 13f, Color.rgb(116, 155, 235), true), LinearLayout.LayoutParams(dp(34), dp(30)))
        top.addView(label(heading, 12f, Color.rgb(176, 190, 218), true))
        box.addView(top)
        box.addView(space(7))
        box.addView(label(description, 17f, Color.WHITE, true))
        box.addView(space(10))
        val state = label("NOT SELECTED", 11f, Color.rgb(145, 158, 184), true)
        box.addView(state)
        box.addView(space(12))
        val button = Button(this).apply {
            text = action
            isAllCaps = false
            textSize = 13f
            typeface = Typeface.create("sans-serif-medium", Typeface.BOLD)
            setTextColor(Color.WHITE)
            background = rounded(Color.rgb(48, 83, 145), 12)
            minHeight = dp(46)
            setOnClickListener { onPick() }
        }
        box.addView(button, LinearLayout.LayoutParams(-1, dp(48)))
        return Pair(box, state)
    }

    private fun sectionTitle(title: String, subtitle: String): LinearLayout {
        return LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            addView(label(title, 13f, Color.WHITE, true))
            addView(space(4))
            addView(label(subtitle, 13f, Color.rgb(143, 156, 181), false))
        }
    }

    private fun card(color: Int, radius: Int) = LinearLayout(this).apply {
        background = rounded(color, radius)
        clipToOutline = true
    }

    private fun label(textValue: String, size: Float, color: Int, bold: Boolean) = TextView(this).apply {
        text = textValue
        textSize = size
        setTextColor(color)
        typeface = Typeface.create("sans-serif", if (bold) Typeface.BOLD else Typeface.NORMAL)
        includeFontPadding = true
    }

    private fun pill(textValue: String, bg: Int, fg: Int) = TextView(this).apply {
        text = textValue
        textSize = 10f
        letterSpacing = .08f
        typeface = Typeface.DEFAULT_BOLD
        setTextColor(fg)
        gravity = Gravity.CENTER
        setPadding(dp(12), dp(7), dp(12), dp(7))
        background = rounded(bg, 30)
    }

    private fun rounded(color: Int, radius: Int) = GradientDrawable().apply {
        setColor(color)
        cornerRadius = dp(radius).toFloat()
    }

    private fun space(height: Int): View = View(this).apply { layoutParams = LinearLayout.LayoutParams(1, dp(height)) }
    private fun marginBottom(value: Int) = LinearLayout.LayoutParams(-1, -2).apply { bottomMargin = dp(value) }
    private fun marginTop(value: Int) = LinearLayout.LayoutParams(-1, -2).apply { topMargin = dp(value) }
    private fun dp(value: Int) = (value * resources.displayMetrics.density + .5f).toInt()

    private fun updateState() {
        val sourceReady = sourceFace != null
        val videoReady = targetVideo != null
        status.text = when {
            sourceReady && videoReady -> "Both files are selected. The processing engine is still being connected; no output can be generated yet."
            sourceReady -> "Source photo selected. Now choose your target video."
            videoReady -> "Target video selected. Now choose your source face photo."
            else -> "Face-swap engine integration is in progress."
        }
    }
}
