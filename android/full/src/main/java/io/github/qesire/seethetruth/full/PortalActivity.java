package io.github.qesire.seethetruth.full;

import android.app.Activity;
import android.content.Intent;
import android.graphics.Typeface;
import android.net.Uri;
import android.os.Build;
import android.os.Bundle;
import android.view.Gravity;
import android.view.WindowInsets;
import android.webkit.CookieManager;
import android.webkit.ValueCallback;
import android.webkit.WebChromeClient;
import android.webkit.WebResourceRequest;
import android.webkit.WebResourceResponse;
import android.webkit.WebSettings;
import android.webkit.WebView;
import android.webkit.WebViewClient;
import android.widget.LinearLayout;
import android.widget.TextView;
import android.widget.Toast;

import androidx.webkit.WebViewCompat;
import androidx.webkit.WebViewFeature;

import java.io.ByteArrayInputStream;
import java.io.IOException;
import java.io.InputStream;
import java.util.Collections;
import java.util.Locale;

/** A single offline origin keeps the portal, graph handoff and evidence store together. */
public final class PortalActivity extends Activity {
    private static final String HOST = "appassets.androidplatform.net";
    private static final String ORIGIN = "https://" + HOST;
    private static final String[] PATHS = {"/portal/dist/", "/teaching.html", "/learn.html", "/mobile/tools.html"};
    private static final String[] LABELS = {"研究首页", "教学中心", "工作台", "全部工具"};
    private final TextView[] tabs = new TextView[PATHS.length];
    private final DocumentExchange documents = new DocumentExchange(this);
    private WebView web;

    @Override public void onCreate(Bundle state) {
        super.onCreate(state);
        LinearLayout frame = new LinearLayout(this);
        frame.setOrientation(LinearLayout.VERTICAL);
        frame.setBackgroundColor(0xFFFDF9EE);
        if (Build.VERSION.SDK_INT >= 35) {
            frame.setOnApplyWindowInsetsListener((v, insets) -> {
                android.graphics.Insets bars = insets.getInsets(WindowInsets.Type.systemBars()
                    | WindowInsets.Type.displayCutout() | WindowInsets.Type.ime());
                v.setPadding(bars.left, bars.top, bars.right, bars.bottom);
                return insets;
            });
        }
        web = new WebView(this);
        web.setBackgroundColor(0xFFFDF9EE);
        frame.addView(web, new LinearLayout.LayoutParams(-1, 0, 1));
        LinearLayout bottom = new LinearLayout(this);
        bottom.setBackgroundColor(0xFFD3C8AD);
        bottom.setPadding(0, 1, 0, 0);
        for (int i = 0; i < PATHS.length; i++) {
            String path = PATHS[i];
            TextView tab = tabs[i] = new TextView(this);
            tab.setText(LABELS[i]);
            tab.setTextSize(14);
            tab.setGravity(Gravity.CENTER);
            tab.setOnClickListener(v -> {
                if (!path.equals(Uri.parse(web.getUrl() == null ? "" : web.getUrl()).getPath())) {
                    web.loadUrl(ORIGIN + path);
                } else {
                    web.scrollTo(0, 0);
                }
            });
            int height = Math.round(50 * getResources().getDisplayMetrics().density);
            bottom.addView(tab, new LinearLayout.LayoutParams(0, height, 1));
        }
        frame.addView(bottom);
        setContentView(frame);
        WebSettings settings = web.getSettings();
        settings.setJavaScriptEnabled(true);
        settings.setDomStorageEnabled(true);
        settings.setAllowFileAccess(false);
        settings.setAllowContentAccess(false);
        settings.setMixedContentMode(WebSettings.MIXED_CONTENT_NEVER_ALLOW);
        settings.setBuiltInZoomControls(true);
        settings.setDisplayZoomControls(false);
        settings.setSafeBrowsingEnabled(true);
        CookieManager.getInstance().setAcceptThirdPartyCookies(web, false);
        web.setWebViewClient(new Client());
        web.setWebChromeClient(new WebChromeClient() {
            @Override public boolean onShowFileChooser(WebView view, ValueCallback<Uri[]> callback,
                                                       FileChooserParams params) {
                if (view.getUrl() == null || !local(Uri.parse(view.getUrl()))) return false;
                return documents.choose(callback, params.getMode() == FileChooserParams.MODE_OPEN_MULTIPLE);
            }
        });
        if (WebViewFeature.isFeatureSupported(WebViewFeature.WEB_MESSAGE_LISTENER)) {
            WebViewCompat.addWebMessageListener(web, "SeetheTruthFiles", Collections.singleton(ORIGIN),
                (view, message, origin, main, reply) -> {
                    if (main && local(origin)) documents.save(message);
                });
        }
        if (state == null || web.restoreState(state) == null) web.loadUrl(ORIGIN + PATHS[0]);
    }

    static boolean local(Uri uri) {
        return "https".equals(uri.getScheme()) && HOST.equals(uri.getEncodedAuthority());
    }

    private static String mime(String path) {
        switch (path.substring(path.lastIndexOf('.') + 1).toLowerCase(Locale.ROOT)) {
            case "html": return "text/html";
            case "js": return "application/javascript";
            case "css": return "text/css";
            case "json": return "application/json";
            case "txt": return "text/plain";
            case "wasm": return "application/wasm";
            case "zip": return "application/zip";
            case "svg": return "image/svg+xml";
            case "jpg": return "image/jpeg";
            case "png": return "image/png";
            case "webp": return "image/webp";
            case "ttf": return "font/ttf";
            case "woff": return "font/woff";
            case "woff2": return "font/woff2";
            default: return null;
        }
    }

    private final class Client extends WebViewClient {
        @Override public WebResourceResponse shouldInterceptRequest(WebView view, WebResourceRequest request) {
            Uri uri = request.getUrl();
            if (local(uri) && "GET".equals(request.getMethod())) {
                String path = uri.getPath();
                if ("/".equals(path)) path = PATHS[0];
                if (path != null && path.startsWith("/") && !path.contains("..")
                        && !path.contains("\\") && !path.contains("//") && path.indexOf(0) < 0) {
                    if (path.endsWith("/")) path += "index.html";
                    String type = mime(path);
                    if (type != null) {
                        try {
                            InputStream stream = getAssets().open(path.substring(1));
                            String encoding = type.startsWith("text/") || type.equals("application/javascript")
                                || type.equals("application/json") ? "UTF-8" : null;
                            return new WebResourceResponse(type, encoding, 200, "OK",
                                Collections.singletonMap("X-Content-Type-Options", "nosniff"), stream);
                        } catch (IOException missing) { /* Return a local 404 below. */ }
                    }
                }
            }
            return new WebResourceResponse("text/plain", "UTF-8", 404, "Not found",
                Collections.emptyMap(), new ByteArrayInputStream(new byte[0]));
        }

        @Override public boolean shouldOverrideUrlLoading(WebView view, WebResourceRequest request) {
            Uri uri = request.getUrl();
            if (local(uri)) return false;
            if (request.isForMainFrame() && request.hasGesture()
                    && ("https".equals(uri.getScheme()) || "http".equals(uri.getScheme()))) {
                try { startActivity(new Intent(Intent.ACTION_VIEW, uri).addCategory(Intent.CATEGORY_BROWSABLE)); }
                catch (android.content.ActivityNotFoundException e) { note("没有可用的浏览器"); }
            }
            return true;
        }

        @Override public void onPageFinished(WebView view, String url) {
            String path = Uri.parse(url).getPath();
            for (int i = 0; i < PATHS.length; i++) {
                boolean active = path != null && (path.equals(PATHS[i]) || i == 0 && path.startsWith(PATHS[0]));
                tabs[i].setSelected(active);
                tabs[i].setTypeface(Typeface.DEFAULT, active ? Typeface.BOLD : Typeface.NORMAL);
                tabs[i].setTextColor(active ? 0xFF244F77 : 0xFF493F33);
                tabs[i].setBackgroundColor(active ? 0xFFE6EDF1 : 0xFFFDF9EE);
            }
        }
    }

    void note(String message) {
        Toast.makeText(this, message, Toast.LENGTH_SHORT).show();
    }
    @Override protected void onActivityResult(int request, int result, Intent data) {
        super.onActivityResult(request, result, data);
        documents.onResult(request, result == RESULT_OK ? data : null);
    }
    @Override protected void onSaveInstanceState(Bundle out) {
        web.saveState(out);
        super.onSaveInstanceState(out);
    }
    @Override public void onBackPressed() {
        if (web.canGoBack()) web.goBack();
        else super.onBackPressed();
    }
    @Override protected void onDestroy() {
        documents.close();
        web.stopLoading();
        web.destroy();
        super.onDestroy();
    }
}
