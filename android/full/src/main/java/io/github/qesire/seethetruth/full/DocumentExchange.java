package io.github.qesire.seethetruth.full;

import android.content.ClipData;
import android.content.Intent;
import android.net.Uri;
import android.util.Base64;
import android.webkit.ValueCallback;
import androidx.webkit.WebMessageCompat;
import org.json.JSONException;
import org.json.JSONObject;
import java.io.IOException;
import java.io.OutputStream;
import java.util.ArrayList;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

/** Reads and writes only documents selected in the Android system picker. */
final class DocumentExchange {
    private static final int OPEN = 10, SAVE = 11, MAX_SIZE = 32 * 1024 * 1024;
    private final PortalActivity activity;
    private final ExecutorService io = Executors.newSingleThreadExecutor();
    private ValueCallback<Uri[]> pending;
    private String base64;

    DocumentExchange(PortalActivity activity) { this.activity = activity; }

    boolean choose(ValueCallback<Uri[]> callback, boolean multiple) {
        if (pending != null) pending.onReceiveValue(null);
        pending = callback;
        Intent intent = new Intent(Intent.ACTION_OPEN_DOCUMENT).addCategory(Intent.CATEGORY_OPENABLE)
            .setType("*/*").putExtra(Intent.EXTRA_ALLOW_MULTIPLE, multiple);
        try { activity.startActivityForResult(intent, OPEN); }
        catch (android.content.ActivityNotFoundException e) {
            pending = null;
            callback.onReceiveValue(null);
            activity.note("没有可用的文件选择器");
        }
        return true;
    }

    void save(WebMessageCompat message) {
        if (message.getType() != WebMessageCompat.TYPE_STRING || base64 != null) return;
        try {
            String data = message.getData();
            if (data == null || data.length() > MAX_SIZE * 4 / 3 + 4096) throw new IllegalArgumentException();
            JSONObject payload = new JSONObject(data);
            String name = payload.getString("name");
            if (name.length() > 240 || name.matches("(?s).*[\\\\/\\p{Cntrl}].*")) throw new IllegalArgumentException();
            String type;
            if (name.endsWith(".json")) type = "application/json";
            else if (name.endsWith(".py")) type = "text/x-python";
            else if (name.endsWith(".png")) type = "image/png";
            else throw new IllegalArgumentException();
            base64 = payload.getString("bytes");
            Intent intent = new Intent(Intent.ACTION_CREATE_DOCUMENT).addCategory(Intent.CATEGORY_OPENABLE)
                .setType(type).putExtra(Intent.EXTRA_TITLE, name);
            activity.startActivityForResult(intent, SAVE);
        } catch (JSONException | IllegalArgumentException | android.content.ActivityNotFoundException e) {
            base64 = null;
            activity.note("无法创建文件，请检查文件名和大小");
        }
    }

    private static boolean document(Uri uri) {
        return uri != null && "content".equals(uri.getScheme());
    }

    void onResult(int request, Intent data) {
        if (request == OPEN && pending != null) {
            ArrayList<Uri> files = new ArrayList<>();
            ClipData clip = data == null ? null : data.getClipData();
            if (clip != null) {
                for (int i = 0; i < clip.getItemCount(); i++) {
                    Uri uri = clip.getItemAt(i).getUri();
                    if (document(uri)) files.add(uri);
                }
            } else if (data != null && document(data.getData())) files.add(data.getData());
            ValueCallback<Uri[]> callback = pending;
            pending = null;
            callback.onReceiveValue(files.isEmpty() ? null : files.toArray(new Uri[0]));
        }
        if (request == SAVE && base64 != null) {
            String content = base64;
            base64 = null;
            if (data == null || !document(data.getData())) return;
            Uri target = data.getData();
            io.execute(() -> {
                try (OutputStream out = activity.getContentResolver().openOutputStream(target, "wt")) {
                    if (out == null) throw new IOException();
                    out.write(Base64.decode(content, Base64.DEFAULT));
                } catch (IOException | SecurityException | IllegalArgumentException e) {
                    activity.runOnUiThread(() -> activity.note("写入失败，请重新选择保存位置"));
                    return;
                }
                activity.runOnUiThread(() -> activity.note("文件已保存"));
            });
        }
    }

    void close() {
        if (pending != null) pending.onReceiveValue(null);
        base64 = null;
        io.shutdown();
    }
}
