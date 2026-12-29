package org.weightlab;

import android.content.Context;
import java.io.*;
import java.nio.charset.StandardCharsets;
import java.util.*;
import org.json.*;

// One runtime per open model, always used on the same worker thread.
final class Engine implements Closeable {
    static { System.loadLibrary("weightlab"); }
    private native long create(byte[] bundle) throws IOException;
    private native byte[] run(long handle, byte[] request) throws IOException;
    private native void destroy(long handle);

    final File[] files;
    final JSONObject model;
    private final RandomAccessFile[] inputs;
    private long handle;
    private byte[] output;

    Engine(Context context, File[] files) throws Exception {
        this.files = files;
        inputs = new RandomAccessFile[files.length];
        try (InputStream stream = context.getAssets().open("codec.js")) {
            ByteArrayOutputStream bundle = new ByteArrayOutputStream();
            copy(stream, bundle);
            bundle.write(0);
            handle = create(bundle.toByteArray());
            if (handle == 0) throw new IOException("Unable to start the model reader.");
            JSONArray parts = new JSONArray();
            for (int i = 0; i < files.length; i++) {
                inputs[i] = new RandomAccessFile(files[i], "r");
                parts.put(new JSONObject().put("name", files[i].getName()).put("size", inputs[i].length()));
            }
            model = send(new JSONObject().put("op","open").put("files",parts));
        } catch (Exception e) {
            close();
            throw e;
        }
    }

    static void copy(InputStream in, OutputStream out) throws IOException {
        byte[] buffer = new byte[131072];
        int n;
        while ((n = in.read(buffer)) >= 0) out.write(buffer, 0, n);
    }

    private byte[] read(int i, long offset, int length) throws IOException {
        RandomAccessFile file = inputs[i];
        if (offset > file.length() - length) throw new EOFException();
        byte[] bytes = new byte[length];
        file.seek(offset);
        file.readFully(bytes);
        return bytes;
    }

    JSONObject send(JSONObject request) throws Exception {
        byte[] data = run(handle, request.toString().getBytes(StandardCharsets.UTF_8));
        if (data == null) throw new IOException("The model reader ran out of memory.");
        return new JSONObject(new String(data, StandardCharsets.UTF_8));
    }

    // Stage the copy privately. For streamed formats only the selected words
    // are replaced, after checking the original bytes and the saved bytes.
    File stage(File directory, File selected) throws Exception {
        JSONObject reply = send(new JSONObject().put("op","export"));
        File result = File.createTempFile("verified-", ".copy", directory);
        try {
            if (reply.optBoolean("encoded")) {
                try (FileOutputStream out = new FileOutputStream(result)) { out.write(output); }
                return result;
            }
            try (InputStream in = new FileInputStream(selected);
                 OutputStream out = new FileOutputStream(result)) { copy(in, out); }
            if (selected.length() != result.length()) throw new IOException("Incomplete copy");
            JSONArray patches = reply.getJSONArray("patches");
            try (RandomAccessFile out = new RandomAccessFile(result, "rw")) {
                for (int i=0; i<patches.length(); i++) {
                    JSONObject patch = patches.getJSONObject(i);
                    if (!selected.getName().equals(patch.optString("name"))) continue;
                    long offset = patch.getLong("offset");
                    byte[] original = bytes(patch.getJSONArray("original"));
                    byte[] replacement = bytes(patch.getJSONArray("bytes"));
                    byte[] check = new byte[original.length];
                    out.seek(offset);
                    out.readFully(check);
                    if (!Arrays.equals(check,original)) throw new IOException("Source changed since opening.");
                    out.seek(offset);
                    out.write(replacement);
                    out.seek(offset);
                    out.readFully(check);
                    if (!Arrays.equals(check,replacement)) throw new IOException("Saved value did not match.");
                }
                out.getFD().sync();
            }
            return result;
        } catch (Exception e) {
            result.delete();
            throw e;
        } finally {
            output = null;
        }
    }

    private static byte[] bytes(JSONArray array) throws JSONException {
        byte[] result = new byte[array.length()];
        for (int i=0; i<result.length; i++) result[i] = (byte)array.getInt(i);
        return result;
    }

    public void close() {
        if (handle != 0) destroy(handle);
        handle = 0;
        for (RandomAccessFile input : inputs) {
            if (input != null) try { input.close(); } catch (IOException ignored) {}
        }
    }
}
