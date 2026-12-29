package org.weightlab;

import android.app.*;
import android.content.*;
import android.database.Cursor;
import android.graphics.*;
import android.graphics.drawable.GradientDrawable;
import android.net.Uri;
import android.os.Bundle;
import android.provider.OpenableColumns;
import android.text.*;
import android.view.*;
import android.widget.*;
import org.json.*;
import java.io.*;
import java.nio.file.Files;
import java.util.*;
import java.util.concurrent.*;
import static android.view.ViewGroup.LayoutParams.*;

public final class Explore extends Activity {
    private static final int INK=0xfff1f5ff, MUTED=0xffa3b2ca, MINT=0xff69edc1, PANEL=0xff1b2536, BG=0xff0d111b;
    private static final String EXAMPLE = "Qwen2.5-0.5B-excerpt.safetensors";
    private final ExecutorService worker = Executors.newSingleThreadExecutor();
    private Engine engine;
    private File pending;
    private JSONObject state;
    private boolean numbers, busy;
    private TextView title, details, position, value, message;
    private Button tensor, mode, edit, undo, redo, save, restore;
    private Matrix grid;
    private ProgressBar progress;
    private interface Job<T> { T run() throws Exception; }
    private interface Result<T> { void accept(T value) throws Exception; }

    private int dp(int n) { return Math.round(n*getResources().getDisplayMetrics().density); }
    private LinearLayout layout(int orientation) {
        LinearLayout box = new LinearLayout(this);
        box.setOrientation(orientation);
        box.setGravity(Gravity.CENTER_VERTICAL);
        return box;
    }
    private LinearLayout row(LinearLayout parent) {
        LinearLayout row = layout(LinearLayout.HORIZONTAL);
        parent.addView(row,MATCH_PARENT,WRAP_CONTENT);
        return row;
    }
    private TextView text(LinearLayout parent,String s,int size,int color,boolean expand) {
        TextView t = new TextView(this);
        t.setText(s);
        t.setTextSize(size);
        t.setTextColor(color);
        t.setPadding(0,dp(3),0,dp(3));
        if (expand) parent.addView(t,new LinearLayout.LayoutParams(0,WRAP_CONTENT,1));
        else parent.addView(t,MATCH_PARENT,WRAP_CONTENT);
        return t;
    }
    private Button button(LinearLayout parent,String label,boolean primary,boolean expand,Runnable onClick) {
        Button b = new Button(this);
        b.setAllCaps(false);
        b.setText(label);
        b.setTextSize(14);
        b.setTextColor(primary ? BG : INK);
        b.setMinWidth(0);
        b.setMinimumWidth(0);
        b.setSingleLine(true);
        b.setEllipsize(TextUtils.TruncateAt.MIDDLE);
        b.setPadding(dp(10),0,dp(10),0);
        GradientDrawable bg = new GradientDrawable();
        bg.setColor(primary ? MINT : PANEL);
        bg.setCornerRadius(dp(12));
        b.setBackground(new android.graphics.drawable.RippleDrawable(
            android.content.res.ColorStateList.valueOf(0x44ffffff),bg,null));
        LinearLayout.LayoutParams params = new LinearLayout.LayoutParams(expand ? 0 : WRAP_CONTENT,dp(46),expand?1:0);
        params.setMargins(dp(3),dp(4),dp(3),dp(4));
        parent.addView(b,params);
        b.setOnClickListener(v -> { if (!busy) onClick.run(); });
        return b;
    }

    @Override protected void onCreate(Bundle bundle) {
        super.onCreate(bundle);
        ScrollView scroll = new ScrollView(this);
        scroll.setFillViewport(true);
        scroll.setFitsSystemWindows(true);
        LinearLayout page = layout(LinearLayout.VERTICAL);
        page.setGravity(Gravity.TOP);
        page.setPadding(dp(16),dp(8),dp(16),dp(18));
        scroll.addView(page,MATCH_PARENT,WRAP_CONTENT);
        LinearLayout header = row(page);
        ImageView logo = new ImageView(this);
        logo.setImageResource(R.drawable.icon);
        header.addView(logo,dp(30),dp(30));
        text(header,"  WeightLab",22,INK,true).setTypeface(Typeface.DEFAULT_BOLD);
        button(header,"Open file",false,false,() -> confirm(this::choose));
        button(header,"More",false,false,this::more);
        progress = new ProgressBar(this,null,android.R.attr.progressBarStyleHorizontal);
        progress.setIndeterminate(true);
        page.addView(progress,MATCH_PARENT,dp(3));
        title = text(page,"Reading model…",15,MINT,false);
        title.setSingleLine(true);
        title.setEllipsize(TextUtils.TruncateAt.MIDDLE);
        tensor = button(row(page),"Choose tensor",false,true,this::pickTensor);
        LinearLayout controls = row(page);
        details = text(controls,"",14,MUTED,true);
        mode = button(controls,"Numbers",false,false,() -> {
            numbers = !numbers;
            action("view","");
        });
        grid = new Matrix(this,(r,c) -> {if (!busy) select(state.optInt("tensor"),r,c);});
        int size = Math.min(360,Math.max(212, getResources().getConfiguration().screenHeightDp-463));
        page.addView(grid,MATCH_PARENT,dp(size));
        LinearLayout legend = row(page);
        text(legend,"●  Negative",12,0xffb09bff,true);
        text(legend,"Swipe to move",12,MUTED,true).setGravity(Gravity.CENTER);
        text(legend,"Positive  ●",12,MINT,true).setGravity(Gravity.END);
        LinearLayout location = row(page);
        position = text(location,"",14,MUTED,true);
        button(location,"Go to",false,false,this::jump);
        LinearLayout selected = row(page);
        value = text(selected,"—",20,INK,true);
        value.setTypeface(Typeface.MONOSPACE);
        value.setSingleLine(true);
        value.setAutoSizeTextTypeUniformWithConfiguration(11,20,1,android.util.TypedValue.COMPLEX_UNIT_SP);
        edit = button(selected,"Edit value",true,false,this::edit);
        LinearLayout actions = row(page);
        undo = button(actions,"Undo",false,true,() -> action("undo",""));
        redo = button(actions,"Redo",false,true,() -> action("redo",""));
        restore = button(actions,"Restore",false,true,() -> action("restore",""));
        save = button(row(page),"Export copy",true,true,this::export);
        button(row(page),"Advanced Studio  ↗",false,true,this::studio);
        message = text(page,"",13,MUTED,false);
        setContentView(scroll);
        example();
    }

    private <T> void async(Job<T> work, Result<T> finish) {
        if (busy) return;
        busy = true;
        progress.setVisibility(View.VISIBLE);
        worker.execute(() -> {
            try {
                T result = work.run();
                runOnUiThread(() -> {
                    busy = false;
                    progress.setVisibility(View.INVISIBLE);
                    if (!isDestroyed()) try { finish.accept(result); } catch (Exception e) { error(e); }
                });
            } catch (Exception e) { runOnUiThread(() -> error(e)); }
        });
    }
    private void error(Exception e) {
        busy = false;
        progress.setVisibility(View.INVISIBLE);
        if (!isDestroyed()) new AlertDialog.Builder(this).setTitle("WeightLab").setMessage(e.getMessage())
            .setPositiveButton("OK",null).show();
    }
    private void confirm(Runnable action) {
        if (state == null || state.optInt("edits")==0) { action.run(); return; }
        new AlertDialog.Builder(this).setTitle("Discard unsaved edits?")
            .setMessage("Export a copy first to keep your changes.")
            .setNegativeButton("Cancel",null).setPositiveButton("Discard",(d,i) -> action.run()).show();
    }
    @Override public void onBackPressed() {
        if (!busy) confirm(this::finish);
    }
    private File workspace() { return new File(getFilesDir(),"models"); }
    private void example() {
        open(() -> {
            File example = new File(workspace(),EXAMPLE);
            workspace().mkdirs();
            try (InputStream in = getAssets().open("examples/"+EXAMPLE);
                 OutputStream out = new FileOutputStream(example)) { Engine.copy(in,out); }
            return new File[]{example};
        },true);
    }
    private void open(Job<File[]> importFiles,boolean example) {
        async(() -> {
            File[] files = importFiles.run();
            if (files.length == 1 && files[0].getName().endsWith(".moex")) return files;
            Engine next = new Engine(this,files);
            if (engine != null) engine.close();
            engine = next;
            return files;
        },files -> {
            if (files[0].getName().endsWith(".moex")) { launch(files[0]); return; }
            state = null;
            title.setText(example ? "Qwen2.5-0.5B   /   Attention excerpt" : files[0].getName());
            JSONArray warnings = engine.model.getJSONArray("warnings");
            message.setText(warnings.length()>0 ? warnings.join("\n") :
                "Files stay on this device. Export a copy before leaving.");
            select(0,example?24:0,example?34:0);
        });
    }

    private JSONObject request(String op,int index,int r,int c,String input) throws JSONException {
        return new JSONObject().put("op",op).put("tensor",index).put("row",r).put("col",c)
            .put("width",numbers?5:20).put("height",numbers?8:20).put("value",input);
    }
    private void select(int index,int r,int c) {
        async(() -> engine.send(request("view",index,r,c,"")),this::show);
    }
    private void action(String op,String input) {
        if (state == null) return;
        async(() -> engine.send(request(op,state.getInt("tensor"),state.getInt("row"),
            state.getInt("col"),input)),data -> {
                if (op.equals("preview")) {
                    new AlertDialog.Builder(this).setTitle("Check stored value")
                        .setMessage(state.getString("dtype")+" will store "+data.getString("value")+
                            "\nBytes   "+data.getString("hex"))
                        .setPositiveButton("Apply",(d,i) -> action("edit",input))
                        .setNegativeButton("Cancel",null).show();
                } else show(data);
            });
    }
    private void enabled(Button b,boolean yes) { b.setEnabled(yes); b.setAlpha(yes?1f:.42f); }
    private void show(JSONObject data) throws JSONException {
        state = data;
        int i = data.getInt("tensor");
        JSONArray names = engine.model.getJSONArray("names");
        tensor.setText((i+1)+" / "+names.length()+"    "+names.getString(i)+"   ▾");
        details.setText(data.getString("dtype")+"    "+data.getString("shape")+
            (data.optBoolean("raw") ? "    Raw bytes" : ""));
        mode.setText(numbers?"Heatmap":"Numbers");
        grid.display(data);
        position.setText("Row "+data.getInt("row")+"   ·   Column "+data.getInt("col")+
            (data.getString("hex").isEmpty()?"":"   ·   "+data.getString("hex")));
        value.setText(data.getString("value"));
        value.setTextColor(data.getBoolean("changed")?MINT:INK);
        enabled(undo,data.getBoolean("undo"));
        enabled(redo,data.getBoolean("redo"));
        enabled(restore,data.getBoolean("changed"));
        enabled(edit,data.getBoolean("editable"));
        edit.setText(data.getBoolean("editable")?"Edit value":"Read only");
        int count = data.getInt("edits");
        save.setText("Export copy"+(count>0?"   ·   "+count+(count==1?" edit":" edits"):""));
    }

    private void pickTensor() {
        if (engine == null) return;
        JSONArray names = engine.model.optJSONArray("names");
        List<String> rows = new ArrayList<>();
        for (int i=0;i<names.length();i++) rows.add((i+1)+"   "+names.optString(i));
        ArrayAdapter<String> adapter = new ArrayAdapter<>(this,android.R.layout.simple_list_item_1,rows);
        LinearLayout box = layout(LinearLayout.VERTICAL);
        EditText filter = new EditText(this);
        filter.setHint("Search tensors");
        box.addView(filter,MATCH_PARENT,WRAP_CONTENT);
        ListView list = new ListView(this);
        list.setAdapter(adapter);
        box.addView(list,MATCH_PARENT,dp(360));
        AlertDialog dialog = new AlertDialog.Builder(this).setView(box).setNegativeButton("Close",null).show();
        filter.addTextChangedListener(new TextWatcher() {
            public void beforeTextChanged(CharSequence s,int a,int b,int c) {}
            public void afterTextChanged(Editable e) {}
            public void onTextChanged(CharSequence s,int a,int b,int c) {
                String q = s.toString().toLowerCase(Locale.ROOT);
                List<String> matches = new ArrayList<>();
                for (int i=0;i<names.length();i++) if (names.optString(i).toLowerCase(Locale.ROOT).contains(q))
                    matches.add((i+1)+"   "+names.optString(i));
                adapter.clear();
                adapter.addAll(matches);
            }
        });
        list.setOnItemClickListener((p,v,i,id) -> {
            dialog.dismiss();
            select(Integer.parseInt(adapter.getItem(i).split(" ",2)[0])-1,0,0);
        });
    }
    private void edit() {
        EditText field = new EditText(this);
        field.setSingleLine();
        field.setText(state.optString("value"));
        field.selectAll();
        new AlertDialog.Builder(this).setTitle("Edit "+state.optString("dtype")+" value").setView(field)
            .setNegativeButton("Cancel",null).setPositiveButton("Check value",(d,i) ->
                action("preview",field.getText().toString())).show();
    }
    private void jump() {
        if (state == null) return;
        LinearLayout box = layout(LinearLayout.VERTICAL);
        EditText r = new EditText(this), c = new EditText(this);
        for (EditText field : new EditText[]{r,c}) {
            field.setInputType(InputType.TYPE_CLASS_NUMBER);
            box.addView(field,MATCH_PARENT,WRAP_CONTENT);
        }
        r.setHint("Row 0–"+(state.optLong("rows")-1));
        c.setHint("Column 0–"+(state.optLong("cols")-1));
        new AlertDialog.Builder(this).setTitle("Go to weight").setView(box)
            .setNegativeButton("Cancel",null).setPositiveButton("Go",(d,i) -> {
                try { select(state.optInt("tensor"),Integer.parseInt(r.getText().toString()),
                    Integer.parseInt(c.getText().toString())); }
                catch (NumberFormatException e) { toast("Enter both coordinates."); }
            }).show();
    }

    private void choose() {
        Intent intent = new Intent(Intent.ACTION_OPEN_DOCUMENT).setType("*/*")
            .addCategory(Intent.CATEGORY_OPENABLE).putExtra(Intent.EXTRA_ALLOW_MULTIPLE,true);
        startActivityForResult(intent,1);
    }
    private File[] importFiles(Intent data) throws Exception {
        List<Uri> selected = new ArrayList<>();
        if (data.getClipData()!=null) {
            ClipData items = data.getClipData();
            for (int i=0;i<items.getItemCount();i++) selected.add(items.getItemAt(i).getUri());
        } else selected.add(data.getData());
        File dir = Files.createTempDirectory(workspace().toPath(),"import-").toFile();
        List<File> copies = new ArrayList<>();
        try {
            for (Uri uri : selected) {
                if (uri==null || !"content".equals(uri.getScheme())) throw new IOException("Choose a document.");
                String name;
                try (Cursor cursor = getContentResolver().query(uri,
                    new String[]{OpenableColumns.DISPLAY_NAME},null,null,null)) {
                    if (cursor==null || !cursor.moveToFirst()) throw new IOException("No document name");
                    name = cursor.getString(0);
                }
                if (name==null || name.contains("/") || name.contains("\\") || name.startsWith("."))
                    throw new IOException("Invalid document name.");
                File copy = new File(dir,name);
                if (!copy.createNewFile()) throw new IOException("Duplicate filename: "+name);
                copies.add(copy);
                try (InputStream in = getContentResolver().openInputStream(uri);
                     OutputStream out = new FileOutputStream(copy)) {
                    if (in==null) throw new IOException("Cannot open "+name);
                    Engine.copy(in,out);
                }
            }
            return copies.toArray(new File[0]);
        } catch (Exception e) {
            for (File copy : copies) copy.delete();
            dir.delete();
            throw e;
        }
    }

    private void export() {
        if (engine == null) return;
        if (engine.files.length == 1) { stage(engine.files[0]); return; }
        String[] labels = new String[engine.files.length];
        for (int i=0;i<labels.length;i++) labels[i] = engine.files[i].getName();
        new AlertDialog.Builder(this).setTitle("Export one part at a time").setItems(labels,(d,i) ->
            stage(engine.files[i])).show();
    }
    private void stage(File file) {
        async(() -> engine.stage(getCacheDir(),file), copy -> saveAs(copy,"edited-"+file.getName()));
    }
    private void saveAs(File copy,String name) {
        pending = copy;
        startActivityForResult(new Intent(Intent.ACTION_CREATE_DOCUMENT).setType("application/octet-stream")
            .addCategory(Intent.CATEGORY_OPENABLE).putExtra(Intent.EXTRA_TITLE,name),2);
    }
    @Override protected void onActivityResult(int code,int result,Intent data) {
        super.onActivityResult(code,result,data);
        if (code==1 && result==RESULT_OK && data!=null) open(() -> importFiles(data),false);
        if (code==2 && pending!=null) {
            File copy = pending;
            pending = null;
            if (result!=RESULT_OK || data==null || data.getData()==null) { cleanup(copy); return; }
            async(() -> {
                try (FileInputStream in = new FileInputStream(copy);
                     OutputStream out = getContentResolver().openOutputStream(data.getData(),"wt")) {
                    if (out==null) throw new IOException("Cannot write the new document.");
                    Engine.copy(in,out);
                } finally { cleanup(copy); }
                return "Copy saved";
            },this::toast);
        }
    }
    private void cleanup(File file) { if (file.getParentFile().equals(getCacheDir())) file.delete(); }
    private void toast(String msg) { Toast.makeText(this,msg,Toast.LENGTH_LONG).show(); }
    private void studio() {
        File path = null;
        if (engine != null) {
            for (File f : engine.files) {
                if (f.getName().endsWith(".index.json")) path=f;
                if (path==null && f.getName().matches("(?i).+\\.(gguf|safetensors)")) path=f;
            }
        }
        File selected = path;
        String note = path==null ? "Studio opens SafeTensors, GGUF and MOEX. Use the touch editor for ONNX and NumPy." :
            "Studio opens the original working copy. Export and reopen first to inspect your edits there.";
        new AlertDialog.Builder(this).setTitle("Open native Studio?").setMessage(note+
            "\n\nRotate to landscape. Use More → Workspace to save Studio outputs to your device.")
            .setPositiveButton("Open Studio",(d,i) -> launch(selected)).setNegativeButton("Cancel",null).show();
    }
    private void launch(File path) {
        Intent intent = new Intent(this,org.qtproject.qt.android.bindings.QtActivity.class);
        if (path!=null) intent.putExtra("checkpoint",path.getAbsolutePath());
        startActivity(intent);
    }
    private void more() {
        new AlertDialog.Builder(this).setItems(new String[]{"Qwen example","Workspace","About & licenses"},
            (d,i) -> {
                if (i==0) confirm(this::example);
                if (i==1) browse(workspace());
                if (i==2) new AlertDialog.Builder(this).setTitle("WeightLab   0.1.0 Android 1")
                    .setMessage("On-device weight inspection. The Qwen example contains 12,288 real BF16 weights from Qwen2.5-0.5B, copyright Alibaba Cloud. Apache 2.0.\n\nNative Studio uses Qt 6.8.3 under LGPLv3. The touch editor runs shared codecs with QuickJS (MIT). Sources and build instructions at github.com/rajwardhanspimple/WeightLab. Full notices are in the APK assets.")
                    .setPositiveButton("OK",null).show();
            }).show();
    }
    private void browse(File dir) {
        File[] files = dir.listFiles();
        if (files==null) return;
        Arrays.sort(files);
        String[] names = new String[files.length];
        for (int i=0;i<files.length;i++) names[i]=files[i].getName()+(files[i].isDirectory()?" /":"");
        new AlertDialog.Builder(this).setTitle("Workspace · "+dir.getName()).setItems(names,(d,i) -> {
            File file = files[i];
            if (file.isDirectory()) { browse(file); return; }
            new AlertDialog.Builder(this).setTitle(file.getName()).setItems(
                new String[]{"Open","Save to device","Delete private copy"},(dialog,n) -> {
                    if (n==0) confirm(() -> open(() -> new File[]{file},false));
                    if (n==1) saveAs(file,file.getName());
                    if (n==2) {
                        if (engine!=null && Arrays.asList(engine.files).contains(file)) {
                            toast("Open a different model before removing this file."); return;
                        }
                        new AlertDialog.Builder(this).setTitle("Delete this private copy?")
                            .setNegativeButton("Cancel",null).setPositiveButton("Delete",(p,k) -> {
                                if (!file.delete()) toast("Could not remove the copy.");
                                browse(dir);
                            }).show();
                    }
                }).show();
        }).setNegativeButton("Close",null).show();
    }
    @Override protected void onDestroy() {
        worker.execute(() -> { if (engine!=null) engine.close(); });
        worker.shutdown();
        super.onDestroy();
    }
}
