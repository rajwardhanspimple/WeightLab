package org.weightlab;

import android.content.Context;
import android.graphics.*;
import android.view.*;
import org.json.*;
import java.util.Locale;

// Render only a bounded window of the current tensor, even for multi-GB files.
final class Matrix extends View {
    interface Selection { void select(int row,int col); }
    final Selection selection;
    private JSONObject state;
    private final Paint paint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final float density;
    private int w,h,left,top;
    private float dx,dy,startX,startY;
    private boolean numbers;

    Matrix(Context context, Selection selection) {
        super(context);
        this.selection = selection;
        density = getResources().getDisplayMetrics().density;
        setClickable(true);
        setFocusable(true);
        paint.setTypeface(Typeface.MONOSPACE);
        paint.setTextAlign(Paint.Align.CENTER);
    }

    void display(JSONObject data) {
        state = data;
        w = data.optInt("w");
        h = data.optInt("h");
        top = data.optInt("top");
        left = data.optInt("left");
        numbers = w <= 5 && h <= 8;
        setContentDescription("Weight grid. Selected row " + data.optInt("row") +
            ", column " + data.optInt("col") + ", value " + data.optString("value"));
        invalidate();
    }

    private int color(double v,double scale) {
        if (!Double.isFinite(v)) return 0xff363343;
        float t = (float)Math.sqrt(Math.abs(v)/scale);
        return Color.valueOf(.10f + (v < 0 ? .49f : .18f)*t, .15f + (v < 0 ? .31f : .79f)*t,
            .23f + (v < 0 ? .76f : .54f)*t).toArgb();
    }

    @Override protected void onDraw(Canvas c) {
        if (state == null || w*h == 0) return;
        dx = getWidth()/(float)w;
        dy = getHeight()/(float)h;
        JSONArray values = state.optJSONArray("grid");
        double scale = 1e-12;
        for (int i=0; i<values.length(); i++) scale = Math.max(scale,Math.abs(values.optDouble(i,0)));
        float gap = Math.min(Math.min(dx,dy)/12, density);
        for (int y=0;y<h;y++) for (int x=0;x<w;x++) {
            double v = values.optDouble(y*w+x);
            float a = x*dx, b = y*dy;
            paint.setStyle(Paint.Style.FILL);
            paint.setColor(color(v,scale));
            c.drawRoundRect(a+gap,b+gap,a+dx-gap,b+dy-gap,2*gap,2*gap,paint);
            if (numbers && Double.isFinite(v)) {
                paint.setTextSize(Math.min(dx/5,dy/2.6f));
                paint.setColor(Math.abs(v)/scale > .28 && v>0 ? 0xff101525 : Color.WHITE);
                c.drawText(String.format(Locale.US,"%.3g",v),a+dx/2,b+dy/2+paint.getTextSize()*.35f,paint);
            }
            if (y+top == state.optInt("row") && x+left == state.optInt("col")) {
                paint.setStyle(Paint.Style.STROKE);
                paint.setStrokeWidth(2*density);
                paint.setColor(Color.WHITE);
                c.drawRoundRect(a+gap,b+gap,a+dx-gap,b+dy-gap,3*gap,3*gap,paint);
            }
        }
    }

    @Override public boolean onTouchEvent(MotionEvent e) {
        if (state == null || w*h == 0 || dx <= 0 || dy <= 0) return false;
        if (e.getActionMasked() == MotionEvent.ACTION_DOWN) {
            startX = e.getX();
            startY = e.getY();
            getParent().requestDisallowInterceptTouchEvent(true);
        } else if (e.getActionMasked() == MotionEvent.ACTION_UP) {
            float x = startX-e.getX(), y = startY-e.getY();
            if (Math.hypot(x,y) < 9*density) {
                performClick();
                selection.select(top+(int)(e.getY()/dy),left+(int)(e.getX()/dx));
            } else {
                selection.select(state.optInt("row")+Math.round(y/dy),state.optInt("col")+Math.round(x/dx));
            }
        }
        return true;
    }

    @Override public boolean performClick() { super.performClick(); return true; }
}
