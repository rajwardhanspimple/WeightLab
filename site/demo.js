// "sample" contains three 16×16 patches from the shipped VisionPatch fixture.
// Keep demo edits in memory, separate from the real file editor.
const canvas = document.querySelector('canvas');
const context = canvas.getContext('2d');
const output = document.querySelector('#value');
const position = document.querySelector('#position');
const initial = 8 * 16 + 8;
const flipped = new Set();
let selected = initial;
let hover = -1;

const X = 16,
  Y = 8,
  topY = 20;
function diamond(x, y, width, height, color, outline) {
  const c = context;
  c.beginPath();
  c.moveTo(x, y - height);
  c.lineTo(x + width, y);
  c.lineTo(x, y + height);
  c.lineTo(x - width, y);
  c.closePath();
  c.fillStyle = color;
  c.fill();
  if (outline) {
    c.strokeStyle = outline;
    c.stroke();
  }
}

function weight(layer, i) {
  return sample[layer][i] * (layer === 0 && flipped.has(i) ? -1 : 1);
}
function tint(value) {
  const t = Math.min(1, Math.sqrt(Math.abs(value) / 0.65));
  const bright = value < 0 ? [196, 148, 255] : [56, 255, 211];
  const base = [33, 37, 79];
  const rgb = base.map((v, i) => Math.round(v + (bright[i] - v) * t));
  return 'rgb(' + rgb.join(',') + ')';
}
function tile(i, layer) {
  const row = Math.floor(i / 16),
    col = i % 16;
  return [320 + (col - row) * X, topY + (row + col + 1) * Y + layer * 73];
}
function draw() {
  const c = context;
  const ratio = canvas.width / 640;
  c.setTransform(ratio, 0, 0, ratio, 0, 0);
  c.clearRect(0, 0, 640, 455);
  c.lineJoin = 'round';
  c.lineWidth = 2;

  // Three floating matrices, with a separate edge and ambient shadow on each.
  for (let layer = 2; layer >= 0; layer--) {
    const center = topY + 16 * Y + layer * 73;
    c.save();
    c.shadowColor = '#11174273';
    c.shadowBlur = 28 * ratio;
    c.shadowOffsetY = 14 * ratio;
    diamond(320, center + 8, 261, 131, '#191c43');
    c.restore();
    for (let depth = 9; depth > 0; depth--)
      diamond(320, center + depth, 262, 132, depth > 2 ? '#242451' : '#8baaf2', '#252949');
    diamond(320, center, 262, 132, '#10172e', '#17203c');
    for (let i = 0; i < 256; i++) {
      const [x, y] = tile(i, layer);
      diamond(x, y, X - 1.1, Y - 0.55, tint(weight(layer, i)));
    }
    if (layer) diamond(320, center, 262, 132, layer === 2 ? '#5a39cb62' : '#2074d53d');
  }
  if (hover >= 0 && hover !== selected) {
    const [x, y] = tile(hover, 0);
    diamond(x, y, X, Y, '#ffffff36', '#ffffff');
  }
  const [x, y] = tile(selected, 0);
  const fill = weight(0, selected) < 0 ? '#d0a2ff' : '#65ffcf';
  diamond(x, y, X, Y, '#090e21', 'white');
  for (let j = 1; j <= 12; j++) diamond(x, y - j, X, Y, '#25274c');
  c.lineWidth = 2.5;
  diamond(x, y - 12, X, Y, fill, '#fff');
  c.beginPath();
  const below = y < 86;
  const labelTop = below ? y + 33 : y - 83;
  c.moveTo(x, below ? y + 10 : y - 27);
  c.lineTo(x, below ? labelTop : labelTop + 35);
  c.lineWidth = 1.5;
  c.strokeStyle = '#fff';
  c.stroke();
  const text = (weight(0, selected) > 0 ? '+' : '') + weight(0, selected).toFixed(4);
  c.font = 'bold 17px monospace';
  c.textAlign = 'center';
  c.textBaseline = 'middle';
  c.fillStyle = '#141932';
  c.beginPath();
  c.roundRect(x - 51, labelTop, 102, 35, 8);
  c.fill();
  c.fillStyle = fill;
  c.fillText(text, x, labelTop + 18);
}

function update() {
  const n = weight(0, selected);
  output.textContent = (n > 0 ? '+' : '') + String(n);
  position.textContent =
    'Row ' + (16 + Math.floor(selected / 16)) + ' · Column ' + (26 + (selected % 16));
  draw();
}
function flip() {
  if (!flipped.delete(selected)) flipped.add(selected);
  update();
}
function locate(event) {
  const box = canvas.getBoundingClientRect();
  const x = (((event.clientX - box.left) * 640) / box.width - 320) / X;
  const y = (((event.clientY - box.top) * 455) / box.height - topY) / Y;
  const col = Math.floor((y + x) / 2),
    row = Math.floor((y - x) / 2);
  if (col < 0 || col >= 16 || row < 0 || row >= 16) return -1;
  return row * 16 + col;
}
canvas.addEventListener('pointermove', (e) => {
  const i = locate(e);
  if (i !== hover) {
    hover = i;
    canvas.classList.toggle('over', i >= 0);
    draw();
  }
});
canvas.addEventListener('pointerleave', () => {
  hover = -1;
  draw();
});
canvas.addEventListener('click', (e) => {
  const i = locate(e);
  if (i >= 0) {
    selected = i;
    update();
  }
});
canvas.addEventListener('keydown', (e) => {
  if (e.ctrlKey || e.altKey || e.metaKey) return;
  if (e.key === ' ' || e.key === 'Enter') {
    e.preventDefault();
    flip();
    return;
  }
  const steps = { ArrowLeft: -1, ArrowRight: 1, ArrowUp: -16, ArrowDown: 16 };
  if (!Object.hasOwn(steps, e.key)) return;
  e.preventDefault();
  const step = steps[e.key];
  if ((step === -1 && selected % 16 === 0) || (step === 1 && selected % 16 === 15)) return;
  const next = selected + step;
  if (next >= 0 && next < 256) {
    selected = next;
    update();
  }
});
document.querySelector('#flipSign').addEventListener('click', flip);
document.querySelector('#reset').addEventListener('click', () => {
  flipped.clear();
  selected = initial;
  update();
});
new ResizeObserver(() => {
  canvas.width = 640 * Math.min(3, Math.max(2, Math.ceil(window.devicePixelRatio || 1)));
  canvas.height = (canvas.width * 455) / 640;
  update();
}).observe(canvas);
