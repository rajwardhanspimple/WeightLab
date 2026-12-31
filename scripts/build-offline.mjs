// Produce one double-clickable file. The normal server build stays code-split.
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { build } from 'vite';
import react from '@vitejs/plugin-react';
import tailwindcss from '@tailwindcss/vite';

const { output } = await build({
  configFile: false,
  mode: 'offline',
  plugins: [react(), tailwindcss()],
  publicDir: false,
  build: {
    write: false,
    // Include the Qwen excerpt in the network-free single-file edition.
    assetsInlineLimit: (file) => file.endsWith('Qwen2.5-0.5B-excerpt.safetensors') || file.endsWith('.json') ? true : undefined,
    cssCodeSplit: false,
    modulePreload: false,
    license: { fileName: 'licenses.md' },
    rolldownOptions: { output: { codeSplitting: false } },
  },
});
const chunks = output.filter((asset) => asset.type === 'chunk');
const styles = output.filter((asset) => asset.fileName.endsWith('.css'));
if (chunks.length !== 1 || styles.length !== 1 || chunks[0].dynamicImports.length) {
  throw new Error('Expected one self-contained script and stylesheet.');
}
const script = chunks[0].code.replace(/<\/script/gi, '<\\/script');
const licenses = [
  readFileSync('NOTICE', 'utf8'),
  readFileSync('LICENSE', 'utf8'),
  output.find((asset) => asset.fileName === 'licenses.md').source,
]
  .join('\n')
  .replaceAll('&', '&amp;')
  .replaceAll('<', '&lt;');
const html = readFileSync('index.html', 'utf8').replace(
  '<script type="module" src="/src/main.tsx"></script>',
  () => `<style>${styles[0].source}</style>
    <pre hidden>${licenses}</pre>
    <script type="module">${script}</script>`,
);
if (!html.includes(script)) throw new Error('Could not inline the application entry point.');
mkdirSync('dist', { recursive: true });
writeFileSync('dist/WeightLab.html', html);
