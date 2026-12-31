// The hosted app uses the offline build. Allow just its exact embedded script
// and deny network requests, including when served from a shared static host.
import { createHash } from 'node:crypto';
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';

const output = 'dist/site';
mkdirSync(output, { recursive: true });
const html = readFileSync('dist/WeightLab.html', 'utf8');
const script = html.match(/<script type="module">([\s\S]+?)<\/script>/)?.[1];
if (!script || !html.includes('Apache License') || !html.includes('Copyright 2026 Rajwardhan Pimple')) {
  throw Error('Build the offline HTML with license notices before packaging the site.');
}
const hash = createHash('sha256').update(script.replaceAll('\r\n', '\n')).digest('base64');
const csp = `default-src 'none'; script-src 'sha256-${hash}'; style-src 'unsafe-inline'; img-src data: blob:; worker-src blob:; connect-src 'none'; base-uri 'none'; form-action 'none'`;
writeFileSync(
  output + '/WeightLab.html',
  html.replace(
    '<head>',
    `<head>
    <meta http-equiv="Content-Security-Policy" content="${csp}">
    <meta name="referrer" content="no-referrer">`,
  ),
);
writeFileSync(output + '/.nojekyll', '');

// Sample a 16×16 patch of each layer-0 attention projection. Decode from
// the Qwen excerpt, so the numbers match the precision seen in Explore.
const { loadDemoModel } = await import('../src/data/demoModels.ts');
const { decodeTensorBytesToFloat32 } = await import('../src/core/formats/quantCodecs.ts');
const model = await loadDemoModel('qwen25_excerpt');
const sample = ['q', 'k', 'v'].map((role) => {
  const tensor = model.tensors.find((t) => t.name === 'model.layers.0.self_attn.' + role + '_proj.weight');
  if (!tensor?.rawBytes || tensor.logicalShape.join('x') !== '64x64') throw Error('Unexpected sample');
  const values = decodeTensorBytesToFloat32(tensor.rawBytes, tensor.dtype, tensor.elementCount);
  return Array.from({ length: 256 }, (_, i) => values[(16 + Math.floor(i / 16)) * 64 + 26 + (i % 16)]);
});
for (const file of ['index.html', 'logo.svg', 'styles.css']) {
  writeFileSync(output + '/' + file, readFileSync('site/' + file));
}
writeFileSync(output + '/weight-microscope.png', readFileSync('docs/weight-microscope.png'));
writeFileSync(
  output + '/demo.js',
  'const sample = ' + JSON.stringify(sample) + ';\n' + readFileSync('site/demo.js', 'utf8'),
);
