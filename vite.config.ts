import tailwindcss from '@tailwindcss/vite';
import react from '@vitejs/plugin-react';
import fs from 'fs';
import path from 'path';
import {defineConfig} from 'vite';

export default defineConfig(() => {
  return {
    plugins: [
      react(),
      tailwindcss(),
      // Copies src/assets into dist/ so root-relative URLs like
      // "/src/assets/images/..." (e.g. generate_image output) still resolve
      // in production builds. Do not remove.
      {
        name: 'copy-unbundled-src-assets',
        apply: 'build',
        closeBundle(error?: Error): void {
          if (error) {
            return;
          }
          const distDir = path.resolve(import.meta.dirname, 'dist');
          const srcAssets = path.resolve(import.meta.dirname, 'src/assets');
          const distAssets = path.resolve(distDir, 'src/assets');
          if (fs.existsSync(distDir) && fs.existsSync(srcAssets)) {
            fs.cpSync(srcAssets, distAssets, {recursive: true, force: true});
          }
        },
      },
    ],
    resolve: {
      alias: {
        '@': path.resolve(import.meta.dirname, '.'),
      },
    },
    worker: {
      format: 'es' as const,
    },
    build: {
      // Historical reports load on demand. The offline build inlines them separately.
      assetsInlineLimit: (file) => file.endsWith(".json") ? false : undefined,
      rolldownOptions: {
        output: {
          codeSplitting: {
            groups: [
              {name: 'vendor-three', test: /node_modules[\\/]three[\\/]/, priority: 30},
              {name: 'vendor-react', test: /node_modules[\\/](react|react-dom|scheduler)[\\/]/, priority: 20},
              {name: 'vendor-icons', test: /node_modules[\\/]lucide-react[\\/]/, priority: 10},
              {name: 'moeEngine', test: /src[\\/]engines[\\/]moe[\\/]moeEngine\./, priority: 8},
              {
                name: 'moe-analysis',
                test: /src[\\/](engines[\\/](experts|moe)[\\/](expertEvaluator|moeHealthEngine|expertStrategy|expertProfile|hopeSolver|byotTelemetry)|engines[\\/]patchAlgebra|core[\\/](computeKernels|storage[\\/](physicalMoEInventory|physicalMoEPreview)))\.ts$/,
                includeDependenciesRecursively: false,
                priority: 5,
              },
              {
                name: 'lazy-workspaces',
                test: /src[\\/]components[\\/](editing[\\/](AblationWorkspace|DiffMergeWorkspace|GradientsWorkspace|ExportVerifyModal)|moe[\\/]PhysicalMoEWorkspace|inspection[\\/]ArchitectureGraph|a11y[\\/]EncodingLegend)\.tsx$/,
                includeDependenciesRecursively: false,
                priority: 4,
              },
              {
                name: 'lazy-3d-lenses',
                test: /src[\\/](components[\\/]spatial[\\/](Scene3DHeightmap|Scene3DTensorEditor|Scene3DNeurons|labelAtlas3D|useAccessibleOrbitControls)|core[\\/]visualization[\\/](binary3DLayout|tensorEditor3DLayout|shape3D|threeDispose))\.(ts|tsx)$/,
                includeDependenciesRecursively: false,
                priority: 3,
              },
            ],
          },
        },
      },
    },
    server: {
      host: "127.0.0.1",
      port: 3000,
      strictPort: true,
      fs: { deny: ["**/.env*", "**/.git/**", "**/weightsmith/**", "**/imports/**", "**/archives/**", "**/studio-native/**", "**/notebooks/**", "**/scripts/research/**"] },
      // HMR is disabled in AI Studio via DISABLE_HMR env var.
      // Do not modify—file watching is disabled to prevent flickering during agent edits.
      hmr: process.env.DISABLE_HMR !== 'true',
      // Disable file watching when DISABLE_HMR is true to save CPU during agent edits.
      watch: process.env.DISABLE_HMR === 'true' ? null : {},
    },
  };
});
