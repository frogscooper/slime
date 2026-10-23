import { fileURLToPath } from 'node:url';
import { defineConfig } from 'vite';

// Standalone build of the Slime Pong showcase: relative asset paths, so dist-showcase/ can be
// copied into any folder of a site (or served and embedded with ?embed in an iframe).
export default defineConfig({
  root: fileURLToPath(new URL('./showcase', import.meta.url)),
  base: './',
  publicDir: false,
  build: {
    outDir: fileURLToPath(new URL('./dist-showcase', import.meta.url)),
    emptyOutDir: true,
    assetsInlineLimit: 0,
  },
  server: { port: 5174, strictPort: true, fs: { allow: ['..'] } },
});
