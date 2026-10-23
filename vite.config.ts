import { fileURLToPath } from 'node:url';
import { defineConfig } from 'vitest/config';

const root = fileURLToPath(new URL('.', import.meta.url));

export default defineConfig({
  build: {
    rollupOptions: {
      input: { main: `${root}index.html`, compare: `${root}compare.html`, tero: `${root}tero.html`, pong: `${root}pong.html` },
    },
  },
  test: { environment: 'node', include: ['tests/**/*.test.ts'] },
});
