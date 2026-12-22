/// <reference types="vitest/config" />
import { copyFileSync, createReadStream, existsSync, mkdirSync } from 'node:fs';
import { join, normalize, resolve } from 'node:path';
import { fileURLToPath } from 'node:url'
import { defineConfig, type Plugin } from 'vite'
import react from '@vitejs/plugin-react'

const root = fileURLToPath(new URL('.', import.meta.url))
const ORT_DIST = join(root, 'node_modules/onnxruntime-web/dist')

/**
 * onnxruntime-web loads its WASM runtime from /ort/ at runtime. These files
 * are served from node_modules in dev and copied into dist/ at build time so
 * the app works fully offline (no CDN).
 */
const ORT_FILES = [
  'ort-wasm-simd-threaded.jsep.wasm',
  'ort-wasm-simd-threaded.jsep.mjs',
  'ort-wasm-simd-threaded.wasm',
  'ort-wasm-simd-threaded.mjs',
]

function ortAssets(): Plugin {
  let resolvedOutDir: string | undefined
  return {
    name: 'bagh-chal-ort-assets',
    configResolved(config) {
      resolvedOutDir = config.build.outDir
    },
    configureServer(server) {
      server.middlewares.use((req, res, next) => {
        const url = (req.url ?? '').split('?')[0]
        if (!url.startsWith('/ort/')) return next()
        const file = normalize(url.slice('/ort/'.length))
        if (file.includes('..') || !ORT_FILES.includes(file)) return next()
        const filePath = join(ORT_DIST, file)
        if (!existsSync(filePath)) {
          res.statusCode = 404
          res.end('ort asset not found')
          return
        }
        res.statusCode = 200
        res.setHeader(
          'Content-Type',
          file.endsWith('.wasm') ? 'application/wasm' : 'text/javascript',
        )
        res.setHeader('Cache-Control', 'no-cache')
        createReadStream(filePath).pipe(res)
      })
    },
    closeBundle() {
      // Only copy for the real app build (the fixtures SSR build uses a
      // different outDir and does not need the WASM runtime).
      const outDir = resolvedOutDir ?? join(root, 'dist')
      if (resolve(outDir) !== resolve(join(root, 'dist'))) return
      const target = join(outDir, 'ort')
      mkdirSync(target, { recursive: true })
      for (const file of ORT_FILES) {
        copyFileSync(join(ORT_DIST, file), join(target, file))
      }
    },
  }
}

// https://vite.dev/config/
export default defineConfig({
  plugins: [react(), ortAssets()],
  build: {
    rolldownOptions: { input: { game: join(root, 'index.html'), guide: join(root, 'guide/index.html') } },
  },
  server: {
    watch: {
      // The watcher does not read .gitignore, and the inotify watch budget is
      // finite (fs.inotify.max_user_watches): watching the Python venv
      // (30k+ files) or the training artifacts exhausts it and crashes the
      // dev server with ENOSPC. None of these need HMR.
      ignored: ['**/.venv/**', '**/checkpoints*/**', '**/evaluations/**', '**/.tmp/**'],
    },
  },
  test: {
    environment: 'jsdom',
    globals: true,
    setupFiles: ['./src/test/setup.ts'],
    // Tests that play a whole game take about 1 s, but over 5 s (the default limit) on a slow CI machine.
    testTimeout: 20_000,
  },
})
