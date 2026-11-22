import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

export default defineConfig({
  plugins: [react()],
  server: { proxy: {
    '/api': { target: 'http://127.0.0.1:8000', timeout: 600000 },
    '/docs': 'http://127.0.0.1:8000',
    '/openapi.json': 'http://127.0.0.1:8000',
  } },
  build: {rollupOptions: {output: {manualChunks: {
    pdf: ['react-pdf'], markdown: ['react-markdown', 'remark-gfm'],
  }}}},
})
