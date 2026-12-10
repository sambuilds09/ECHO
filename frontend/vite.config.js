import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

export default defineConfig({
  plugins: [react()],
  build: { outDir: 'webdist' },   // 'dist' is excluded from workspace snapshots
  server: {
    host: true,
    allowedHosts: true,
    proxy: {
      '/api': 'http://127.0.0.1:8000',
      '/evidence': 'http://127.0.0.1:8000',
      '/snapshots': 'http://127.0.0.1:8000',
    },
  },
})
