import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// VITE_SERVER=1 npm run dev: /api and /files go to the job server, through the SSH tunnel on port 8020
const server = { target: 'http://127.0.0.1:8020', changeOrigin: true }
export default defineConfig({
  base: './', plugins: [react()], build: { chunkSizeWarningLimit: 1600 },
  server: { proxy: { '/api': server, '/files': server } },
})
