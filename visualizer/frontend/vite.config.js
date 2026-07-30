import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// The backend holds the R2 credentials; proxying keeps the browser same-origin
// so /api/video/<id> redirects work without CORS games.
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      '/api': {
        target: 'http://127.0.0.1:8077',
        changeOrigin: true,
      },
    },
  },
})
