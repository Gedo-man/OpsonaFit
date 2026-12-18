import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

// In development the API runs separately (uvicorn on :8000); in production
// FastAPI serves this build from the same origin.
export default defineConfig({
  plugins: [react()],
  server: {
    proxy: {
      '/api': process.env.API_URL ?? 'http://127.0.0.1:8000',
      '/health': process.env.API_URL ?? 'http://127.0.0.1:8000',
    },
  },
})
