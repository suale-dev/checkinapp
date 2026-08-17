import { defineConfig } from 'vite';

export default defineConfig({
  base: '/checkinapp/',
  server: {
    host: true,
    allowedHosts: ['.trycloudflare.com'],
  },
});
