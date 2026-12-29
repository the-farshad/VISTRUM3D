import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// During development (`npm run dev`), API calls go to a running
// `vistrum serve` on port 8080.
export default defineConfig({
  plugins: [react()],
  server: {
    proxy: {
      "/api": { target: "http://127.0.0.1:8080", ws: true },
    },
  },
  build: { chunkSizeWarningLimit: 2000 },
});
