// Minimal service worker so the interface can be installed as an app.
// Requests always go to the network; the server is the source of truth.
self.addEventListener("install", () => self.skipWaiting());
self.addEventListener("activate", (e) => e.waitUntil(self.clients.claim()));
self.addEventListener("fetch", () => {});
