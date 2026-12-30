// Retired service worker. The old landing page cached itself aggressively, so this
// clears those caches and unregisters, letting visitors get the current site.
self.addEventListener("install", () => self.skipWaiting());
self.addEventListener("activate", (event) => {
	event.waitUntil(
		(async () => {
			const keys = await caches.keys();
			await Promise.all(keys.map((k) => caches.delete(k)));
			await self.registration.unregister();
			const clients = await self.clients.matchAll({ type: "window" });
			clients.forEach((c) => c.navigate(c.url));
		})()
	);
});
