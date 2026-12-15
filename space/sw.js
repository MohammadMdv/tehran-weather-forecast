// shortcut: @gradio/lite 5.45 (its last release, Sep 2025) no longer installs with today's PyPI packages
// (e.g. huggingface-hub 2.x, a newer anyio). This hides PyPI files uploaded after that release, so the browser
// installs the package versions it was built with. Remove this file if a newer @gradio/lite fixes the install.
const CUTOFF = '2025-09-15';
self.addEventListener('install', () => self.skipWaiting());
self.addEventListener('activate', (e) => e.waitUntil(self.clients.claim()));
self.addEventListener('fetch', (e) => {
  if (!e.request.url.startsWith('https://pypi.org/simple/')) return;
  e.respondWith(fetch(e.request).then(async (r) => {
    const type = r.headers.get('Content-Type') || '';
    if (!r.ok || !type.includes('json')) return r;
    const j = await r.json();
    j.files = j.files.filter((f) => !f['upload-time'] || f['upload-time'] < CUTOFF);
    return new Response(JSON.stringify(j), { headers: { 'Content-Type': type } });
  }));
});
