// Serves the site locally. `npm start`, then open http://localhost:8000
const http = require('http'), fs = require('fs'), path = require('path');
const ROOT = path.join(__dirname, '..');
const TYPES = { '.html': 'text/html', '.js': 'text/javascript', '.css': 'text/css', '.json': 'application/json', '.svg': 'image/svg+xml', '.jpg': 'image/jpeg', '.png': 'image/png', '.webp': 'image/webp', '.woff2': 'font/woff2', '.pdf': 'application/pdf' };
const serve = port => new Promise(ready => {
  const server = http.createServer((req, res) => {
    const url = decodeURIComponent(new URL(req.url, 'http://x').pathname);
    const file = path.join(ROOT, url === '/' ? 'index.html' : url);
    fs.readFile(file.startsWith(ROOT + path.sep) ? file : '', (err, body) => {
      res.writeHead(err ? 404 : 200, { 'content-type': TYPES[path.extname(file)] || 'application/octet-stream' });
      res.end(err ? 'Not found' : body);
    });
  }).listen(port, '127.0.0.1', () => ready(server));
});
module.exports = serve;
if (require.main === module) serve(8000).then(() => console.log('http://localhost:8000'));
