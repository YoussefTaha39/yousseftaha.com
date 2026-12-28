# yousseftaha.com

The portfolio of Youssef Taha, AI Engineer. Plain HTML, CSS and JavaScript with no build step, hosted on GitHub Pages.

## What is in it

| Path | What it does |
| --- | --- |
| `index.html`, `style.css`, `main.js` | The page, including the hero network that trains live and the skills map |
| `tests/` | Browser tests, run on every pull request and every push to `main` |

## Work on the site

```bash
npm install && npx playwright install chromium
```

```bash
npm start
```

```bash
npm test
```

After changing a CSS or JavaScript file, raise its `?v=` number in `index.html` so returning visitors get the new version.
