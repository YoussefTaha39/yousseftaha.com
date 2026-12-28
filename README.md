# yousseftaha.com

The portfolio of Youssef Taha, AI Engineer. Plain HTML, CSS and JavaScript with no build step, hosted on GitHub Pages.

## What is in it

| Path | What it does |
| --- | --- |
| `index.html`, `style.css`, `main.js` | The page, including the hero network that trains live and the skills map |
| `lab.js` | The digit reader: drawing, preprocessing, inference and the network view |
| `model/train.py` | Trains the digit reader and writes `model/digits.json` |
| `tests/` | Browser tests, run on every pull request and every push to `main` |

## The digit reader

1. `train.py` trains a 64-32-10 network on the UCI digits in scikit-learn, with shifted, scaled and slanted copies of the training images.
2. It scores 98.1% (353 of 360) on held-out images and exports 2,410 parameters as an 18 KB JSON file.
3. `lab.js` crops and centres each drawing, reduces it to 8x8 pixels and runs the network in the browser. No drawing is sent anywhere.

Retrain it:

```bash
pip install -r model/requirements.txt && python model/train.py
```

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
