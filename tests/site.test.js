const { test, before, after } = require('node:test');
const assert = require('node:assert/strict');
const { chromium } = require('playwright');
const serve = require('./serve');

let server, browser, base;
before(async () => { server = await serve(0); base = `http://127.0.0.1:${server.address().port}/`; browser = await chromium.launch(); });
after(async () => { await browser?.close(); server?.close(); });

const open = async (hash = '', width = 1360) => {
  const page = await browser.newPage({ viewport: { width, height: 850 }, reducedMotion: 'reduce' });
  page.errors = [];
  page.on('pageerror', e => page.errors.push(e.message));
  page.on('response', r => { if (r.status() >= 400) page.errors.push(`${r.status()} ${r.url()}`); });
  await page.goto(base + hash);
  return page;
};

for (const width of [320, 390, 768, 1021, 1360]) test(`fits a ${width}px screen without errors`, async () => {
  const page = await open('', width);
  const height = await page.evaluate(() => document.body.scrollHeight);
  for (let y = 0; y < height; y += 500) { await page.evaluate(y => scrollTo(0, y), y); await page.waitForTimeout(20); }
  await page.waitForSelector('#odds .best');
  assert.equal(await page.evaluate(() => document.documentElement.scrollWidth - innerWidth), 0);
  assert.deepEqual(page.errors, []);
  await page.close();
});

// Digits drawn as pen strokes, on a 0 to 1 box.
const DRAWN = {
  0: [[[.5, .15], [.33, .25], [.28, .5], [.33, .75], [.5, .85], [.67, .75], [.72, .5], [.67, .25], [.5, .15]]],
  1: [[[.5, .15], [.5, .85]]],
  2: [[[.3, .3], [.4, .17], [.58, .16], [.68, .3], [.6, .5], [.3, .84], [.72, .84]]],
  3: [[[.32, .2], [.5, .14], [.66, .25], [.62, .42], [.46, .48], [.64, .54], [.7, .7], [.55, .85], [.32, .8]]],
  4: [[[.55, .15], [.28, .6], [.74, .6]], [[.6, .4], [.58, .87]]],
  5: [[[.68, .16], [.36, .16], [.34, .45], [.55, .42], [.7, .58], [.62, .8], [.34, .84]]],
  6: [[[.6, .14], [.4, .35], [.32, .62], [.42, .84], [.6, .82], [.66, .65], [.54, .53], [.36, .62]]],
  7: [[[.3, .17], [.7, .17], [.45, .86]]],
  8: [[[.62, .25], [.48, .15], [.36, .28], [.5, .47], [.65, .66], [.5, .85], [.35, .68], [.5, .47], [.62, .25]]],
  9: [[[.64, .32], [.48, .16], [.34, .32], [.46, .48], [.64, .34], [.62, .6], [.56, .86]]]
};
test('the network reads digits drawn with the mouse', async () => {
  const page = await open('#demo');
  await page.waitForSelector('#odds .best');
  await page.locator('#pad').scrollIntoViewIfNeeded();
  const box = await page.locator('#pad').boundingBox(), got = {};
  for (const [digit, strokes] of Object.entries(DRAWN)) {
    await page.click('#pad-clear');
    for (const s of strokes) {
      const at = ([x, y]) => [box.x + x * box.width, box.y + y * box.height];
      await page.mouse.move(...at(s[0])); await page.mouse.down();
      for (const p of s.slice(1)) await page.mouse.move(...at(p), { steps: 4 });
      await page.mouse.up();
    }
    await page.waitForTimeout(60);
    got[digit] = await page.textContent('#odds .best b');
  }
  const wrong = Object.entries(got).filter(([a, b]) => a !== b);
  assert.ok(wrong.length <= 1, 'misread ' + JSON.stringify(wrong));
  await page.close();
});

test('the browser scores the model’s own examples', async () => {
  const page = await open('#demo');
  await page.waitForSelector('#odds .best');
  await page.click('#pad-example');
  await page.waitForFunction(() => /labelled \d/.test(document.querySelector('#read-say').textContent));
  await page.close();
});

test('a project link opens that project, and the skills map leads to projects', async () => {
  const page = await open('#p-heart');
  assert.ok(await page.isVisible('#p-heart'));
  assert.ok(!await page.isVisible('#p-startup'));
  await page.locator('#net').scrollIntoViewIfNeeded();
  await page.click('#net-l button >> text=Computer vision');
  await page.click('#net-say a >> text=AI Vision');
  assert.ok(await page.isVisible('#p-vision'));
  assert.ok(page.url().endsWith('#p-vision'));
  await page.close();
});

test('screenshots enlarge, and Escape closes them', async () => {
  const page = await open('#p-startup');
  await page.click('.shots >> text=Risk factors');
  await page.click('.shots .zoom');
  assert.match(await page.getAttribute('#zoom img', 'src'), /risk/);
  await page.keyboard.press('Escape');
  assert.ok(!await page.isVisible('#zoom'));
  await page.close();
});

test('the hall demo refuses a double booking', async () => {
  const page = await open('#p-hall');
  await page.click('[aria-label="Hall A, 10:00, Taken"]');
  assert.match(await page.textContent('#halls .demo-bar p'), /Conflict/);
  await page.close();
});
