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
  assert.equal(await page.evaluate(() => document.documentElement.scrollWidth - innerWidth), 0);
  assert.deepEqual(page.errors, []);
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
