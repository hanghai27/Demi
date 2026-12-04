import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { setTimeout as delay } from 'node:timers/promises';
import { chromium } from 'playwright';

const port = Number.parseInt(process.env.DEMI_UI_TEST_PORT || '4176', 10);
const url = `http://127.0.0.1:${port}`;
const server = spawn(process.execPath, [
  'node_modules/vite/bin/vite.js',
  '--host',
  '127.0.0.1',
  '--port',
  String(port),
  '--strictPort',
], {
  stdio: 'inherit',
  env: {
    ...process.env,
    DISABLE_HMR: 'true',
    GITHUB_ACTIONS: 'false',
    GITHUB_REPOSITORY: '',
  },
});

let browser;
try {
  let ready = false;
  for (let attempt = 0; attempt < 120; attempt += 1) {
    if (server.exitCode !== null) throw new Error('Máy chủ Vite đã dừng trước khi sẵn sàng.');
    try {
      const response = await fetch(url);
      if (response.ok) {
        ready = true;
        break;
      }
    } catch {
      // Máy chủ đang khởi động; thử lại sau.
    }
    await delay(500);
  }
  assert.equal(ready, true, 'Hết thời gian chờ máy chủ Vite.');

  browser = await chromium.launch({ headless: true });
  const failures = [];
  const reports = [];

  for (const width of [320, 375, 768, 1024, 1440, 1920]) {
    const page = await browser.newPage({
      viewport: { width, height: 900 },
      deviceScaleFactor: 1,
      isMobile: width < 768,
      hasTouch: width < 768,
    });
    page.on('pageerror', (error) => failures.push(`[${width}px] ${error.message}`));
    await page.goto(url, { waitUntil: 'domcontentloaded' });
    await page.getByLabel('Nhập câu hỏi cho trợ lý AI Demi').waitFor({ state: 'visible' });
    await page.getByRole('heading', { name: 'Trợ lý AI đa lĩnh vực - Demi' }).waitFor();

    const dimensions = await page.evaluate(() => ({
      viewport: globalThis.window.innerWidth,
      document: globalThis.document.documentElement.scrollWidth,
      body: globalThis.document.body.scrollWidth,
      main: globalThis.document.querySelector('main')?.scrollWidth ?? 0,
      mainClient: globalThis.document.querySelector('main')?.clientWidth ?? 0,
      composer: globalThis.document.querySelector('#chat-message-input')?.getBoundingClientRect().toJSON(),
    }));
    assert.ok(dimensions.document <= dimensions.viewport, `Tràn ngang tài liệu ở ${width}px: ${JSON.stringify(dimensions)}`);
    assert.ok(dimensions.body <= dimensions.viewport, `Tràn ngang body ở ${width}px: ${JSON.stringify(dimensions)}`);
    assert.ok(dimensions.main <= dimensions.mainClient + 1, `Tràn ngang vùng chat ở ${width}px: ${JSON.stringify(dimensions)}`);
    assert.ok(dimensions.composer.left >= 0 && dimensions.composer.right <= width + 1,
      `Ô nhập vượt khỏi màn hình ở ${width}px: ${JSON.stringify(dimensions.composer)}`);

    if (width < 1024) {
      await page.getByRole('button', { name: 'Mở danh sách chủ đề gợi ý' }).click();
      const mobileDialog = page.getByRole('dialog', { name: 'Menu gợi ý câu hỏi' });
      await mobileDialog.waitFor({ state: 'visible' });
      await page.waitForFunction(() => {
        const dialog = globalThis.document.querySelector('[role="dialog"][aria-label="Menu gợi ý câu hỏi"]');
        const first = dialog?.querySelector('div.relative button:not([disabled])');
        return Boolean(first && globalThis.document.activeElement === first);
      });

      const focusTrapResult = await page.evaluate(() => {
        const dialog = globalThis.document.querySelector('[role="dialog"][aria-label="Menu gợi ý câu hỏi"]');
        const panel = dialog?.querySelector('div.relative');
        const focusable = [...(panel?.querySelectorAll(
          'button:not([disabled]), a[href], input:not([disabled]), [tabindex]:not([tabindex="-1"])'
        ) || [])];
        if (focusable.length < 2) return false;
        focusable.at(-1).focus();
        return globalThis.document.activeElement === focusable.at(-1);
      });
      assert.equal(focusTrapResult, true, 'Menu di động phải có các phần tử nhận focus.');
      await page.keyboard.press('Tab');
      const focusWrapped = await page.evaluate(() => {
        const dialog = globalThis.document.querySelector('[role="dialog"][aria-label="Menu gợi ý câu hỏi"]');
        return globalThis.document.activeElement === dialog?.querySelector('div.relative button');
      });
      assert.equal(focusWrapped, true, 'Focus phải quay về đầu menu khi Tab tại phần tử cuối.');

      await page.keyboard.press('Escape');
      await mobileDialog.waitFor({ state: 'detached' });
      assert.equal(
        await page.evaluate(() => globalThis.document.activeElement?.getAttribute('aria-label')),
        'Mở danh sách chủ đề gợi ý',
        'Khi đóng menu, focus phải quay lại nút mở menu.'
      );

      await page.getByRole('button', { name: 'Mở danh sách chủ đề gợi ý' }).click();
      await mobileDialog.getByRole('button', { name: 'Đóng thanh bên' }).click();
      await mobileDialog.waitFor({ state: 'detached' });
    } else {
      await page.getByRole('complementary', { name: 'Thanh điều hướng trợ lý AI' }).waitFor({ state: 'visible' });
    }

    await page.getByRole('button', { name: 'Quản lý kiến thức đã học' }).click();
    await page.getByRole('dialog', { name: 'Quản lý kiến thức học được' }).waitFor({ state: 'visible' });
    await page.getByRole('button', { name: 'Đóng' }).click();
    await page.getByRole('dialog', { name: 'Quản lý kiến thức học được' }).waitFor({ state: 'detached' });

    await page.getByRole('button', { name: 'Chuyển sang chế độ sáng' }).click();
    assert.equal(await page.locator('#root > div[data-theme]').getAttribute('data-theme'), 'light');
    await page.getByRole('button', { name: 'Chuyển sang chế độ tối' }).click();
    assert.equal(await page.locator('#root > div[data-theme]').getAttribute('data-theme'), 'dark');

    reports.push({
      viewport: `${width}x900`,
      horizontalOverflow: false,
      composerWithinViewport: true,
      navigation: width < 1024 ? 'mobile-drawer' : 'desktop-sidebar',
      learningDialog: 'passed',
      themeToggle: 'passed',
    });
    await page.close();
  }

  assert.deepEqual(failures, [], `Lỗi JavaScript trên trình duyệt: ${failures.join(' | ')}`);
  process.stdout.write(`${JSON.stringify({ suite: 'Demi responsive browser smoke test', browser: 'Chromium', reports }, null, 2)}\n`);
} catch (error) {
  console.error(error);
  process.exitCode = 1;
} finally {
  await browser?.close();
  if (server.exitCode === null && server.signalCode === null) {
    const stopped = new Promise((resolve) => server.once('exit', resolve));
    server.kill('SIGTERM');
    if (await Promise.race([stopped.then(() => true), delay(5000).then(() => false)]) === false) {
      server.kill('SIGKILL');
      await stopped;
    }
  }
}
