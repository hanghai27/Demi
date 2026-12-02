import { spawn } from 'node:child_process';
import { setTimeout as delay } from 'node:timers/promises';

export function startViteServer(port) {
  return spawn(process.execPath, [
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
}

export async function stopServer(child) {
  if (!child || child.exitCode !== null || child.signalCode !== null) return;

  const exited = new Promise((resolve) => child.once('exit', resolve));
  child.kill('SIGTERM');
  const stopped = await Promise.race([
    exited.then(() => true),
    delay(5000).then(() => false),
  ]);
  if (!stopped) {
    child.kill('SIGKILL');
    await exited;
  }
}

export async function closeBrowserTest(browser, server) {
  try {
    await browser?.close();
  } finally {
    await stopServer(server);
  }
}

export async function waitForServer(child, url, {
  exitMessage,
  timeoutMessage,
  attempts = 120,
  intervalMs = 500,
}) {
  for (let attempt = 0; attempt < attempts; attempt += 1) {
    if (child.exitCode !== null) throw new Error(exitMessage);
    try {
      const response = await fetch(url);
      if (response.ok) return;
    } catch {
      // The local server may still be starting; retry on the next interval.
    }
    await delay(intervalMs);
  }
  throw new Error(timeoutMessage);
}
