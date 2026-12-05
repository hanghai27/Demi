import { spawn } from 'node:child_process';
import { performance } from 'node:perf_hooks';

const tasks = [
  {
    name: 'Node.js unit and IndexedDB tests',
    args: ['--experimental-strip-types', '--test', 'src/**/*.test.ts', 'scripts/**/*.test.mjs'],
  },
  {
    name: 'Vitest UI tests',
    args: ['node_modules/vitest/vitest.mjs', 'run', '--config', 'vite.config.ts'],
  },
];

const startedAt = performance.now();
const results = await Promise.all(tasks.map((task) => new Promise((resolve) => {
  console.log(`\\n▶ Starting ${task.name}`);
  const child = spawn(process.execPath, task.args, {
    cwd: process.cwd(),
    env: process.env,
    stdio: 'inherit',
    windowsHide: true,
  });

  child.once('error', (error) => {
    console.error(`✖ ${task.name}: ${error.message}`);
    resolve({ name: task.name, code: 1 });
  });
  child.once('close', (code, signal) => {
    const exitCode = code ?? 1;
    console.log(`${exitCode === 0 ? '✓' : '✖'} ${task.name} (exit=${exitCode}, signal=${signal ?? 'none'})`);
    resolve({ name: task.name, code: exitCode });
  });
})));

const failed = results.filter((result) => result.code !== 0);
console.log(`\\nTest suites finished in ${((performance.now() - startedAt) / 1000).toFixed(1)}s.`);
if (failed.length) {
  console.error(`Failed suites: ${failed.map((result) => result.name).join(', ')}`);
  process.exitCode = 1;
} else {
  console.log('All test suites passed.');
}
