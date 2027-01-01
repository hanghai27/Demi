import { spawnSync } from 'node:child_process';
import {
  copyFileSync,
  existsSync,
  mkdirSync,
  mkdtempSync,
  readdirSync,
  rmSync,
  statSync,
} from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const scriptDir = path.dirname(fileURLToPath(import.meta.url));
const projectRoot = path.resolve(scriptDir, '..');
const outDir = path.join(projectRoot, 'public', 'wasm');
const outName = 'demi_wasm';
const requiredOutputs = [
  path.join(outDir, `${outName}.js`),
  path.join(outDir, `${outName}.d.ts`),
  path.join(outDir, `${outName}_bg.wasm`),
];
const inputPaths = [
  path.join(projectRoot, 'Cargo.toml'),
  path.join(projectRoot, 'Cargo.lock'),
  path.join(projectRoot, 'crates', 'demi-core', 'Cargo.toml'),
  path.join(projectRoot, 'crates', 'demi-core', 'src'),
  fileURLToPath(import.meta.url),
];

function probe(command: string, args: string[], env: NodeJS.ProcessEnv): boolean {
  const result = spawnSync(command, args, { cwd: projectRoot, env, stdio: 'ignore' });
  return !result.error && result.status === 0;
}

function buildEnvWithCargo(): NodeJS.ProcessEnv {
  const cargoBin = path.join(os.homedir(), '.cargo', 'bin');
  const currentPath = process.env.PATH ?? '';
  const pathSep = path.delimiter;
  const hasCargoBin = currentPath.split(pathSep).includes(cargoBin);
  const nextPath =
    existsSync(cargoBin) && !hasCargoBin
      ? `${cargoBin}${pathSep}${currentPath}`
      : currentPath;
  return {
    ...process.env,
    PATH: nextPath,
  };
}

function collectNewestMtimeMs(targetPath: string): number {
  if (!existsSync(targetPath)) return 0;
  const stats = statSync(targetPath);
  if (stats.isFile()) return stats.mtimeMs;
  if (!stats.isDirectory()) return 0;

  let newest = stats.mtimeMs;
  for (const entry of readdirSync(targetPath, { withFileTypes: true })) {
    if (entry.name === 'target' || entry.name === 'vendor') continue;
    const childMtime = collectNewestMtimeMs(path.join(targetPath, entry.name));
    if (childMtime > newest) newest = childMtime;
  }
  return newest;
}

function isWasmUpToDate(): boolean {
  if (requiredOutputs.some((file) => !existsSync(file))) return false;
  const oldestOutputMtime = Math.min(
    ...requiredOutputs.map((file) => statSync(file).mtimeMs),
  );
  const newestInputMtime = Math.max(
    ...inputPaths.map(collectNewestMtimeMs),
  );
  return oldestOutputMtime >= newestInputMtime;
}

function removeUnexpectedOutputs(): void {
  if (!existsSync(outDir)) return;
  const expected = new Set(requiredOutputs.map((file) => path.basename(file)));
  for (const entry of readdirSync(outDir, { withFileTypes: true })) {
    if (entry.isFile() && !expected.has(entry.name)) {
      rmSync(path.join(outDir, entry.name));
    }
  }
}

function checkToolchain(env: NodeJS.ProcessEnv): string[] {
  const missing: string[] = [];
  if (!probe('cargo', ['--version'], env)) missing.push('cargo');
  if (!probe('wasm-pack', ['--version'], env)) missing.push('wasm-pack');

  if (probe('rustup', ['target', 'list', '--installed'], env)) {
    const targets = spawnSync('rustup', ['target', 'list', '--installed'], {
      cwd: projectRoot,
      env,
      encoding: 'utf8',
    });
    if (!targets.stdout.split(/\r?\n/).includes('wasm32-unknown-unknown')) {
      missing.push('rust target wasm32-unknown-unknown (rustup target add wasm32-unknown-unknown)');
    }
  } else {
    const targetLibdir = spawnSync(
      'rustc',
      ['--print', 'target-libdir', '--target', 'wasm32-unknown-unknown'],
      { cwd: projectRoot, env, encoding: 'utf8' },
    );
    if (
      targetLibdir.error ||
      targetLibdir.status !== 0 ||
      !existsSync(targetLibdir.stdout.trim())
    ) {
      missing.push('rust target wasm32-unknown-unknown');
    }
  }
  return missing;
}

function runWasmPack(env: NodeJS.ProcessEnv, devProfile: boolean, force: boolean): number {
  removeUnexpectedOutputs();
  const missing = checkToolchain(env);
  if (missing.length) {
    const message = `[wasm:build] Thiếu toolchain: ${missing.join(', ')}.`;
    if (process.argv.includes('--require')) {
      console.error(message);
      return 1;
    }
    console.warn(`${message} Tiếp tục với fallback TypeScript.`);
    return 0;
  }

  if (!force && isWasmUpToDate()) {
    console.log('[wasm:build] public/wasm đã cập nhật mới nhất.');
    return 0;
  }

  const stagedOutDir = mkdtempSync(path.join(os.tmpdir(), 'demi-wasm-build-'));
  try {
    const args = [
      'build',
      '--target',
      'web',
      '--out-dir',
      stagedOutDir,
      '--out-name',
      outName,
      ...(devProfile ? ['--dev'] : ['--release']),
      path.join(projectRoot, 'crates', 'demi-core'),
    ];

    console.log(
      `[wasm:build] Đang biên dịch demi-core (${devProfile ? 'dev' : 'release'}) -> public/wasm/${outName}_bg.wasm ...`,
    );
    const result = spawnSync('wasm-pack', args, {
      cwd: projectRoot,
      env,
      stdio: 'inherit',
    });
    if (result.error || result.status !== 0) return result.status ?? 1;

    const stagedOutputs = requiredOutputs.map((file) => path.join(stagedOutDir, path.basename(file)));
    const missingOutputs = stagedOutputs.filter((file) => !existsSync(file));
    if (missingOutputs.length) {
      console.error(`[wasm:build] Thiếu đầu ra bắt buộc: ${missingOutputs.join(', ')}`);
      return 1;
    }

    mkdirSync(outDir, { recursive: true });
    for (const entry of readdirSync(outDir, { withFileTypes: true })) {
      if (entry.isFile() && entry.name.startsWith(outName)) {
        rmSync(path.join(outDir, entry.name));
      }
    }
    for (const stagedFile of stagedOutputs) {
      copyFileSync(stagedFile, path.join(outDir, path.basename(stagedFile)));
    }
    return 0;
  } finally {
    rmSync(stagedOutDir, { recursive: true, force: true });
  }
}

const force = process.argv.includes('--force');
const devProfile = process.argv.includes('--dev');
const env = buildEnvWithCargo();

process.exit(runWasmPack(env, devProfile, force));
