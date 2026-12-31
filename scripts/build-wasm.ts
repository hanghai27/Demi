import { spawnSync } from 'node:child_process';
import { existsSync, readdirSync, statSync } from 'node:fs';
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
    collectNewestMtimeMs(path.join(projectRoot, 'Cargo.toml')),
    collectNewestMtimeMs(path.join(projectRoot, 'Cargo.lock')),
    collectNewestMtimeMs(path.join(projectRoot, 'crates', 'demi-core', 'src')),
  );
  return oldestOutputMtime >= newestInputMtime;
}

function runWasmPack(env: NodeJS.ProcessEnv, devProfile: boolean): number {
  const args = [
    'build',
    '--target',
    'web',
    '--out-dir',
    outDir,
    '--out-name',
    outName,
    ...(devProfile ? ['--dev'] : ['--release']),
    path.join(projectRoot, 'crates', 'demi-core'),
  ];
  const probe = spawnSync('wasm-pack', ['--version'], { env, stdio: 'pipe' });
  if (probe.error || probe.status !== 0) {
    if (requiredOutputs.every((file) => existsSync(file))) {
      console.warn(
        '[wasm:build] Không tìm thấy wasm-pack; giữ nguyên bản dựng public/wasm hiện có.',
      );
      return 0;
    }
    console.warn(
      '[wasm:build] Không tìm thấy wasm-pack và chưa có public/wasm. Ứng dụng sẽ dùng bản dự phòng TypeScript cho tới khi cài wasm-pack.',
    );
    return process.argv.includes('--require') ? 1 : 0;
  }

  console.log(
    `[wasm:build] Đang biên dịch demi-core (${devProfile ? 'dev' : 'release'}) -> public/wasm/${outName}_bg.wasm ...`,
  );
  const result = spawnSync('wasm-pack', args, {
    cwd: projectRoot,
    env,
    stdio: 'inherit',
  });
  return result.status ?? 1;
}

const force = process.argv.includes('--force');
const devProfile = process.argv.includes('--dev');
const env = buildEnvWithCargo();

if (!force && isWasmUpToDate()) {
  console.log('[wasm:build] public/wasm đã cập nhật mới nhất.');
  process.exit(0);
}

process.exit(runWasmPack(env, devProfile));
