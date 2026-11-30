import tailwindcss from '@tailwindcss/vite';
import react from '@vitejs/plugin-react';
import { readFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { defineConfig, type Plugin } from 'vite';

const projectRoot = path.dirname(fileURLToPath(import.meta.url));
const repositoryName = process.env.GITHUB_REPOSITORY?.split('/')[1];
const isUserOrOrganizationSite = repositoryName?.endsWith('.github.io');

const base =
  process.env.GITHUB_ACTIONS === 'true' &&
  repositoryName &&
  !isUserOrOrganizationSite
    ? `/${repositoryName}/`
    : '/';

function trafficSafetyDataPlugin(): Plugin {
  const dataPath = path.resolve(
    projectRoot,
    'src/data/trafficSafetyData.json'
  );

  return {
    name: 'traffic-safety-data',
    configureServer(server) {
      server.middlewares.use(
        '/trafficSafetyData.json',
        (_request, response, next) => {
          try {
            response.setHeader(
              'Content-Type',
              'application/json; charset=utf-8'
            );
            response.setHeader('Cache-Control', 'no-store');
            response.end(readFileSync(dataPath, 'utf8'));
          } catch (error) {
            next(error);
          }
        }
      );
    },
    generateBundle() {
      this.emitFile({
        type: 'asset',
        fileName: 'trafficSafetyData.json',
        source: readFileSync(dataPath, 'utf8'),
      });
    },
  };
}

export default defineConfig({
  base,
  plugins: [react(), tailwindcss(), trafficSafetyDataPlugin()],
  resolve: {
    alias: {
      '@': path.resolve(projectRoot, 'src'),
    },
  },
  server: {
    hmr: process.env.DISABLE_HMR !== 'true',
    watch: process.env.DISABLE_HMR === 'true' ? null : {},
  },
});
