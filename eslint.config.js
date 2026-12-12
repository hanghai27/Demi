import js from '@eslint/js';
import globals from 'globals';

const scriptFiles = ['scripts/**/*.mjs'];

export default [
  {
    ignores: ['dist/**', 'node_modules/**', 'public/wasm/**', '**/*.ts', '**/*.tsx'],
  },
  {
    files: scriptFiles,
    languageOptions: {
      ecmaVersion: 'latest',
      sourceType: 'module',
      globals: globals.node,
    },
    rules: {
      ...js.configs.recommended.rules,
      'no-unused-vars': ['error', { ignoreRestSiblings: true }],
    },
  },
];
