import js from '@eslint/js';
import globals from 'globals';
import eslintReact from '@eslint-react/eslint-plugin';
import reactHooks from 'eslint-plugin-react-hooks';

const sourceFiles = [
  'src/**/*.{js,jsx}',
  'scripts/**/*.{js,mjs}',
];

export default [
  {
    ignores: ['dist/**', 'node_modules/**', '**/*.ts', '**/*.tsx'],
  },
  {
    ...eslintReact.configs.recommended,
    files: sourceFiles,
    languageOptions: {
      ...eslintReact.configs.recommended.languageOptions,
      ecmaVersion: 'latest',
      sourceType: 'module',
      parserOptions: {
        ...eslintReact.configs.recommended.languageOptions.parserOptions,
        ecmaFeatures: { jsx: true },
      },
    },
    plugins: {
      ...eslintReact.configs.recommended.plugins,
      'react-hooks': reactHooks,
    },
    rules: {
      ...js.configs.recommended.rules,
      ...eslintReact.configs.recommended.rules,
      'react-hooks/rules-of-hooks': 'error',
      'react-hooks/exhaustive-deps': 'error',
      'no-unused-vars': ['error', { ignoreRestSiblings: true }],
    },
  },
  {
    files: ['src/**/*.{js,jsx}'],
    languageOptions: {
      globals: globals.browser,
    },
  },
  {
    files: ['src/**/*.{test,spec}.{js,jsx}', 'scripts/**/*.{js,mjs}'],
    languageOptions: {
      globals: globals.node,
    },
  },
  {
    files: ['src/features/learning/learningFeature.jsx'],
    rules: {
      // Some legacy imported records do not have a stable unique key.
      '@eslint-react/no-array-index-key': 'off',
    },
  },
];
