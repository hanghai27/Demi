import { createRoot } from 'react-dom/client';
import App from './App.jsx';
import './index.css';

createRoot(document.getElementById('root')!).render(<App />);

if (import.meta.env.PROD && 'serviceWorker' in navigator) {
  window.addEventListener('load', () => {
    navigator.serviceWorker.register(`${import.meta.env.BASE_URL}sw.js`, {
      scope: import.meta.env.BASE_URL,
    }).then(() => navigator.serviceWorker.ready).then((registration) => {
      const basePath = new URL(import.meta.env.BASE_URL, window.location.origin).pathname;
      const assets = performance.getEntriesByType('resource')
        .map((entry) => entry.name)
        .filter((value) => {
          try {
            const url = new URL(value);
            return url.origin === window.location.origin &&
              url.pathname.startsWith(basePath) &&
              /\\.(?:js|css|mjs|wasm)$/i.test(url.pathname);
          } catch {
            return false;
          }
        });
      registration.active?.postMessage({ type: 'PRECACHE_ASSETS', urls: assets });
    }).catch((error) => {
      console.warn('Demi: không thể đăng ký bộ nhớ ứng dụng.', error);
    });
  });
}
