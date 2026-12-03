import { createRoot } from 'react-dom/client';
import App from './App.jsx';
import './index.css';

createRoot(document.getElementById('root')!).render(<App />);


function removeLegacyDemiServiceWorker() {
  if (!('serviceWorker' in navigator)) return;

  const legacyScriptPath = new URL(
    `${import.meta.env.BASE_URL}sw.js`,
    window.location.origin
  ).pathname;

  window.addEventListener('load', () => {
    void (async () => {
      try {
        const registrations = await navigator.serviceWorker.getRegistrations();
        const legacyRegistrations = registrations.filter((registration) => {
          const worker = registration.active || registration.waiting || registration.installing;
          if (!worker) return false;

          const scriptUrl = new URL(worker.scriptURL);
          return scriptUrl.origin === window.location.origin &&
            scriptUrl.pathname === legacyScriptPath;
        });

        await Promise.all(
          legacyRegistrations.map((registration) => registration.unregister())
        );

        if ('caches' in window) {
          const cacheNames = await caches.keys();
          await Promise.all(
            cacheNames
              .filter((name) => name.startsWith('demi-shell-'))
              .map((name) => caches.delete(name))
          );
        }
      } catch (error) {
        console.warn('Demi: không thể dọn bộ nhớ Service Worker cũ.', error);
      }
    })();
  });
}

removeLegacyDemiServiceWorker();
