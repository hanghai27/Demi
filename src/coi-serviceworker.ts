/* Demi COOP/COEP Isolation Service Worker (TypeScript source) */

interface SwClientLike {
  navigate(url: string): Promise<unknown>;
  readonly url: string;
}

interface SwRegistrationLike {
  unregister(): Promise<boolean>;
}

interface SwClientsLike {
  claim(): Promise<void>;
  matchAll(): Promise<SwClientLike[]>;
}

interface SwExtendableEventLike extends Event {
  waitUntil(promise: Promise<unknown>): void;
}

interface SwMessageEventLike extends Event {
  readonly data?: { readonly type?: string } | null;
}

interface SwFetchEventLike extends Event {
  readonly request: Request;
  respondWith(response: Promise<Response> | Response): void;
}

interface SwGlobalScopeLike {
  readonly location: { readonly origin: string };
  readonly registration: SwRegistrationLike;
  readonly clients: SwClientsLike;
  skipWaiting(): Promise<void>;
  addEventListener(type: 'install', listener: () => void): void;
  addEventListener(type: 'activate', listener: (event: SwExtendableEventLike) => void): void;
  addEventListener(type: 'message', listener: (event: SwMessageEventLike) => void): void;
  addEventListener(type: 'fetch', listener: (event: SwFetchEventLike) => void): void;
}

const sw = globalThis as unknown as SwGlobalScopeLike;

sw.addEventListener('install', () => {
  void sw.skipWaiting();
});

sw.addEventListener('activate', (event: SwExtendableEventLike) => {
  event.waitUntil(sw.clients.claim());
});

sw.addEventListener('message', (event: SwMessageEventLike) => {
  if (event.data && event.data.type === 'deregister') {
    void sw.registration
      .unregister()
      .then(() => sw.clients.matchAll())
      .then((clients) => {
        for (const client of clients) {
          void client.navigate(client.url);
        }
      })
      .catch(() => {});
  }
});

sw.addEventListener('fetch', (event: SwFetchEventLike) => {
  const { request } = event;
  if (request.cache === 'only-if-cached' && request.mode !== 'same-origin') {
    return;
  }

  let requestUrl: URL;
  try {
    requestUrl = new URL(request.url);
  } catch {
    return;
  }

  if (requestUrl.origin !== sw.location.origin) {
    return;
  }

  event.respondWith(
    fetch(request).then((response: Response): Response => {
      if (
        response.status === 0 ||
        response.type === 'opaque' ||
        response.type === 'opaqueredirect'
      ) {
        return response;
      }
      const headers = new Headers(response.headers);
      headers.set('Cross-Origin-Opener-Policy', 'same-origin');
      headers.set('Cross-Origin-Embedder-Policy', 'credentialless');
      if (!headers.has('Cross-Origin-Resource-Policy')) {
        headers.set('Cross-Origin-Resource-Policy', 'same-origin');
      }
      const isNullBodyStatus =
        response.status === 101 ||
        response.status === 204 ||
        response.status === 205 ||
        response.status === 304;
      return new Response(isNullBodyStatus ? null : response.body, {
        status: response.status,
        statusText: response.statusText,
        headers,
      });
    }),
  );
});
