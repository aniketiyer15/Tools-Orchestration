/* ------------------------------------------------------------------ */
/*  SSE (Server-Sent Events) helper                                   */
/*                                                                    */
/*  Works with endpoints that accept a POST and return a text/event-  */
/*  stream response.  Falls back to native EventSource for GET-only   */
/*  endpoints.                                                        */
/* ------------------------------------------------------------------ */

export interface SSEEvent {
  /** Event name (defaults to "message" when the server omits `event:`). */
  event: string;
  /** Raw string data from the `data:` field. */
  data: string;
  /** Parsed JSON if `data` is valid JSON, otherwise `null`. */
  json: unknown | null;
  /** The optional `id:` field sent by the server. */
  id?: string;
}

export interface SSEOptions {
  /** HTTP method. Defaults to "POST". */
  method?: "GET" | "POST";
  /** JSON body string for POST requests. */
  body?: string;
  /** Extra headers. */
  headers?: Record<string, string>;
  /** Called for every parsed event. */
  onEvent?: (event: SSEEvent) => void;
  /** Called when the connection is cleanly closed. */
  onClose?: () => void;
  /** Called when an error occurs. */
  onError?: (error: Error) => void;
  /** AbortSignal so the caller can cancel the stream. */
  signal?: AbortSignal;
}

/**
 * Connects to an SSE endpoint using `fetch` (supports POST bodies) and
 * yields parsed `SSEEvent` objects via a callback.
 *
 * Returns a cleanup function.
 */
export function connectSSE(url: string, opts: SSEOptions): () => void {
  const controller = new AbortController();
  const signal = opts.signal
    ? composeSignals(opts.signal, controller.signal)
    : controller.signal;

  const method = opts.method ?? "POST";

  (async () => {
    try {
      const res = await fetch(url, {
        method,
        headers: {
          "Content-Type": "application/json",
          Accept: "text/event-stream",
          ...opts.headers,
        },
        body: method === "POST" ? opts.body : undefined,
        signal,
      });

      if (!res.ok) {
        const text = await res.text().catch(() => "Unknown error");
        throw new Error(`SSE ${res.status}: ${text}`);
      }

      if (!res.body) {
        throw new Error("Response body is null -- SSE not supported");
      }

      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";

      // Current event being assembled (SSE spec allows multi-line data)
      let currentEvent = "";
      let currentData: string[] = [];
      let currentId: string | undefined;

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;

        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split("\n");
        // Keep the last (potentially incomplete) line in the buffer
        buffer = lines.pop() ?? "";

        for (const rawLine of lines) {
          const line = rawLine.replace("\r", "");
          if (line === "") {
            // Blank line = dispatch the event
            if (currentData.length > 0) {
              const dataStr = currentData.join("\n");
              let json: unknown = null;
              try {
                json = JSON.parse(dataStr);
              } catch {
                /* data is not JSON -- that is fine */
              }
              const sseEvent: SSEEvent = {
                event: currentEvent || "message",
                data: dataStr,
                json,
                id: currentId,
              };
              opts.onEvent?.(sseEvent);
            }
            // Reset
            currentEvent = "";
            currentData = [];
            currentId = undefined;
          } else if (line.startsWith(":")) {
            // Comment -- ignore
          } else if (line.startsWith("event:")) {
            currentEvent = line.slice(6).trim();
          } else if (line.startsWith("data:")) {
            currentData.push(line.slice(5).trimStart());
          } else if (line.startsWith("id:")) {
            currentId = line.slice(3).trim();
          }
        }
      }

      // If there is leftover data in the buffer, try to dispatch
      if (currentData.length > 0) {
        const dataStr = currentData.join("\n");
        let json: unknown = null;
        try {
          json = JSON.parse(dataStr);
        } catch {
          /* not JSON */
        }
        opts.onEvent?.({
          event: currentEvent || "message",
          data: dataStr,
          json,
          id: currentId,
        });
      }

      opts.onClose?.();
    } catch (err: unknown) {
      if (signal.aborted) return; // intentional cancel
      opts.onError?.(err instanceof Error ? err : new Error(String(err)));
    }
  })();

  return () => controller.abort();
}

/* ------------------------------------------------------------------ */
/*  Utility: compose two AbortSignals                                 */
/* ------------------------------------------------------------------ */

function composeSignals(a: AbortSignal, b: AbortSignal): AbortSignal {
  const controller = new AbortController();

  function onAbort() {
    controller.abort();
  }

  if (a.aborted || b.aborted) {
    controller.abort();
    return controller.signal;
  }

  a.addEventListener("abort", onAbort, { once: true });
  b.addEventListener("abort", onAbort, { once: true });

  return controller.signal;
}

/* ------------------------------------------------------------------ */
/*  Convenience: GET-based EventSource wrapper                        */
/* ------------------------------------------------------------------ */

export function connectEventSource(
  url: string,
  opts: {
    onEvent?: (event: SSEEvent) => void;
    onError?: (error: Error) => void;
    onClose?: () => void;
  }
): () => void {
  const source = new EventSource(url);

  source.onmessage = (ev) => {
    let json: unknown = null;
    try {
      json = JSON.parse(ev.data);
    } catch {
      /* not JSON */
    }
    opts.onEvent?.({
      event: ev.type || "message",
      data: ev.data,
      json,
      id: ev.lastEventId || undefined,
    });
  };

  source.onerror = () => {
    if (source.readyState === EventSource.CLOSED) {
      opts.onClose?.();
    } else {
      opts.onError?.(new Error("EventSource connection error"));
    }
  };

  return () => source.close();
}
