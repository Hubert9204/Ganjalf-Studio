# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

# Artifact previews and MCP app frames: the sandboxed preview frame, short-lived preview pages, the React preview compiler and the MCP app frame with its CSP.
#
# A part of routes/inference.py, not a module (its folder has no __init__.py on purpose):
# routes.inference runs this file with its own globals (see _run_part there), so every name used here
# is defined or imported in routes/inference.py or an earlier part. Never import it;
# scripts/inference_split/check_names.py checks that the names resolve.

# Allow tauri origins plus any localhost dev origin; the shell exposes no server resource.
_ARTIFACT_PREVIEW_FRAME_ANCESTORS = (
    "'self' tauri://localhost http://tauri.localhost http://localhost:* http://127.0.0.1:*"
)
_ARTIFACT_PREVIEW_FRAME_STRICT_CSP = (
    "default-src 'none'; "
    "script-src 'unsafe-inline'; "
    "style-src 'unsafe-inline'; "
    "img-src data: blob:; "
    "font-src data:; "
    "media-src data: blob:; "
    "connect-src 'none'; "
    "object-src 'none'; "
    "base-uri 'none'; "
    "form-action 'none'; "
    f"frame-ancestors {_ARTIFACT_PREVIEW_FRAME_ANCESTORS}; "
    "sandbox allow-scripts"
)
_ARTIFACT_PREVIEW_FRAME_NETWORK_CSP = (
    "default-src http: https: data: blob:; "
    "script-src 'unsafe-inline' 'unsafe-eval' http: https: data: blob:; "
    "script-src-elem 'unsafe-inline' http: https: data: blob:; "
    "style-src 'unsafe-inline' http: https: data: blob:; "
    "style-src-elem 'unsafe-inline' http: https: data: blob:; "
    "img-src http: https: data: blob:; "
    "font-src http: https: data: blob:; "
    "media-src http: https: data: blob:; "
    "connect-src http: https: ws: wss: data: blob:; "
    "worker-src http: https: blob:; "
    "object-src 'none'; "
    "base-uri 'none'; "
    "form-action 'none'; "
    f"frame-ancestors {_ARTIFACT_PREVIEW_FRAME_ANCESTORS}; "
    "sandbox allow-scripts"
)
_ARTIFACT_PREVIEW_FRAME_HTML = """<!doctype html>
<html>
  <head><meta charset=\"utf-8\" /></head>
  <body>
    <script>
      (() => {
        const createMemoryStorage = () => {
          const data = new Map();
          return {
            get length() { return data.size; },
            key: (index) => Array.from(data.keys())[index] ?? null,
            getItem: (key) => data.has(String(key)) ? data.get(String(key)) : null,
            setItem: (key, value) => data.set(String(key), String(value)),
            removeItem: (key) => data.delete(String(key)),
            clear: () => data.clear(),
          };
        };
        const installStorageFallback = (name) => {
          try {
            void window[name];
            return;
          } catch {
            // Opaque-origin sandboxed frames throw SecurityError for Web Storage.
          }
          try {
            Object.defineProperty(window, name, {
              value: createMemoryStorage(),
              configurable: true,
            });
          } catch {
            // Leave the sandbox failure contained in the canvas if the
            // browser refuses to shadow the Web Storage accessor.
          }
        };
        const installStorageFallbacks = () => {
          installStorageFallback("localStorage");
          installStorageFallback("sessionStorage");
        };
        // randomUUID is unavailable in this opaque HTTP context. The strict CSP
        // forbids crypto-boot.js, so install the same fallback inline.
        const installRandomUUIDFallback = () => {
          if (!window.crypto || typeof crypto.randomUUID === "function") return;
          const randomByte = () => crypto.getRandomValues(new Uint8Array(1))[0];
          crypto.randomUUID = () =>
            "10000000-1000-4000-8000-100000000000".replace(/[018]/g, (c) =>
              (+c ^ (randomByte() & (15 >> (+c / 4)))).toString(16));
        };
        // Stamp the load this frame was served for. A report still in flight
        // when the canvas is swapped would otherwise be read as the new one's.
        const loadVersion = new URLSearchParams(location.search).get("v") || "";
        const reportBlocked = (event) => {
          parent.postMessage({
            type: "unsloth:artifact-blocked",
            blockedURI: event.blockedURI || "",
            effectiveDirective: event.effectiveDirective || "",
            v: loadVersion,
          }, "*");
        };
        // Runtime errors and console output cross to the parent as plain strings.
        // The parent clips, counts and escapes them; nothing here is trusted.
        const REPORT_MAX_CHARS = 2048;
        // Separate budgets, so a page logging every frame cannot spend the one its crash needs.
        const REPORTS_MAX = { "unsloth:artifact-error": 100, "unsloth:artifact-console": 1000 };
        const reportsLeft = { ...REPORTS_MAX };
        const clip = (value) => String(value).slice(0, REPORT_MAX_CHARS);
        // JSON-like, but stops at the report budget: JSON.stringify would build the whole value first.
        const serialize = (root) => {
          let left = REPORT_MAX_CHARS;
          const seen = new Set();
          const leaf = (out) => {
            left -= out.length;
            return out;
          };
          const walk = (value) => {
            if (left <= 0) return "…";
            if (typeof value === "string") return leaf(JSON.stringify(value.slice(0, left)));
            if (value === null || typeof value !== "object") return leaf(String(value));
            if (seen.has(value)) return leaf("[Circular]");
            seen.add(value);
            const indexed = Array.isArray(value) || ArrayBuffer.isView(value);
            const keys = indexed ? null : Object.keys(value);
            const count = indexed ? value.length : keys.length;
            const parts = [];
            for (let i = 0; i < count; i += 1) {
              if (left <= 0) {
                parts.push("…");
                break;
              }
              // Accessors are shown, not called: a getter may have side effects, and consoles do not run them.
              const field = indexed ? null : Object.getOwnPropertyDescriptor(value, keys[i]);
              const item = indexed ? walk(value[i]) : field && "value" in field ? walk(field.value) : leaf("[Getter]");
              parts.push(indexed ? item : `${JSON.stringify(keys[i])}:${item}`);
              left -= indexed ? 1 : keys[i].length + 4;
            }
            seen.delete(value);
            left -= 2;
            return indexed ? `[${parts.join(",")}]` : `{${parts.join(",")}}`;
          };
          return walk(root);
        };
        const describe = (value) => {
          if (value instanceof Error) return value.stack || `${value.name}: ${value.message}`;
          if (typeof value === "string") return value.slice(0, REPORT_MAX_CHARS);
          try {
            return serialize(value);
          } catch {
            return String(value);
          }
        };
        const report = (fields) => {
          if (!(reportsLeft[fields.type] > 0)) return;
          reportsLeft[fields.type] -= 1;
          parent.postMessage({ ...fields, v: loadVersion }, "*");
        };
        const reportError = (event) => {
          const error = event.error;
          report({
            type: "unsloth:artifact-error",
            message: clip(event.message || (error && error.message) || "Script error"),
            line: event.lineno || 0,
            column: event.colno || 0,
            stack: clip(error && error.stack ? error.stack : ""),
          });
        };
        const reportRejection = (event) => {
          const reason = event.reason;
          report({
            type: "unsloth:artifact-error",
            message: clip(
              reason instanceof Error
                ? `${reason.name}: ${reason.message}`
                : `Unhandled promise rejection: ${describe(reason)}`,
            ),
            line: 0,
            column: 0,
            stack: clip(reason && reason.stack ? reason.stack : ""),
          });
        };
        const captureConsole = () => {
          for (const level of ["error", "warn", "info", "log", "debug"]) {
            const original = console[level];
            console[level] = (...args) => {
              try {
                if (reportsLeft["unsloth:artifact-console"] > 0) report({
                  type: "unsloth:artifact-console",
                  level,
                  text: clip(args.map(describe).join(" ")),
                });
              } catch {
                // A report must never break the page's own logging.
              }
              if (typeof original === "function") original.apply(console, args);
            };
          }
        };
        const annotationFactory = (post) => {
          /* ANNOTATE_JS */
        };
        // No eval under this CSP: the page agent arrives as an inline script, on a one-time key.
        const buildAgent = (() => {
          let apply, create, root, setText, append, detach, random, join, Words;
          try {
            apply = Reflect.apply;
            create = Document.prototype.createElement;
            root = Object.getOwnPropertyDescriptor(Document.prototype, "documentElement").get;
            setText = Object.getOwnPropertyDescriptor(HTMLScriptElement.prototype, "text").set;
            append = Node.prototype.appendChild;
            detach = Element.prototype.remove;
            random = Crypto.prototype.getRandomValues;
            join = Array.prototype.join;
            Words = Uint32Array;
          } catch {
            return () => null;
          }
          return (code) => {
            const parent = apply(root, document, []);
            if (!parent) return null;
            const key = "unslothAgent" + apply(join, apply(random, crypto, [new Words(4)]), ["_"]);
            const script = apply(create, document, ["script"]);
            apply(setText, script, ["window." + key + " = " + code]);
            apply(append, parent, [script]);
            apply(detach, script, []);
            const agent = window[key];
            delete window[key];
            return agent && typeof agent.run === "function" ? agent : null;
          };
        })();
        // Named for canvasStack() in the frontend, which trims from this frame down.
        const unslothRenderArtifact = (html) => {
          installStorageFallbacks();
          document.open();
          // document.open() clears the window's listeners too, and an inline script's
          // error fires during document.write(), so these go between the two.
          window.addEventListener("error", reportError);
          window.addEventListener("unhandledrejection", reportRejection);
          captureConsole();
          document.write(html);
          document.close();
          // Instantiate only on a parent command; the factory predates the page's meta CSP.
          let annotation = null;
          let agent = null;
          const postAnnotation = (message) => parent.postMessage({ source: "unsloth-browser", ...message }, "*");
          window.addEventListener("message", (event) => {
            if (event.source !== parent) return;
            const data = event.data;
            if (!data || data.type !== "unsloth:browser-command") return;
            if (data.command === "annotateInstall") {
              if (!annotation) annotation = annotationFactory(postAnnotation);
            } else if (data.command === "annotate") {
              if (data.on === true) annotation?.start(data.color);
              else annotation?.stop();
            } else if (data.command === "annotateForget") annotation?.forget(Number(data.id));
            else if (data.command === "annotateNumbers") annotation?.number(data.numbers);
            else if (data.command === "agent" && typeof data.id === "string") {
              if (!agent && typeof data.code === "string" && data.code.length <= 262144) agent = buildAgent(data.code);
              postAnnotation({ type: "agent", id: data.id, installed: Boolean(agent), result: agent ? agent.run(data.op || {}) : null });
            }
          });
          postAnnotation({ type: "annotate", event: "ready" });
          // document.open() drops listeners bound before it, so rebind here.
          document.addEventListener("securitypolicyviolation", reportBlocked, true);
        };
        installStorageFallbacks();
        // Survives the document.open() in unslothRenderArtifact(), so once is enough.
        installRandomUUIDFallback();
        window.addEventListener("message", (event) => {
          // The canvas shares this window, so it can post to itself. Only the embedder drives unslothRenderArtifact().
          if (event.source !== parent) return;
          const data = event.data;
          if (!data || data.type !== "unsloth:artifact-html" || typeof data.html !== "string") return;
          unslothRenderArtifact(data.html);
        });
      })();
    </script>
  </body>
</html>"""


def _artifact_preview_frame_html() -> str:
    # Imported at request time: browser also uses the frame-ancestors policy from this module.
    from routes.browser import _ANNOTATE_JS
    return _ARTIFACT_PREVIEW_FRAME_HTML.replace("/* ANNOTATE_JS */", _ANNOTATE_JS, 1)


async def _authenticate_header_or_query(request: Request, token: Optional[str]) -> str:
    """Accepts ?token= (img/iframe cannot send headers); a covering scope needs no key."""
    from auth.authentication import subject_for_header_or_query_token
    return await subject_for_header_or_query_token(request, token)


@studio_router.get("/artifact-preview-frame", include_in_schema = False)
async def artifact_preview_frame(allow_network: bool = False):
    """Serve the opaque sandbox shell for client-side HTML canvases.

    No auth token by design: the URL is readable by the untrusted canvas via
    location.href, and this static shell exposes no server resource (frame-ancestors
    plus the sandbox already gate it), so the CSP is chosen from allow_network alone.
    """

    csp = (
        _ARTIFACT_PREVIEW_FRAME_NETWORK_CSP if allow_network else _ARTIFACT_PREVIEW_FRAME_STRICT_CSP
    )
    return Response(
        content = _artifact_preview_frame_html(),
        media_type = "text/html; charset=utf-8",
        headers = {
            "Cache-Control": "no-store",
            "Content-Security-Policy": csp,
            "Referrer-Policy": "no-referrer",
            "X-Content-Type-Options": "nosniff",
        },
    )


# Chat HTML opened in the user's own browser, at a one-off URL. Same CSP as the in-app frame, so
# the page keeps an opaque origin and the network setting.
_ARTIFACT_PAGE_TTL_SECONDS = 60 * 60
_ARTIFACT_PAGE_MAX_BYTES = 8 * 1024 * 1024
# Per account, so one account cannot evict another's pages; the totals only bound memory.
_ARTIFACT_PAGE_MAX_PAGES = 32
_ARTIFACT_PAGE_MAX_SUBJECT_BYTES = 64 * 1024 * 1024
_ARTIFACT_PAGE_MAX_TOTAL_PAGES = 512
_ARTIFACT_PAGE_MAX_TOTAL_BYTES = 512 * 1024 * 1024
_ARTIFACT_PAGE_SANDBOX = "sandbox allow-scripts allow-modals allow-popups allow-pointer-lock"
# token -> (created, body, allow_network, subject), oldest first.
_artifact_pages: dict[str, tuple[float, bytes, bool, str]] = {}
# Storage and randomUUID fallbacks for the opaque origin, as in _ARTIFACT_PREVIEW_FRAME_HTML.
_ARTIFACT_PAGE_PRELUDE = """<script>(() => {
  const memory = () => { const data = new Map(); return {
    get length() { return data.size; },
    key: (index) => Array.from(data.keys())[index] ?? null,
    getItem: (key) => data.has(String(key)) ? data.get(String(key)) : null,
    setItem: (key, value) => data.set(String(key), String(value)),
    removeItem: (key) => data.delete(String(key)),
    clear: () => data.clear(),
  }; };
  for (const name of ["localStorage", "sessionStorage"]) {
    try { void window[name]; continue; } catch {}
    try { Object.defineProperty(window, name, { value: memory(), configurable: true }); } catch {}
  }
  if (window.crypto && typeof crypto.randomUUID !== "function") {
    const randomByte = () => crypto.getRandomValues(new Uint8Array(1))[0];
    crypto.randomUUID = () => "10000000-1000-4000-8000-100000000000".replace(/[018]/g, (c) =>
      (+c ^ (randomByte() & (15 >> (+c / 4)))).toString(16));
  }
})();</script>"""
# Inserted after a leading doctype (before it means quirks mode), else first. Never after a later
# "<head>": that text may sit in a comment or a script string. The parser opens the head for the
# script and folds a later <html>'s attributes into the root.
# A comment body never contains "-->", so each comment has one match: a lazy `.*?` could also span
# later comments, and a run of `<!---->` without a doctype then backtracks exponentially.
_ARTIFACT_PAGE_PRELUDE_AT = _re.compile(
    r"\A\ufeff?(?:\s|<!--(?:(?!-->).)*-->)*<!doctype[^>]*>", _re.IGNORECASE | _re.DOTALL
)


def _artifact_page_csp(allow_network: bool) -> str:
    base = (
        _ARTIFACT_PREVIEW_FRAME_NETWORK_CSP if allow_network else _ARTIFACT_PREVIEW_FRAME_STRICT_CSP
    )
    directives = [
        part.strip()
        for part in base.split(";")
        if part.strip() and not part.strip().startswith(("frame-ancestors", "sandbox"))
    ]
    return "; ".join([*directives, "frame-ancestors 'none'", _ARTIFACT_PAGE_SANDBOX])


def _artifact_page_with_prelude(html: str) -> str:
    match = _ARTIFACT_PAGE_PRELUDE_AT.match(html)
    at = match.end() if match else 0
    return html[:at] + _ARTIFACT_PAGE_PRELUDE + html[at:]


def _prune_artifact_pages(now: float, subject: str, incoming: int) -> None:
    """Drop expired pages, then the oldest until `incoming` bytes fit the subject's and the total budget."""
    for token, (created, *_) in list(_artifact_pages.items()):
        if now - created > _ARTIFACT_PAGE_TTL_SECONDS:
            _artifact_pages.pop(token, None)

    def mine() -> list[str]:
        return [token for token, entry in _artifact_pages.items() if entry[3] == subject]

    def size(tokens) -> int:
        return sum(len(_artifact_pages[token][1]) for token in tokens)

    own = mine()
    while own and (
        len(own) >= _ARTIFACT_PAGE_MAX_PAGES
        or size(own) + incoming > _ARTIFACT_PAGE_MAX_SUBJECT_BYTES
    ):
        _artifact_pages.pop(own.pop(0))
    while _artifact_pages and (
        len(_artifact_pages) >= _ARTIFACT_PAGE_MAX_TOTAL_PAGES
        or size(_artifact_pages) + incoming > _ARTIFACT_PAGE_MAX_TOTAL_BYTES
    ):
        _artifact_pages.pop(next(iter(_artifact_pages)))


class ArtifactPreviewPageRequest(BaseModel):
    html: str
    allow_network: bool = False


@studio_router.post("/artifact-preview-page", include_in_schema = False)
async def create_artifact_preview_page(
    request: ArtifactPreviewPageRequest, current_subject: str = Depends(get_current_subject)
):
    """Stage chat HTML for the user's own browser; returns the path that serves it."""
    body = _artifact_page_with_prelude(request.html).encode("utf-8")
    if len(body) > _ARTIFACT_PAGE_MAX_BYTES:
        raise HTTPException(status_code = 413, detail = "This page is too large to open")
    now = time.monotonic()
    _prune_artifact_pages(now, current_subject, len(body))
    token = _secrets.token_urlsafe(24)
    _artifact_pages[token] = (now, body, request.allow_network, current_subject)
    return {"path": f"/api/inference/artifact-preview-page/{token}"}


@studio_router.get("/artifact-preview-page/{token}", include_in_schema = False)
async def artifact_preview_page(token: str):
    """Unauthenticated: an outside browser has no Unsloth session, so the token is the capability."""
    entry = _artifact_pages.get(token)
    if entry is None or time.monotonic() - entry[0] > _ARTIFACT_PAGE_TTL_SECONDS:
        _artifact_pages.pop(token, None)
        return Response(
            content = "This preview has expired. Open it again from the chat in Unsloth Studio.",
            status_code = 404,
            media_type = "text/plain; charset=utf-8",
            headers = {"Cache-Control": "no-store"},
        )
    _, body, allow_network, _ = entry
    return Response(
        content = body,
        media_type = "text/html; charset=utf-8",
        headers = {
            "Cache-Control": "no-store",
            "Content-Security-Policy": _artifact_page_csp(allow_network),
            "Referrer-Policy": "no-referrer",
            "X-Content-Type-Options": "nosniff",
        },
    )


from core.inference import react_preview


class ArtifactReactCompileRequest(BaseModel):
    source: str
    lang: Literal["jsx", "tsx"] = "tsx"


@studio_router.post("/artifact-react-compile", include_in_schema = False)
async def compile_artifact_react_preview(
    request: ArtifactReactCompileRequest, current_subject: str = Depends(get_current_subject)
):
    """Compile a chat React component for the preview frame; Node only transpiles, never runs it."""
    if len(request.source.encode("utf-8", "surrogatepass")) > react_preview.MAX_SOURCE_BYTES:
        raise HTTPException(status_code = 413, detail = "This component is too large to preview")
    return await react_preview.compile_react_preview_async(request.source, request.lang)


# A bare "*" is refused: such a template gets the default-deny.
_MCP_APP_DOMAIN_RE = _re.compile(
    r"^(?:(?:https?|wss?)://)?"
    r"(?:\*\.)?"
    r"(?:[a-zA-Z0-9](?:[a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?\.)*"
    r"[a-zA-Z0-9](?:[a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?"
    r"(?::[0-9]{1,5})?$"
)
_MCP_APP_MAX_DOMAINS = 24
# Documents/workers from these schemes inherit this policy and origin; bare "https:" would equal "*".
_MCP_APP_LOCAL_SCHEMES = frozenset({"blob:", "data:"})


def _mcp_app_domains(raw: Optional[str], local_schemes: bool = True) -> list:
    """Non-host entries are dropped: these come from the browser and go into a response header."""
    out = []
    for part in (raw or "").split(","):
        candidate = part.strip()
        if local_schemes and candidate.lower() in _MCP_APP_LOCAL_SCHEMES:
            out.append(candidate.lower())
        elif _MCP_APP_DOMAIN_RE.fullmatch(candidate):
            out.append(candidate)
    return out[:_MCP_APP_MAX_DOMAINS]


def _mcp_app_csp(connect: list, resource: list, frame: list, base_uri: list) -> str:
    none = "'none'"
    directives = {
        "default-src": [],
        "script-src": ["'unsafe-inline'", *resource],
        "style-src": ["'unsafe-inline'", *resource],
        "img-src": ["data:", "blob:", *resource],
        "font-src": ["data:", *resource],
        "media-src": ["data:", "blob:", *resource],
        "connect-src": connect,
        "frame-src": frame,
        "worker-src": ["blob:"] if "blob:" in resource else [],
        "object-src": [],
        "base-uri": base_uri,
        "form-action": [],
        "frame-ancestors": [_ARTIFACT_PREVIEW_FRAME_ANCESTORS],
    }
    policy = [f"{name} {' '.join(srcs) or none}" for name, srcs in directives.items()]
    return "; ".join(policy) + "; sandbox allow-scripts"


@studio_router.get("/mcp-app-frame", include_in_schema = False)
async def mcp_app_frame(
    connect: Optional[str] = None,
    resource: Optional[str] = None,
    frame: Optional[str] = None,
    base_uri: Optional[str] = None,
):
    """Unauthenticated like the canvas shell: no server resource here; calls use the authenticated /ui-tool-call."""
    csp = _mcp_app_csp(
        _mcp_app_domains(connect),
        _mcp_app_domains(resource),
        _mcp_app_domains(frame),
        _mcp_app_domains(base_uri, local_schemes = False),
    )
    return Response(
        content = _artifact_preview_frame_html(),
        media_type = "text/html; charset=utf-8",
        headers = {
            "Cache-Control": "no-store",
            "Content-Security-Policy": csp,
            "Referrer-Policy": "no-referrer",
            "X-Content-Type-Options": "nosniff",
        },
    )
