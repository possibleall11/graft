//! Local loopback-only Axum 0.8 + Reqwest 0.13 HTTP/SSE Sawtooth Proxy Server.
//!
//! Features:
//! - Strictly binds loopback addresses only (`127.0.0.1` / `::1`).
//! - Intercepts `POST /v1/responses`, `POST /v1/chat/completions`, and `POST /v1/messages`
//!   for epoch-pinned sawtooth context rewriting.
//! - Transparent pass-through for all other `/v1/*` routes (e.g. `GET /v1/models`,
//!   `GET /v1/responses/{id}`, `POST /v1/messages/count_tokens`).
//! - Local read-only health endpoint `GET /_graft/health`.
//! - Pure SSE streaming passthrough (`Body::from_stream`) without buffering or mutating chunks.
//! - Proper hop-by-hop header stripping (`host`, `content-length`, `transfer-encoding`,
//!   `connection`, etc.) and strict secret hygiene (never logs `authorization` / `x-api-key`).
//! - Clean graceful shutdown handle (`ProxyHandle`) via `tokio::sync::watch`.

use std::collections::HashSet;
use std::net::{IpAddr, SocketAddr};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

use axum::body::Body;
use axum::extract::{DefaultBodyLimit, State};
use axum::http::{HeaderMap, HeaderName, HeaderValue, Method, Request, Response, StatusCode, Uri};
use axum::response::IntoResponse;
use axum::routing::{any, get};
use axum::{Json, Router};
use bytes::Bytes;
use futures_util::TryStreamExt;
use http_body_util::{BodyExt, LengthLimitError, Limited};
use serde::Serialize;
use tokio::net::TcpListener;
use tokio::sync::watch;
use tracing::{debug, info, warn};

use crate::sawtooth::{
    ApiFormat, BriefProvider, NoopBriefProvider, RewriteContext, SawtoothRewriter,
};
use crate::telemetry::{ProxyTelemetryState, SawtoothConfig};
use crate::{ProxyError, Result, DEFAULT_BIND_ADDR, VERSION};

/// Maximum incoming request body size (64 MiB) enforced strictly when buffering request bodies
/// so long coding contexts work while unbounded memory exhaustion (DoS) is rejected with HTTP 413.
pub const MAX_REQUEST_BODY_BYTES: usize = 64 * 1024 * 1024;

/// Connect timeout for outbound upstream connections. We intentionally do NOT set a total
/// request timeout because long reasoning / streaming LLM responses can run for many minutes.
const UPSTREAM_CONNECT_TIMEOUT: Duration = Duration::from_secs(30);

/// Internal Graft routing headers stripped before forwarding upstream.
const INTERNAL_GRAFT_HEADERS: &[&str] = &["x-graft-workspace", "x-graft-session-id"];

/// Sensitive header names whose values must ALWAYS be redacted if headers are ever logged.
const SENSITIVE_HEADER_NAMES: &[&str] = &[
    "authorization",
    "proxy-authorization",
    "x-api-key",
    "api-key",
    "x-auth-token",
    "cookie",
    "set-cookie",
];

/// Standard RFC 7230 / HTTP/1.1 hop-by-hop headers (plus `host` and `content-length`).
const STRIPPED_HOP_BY_HOP_HEADERS: &[&str] = &[
    "host",
    "content-length",
    "transfer-encoding",
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailers",
    "upgrade",
];

/// Startup configuration for `ProxyServer`.
#[derive(Debug, Clone)]
pub struct ProxyServerConfig {
    /// Loopback socket address to listen on (default `127.0.0.1:7788`; use `127.0.0.1:0` in tests).
    pub bind_addr: SocketAddr,
    /// Dynamic runtime Sawtooth configuration.
    pub sawtooth: SawtoothConfig,
    /// Maximum incoming request body size in bytes (default `MAX_REQUEST_BODY_BYTES` = 64 MiB).
    pub max_request_body_bytes: usize,
}

impl Default for ProxyServerConfig {
    fn default() -> Self {
        Self {
            bind_addr: DEFAULT_BIND_ADDR
                .parse()
                .expect("DEFAULT_BIND_ADDR is a valid SocketAddr"),
            sawtooth: SawtoothConfig::default(),
            max_request_body_bytes: MAX_REQUEST_BODY_BYTES,
        }
    }
}

/// Monotonic per-instance counter used to mint distinct RFC 9110 `Via` pseudonyms for each
/// `ProxyServer` instance so multi-hop and DNS-aliased self-loops are broken on first re-entry.
static NEXT_PROXY_INSTANCE_ID: AtomicU64 = AtomicU64::new(1);

#[derive(Clone)]
struct AppState {
    client: reqwest::Client,
    rewriter: Arc<SawtoothRewriter>,
    telemetry: ProxyTelemetryState,
    bind_addr: SocketAddr,
    max_request_body_bytes: usize,
    via_pseudonym: String,
}

#[derive(Debug, Serialize)]
struct HealthResponse {
    status: &'static str,
    version: &'static str,
    running: bool,
    bind_addr: String,
    enabled: bool,
    current_epoch: u64,
    total_requests: u64,
    folded_requests: u64,
    total_tokens_saved: u64,
}

/// Running local proxy server handle supporting live telemetry, config updates, manual fold
/// triggering, and clean graceful shutdown.
pub struct ProxyHandle {
    bind_addr: SocketAddr,
    telemetry: ProxyTelemetryState,
    rewriter: Arc<SawtoothRewriter>,
    shutdown_tx: watch::Sender<bool>,
    join_handle: Option<tokio::task::JoinHandle<()>>,
}

impl ProxyHandle {
    /// Actual local loopback `SocketAddr` bound by the proxy (especially useful with port `0`).
    pub fn bind_addr(&self) -> SocketAddr {
        self.bind_addr
    }

    /// HTTP base URL of this local proxy (e.g. `http://127.0.0.1:7788`).
    pub fn base_url(&self) -> String {
        format!("http://{}", self.bind_addr)
    }

    /// Live telemetry, config, and event broadcast handle.
    pub fn telemetry(&self) -> &ProxyTelemetryState {
        &self.telemetry
    }

    /// Underlying `SawtoothRewriter` for inspecting or clearing epoch state.
    pub fn rewriter(&self) -> &Arc<SawtoothRewriter> {
        &self.rewriter
    }

    /// Trigger an immediate fold on the next eligible LLM request.
    pub fn trigger_manual_fold(&self) {
        self.telemetry.trigger_manual_fold();
    }

    /// Signal graceful shutdown and wait for the server task to finish cleanly.
    pub async fn shutdown(mut self) -> Result<()> {
        let _ = self.shutdown_tx.send(true);
        if let Some(handle) = self.join_handle.take() {
            handle
                .await
                .map_err(|e| ProxyError::TaskJoin(e.to_string()))?;
        }
        Ok(())
    }
}

impl Drop for ProxyHandle {
    fn drop(&mut self) {
        let _ = self.shutdown_tx.send(true);
    }
}

/// Local HTTP/SSE Sawtooth Proxy Server builder & launcher.
pub struct ProxyServer;

impl ProxyServer {
    /// Start the loopback-only HTTP proxy server using a default `NoopBriefProvider`.
    pub async fn start_standalone(config: ProxyServerConfig) -> Result<ProxyHandle> {
        Self::start(config, Arc::new(NoopBriefProvider), None).await
    }

    /// Start the loopback-only HTTP proxy server backed by `brief_provider` and an optional
    /// pre-created `ProxyTelemetryState`.
    pub async fn start(
        config: ProxyServerConfig,
        brief_provider: Arc<dyn BriefProvider>,
        telemetry: Option<ProxyTelemetryState>,
    ) -> Result<ProxyHandle> {
        validate_loopback(config.bind_addr)?;

        let listener = TcpListener::bind(config.bind_addr).await?;
        let actual_addr = listener.local_addr()?;

        let telemetry_state = telemetry
            .unwrap_or_else(|| ProxyTelemetryState::new(actual_addr.to_string(), config.sawtooth));
        telemetry_state.set_running(true, Some(actual_addr.to_string()));

        // Disable automatic response decompression so raw upstream bytes (and any original
        // content-encoding headers) pass through untouched without mismatch or buffering.
        // Disable redirects so auth headers are never forwarded to an unexpected host.
        let client = reqwest::Client::builder()
            .no_gzip()
            .redirect(reqwest::redirect::Policy::none())
            .connect_timeout(UPSTREAM_CONNECT_TIMEOUT)
            .build()?;

        let max_request_body_bytes = config.max_request_body_bytes.max(1);
        let instance_id = NEXT_PROXY_INSTANCE_ID.fetch_add(1, Ordering::Relaxed);
        let via_pseudonym = format!("graft-{:x}-{instance_id:x}", std::process::id());
        let rewriter = Arc::new(SawtoothRewriter::new(brief_provider));
        let app_state = AppState {
            client,
            rewriter: Arc::clone(&rewriter),
            telemetry: telemetry_state.clone(),
            bind_addr: actual_addr,
            max_request_body_bytes,
            via_pseudonym,
        };

        let router = build_router(app_state, max_request_body_bytes);
        let (shutdown_tx, mut shutdown_rx) = watch::channel(false);
        let telemetry_on_stop = telemetry_state.clone();

        info!(bind_addr = %actual_addr, "graft-proxy listening on loopback");

        let join_handle = tokio::spawn(async move {
            let serve_res = axum::serve(listener, router)
                .with_graceful_shutdown(async move {
                    while !*shutdown_rx.borrow() {
                        if shutdown_rx.changed().await.is_err() {
                            break;
                        }
                    }
                })
                .await;

            if let Err(err) = serve_res {
                warn!(error = %err, "graft-proxy server terminated with error");
            }
            telemetry_on_stop.set_running(false, None);
            info!(bind_addr = %actual_addr, "graft-proxy stopped");
        });

        Ok(ProxyHandle {
            bind_addr: actual_addr,
            telemetry: telemetry_state,
            rewriter,
            shutdown_tx,
            join_handle: Some(join_handle),
        })
    }
}

fn validate_loopback(addr: SocketAddr) -> Result<()> {
    if !addr.ip().is_loopback() {
        return Err(ProxyError::NonLoopbackBind(addr));
    }
    Ok(())
}

fn build_router(state: AppState, max_request_body_bytes: usize) -> Router {
    Router::new()
        .route("/_graft/health", get(health_handler))
        .route("/v1/responses", any(responses_handler))
        .route("/v1/chat/completions", any(chat_completions_handler))
        .route("/v1/messages", any(anthropic_messages_handler))
        .route("/v1/{*rest}", any(v1_passthrough_handler))
        .layer(DefaultBodyLimit::max(max_request_body_bytes))
        .with_state(state)
}

async fn health_handler(State(state): State<AppState>) -> Json<HealthResponse> {
    let snap = state.telemetry.snapshot();
    let cfg = state.telemetry.config();
    Json(HealthResponse {
        status: "ok",
        version: VERSION,
        running: snap.running,
        bind_addr: snap.bind_addr,
        enabled: cfg.enabled,
        current_epoch: snap.current_epoch,
        total_requests: snap.total_requests,
        folded_requests: snap.folded_requests,
        total_tokens_saved: snap.total_tokens_saved,
    })
}

async fn responses_handler(
    State(state): State<AppState>,
    req: Request<Body>,
) -> Response<Body> {
    if req.method() == Method::POST {
        handle_rewritable_request(state, req, ApiFormat::OpenAiResponses).await
    } else {
        handle_passthrough_request(state, req, UpstreamTarget::OpenAi).await
    }
}

async fn chat_completions_handler(
    State(state): State<AppState>,
    req: Request<Body>,
) -> Response<Body> {
    if req.method() == Method::POST {
        handle_rewritable_request(state, req, ApiFormat::OpenAiChatCompletions).await
    } else {
        handle_passthrough_request(state, req, UpstreamTarget::OpenAi).await
    }
}

async fn anthropic_messages_handler(
    State(state): State<AppState>,
    req: Request<Body>,
) -> Response<Body> {
    if req.method() == Method::POST {
        handle_rewritable_request(state, req, ApiFormat::AnthropicMessages).await
    } else {
        handle_passthrough_request(state, req, UpstreamTarget::Anthropic).await
    }
}

async fn v1_passthrough_handler(
    State(state): State<AppState>,
    req: Request<Body>,
) -> Response<Body> {
    let target = choose_passthrough_target(req.uri().path(), req.headers());
    handle_passthrough_request(state, req, target).await
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum UpstreamTarget {
    OpenAi,
    Anthropic,
}

fn choose_passthrough_target(path: &str, headers: &HeaderMap) -> UpstreamTarget {
    if path.starts_with("/v1/messages") {
        return UpstreamTarget::Anthropic;
    }
    if headers.contains_key("anthropic-version")
        || (headers.contains_key("x-api-key") && !headers.contains_key("authorization"))
    {
        return UpstreamTarget::Anthropic;
    }
    UpstreamTarget::OpenAi
}

async fn handle_rewritable_request(
    state: AppState,
    req: Request<Body>,
    format: ApiFormat,
) -> Response<Body> {
    let (parts, body) = req.into_parts();
    let config = state.telemetry.config();
    let target = match format {
        ApiFormat::OpenAiResponses | ApiFormat::OpenAiChatCompletions => UpstreamTarget::OpenAi,
        ApiFormat::AnthropicMessages => UpstreamTarget::Anthropic,
    };

    // Validate Via loop guard, upstream URL construction (including path traversal checks),
    // and direct self-loop aliases BEFORE buffering, rewriting, consuming manual fold, or
    // mutating epoch/telemetry state.
    let upstream_url = match resolve_and_validate_upstream(
        &state,
        &config,
        target,
        &parts.uri,
        &parts.headers,
    ) {
        Ok(url) => url,
        Err(resp) => return resp,
    };

    let raw_bytes = match collect_body_bytes(body, state.max_request_body_bytes).await {
        Ok(b) => b,
        Err(resp) => return resp,
    };

    let session_hint = extract_session_hint(&parts.headers);
    let workspace_hint = extract_header_str(&parts.headers, "x-graft-workspace");
    let shared_manual_fold = if config.enabled {
        Some(state.telemetry.manual_fold_flag())
    } else {
        None
    };

    let rewriter = Arc::clone(&state.rewriter);
    let config_for_rewrite = config.clone();
    let rewrite_res = tokio::task::spawn_blocking(move || {
        rewriter.rewrite_request_with_shared_manual_fold(
            raw_bytes,
            RewriteContext {
                format,
                session_hint: session_hint.as_deref(),
                workspace_hint: workspace_hint.as_deref(),
                force_manual_fold: false,
            },
            &config_for_rewrite,
            shared_manual_fold.as_deref(),
        )
    })
    .await;

    let outcome = match rewrite_res {
        Ok(Ok(outcome)) => outcome,
        Ok(Err(err)) => {
            warn!(error = %err, route = %parts.uri.path(), "sawtooth rewrite failed");
            return proxy_error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                "sawtooth_rewrite_error",
                "failed to compile or apply sawtooth context rewrite",
            );
        }
        Err(join_err) => {
            warn!(error = %join_err, route = %parts.uri.path(), "sawtooth worker join error");
            return proxy_error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                "sawtooth_worker_error",
                "sawtooth rewrite task terminated unexpectedly",
            );
        }
    };

    state.telemetry.record_request(
        outcome.raw_tokens,
        outcome.sent_tokens,
        outcome.epoch_number,
        outcome.folded,
        outcome.brief_refreshed,
    );

    debug!(
        method = %parts.method,
        path = %parts.uri.path(),
        format = format.as_str(),
        raw_tokens = outcome.raw_tokens,
        sent_tokens = outcome.sent_tokens,
        epoch = outcome.epoch_number,
        folded = outcome.folded,
        brief_refreshed = outcome.brief_refreshed,
        headers = ?sanitize_headers_for_log(&parts.headers),
        "forwarding LLM request"
    );

    forward_to_validated_upstream(
        &state,
        &upstream_url,
        parts.method,
        &parts.uri,
        &parts.headers,
        outcome.body,
    )
    .await
}

async fn handle_passthrough_request(
    state: AppState,
    req: Request<Body>,
    target: UpstreamTarget,
) -> Response<Body> {
    let (parts, body) = req.into_parts();
    let config = state.telemetry.config();

    let upstream_url = match resolve_and_validate_upstream(
        &state,
        &config,
        target,
        &parts.uri,
        &parts.headers,
    ) {
        Ok(url) => url,
        Err(resp) => return resp,
    };

    let raw_bytes = match collect_body_bytes(body, state.max_request_body_bytes).await {
        Ok(b) => b,
        Err(resp) => return resp,
    };

    debug!(
        method = %parts.method,
        path = %parts.uri.path(),
        headers = ?sanitize_headers_for_log(&parts.headers),
        "forwarding transparent passthrough request"
    );

    forward_to_validated_upstream(
        &state,
        &upstream_url,
        parts.method,
        &parts.uri,
        &parts.headers,
        raw_bytes,
    )
    .await
}

fn resolve_and_validate_upstream(
    state: &AppState,
    config: &SawtoothConfig,
    target: UpstreamTarget,
    uri: &Uri,
    incoming_headers: &HeaderMap,
) -> std::result::Result<String, Response<Body>> {
    if has_via_self_loop(incoming_headers, &state.via_pseudonym) {
        warn!(path = %uri.path(), "detected recursive proxy loop via Via header");
        return Err(proxy_error_response(
            StatusCode::BAD_GATEWAY,
            "proxy_self_loop",
            "detected recursive proxy loop via Via header",
        ));
    }

    let base_url = match target {
        UpstreamTarget::OpenAi => &config.openai_upstream_base_url,
        UpstreamTarget::Anthropic => &config.anthropic_upstream_base_url,
    };
    let path_and_query = uri
        .path_and_query()
        .map(|pq| pq.as_str())
        .unwrap_or(uri.path());

    let upstream_url = match build_upstream_url(base_url, path_and_query) {
        Ok(url) => url,
        Err(err) => {
            warn!(error = %err, "rejected invalid upstream URL or path");
            return Err(proxy_error_response(
                StatusCode::BAD_GATEWAY,
                "invalid_upstream_url",
                &err.to_string(),
            ));
        }
    };

    if is_self_loop_url(&upstream_url, state.bind_addr) {
        return Err(proxy_error_response(
            StatusCode::BAD_GATEWAY,
            "proxy_self_loop",
            "configured upstream URL points back to graft-proxy itself",
        ));
    }

    Ok(upstream_url)
}

async fn forward_to_validated_upstream(
    state: &AppState,
    upstream_url: &str,
    method: Method,
    uri: &Uri,
    incoming_headers: &HeaderMap,
    body_bytes: Bytes,
) -> Response<Body> {
    let mut outbound_headers = filter_request_headers(incoming_headers);
    append_via_header(&mut outbound_headers, &state.via_pseudonym);
    let mut req_builder = state
        .client
        .request(method, upstream_url)
        .headers(outbound_headers);
    if !body_bytes.is_empty() {
        req_builder = req_builder.body(body_bytes);
    }

    let upstream_resp = match req_builder.send().await {
        Ok(resp) => resp,
        Err(err) => {
            // Sanitize: never log request headers or credentials; reqwest error only carries
            // URL/status/network diagnostics.
            let safe_err = err.without_url();
            warn!(
                path = %uri.path(),
                error = %safe_err,
                "upstream request failed"
            );
            return proxy_error_response(
                StatusCode::BAD_GATEWAY,
                "proxy_upstream_error",
                &format!("upstream connection failed: {safe_err}"),
            );
        }
    };

    let status = upstream_resp.status();
    let response_headers = filter_response_headers(upstream_resp.headers());
    let byte_stream = upstream_resp
        .bytes_stream()
        .map_err(std::io::Error::other);

    let mut builder = Response::builder().status(status);
    if let Some(headers_mut) = builder.headers_mut() {
        *headers_mut = response_headers;
    }

    builder
        .body(Body::from_stream(byte_stream))
        .unwrap_or_else(|_| {
            proxy_error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                "response_build_error",
                "failed to construct streaming proxy response",
            )
        })
}

async fn collect_body_bytes(
    body: Body,
    max_bytes: usize,
) -> std::result::Result<Bytes, Response<Body>> {
    let limited = Limited::new(body, max_bytes);
    match limited.collect().await {
        Ok(collected) => Ok(collected.to_bytes()),
        Err(err) => {
            if err.downcast_ref::<LengthLimitError>().is_some() {
                warn!(max_bytes, "incoming request body exceeded size limit");
                return Err(proxy_error_response(
                    StatusCode::PAYLOAD_TOO_LARGE,
                    "payload_too_large",
                    &format!("request body exceeds maximum allowed size of {max_bytes} bytes"),
                ));
            }
            warn!(error = %err, "failed to read incoming request body");
            Err(proxy_error_response(
                StatusCode::BAD_REQUEST,
                "invalid_request_body",
                "failed to read request body",
            ))
        }
    }
}

fn proxy_error_response(
    status: StatusCode,
    error_type: &str,
    message: &str,
) -> Response<Body> {
    let payload = serde_json::json!({
        "error": {
            "type": error_type,
            "message": message
        }
    });
    (status, Json(payload)).into_response()
}

// =============================================================================
// URL Normalization, Header Stripping & Secret Hygiene
// =============================================================================

/// Combine an upstream `base_url` (with or without trailing `/v1`, query parameters, or
/// fragments) and an incoming `path_and_query` (e.g. `/v1/responses` or `/v1/models?limit=20`)
/// cleanly using `reqwest::Url::parse` without duplicating `/v1/v1` or corrupting query strings.
pub fn build_upstream_url(base_url: &str, path_and_query: &str) -> Result<String> {
    let trimmed_base = base_url.trim();
    let mut url = reqwest::Url::parse(trimmed_base).map_err(|err| {
        ProxyError::InvalidUpstreamUrl(format!("invalid upstream base_url `{base_url}`: {err}"))
    })?;

    if !matches!(url.scheme(), "http" | "https") {
        return Err(ProxyError::InvalidUpstreamUrl(format!(
            "upstream base_url must use http or https scheme, got `{base_url}`"
        )));
    }
    if url.host_str().is_none_or(str::is_empty) {
        return Err(ProxyError::InvalidUpstreamUrl(format!(
            "upstream base_url must contain a non-empty host, got `{base_url}`"
        )));
    }

    // Fragments are never sent over HTTP and must not swallow appended paths.
    url.set_fragment(None);

    if !path_and_query.starts_with('/') {
        return Err(ProxyError::InvalidUpstreamUrl(format!(
            "request path must start with `/`, got `{path_and_query}`"
        )));
    }

    let (req_path, req_query) = match path_and_query.split_once('?') {
        Some((p, q)) => (p, Some(q).filter(|q| !q.is_empty())),
        None => (path_and_query, None),
    };

    validate_no_path_traversal(req_path)?;

    let base_path = url.path().trim_end_matches('/').to_string();
    let base_ends_v1 = base_path == "/v1" || base_path.ends_with("/v1");
    let req_starts_v1 = req_path == "/v1" || req_path.starts_with("/v1/");
    let effective_suffix = if base_ends_v1 && req_starts_v1 {
        &req_path[3..]
    } else {
        req_path
    };

    let joined_path = format!("{base_path}{effective_suffix}");
    if joined_path.is_empty() {
        url.set_path("/");
    } else {
        url.set_path(&joined_path);
    }

    // Post-normalization containment invariant: ensure WHATWG URL path normalization
    // can never escape the configured gateway `base_path` prefix.
    if !base_path.is_empty() {
        let normalized_path = url.path();
        let prefix_with_slash = format!("{base_path}/");
        if normalized_path != base_path && !normalized_path.starts_with(&prefix_with_slash) {
            return Err(ProxyError::InvalidUpstreamUrl(format!(
                "normalized request path escaped base_url prefix `{base_path}`"
            )));
        }
    }

    let base_query = url.query().filter(|q| !q.is_empty()).map(str::to_string);
    match (base_query, req_query) {
        (Some(bq), Some(rq)) => url.set_query(Some(&format!("{bq}&{rq}"))),
        (Some(bq), None) => url.set_query(Some(&bq)),
        (None, Some(rq)) => url.set_query(Some(rq)),
        (None, None) => url.set_query(None),
    }

    Ok(url.into())
}

fn validate_no_path_traversal(req_path: &str) -> Result<()> {
    let lower = req_path.to_ascii_lowercase();
    if req_path.contains('\\') || lower.contains("%5c") {
        return Err(ProxyError::InvalidUpstreamUrl(
            "request path contains forbidden backslash separator".to_string(),
        ));
    }

    // Split on both raw `/` and percent-encoded `%2f` when checking for dot-segments so
    // `..%2f..%2fadmin` and `%2e%2e/%2e%2e/admin` are rejected while legitimate encoded
    // resource IDs like `/v1/models/anthropic%2Fclaude-3.5-sonnet` continue to work.
    let split_ready = lower.replace("%2f", "/");
    for seg in split_ready.split('/') {
        let decoded_dots = seg.replace("%2e", ".");
        if decoded_dots == "." || decoded_dots == ".." {
            return Err(ProxyError::InvalidUpstreamUrl(
                "request path contains forbidden dot-segment traversal".to_string(),
            ));
        }
    }

    Ok(())
}

fn has_via_self_loop(headers: &HeaderMap, via_pseudonym: &str) -> bool {
    for val in headers.get_all("via") {
        if let Ok(s) = val.to_str() {
            for hop in s.split(',') {
                if hop.split_whitespace().any(|tok| tok == via_pseudonym) {
                    return true;
                }
            }
        }
    }
    false
}

fn append_via_header(headers: &mut HeaderMap, via_pseudonym: &str) {
    let entry = format!("1.1 {via_pseudonym}");
    let existing: Vec<String> = headers
        .get_all("via")
        .iter()
        .filter_map(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .collect();

    let combined = if existing.is_empty() {
        entry
    } else {
        format!("{}, {entry}", existing.join(", "))
    };
    if let Ok(val) = HeaderValue::from_str(&combined) {
        headers.insert(HeaderName::from_static("via"), val);
    }
}

/// Returns `true` if `url_str` resolves to the proxy's own loopback listen address/port,
/// blocking direct matches as well as common loopback/unspecified aliases (`0.0.0.0`, `::`,
/// `localhost`, `localhost.`, `*.localhost`, `127.1`, `2130706433`, `[::ffff:127.0.0.1]`,
/// and implicit default ports 80/443).
pub fn is_self_loop_url(url_str: &str, bind_addr: SocketAddr) -> bool {
    let Ok(url) = reqwest::Url::parse(url_str) else {
        return false;
    };
    if url.port_or_known_default() != Some(bind_addr.port()) {
        return false;
    }

    let Some(raw_host) = url.host_str() else {
        return false;
    };

    // IPv6 hosts returned by `Url::host_str()` are bracketed (`[::1]`, `[::ffff:7f00:1]`).
    if let Some(inner_v6) = raw_host
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
    {
        if let Ok(v6) = inner_v6.parse::<std::net::Ipv6Addr>() {
            if v6.is_unspecified() || IpAddr::V6(v6) == bind_addr.ip() {
                return true;
            }
            if let Some(mapped_v4) = v6.to_ipv4_mapped() {
                return mapped_v4.is_unspecified() || IpAddr::V4(mapped_v4) == bind_addr.ip();
            }
        }
        return false;
    }

    // `reqwest::Url::parse` normalizes shorthand/decimal/octal IPv4 aliases (`127.1`,
    // `2130706433`, `0177.0.0.1`) to canonical dotted-quad IPv4 strings.
    if let Ok(v4) = raw_host.parse::<std::net::Ipv4Addr>() {
        if v4.is_unspecified() || IpAddr::V4(v4) == bind_addr.ip() {
            return true;
        }
        if let IpAddr::V6(bind_v6) = bind_addr.ip() {
            if bind_v6.to_ipv4_mapped() == Some(v4) {
                return true;
            }
        }
        return false;
    }

    // Domain hostnames: RFC 6761 reserves `localhost` and `*.localhost` (with optional trailing dots).
    let normalized_domain = raw_host.trim_end_matches('.').to_ascii_lowercase();
    normalized_domain == "localhost" || normalized_domain.ends_with(".localhost")
}

fn collect_connection_nominated_headers(headers: &HeaderMap) -> HashSet<String> {
    let mut nominated = HashSet::new();
    for val in headers.get_all("connection") {
        if let Ok(s) = val.to_str() {
            for token in s.split(',') {
                let name = token.trim().to_ascii_lowercase();
                if !name.is_empty() {
                    nominated.insert(name);
                }
            }
        }
    }
    nominated
}

fn is_hop_by_hop_or_stripped(name_lower: &str, connection_nominated: &HashSet<String>) -> bool {
    STRIPPED_HOP_BY_HOP_HEADERS.contains(&name_lower) || connection_nominated.contains(name_lower)
}

fn filter_request_headers(incoming: &HeaderMap) -> HeaderMap {
    let nominated = collect_connection_nominated_headers(incoming);
    let mut out = HeaderMap::with_capacity(incoming.len());
    for (name, value) in incoming {
        let lower = name.as_str().to_ascii_lowercase();
        if is_hop_by_hop_or_stripped(&lower, &nominated)
            || INTERNAL_GRAFT_HEADERS.contains(&lower.as_str())
        {
            continue;
        }
        out.append(name.clone(), value.clone());
    }
    out
}

fn filter_response_headers(upstream: &HeaderMap) -> HeaderMap {
    let nominated = collect_connection_nominated_headers(upstream);
    let mut out = HeaderMap::with_capacity(upstream.len());
    for (name, value) in upstream {
        let lower = name.as_str().to_ascii_lowercase();
        if is_hop_by_hop_or_stripped(&lower, &nominated) {
            continue;
        }
        out.append(name.clone(), value.clone());
    }
    out
}

fn extract_header_str(headers: &HeaderMap, name: &str) -> Option<String> {
    headers
        .get(name)
        .and_then(|v| v.to_str().ok())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

fn extract_session_hint(headers: &HeaderMap) -> Option<String> {
    for candidate in [
        "x-graft-session-id",
        "x-codex-conversation-id",
        "conversation_id",
        "session_id",
        "x-session-id",
    ] {
        if let Some(val) = extract_header_str(headers, candidate) {
            return Some(val);
        }
    }
    None
}

/// Produce a log-safe representation of HTTP headers with all secret/credential headers
/// (`authorization`, `x-api-key`, `proxy-authorization`, `cookie`, `set-cookie`, etc.)
/// replaced with `"[REDACTED]"`.
pub fn sanitize_headers_for_log(headers: &HeaderMap) -> Vec<(String, String)> {
    let mut sanitized: Vec<(String, String)> = headers
        .iter()
        .map(|(name, value): (&HeaderName, &HeaderValue)| {
            let lower = name.as_str().to_ascii_lowercase();
            let is_sensitive = SENSITIVE_HEADER_NAMES.contains(&lower.as_str())
                || lower.contains("api-key")
                || lower.contains("secret")
                || lower.contains("token")
                || lower.contains("auth");
            let safe_val = if is_sensitive {
                "[REDACTED]".to_string()
            } else {
                value.to_str().unwrap_or("<non-utf8>").to_string()
            };
            (lower, safe_val)
        })
        .collect();
    sanitized.sort();
    sanitized
}
