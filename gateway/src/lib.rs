use std::{sync::Arc, time::Duration};

use anyhow::{Context, Result, ensure};
use axum::{
    Router,
    body::{Body, Bytes},
    extract::{OriginalUri, State},
    http::{HeaderMap, HeaderValue, Method, StatusCode, header},
    middleware,
    response::{IntoResponse, Response},
    routing::{any, get},
};
use futures_util::StreamExt;

pub mod config;
mod metrics;
use config::AppOptions;

struct AppState {
    client: reqwest::Client,
    upstream: String,
    authorization: Option<HeaderValue>,
    options: AppOptions,
    permits: Arc<tokio::sync::Semaphore>,
}

/// Construit la gateway sans ouvrir de socket, afin de pouvoir la tester.
pub fn app(upstream: &str, api_key: Option<&str>) -> Result<Router> {
    app_with_options(upstream, api_key, AppOptions::default())
}

pub fn app_with_options(
    upstream: &str,
    api_key: Option<&str>,
    options: AppOptions,
) -> Result<Router> {
    options.validate()?;
    let url = reqwest::Url::parse(upstream).context("VLLM_UPSTREAM_URL invalide")?;
    ensure!(
        matches!(url.scheme(), "http" | "https")
            && url.host_str().is_some()
            && url.username().is_empty()
            && url.password().is_none()
            && url.query().is_none()
            && url.fragment().is_none(),
        "VLLM_UPSTREAM_URL doit être une URL HTTP(S) sans identifiants, paramètres ni fragment"
    );
    let authorization = api_key
        .map(|key| {
            ensure!(
                !key.trim().is_empty(),
                "GATEWAY_API_KEY ne doit pas être vide"
            );
            HeaderValue::from_str(&format!("Bearer {key}"))
                .context("GATEWAY_API_KEY contient des caractères interdits")
        })
        .transpose()?;
    let state = Arc::new(AppState {
        client: reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(5))
            .redirect(reqwest::redirect::Policy::none())
            .build()?,
        upstream: url.as_str().trim_end_matches('/').to_owned(),
        authorization,
        permits: Arc::new(tokio::sync::Semaphore::new(options.max_in_flight)),
        options,
    });

    let metrics = Arc::new(metrics::Metrics::default());
    let metrics_state = state.clone();
    let api =
        Router::new()
            .route("/v1/{*path}", any(proxy))
            .route_layer(middleware::from_fn_with_state(
                metrics.clone(),
                metrics::observe,
            ));

    Ok(Router::new()
        .route("/healthz", get(|| async { "ok" }))
        .route("/readyz", get(ready))
        .route(
            "/metrics",
            get(move || {
                let metrics = metrics.clone();
                let state = metrics_state.clone();
                async move {
                    let ready = u8::from(upstream_ready(&state).await);
                    (
                        [(
                            header::CONTENT_TYPE,
                            "text/plain; version=0.0.4; charset=utf-8",
                        )],
                        format!("{}# HELP custom_ai_gateway_upstream_ready Whether the inference engine is ready.\n# TYPE custom_ai_gateway_upstream_ready gauge\ncustom_ai_gateway_upstream_ready {ready}\n", metrics.render()),
                    )
                }
            }),
        )
        .merge(api)
        .with_state(state))
}

async fn ready(State(state): State<Arc<AppState>>) -> Response {
    if upstream_ready(&state).await {
        "ok".into_response()
    } else {
        (
            StatusCode::SERVICE_UNAVAILABLE,
            "inference upstream not ready",
        )
            .into_response()
    }
}

async fn upstream_ready(state: &AppState) -> bool {
    state
        .client
        .get(format!("{}/health", state.upstream))
        .timeout(Duration::from_secs(3))
        .send()
        .await
        .is_ok_and(|response| response.status().is_success())
}

async fn proxy(
    State(state): State<Arc<AppState>>,
    OriginalUri(uri): OriginalUri,
    method: Method,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    if let Some(expected) = &state.authorization
        && headers.get(header::AUTHORIZATION) != Some(expected)
    {
        return (
            StatusCode::UNAUTHORIZED,
            [(header::WWW_AUTHENTICATE, "Bearer")],
            "missing or invalid bearer token",
        )
            .into_response();
    }

    let Ok(permit) = state.permits.clone().try_acquire_owned() else {
        return (
            StatusCode::TOO_MANY_REQUESTS,
            [(header::RETRY_AFTER, "1")],
            "gateway concurrency limit reached",
        )
            .into_response();
    };

    // OriginalUri préserve les échappements du chemin et les paramètres d'URL.
    let path = uri.path_and_query().map_or("/", |value| value.as_str());
    let url = format!("{}{path}", state.upstream);
    let mut request = state.client.request(method, url).body(body);
    // La clé publique de la gateway reste locale ; elle n'est pas envoyée à vLLM.
    for name in [header::CONTENT_TYPE, header::ACCEPT] {
        if let Some(value) = headers.get(&name) {
            request = request.header(name, value);
        }
    }

    let upstream =
        match tokio::time::timeout(state.options.response_header_timeout, request.send()).await {
            Ok(result) => result,
            Err(_) => {
                return (
                    StatusCode::GATEWAY_TIMEOUT,
                    "inference response headers timed out",
                )
                    .into_response();
            }
        };
    match upstream {
        Ok(upstream) => {
            let status = upstream.status();
            let mut headers = upstream.headers().clone();
            remove_connection_headers(&mut headers);
            // Keep the admission permit until the stream ends or the client disconnects.
            let body = futures_util::stream::unfold(
                (upstream.bytes_stream(), permit),
                |(mut stream, permit)| async move {
                    stream.next().await.map(|chunk| (chunk, (stream, permit)))
                },
            );
            let mut response = Response::new(Body::from_stream(body));
            *response.status_mut() = status;
            *response.headers_mut() = headers;
            response
        }
        Err(error) => {
            tracing::error!(
                connect_error = error.is_connect(),
                timeout = error.is_timeout(),
                "upstream request failed"
            );
            (StatusCode::BAD_GATEWAY, "inference upstream unreachable").into_response()
        }
    }
}

/// Stop accepting connections, then allow active responses at most 30 seconds.
pub async fn serve(listener: tokio::net::TcpListener, app: Router) -> Result<()> {
    use std::future::IntoFuture;
    let (stop, mut stopped) = tokio::sync::watch::channel(false);
    let mut server = Box::pin(
        axum::serve(listener, app)
            .with_graceful_shutdown(async move {
                let _ = stopped.wait_for(|value| *value).await;
            })
            .into_future(),
    );
    tokio::select! {
        result = &mut server => return result.context("serveur HTTP interrompu"),
        () = shutdown_signal() => {},
    }
    let _ = stop.send(true);
    match tokio::time::timeout(Duration::from_secs(30), &mut server).await {
        Ok(result) => result.context("arrêt HTTP"),
        Err(_) => {
            tracing::warn!("délai de drainage HTTP dépassé");
            Ok(())
        }
    }
}

fn remove_connection_headers(headers: &mut HeaderMap) {
    // Connection peut nommer d'autres en-têtes valables pour une seule connexion.
    let connection_headers: Vec<_> = headers
        .get_all(header::CONNECTION)
        .iter()
        .filter_map(|value| value.to_str().ok())
        .flat_map(|value| value.split(','))
        .filter_map(|name| header::HeaderName::from_bytes(name.trim().as_bytes()).ok())
        .collect();
    for name in connection_headers {
        headers.remove(name);
    }
    for name in [
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailer",
        "transfer-encoding",
        "upgrade",
    ] {
        headers.remove(name);
    }
}

/// Signaux d'arrêt partagés par le serveur autonome et la CLI locale.
pub async fn shutdown_signal() {
    let ctrl_c = async { tokio::signal::ctrl_c().await.expect("signal Ctrl+C") };
    #[cfg(unix)]
    let terminate = async {
        tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
            .expect("signal SIGTERM")
            .recv()
            .await;
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        () = ctrl_c => {},
        _ = terminate => {},
    }
}
