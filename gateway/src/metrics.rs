use std::{
    fmt::Write,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
    time::Instant,
};

use axum::{
    body::Body,
    extract::{Request, State},
    middleware::Next,
    response::Response,
};
use futures_util::StreamExt;

#[derive(Default)]
pub(crate) struct Metrics {
    responses: [AtomicU64; 6],
    in_flight: AtomicU64,
    header_micros: AtomicU64,
    headers_count: AtomicU64,
    body_errors: AtomicU64,
}

impl Metrics {
    pub(crate) fn render(&self) -> String {
        let mut text = String::from(
            "# HELP custom_ai_gateway_responses_total API responses by HTTP status class (headers received).\n# TYPE custom_ai_gateway_responses_total counter\n",
        );
        for class in 1..=5 {
            let _ = writeln!(
                text,
                "custom_ai_gateway_responses_total{{status_class=\"{class}xx\"}} {}",
                self.responses[class].load(Ordering::Relaxed)
            );
        }
        let _ = writeln!(
            text,
            "# HELP custom_ai_gateway_in_flight API requests whose response body is still open.\n# TYPE custom_ai_gateway_in_flight gauge\ncustom_ai_gateway_in_flight {}",
            self.in_flight.load(Ordering::Relaxed)
        );
        let _ = writeln!(
            text,
            "# HELP custom_ai_gateway_response_headers_seconds Time to response headers, including queue and prefill.\n# TYPE custom_ai_gateway_response_headers_seconds summary\ncustom_ai_gateway_response_headers_seconds_sum {}\ncustom_ai_gateway_response_headers_seconds_count {}",
            self.header_micros.load(Ordering::Relaxed) as f64 / 1_000_000.0,
            self.headers_count.load(Ordering::Relaxed)
        );
        let _ = writeln!(
            text,
            "# HELP custom_ai_gateway_body_errors_total Transport errors while reading response bodies (excludes application errors inside SSE).\n# TYPE custom_ai_gateway_body_errors_total counter\ncustom_ai_gateway_body_errors_total {}",
            self.body_errors.load(Ordering::Relaxed)
        );
        text
    }
}

struct InFlight(Arc<Metrics>);

impl Drop for InFlight {
    fn drop(&mut self) {
        self.0.in_flight.fetch_sub(1, Ordering::Relaxed);
    }
}

pub(crate) async fn observe(
    State(metrics): State<Arc<Metrics>>,
    request: Request,
    next: Next,
) -> Response {
    metrics.in_flight.fetch_add(1, Ordering::Relaxed);
    let guard = InFlight(metrics.clone());
    let started = Instant::now();
    let response = next.run(request).await;
    let status = response.status().as_u16();
    metrics.responses[usize::from(status / 100).min(5)].fetch_add(1, Ordering::Relaxed);
    metrics.header_micros.fetch_add(
        started.elapsed().as_micros().min(u128::from(u64::MAX)) as u64,
        Ordering::Relaxed,
    );
    metrics.headers_count.fetch_add(1, Ordering::Relaxed);
    // Never log prompts, query strings, credentials or arbitrary URL paths.
    tracing::info!(
        status,
        response_headers_ms = started.elapsed().as_millis() as u64,
        "API response headers"
    );
    let (parts, body) = response.into_parts();
    let stream = futures_util::stream::unfold(
        (body.into_data_stream(), guard),
        |(mut body, guard)| async move {
            let frame = body.next().await?;
            if frame.is_err() {
                guard.0.body_errors.fetch_add(1, Ordering::Relaxed);
            }
            Some((frame, (body, guard)))
        },
    );
    Response::from_parts(parts, Body::from_stream(stream))
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{
        Router,
        body::to_bytes,
        http::{Request, StatusCode},
        middleware,
        routing::get,
    };
    use tower::ServiceExt;

    #[tokio::test]
    async fn streaming_request_remains_in_flight_until_the_body_is_dropped() {
        let metrics = Arc::new(Metrics::default());
        let app = Router::new()
            .route(
                "/v1/chat/completions",
                get(|| async {
                    Body::from_stream(futures_util::stream::pending::<
                        Result<&'static str, std::io::Error>,
                    >())
                }),
            )
            .route_layer(middleware::from_fn_with_state(metrics.clone(), observe));
        let response = app
            .oneshot(
                Request::get("/v1/chat/completions?private=secret")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(metrics.in_flight.load(Ordering::Relaxed), 1);
        assert!(metrics.render().contains("status_class=\"2xx\"} 1"));
        assert!(!metrics.render().contains("private"));
        drop(response);
        assert_eq!(metrics.in_flight.load(Ordering::Relaxed), 0);
    }

    #[tokio::test]
    async fn body_transport_errors_are_counted_and_release_the_gauge() {
        let metrics = Arc::new(Metrics::default());
        let app = Router::new()
            .route(
                "/v1/chat/completions",
                get(|| async {
                    Body::from_stream(futures_util::stream::once(async {
                        Err::<&'static str, _>(std::io::Error::other("disconnected"))
                    }))
                }),
            )
            .route_layer(middleware::from_fn_with_state(metrics.clone(), observe));
        let response = app
            .oneshot(
                Request::get("/v1/chat/completions")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert!(to_bytes(response.into_body(), 1024).await.is_err());
        assert_eq!(metrics.body_errors.load(Ordering::Relaxed), 1);
        assert_eq!(metrics.in_flight.load(Ordering::Relaxed), 0);
    }
}
