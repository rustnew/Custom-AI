use anyhow::{Context, Result};

#[tokio::main]
async fn main() -> Result<()> {
    gateway::config::init_logging()?;

    let upstream =
        std::env::var("VLLM_UPSTREAM_URL").unwrap_or_else(|_| "http://127.0.0.1:8000".into());
    let bind_addr = std::env::var("GATEWAY_BIND_ADDR").unwrap_or_else(|_| "0.0.0.0:8080".into());
    let api_key = gateway::config::api_key_from_env()?;
    let app = gateway::app_with_options(
        &upstream,
        api_key.as_deref(),
        gateway::config::AppOptions::from_env()?,
    )?;
    let listener = tokio::net::TcpListener::bind(&bind_addr)
        .await
        .with_context(|| format!("impossible d'écouter sur {bind_addr}"))?;

    tracing::info!("gateway listening on {}", listener.local_addr()?);
    gateway::serve(listener, app).await?;
    Ok(())
}
