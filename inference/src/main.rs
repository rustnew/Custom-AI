mod model;

use std::{future::IntoFuture, net::SocketAddr, path::PathBuf, time::Duration};

use anyhow::{Context, Result, bail, ensure};
use clap::Parser;
use tokio::{
    net::TcpListener,
    sync::{mpsc, watch},
};

#[derive(Parser)]
#[command(about = "Qwen3 local sur GPU CUDA avec Candle et la gateway Rust")]
struct Args {
    #[arg(
        long,
        default_value = "/home/rustspeak/neurax-ai-lab/models/Qwen3-4B-Instruct-2507"
    )]
    model: PathBuf,
    #[arg(long, default_value = "127.0.0.1:8080")]
    bind: SocketAddr,
    #[arg(long, default_value_t = 8000, value_parser = clap::value_parser!(u16).range(1..))]
    upstream_port: u16,
    #[arg(long, default_value = "qwen3-4b-instruct")]
    served_model_name: String,
    #[arg(long, default_value_t = 28672, value_parser = clap::value_parser!(u32).range(2..=262144))]
    max_model_len: u32,
    /// Tokens de préfixe réutilisables ; 0 désactive le cache pour comparaison
    #[arg(long, default_value_t = 2048, value_parser = clap::value_parser!(u32).range(0..=8192))]
    prefix_cache_tokens: u32,
}

fn main() -> Result<()> {
    gateway::config::init_logging()?;
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()?;
    let result = runtime.block_on(run());
    // CUDA calls cannot be interrupted by aborting a blocking Tokio task.
    runtime.shutdown_timeout(Duration::from_secs(5));
    result
}

async fn run() -> Result<()> {
    let args = Args::parse();
    ensure!(
        args.bind.port() != args.upstream_port,
        "ports gateway et moteur identiques"
    );
    let upstream = format!("127.0.0.1:{}", args.upstream_port);
    let key = gateway::config::api_key_from_env()?;
    let gateway = gateway::app_with_options(
        &format!("http://{upstream}"),
        key.as_deref(),
        gateway::config::AppOptions::from_env()?,
    )?;
    let public_listener = TcpListener::bind(args.bind)
        .await
        .context("port gateway indisponible")?;
    let engine_listener = TcpListener::bind(&upstream)
        .await
        .context("port moteur indisponible")?;
    let (jobs, mut queue) = mpsc::channel::<inference::Job>(8);
    let status = inference::worker::WorkerStatus::starting();
    let api = inference::router_with_status(
        jobs,
        args.served_model_name,
        args.max_model_len as usize,
        status.clone(),
    );
    let mut worker = tokio::task::spawn_blocking(move || -> Result<()> {
        let mut engine = model::Engine::load(
            &args.model,
            args.max_model_len as usize,
            args.prefix_cache_tokens as usize,
        )?;
        status.mark_ready();
        tracing::info!("modèle prêt");
        inference::worker::run_worker(&mut engine, &mut queue, &status)
            .map_err(anyhow::Error::msg)?;
        Ok(())
    });
    tracing::info!(address = %public_listener.local_addr()?, "gateway démarrée ; readiness attend le modèle");
    let (stop, stopped) = watch::channel(false);
    let engine_stopped = stopped.clone();
    let mut public_server = Box::pin(
        axum::serve(public_listener, gateway)
            .with_graceful_shutdown(async move {
                let mut stopped = stopped;
                let _ = stopped.wait_for(|value| *value).await;
            })
            .into_future(),
    );
    let mut engine_server = Box::pin(
        axum::serve(engine_listener, api)
            .with_graceful_shutdown(async move {
                let mut stopped = engine_stopped;
                let _ = stopped.wait_for(|value| *value).await;
            })
            .into_future(),
    );
    tokio::select! {
        result = &mut public_server => return result.context("gateway interrompue"),
        result = &mut engine_server => return result.context("API moteur interrompue"),
        result = &mut worker => { result.context("thread GPU interrompu")??; bail!("moteur arrêté"); },
        () = gateway::shutdown_signal() => {},
    }
    tracing::info!("arrêt demandé ; délai de drainage de 30 secondes");
    let _ = stop.send(true);
    match tokio::time::timeout(Duration::from_secs(30), async {
        let (public, engine) = tokio::join!(&mut public_server, &mut engine_server);
        public.context("arrêt gateway")?;
        engine.context("arrêt moteur HTTP")?;
        worker.await.context("arrêt thread GPU")??;
        Ok::<(), anyhow::Error>(())
    })
    .await
    {
        Ok(result) => result?,
        Err(_) => tracing::warn!("délai de drainage dépassé ; requêtes restantes interrompues"),
    }
    Ok(())
}
