use std::{path::PathBuf, time::Duration};

use anyhow::{Context, Result, ensure};

#[derive(Clone)]
pub struct AppOptions {
    pub max_in_flight: usize,
    pub response_header_timeout: Duration,
}

impl Default for AppOptions {
    fn default() -> Self {
        Self {
            max_in_flight: 9,
            response_header_timeout: Duration::from_secs(600),
        }
    }
}

impl AppOptions {
    pub fn from_env() -> Result<Self> {
        let defaults = Self::default();
        let options = Self {
            max_in_flight: value("GATEWAY_MAX_IN_FLIGHT", defaults.max_in_flight)?,
            response_header_timeout: Duration::from_secs(value(
                "GATEWAY_HEADER_TIMEOUT_SECONDS",
                defaults.response_header_timeout.as_secs(),
            )?),
        };
        options.validate()?;
        Ok(options)
    }

    pub(crate) fn validate(&self) -> Result<()> {
        ensure!(
            self.max_in_flight > 0 && self.max_in_flight <= 65536,
            "GATEWAY_MAX_IN_FLIGHT doit être compris entre 1 et 65536"
        );
        ensure!(
            !self.response_header_timeout.is_zero(),
            "GATEWAY_HEADER_TIMEOUT_SECONDS doit être positif"
        );
        Ok(())
    }
}

fn value<T: std::str::FromStr>(name: &str, default: T) -> Result<T> {
    match std::env::var(name) {
        Ok(text) => text.parse().map_err(|_| anyhow::anyhow!("{name} invalide")),
        Err(std::env::VarError::NotPresent) => Ok(default),
        Err(error) => Err(error).with_context(|| format!("{name} invalide")),
    }
}

pub fn api_key_from_env() -> Result<Option<String>> {
    let key = std::env::var("GATEWAY_API_KEY").context("GATEWAY_API_KEY invalide");
    let key = match key {
        Ok(key) => Some(key),
        Err(_) if std::env::var_os("GATEWAY_API_KEY").is_none() => None,
        Err(error) => return Err(error),
    };
    let file = std::env::var_os("GATEWAY_API_KEY_FILE").map(PathBuf::from);
    let key = load_api_key(key, file)?;
    if value("GATEWAY_REQUIRE_API_KEY", false)? {
        ensure!(
            key.is_some(),
            "une clé est requise : définir GATEWAY_API_KEY_FILE ou GATEWAY_API_KEY"
        );
    }
    Ok(key)
}

fn load_api_key(key: Option<String>, file: Option<PathBuf>) -> Result<Option<String>> {
    ensure!(
        key.is_none() || file.is_none(),
        "définir une seule source : GATEWAY_API_KEY ou GATEWAY_API_KEY_FILE"
    );
    let key = match file {
        Some(path) => Some(
            std::fs::read_to_string(path)
                .context("lecture de GATEWAY_API_KEY_FILE impossible")?
                .trim_end_matches(['\r', '\n'])
                .to_owned(),
        ),
        None => key,
    };
    if let Some(key) = &key {
        ensure!(
            !key.trim().is_empty(),
            "la clé gateway ne doit pas être vide"
        );
        axum::http::HeaderValue::from_str(&format!("Bearer {key}"))
            .context("la clé gateway contient des caractères interdits")?;
    }
    Ok(key)
}

pub fn init_logging() -> Result<()> {
    let filter =
        tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into());
    tracing_subscriber::fmt()
        .json()
        .with_env_filter(filter)
        .try_init()
        .map_err(|error| anyhow::anyhow!("initialisation des logs : {error}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn secret_sources_are_exclusive_and_invalid_keys_are_rejected() {
        assert!(load_api_key(Some("key".into()), Some("unused".into())).is_err());
        assert!(load_api_key(Some(" \n".into()), None).is_err());
        assert!(load_api_key(Some("key\ninvalid".into()), None).is_err());
        assert!(load_api_key(None, Some("/nonexistent/custom-ai-secret".into())).is_err());
        assert_eq!(
            load_api_key(Some("valid".into()), None).unwrap().as_deref(),
            Some("valid")
        );
        assert!(load_api_key(None, None).unwrap().is_none());
    }

    #[test]
    fn reads_a_secret_file_with_a_trailing_newline() {
        let path = std::env::temp_dir().join(format!(
            "custom-ai-secret-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::write(&path, "test-only-key\r\n").unwrap();
        let key = load_api_key(None, Some(path.clone()));
        std::fs::remove_file(path).unwrap();
        assert_eq!(key.unwrap().as_deref(), Some("test-only-key"));
    }
}
