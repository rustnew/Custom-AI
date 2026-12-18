# Passage en production — suivi

Cible retenue pour le premier lot, en attente d'une éventuelle précision : un
serveur Linux x86_64 avec un GPU NVIDIA, Docker Compose et un domaine HTTPS.

Critères : préserver chat/API/outils existants ; fournir une image Candle CUDA
et une image gateway autonome ; imposer une clé en déploiement ; servir les
métriques, logs et états de santé ; borner concurrence et arrêt ; fournir une CI
et des instructions de livraison/retour arrière.

Implémentation : Dockerfile multi-stage, Compose, Caddy, Prometheus, Grafana,
secrets par fichiers, logs JSON, admission concurrente, délai d'en-têtes,
readiness pendant le chargement, drainage borné, CI et Dependabot.

Vérifications finales du 18 décembre 2026 :

- `cargo fmt --all -- --check` et `git diff --check` passent.
- `cargo clippy --workspace --all-targets --locked --offline -- -D warnings`
  passe, ainsi que la variante avec `--features inference/cuda` et
  `CUDA_COMPUTE_CAP=75`.
- `CUDA_COMPUTE_CAP=75 cargo check -p inference --features cuda --locked --offline`
  passe ; il ne s'agit pas d'une génération GPU.
- `cargo test --workspace --locked --offline --no-fail-fast` : 59 tests passent,
  16 échouent tous à l'ouverture d'une socket locale avec `PermissionDenied /
  Operation not permitted` (7 CLI, 2 lancement vLLM, 7 proxy). Les 30 tests
  d'inférence passent, dont le nouveau test de readiness au démarrage. Les quatre
  tests unitaires gateway passent, dont les secrets et le cycle de vie des flux.
- La construction CPU de la gateway passe. Son binaire réel rejette correctement
  trois configurations invalides ; un fichier secret est lu sans exposer sa valeur
  dans la sortie. Les requêtes HTTP réelles restent bloquées par les sockets.
- `docker compose --env-file deploy/compose/.env.example -f
  deploy/compose/compose.yaml config --quiet` passe. Huit fichiers YAML se parsèrent,
  ainsi que le tableau de bord Grafana à six panneaux.

Blocages restants : le socket Docker est refusé et `nvidia-smi` ne communique pas
avec le pilote dans cet environnement. Construction/démarrage des images,
validation native Caddy/Prometheus, tests proxy avec sockets, génération GPU,
certificats HTTPS, arrêt sous charge et restauration restent à exécuter sur une
cible disposant des accès nécessaires. Les workflows CI sont écrits mais n'ont
pas été exécutés sur GitHub. Aucun déploiement externe, push Git ou publication
d'image n'est effectué dans ce lot.
