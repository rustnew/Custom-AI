# Exploitation sur un serveur GPU

Ce premier profil de production conserve le moteur Candle et l'API existante. Il
cible un serveur Linux x86_64 avec un GPU NVIDIA, Docker Engine, Compose et le
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).
Il apporte une configuration de déploiement ; la validation sur le serveur cible
reste nécessaire avant l'ouverture du service.

```text
Clients HTTPS → Caddy :443 → inference :8080 → moteur interne :8000 → GPU
                                 ↑
                            Prometheus ← Grafana (localhost :3000)
```

L'image `inference` embarque la gateway Rust et Candle. Le port interne 8000
écoute seulement sur la boucle locale du conteneur. Compose publie uniquement
80/443 pour Caddy et 3000 sur la boucle locale de l'hôte pour Grafana. Le réseau
backend est interne, sans accès Internet depuis le moteur ou les collecteurs.
L'agent navigateur reste un client séparé ; il n'est pas inclus dans le serveur.

## Préparer l'hôte

1. Vérifier `nvidia-smi`, `docker version` et `docker compose version`.
2. Installer/configurer le Container Toolkit selon la documentation NVIDIA, puis
   vérifier l'accès GPU depuis un conteneur. Le profil réserve un GPU via la
   [configuration GPU Compose](https://docs.docker.com/compose/how-tos/gpu-support/).
3. Placer les poids Qwen3 dans un dossier local lisible par l'UID 10001, avec
   `config.json`, `tokenizer.json`, l'index et tous les shards Safetensors. Les
   répertoires parents doivent autoriser la traversée. Les poids sont montés en
   lecture seule et ne sont jamais copiés dans l'image.
4. Faire pointer les enregistrements DNS A/AAAA du domaine vers le serveur et
   ouvrir les ports TCP 80 et 443. Caddy gère les certificats et leur renouvellement
   avec [Automatic HTTPS](https://caddyserver.com/docs/automatic-https).

Depuis la racine du dépôt, créer les secrets sans les afficher :

```sh
install -d -m 700 .local/production
openssl rand -hex 32 > .local/production/api-key
openssl rand -hex 32 > .local/production/grafana-password
chmod 444 .local/production/api-key .local/production/grafana-password
cp deploy/compose/.env.example deploy/compose/.env
```

Le dossier parent en mode 700 protège l'accès des autres utilisateurs de l'hôte ;
les fichiers en lecture seule restent lisibles par les utilisateurs différents des
conteneurs. Avec des secrets Compose issus de fichiers, les permissions du fichier
source doivent être compatibles avec ces utilisateurs. Ne pas remplacer un secret
existant lors d'une mise à jour.

Modifier `deploy/compose/.env` : domaine, email ACME, chemins absolus du modèle et
des deux secrets. Les versions des composants sont explicites ; les références
d'images peuvent être remplacées par des digests après validation. Le profil CUDA
par défaut est Turing `sm_75` ; adapter `CUDA_COMPUTE_CAP` au GPU du serveur.

## Construire et lancer

```sh
docker compose --env-file deploy/compose/.env -f deploy/compose/compose.yaml config --quiet
docker compose --env-file deploy/compose/.env -f deploy/compose/compose.yaml build inference
docker compose --env-file deploy/compose/.env -f deploy/compose/compose.yaml up -d
docker compose --env-file deploy/compose/.env -f deploy/compose/compose.yaml ps
docker compose --env-file deploy/compose/.env -f deploy/compose/compose.yaml logs --tail=100 inference caddy
```

La compilation CUDA peut être longue. L'image finale utilise CUDA 12.8.1, un
utilisateur sans privilèges, un système de fichiers en lecture seule et des poids
externes. La gateway écoute pendant le chargement ; `/readyz` renvoie 503 tant
que le modèle n'est pas prêt. Le démarrage de Caddy attend la santé du moteur.
Un healthcheck négatif signale une anomalie ; Compose ne redémarre pas à lui seul
un conteneur simplement marqué unhealthy. Une sortie du processus déclenche la
politique `unless-stopped`.

## Vérifier le service réel

```sh
docker compose --env-file deploy/compose/.env -f deploy/compose/compose.yaml exec inference curl --fail http://127.0.0.1:8080/readyz
```

Depuis un client, vérifier successivement :

- `GET https://VOTRE_DOMAINE/healthz` répond 200.
- `/v1/models` sans clé répond 401 ; avec la clé, le modèle est listé.
- Un `POST /v1/chat/completions` authentifié répond en JSON avec un prompt court.
- Le même appel avec `stream: true` produit du contenu avant `[DONE]`.
- `/metrics`, `/readyz` et les chemins hors `/v1/*` et `/healthz` répondent 404
  à travers Caddy. Les métriques restent accessibles uniquement sur le backend.
- Après une charge dépassant la capacité, les requêtes excédentaires répondent
  429 et le moteur continue de traiter les requêtes suivantes.

La clé peut être fournie à un client par `GATEWAY_API_KEY`, comme auparavant.
Le serveur accepte aussi `GATEWAY_API_KEY_FILE` ; définir les deux est une erreur.
Avec `GATEWAY_REQUIRE_API_KEY=true`, un démarrage sans clé échoue. Compose active
cette exigence. Les secrets sont lus au démarrage ; leur rotation demande de
recréer les conteneurs concernés.

## Supervision et limites

Grafana est accessible sur `http://127.0.0.1:3000` depuis l'hôte, ou par tunnel
SSH. L'utilisateur initial est `admin`, avec le mot de passe du fichier secret.
Prometheus et le tableau de bord « Custom AI » sont provisionnés automatiquement.

Les métriques exposent le nombre de réponses par classe HTTP, les requêtes dont
le corps est encore ouvert, la durée jusqu'aux en-têtes, les erreurs de transport
du corps et la disponibilité du moteur. La durée jusqu'aux en-têtes comprend
l'attente et le préremplissage ; elle ne mesure pas la génération complète. Les
erreurs applicatives transportées dans un flux SSE 200 ne deviennent pas des
erreurs HTTP 5xx et ne sont pas comptées comme erreurs de transport.

Les règles Prometheus détectent une perte du collecteur, un moteur non prêt et
des erreurs 5xx prolongées. Elles sont visibles dans Prometheus ; aucun envoi de
notification n'est configuré tant qu'aucun destinataire Alertmanager n'est choisi.
La rétention des métriques est bornée à 15 jours et 5 Go. Les logs Docker tournent
sur cinq fichiers de 20 Mo par service. Les logs Rust sont en JSON ; `RUST_LOG`
règle leur niveau. Le code ne journalise pas les prompts, clés ou URL de requêtes.

`GATEWAY_MAX_IN_FLIGHT` borne les appels simultanés, flux ouverts compris (9 par
défaut). Le refus ajoute `Retry-After: 1`. Il s'agit d'une limite de concurrence,
pas d'un quota par utilisateur. `GATEWAY_HEADER_TIMEOUT_SECONDS` borne l'attente
des en-têtes du moteur (600 secondes par défaut) et produit un HTTP 504.
La file GPU reste bornée à huit travaux et une génération active. Les corps
entrants restent limités à 2 Mio. Le contexte par défaut reste 28 672 tokens.

## Arrêt, sauvegarde et retour arrière

```sh
docker compose --env-file deploy/compose/.env -f deploy/compose/compose.yaml stop
```

SIGTERM arrête les nouvelles connexions ; les réponses actives disposent de
30 secondes pour se terminer. Le runtime attend ensuite au maximum cinq secondes
le thread CUDA. Au-delà, les requêtes restantes sont interrompues. Compose laisse
45 secondes au conteneur pour ce processus.

Sauvegarder les deux secrets et les volumes `caddy_data`, `grafana_data` et
`prometheus_data` avec les outils de sauvegarde de l'hôte, en arrêtant les services
pour une copie cohérente. Conserver également les poids, la configuration et la
référence exacte de l'image déployée. Éviter `down --volumes`, qui efface les
données persistantes. Tester la restauration avant de dépendre des sauvegardes.

Pour une livraison, construire/taguer une nouvelle image, conserver la référence
précédente, modifier `CUSTOM_AI_IMAGE` et recréer avec `up -d --no-build`.
Vérifier readiness, authentification et streaming. Pour revenir en arrière,
remettre la référence précédente et répéter la recréation. Un seul GPU implique
une interruption lors du remplacement du processus ; ce profil n'assure pas la
haute disponibilité ni les déploiements sans interruption.

## Contrôles de livraison

La CI exécute formatage, Clippy, tests CPU, validation Compose, Caddy et Prometheus,
puis construit et démarre l'image gateway pour tester son entrée HTTP réelle.
Le workflow manuel `Build CUDA image` compile aussi Candle, puis contrôle `--help`
sans GPU. Il ne réalise pas de génération GPU et ne publie aucune image.
Les dépendances Cargo, Dockerfile et Actions sont suivies par Dependabot.

La génération CUDA réelle, les certificats HTTPS, la restauration et l'arrêt sous
charge doivent être validés sur la cible. Le présent profil ne remplace pas ces
contrôles par une simple validation syntaxique.

Références des versions proposées : [Caddy 2.11.9](https://github.com/caddyserver/caddy/releases/tag/v2.11.9),
[Prometheus 3.17.0](https://github.com/prometheus/prometheus/releases/tag/v3.17.0),
[Grafana 13.4.0](https://github.com/grafana/grafana/releases/tag/v13.4.0).
