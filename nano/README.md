# kaiLLM Nano sur deux RTX 3090

Version expérimentale pour le banc. L'image garde les sondes par défaut.
La commande `kaillm serve` lance le moteur texte indépendant qui utilise les
opérateurs Marlin de vLLM. Elle ne modifie pas le registre de `vllm serve`.
Les tests CPU couvrent le format, la planification et l'API sur moteur simulé.
Le chargement réel, les noyaux GPU, la justesse du texte et le débit restent
à valider sur l'image.

## Lancement du serveur

Base visée `vllm/vllm-openai:nightly-9192bb291ca9f67c264152a46458a9dbf97daf48`.
Construire avec le répertoire nano comme contexte. Exposer uniquement les
deux GPU réservés au banc. Monter en lecture seule sous les noms suivants
les deux morceaux UD-Q4_K_XL (révision Unsloth 165c61b8), le tokenizer officiel
Mistral et, si activé, le fichier MTP Q8_0 séparé.

| Chemin dans le conteneur | Contenu |
|---|---|
| /models/nano/part1.gguf | Premier morceau |
| /models/nano/part2.gguf | Second morceau |
| /models/nano/tekken.json | Tokenizer officiel |
| /models/nano/mtp.gguf | Draft séparé |

Commande exacte dans le conteneur, depuis /opt/kaillm-nano, pour le premier essai.

```bash
kaillm serve --gguf /models/nano/part1.gguf /models/nano/part2.gguf \
  --tokenizer /models/nano/tekken.json --served-model-name nemochonk-nano \
  --host 0.0.0.0 --port 8000 --ctx 8192 --places 1 --chunk 64 --kv mxfp4 --mtp 0
```

Pour Kubernetes, remplacer l'ENTRYPOINT par
`command: ["/opt/kaillm-nano/kaillm"]` et commencer les arguments par
`serve`. Autre forme équivalente si le runner ne copie que le paquet Python,
`python -m kaillm_nano.cli serve`. L'API est sans authentification et destinée
au réseau isolé du banc.

```bash
curl -fsS http://127.0.0.1:8000/health
curl -fsS http://127.0.0.1:8000/v1/models
curl -fsSN http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"nemochonk-nano","messages":[{"role":"user","content":"Combien font 17 + 25 ? Réponds uniquement par le nombre."}],"temperature":0,"max_tokens":32,"stream":true,"stream_options":{"include_usage":true}}'
```

Attendre une génération cohérente, puis comparer les premiers tokens à
Strata en greedy avec les mêmes IDs via POST /v1/completions, champ
`prompt` sous forme de liste d'entiers. Le premier appel inclut le JIT Triton.
Après échauffement, lancer la matrice avec MTP désactivée puis avec la commande suivante.

```bash
kaillm serve --gguf /models/nano/part1.gguf /models/nano/part2.gguf \
  --tokenizer /models/nano/tekken.json --served-model-name nemochonk-nano \
  --host 0.0.0.0 --port 8000 --ctx 131072 --places 4 --chunk 64 --kv mxfp4 \
  --mtp 2 --mtp-gguf /models/nano/mtp.gguf --host-gib 24 --reserve-gib 2.5
```

Pour désactiver la MTP, remplacer `--mtp 2 --mtp-gguf /models/nano/mtp.gguf`
par `--mtp 0`. La limite de contexte inclut la sortie. À 128k réserver par
exemple 512 tokens de génération sur 131072. Pour le même placement des
experts à toutes les longueurs, conserver le serveur à 131072 et varier la
longueur des prompts. À 32k et 128k, lancer 2 puis 4 requêtes simultanées.
Renvoyer le SHA, le digest, le pilote, les sorties /health avant et après,
la mémoire par GPU, le TTFT, les tokens/s de prefill et de génération
(total et par conversation), la latence inter-token p95 et les erreurs.
Contrôler le taux d'acceptation par différence des compteurs accepted/proposed.
Un essai à 6 places est possible après ces validations.

## Architecture et limites connues

- Les 40 blocs GGUF sont répartis en deux groupes successifs, avec 14 MoE
  par GPU. Le résidu traverse le PCIe une fois par passage du tronc.
  Les deux étages s'exécutent en série. Pas de TP2 ni de NCCL dans ce chemin.
  Les essais n'évaluent donc pas le scheduler vLLM ni ses graphes CUDA.
- Par défaut, conversion des poids Q8_0 ordinaires en BF16 au chargement, tenseurs F32
  conservés, experts du tronc MXFP4 reconditionnés en lots de huit avant
  placement statique Marlin/UVA. Le cache unique de 528 octets comprend
  K/V MXFP4 et la clé BF16. Chaque couche réside sur une seule carte.
  Les états GDP restent FP32, avec trois mises à jour par token.
- `--places` réserve de 1 à 8 conversations indépendantes. `--ctx` est un
  multiple de 64 jusqu'à 131072. `--chunk` borne le prefill par conversation.
  Par défaut les prompts sont réévalués à chaque requête. Le cache intertour est facultatif.
- `--hot` fixe le maximum d'experts chauds par couche (512 par défaut).
  Le moteur réduit ce nombre selon la mémoire libre après chargement des
  autres poids et allocation des caches. `--reserve-gib` est la marge GPU
  par carte. `--host-gib` plafonne les seuls poids épinglés cumulés.
  Prévoir davantage de RAM pour le processus, les pages fichiers et les
  temporaires. `--profile` accepte un objet JSON dont chaque clé est un
  numéro de bloc et chaque valeur une permutation des 512 IDs par fréquence
  décroissante. Sans profil, le classement suit l'ordre numérique.
- MTP 1 à 3 en greedy seulement. Le draft accepte des experts MXFP4 ou Q8_0 et le
  même format d'attention que le tronc. Vérification par le modèle cible,
  restauration des états GDP et réécriture des lignes du draft après
  acceptation. Aucun bénéfice de performance présumé. En échantillonnage
  le moteur décode sans spéculation.
- Endpoints de texte et chat simples, streaming SSE, un candidat, température
  par défaut 0. Pas de fonctions, d'images, de logprobs ni de stop personnalisé.
  Un échec du worker fait passer /health à 503. Conserver la première trace
  avant de poursuivre. Pas de compilation nvcc au lancement.

## Comparaison p2 / Q8_0

Sur une seule carte exposée, dans la même image, exécuter les contrôles suivants.

```bash
python -m kaillm_nano.probe paged
python -m kaillm_nano.probe q8 --batch 4 --steps 20
python -m kaillm_nano.checkpoint /models/nano/part1.gguf /models/nano/part2.gguf
```

La sonde paginée accepte les noms des deux révisions Mistral.
La sonde q8 compare la lecture des embeddings et les produits W8A16 avec
la déquantification de référence NumPy suivie du produit BF16. Elle teste
aussi les échelles négatives, les dimensions non multiples de 64 et les
fenêtres de vérification MTP. Le JSON donne les temps par appel CUDA.

Sur deux cartes, reprendre les commandes de démarrage ci-dessus avec
`--linears bf16` (défaut p2) puis `--linears q8_0`. La seconde option
conserve les blocs GGUF de 34 octets sur GPU pour les embeddings, la tête
et les projections Q8_0 du tronc et du draft. Le noyau Triton décode les
tuiles en BF16 pour le produit avec accumulation FP32. Les scores du
routeur et la pondération de l'indexeur gardent leur chemin de référence.

Comparer sur /health les champs linears, q8_saved_bytes (différence théorique
des poids résidents par carte), hot, pinned_bytes et allocated. Le placement
réinvestit la mémoire libre en experts chauds. Mesurer aussi à --hot identique
si l'on souhaite isoler le coût des linéaires. Comparer les tokens émis en
greedy avant les débits. Le facteur UVA d'une couche isolée ne prédit pas
à lui seul le gain du serveur.

## Q8_0 à 32k et quatre places avec cache intertour

Exposer exactement les deux GPU du banc. La commande suivante correspond
au nouveau serveur. Pour p3 ou le témoin sans cache, retirer `--prefix-cache`.

```bash
/opt/kaillm-nano/kaillm serve --gguf /models/nano/part1.gguf /models/nano/part2.gguf \
  --tokenizer /models/nano/tekken.json --served-model-name nemochonk-nano \
  --host 0.0.0.0 --port 8000 --ctx 32768 --places 4 --chunk 64 \
  --kv mxfp4 --linears q8_0 --mtp 0 --host-gib 24 --reserve-gib 2.5 --prefix-cache
```

`curl -fsS http://127.0.0.1:8000/health` doit répondre HTTP 200 après le
chargement. Vérifier `status=ok`, `ctx=32768`, `places=4`, `kv=mxfp4`,
`linears=q8_0`, `mtp=0` et `prefix_cache=true`. Les tableaux `hot`,
`allocated`, `q8_saved_bytes` et `prefix_snapshot_bytes` ont deux entrées
dans l'ordre des cartes visibles. Les économies Q8_0 sont positives.
`pinned_bytes` est le total des experts en mémoire hôte. Les sauvegardes
GDP représentent 113639424 octets cumulés pour quatre places avec 32 GDP,
hors allocations de l'allocateur. Les compteurs de trafic démarrent à zéro.
Un statut sain confirme le chargement, la première génération vérifie le JIT.

Le cache conserve uniquement les places libres, avec éviction de la plus
ancienne quand elles sont toutes occupées par des historiques. Les places
actives restent exclusives. La recherche compare les IDs complets et choisit
la plus longue des deux frontières valides pour chaque historique terminé.

- Fin du tronc traité, y compris les tokens générés déjà consommés. Le
  dernier token émis reste à traiter si le client le renvoie.
- Fin du prompt précédent, avec restauration des convolutions et des états
  récurrents GDP. Cela couvre notamment une réponse reformattée par l'agent.

Les pages KV et les clés d'index restent sur place. Une position ultérieure
est masquée jusqu'à sa réécriture. La MTP reconstruit la transition avec
l'état caché cible précédent et le premier token du suffixe. Un EOS au milieu
d'une fenêtre spéculative invalide la reprise sur la fin de réponse. Un
historique raccourci avant le prompt sauvegardé exige un calcul complet.
Une requête annulée avant sa fin ne crée aucune entrée.

Le champ JSON facultatif `cache_salt` regroupe les requêtes à comparer.
Utiliser une valeur stable par agent dans ce banc privé. La valeur vide
partage le cache entre tous les clients. Ce champ ne fournit pas de contrôle
d'accès. Les IDs sont conservés en RAM jusqu'à éviction ou arrêt du serveur.

### Mesure du coût intertour

Utiliser un fichier JSON local contenant un tableau d'IDs de tokens valides
du modèle, sur le banc isolé. Le premier appel amorce le cache avec un seul
token de sortie. Le deuxième prolonge exactement le prompt et le troisième
rejoue la même entrée avec un autre sel pour forcer le calcul intégral.

```bash
python -m kaillm_nano.prefix_probe /bench/ids.json --prefix 30000 --suffix 256 --output 32
```

Pour le scénario agent, relancer le serveur avec `--ctx 131072` puis exécuter
la même sonde avec `--prefix 90000`. Répéter avec MTP 2 et son GGUF séparé.
Comparer `first_event_ms` après échauffement et `same_text` en greedy.
La sonde quitte avec un code non nul si le texte ou le nombre de tokens
diffère ou si les volumes repris sont incorrects. Les tailles de lots et
découpages peuvent influer sur les arrondis.

Sur le deuxième appel de 90k + 256, attendre les variations suivantes
dans /health sans autre trafic. `prefix_hits` augmente de 1,
`prefix_reused_tokens` de 90000 et `prompt_tokens` de 256. Le dernier
compteur porte sur le prefill réellement exécuté. L'API renvoie le nombre
complet de tokens d'entrée et `usage.prompt_tokens_details.cached_tokens`
pour chaque requête (en streaming demander `stream_options.include_usage`).
`prefix_misses`, `prefix_evictions`, `prefix_prompt_restores` sont cumulés.
`prefix_idle_slots` est le nombre actuel de places réutilisables.

## Placement des experts et mesure des routes froides

Démarrer le serveur du banc avec `--profile-routes`, désactivé par défaut.
Exemple avec deux cartes visibles et les variables GGUF_1, GGUF_2 et TEKKEN
pointant sur les vrais chemins du PVC sous /models/hub/.

```bash
kaillm serve --gguf "$GGUF_1" "$GGUF_2" --tokenizer "$TEKKEN" \
  --served-model-name nemochonk-nano --host 0.0.0.0 --port 8000 \
  --ctx 131072 --places 4 --chunk 64 --linears q8_0 --kv mxfp4 \
  --mtp 0 --host-gib 24 --reserve-gib 2.5 --profile-routes
```

Le client tourne dans un second processus. Utiliser un répertoire de résultats
inscriptible et persistant entre les deux lancements. Le serveur lit le modèle
en lecture seule. La commande accepte un fichier JSONL, une requête par ligne,
sous forme de texte JSON, d'un tableau d'IDs, de `{"prompt":"..."}` ou de
`{"messages":[{"role":"user","content":"..."}]}`. Seuls prompt ou messages
sont extraits. Les autres paramètres viennent de la ligne de commande.
Chaque requête utilise un cache_salt distinct pour forcer le calcul du prompt.

```bash
python -m kaillm_nano.profile /bench/prompts.jsonl \
  --url http://127.0.0.1:8000 --concurrency 4 --max-tokens 128 \
  --phase decode --output /bench/experts.json > /bench/routes-before.json
```

Le client prend deux relevés de GET /v1/expert-routes au repos. Il soustrait
les compteurs antérieurs et rejette un changement de serveur, un trafic tiers
ou une couverture incomplète. Le fichier de sortie est remplacé atomiquement
après validation. Ses 28 clés sont les numéros GGUF des blocs MoE, chacune
associée aux 512 IDs triés par fréquence décroissante puis ID croissant.
`--phase decode` optimise les routes de génération. `--phase prefill` vise le
prompt et `--phase all` (défaut) additionne toutes les activations. Un jeu de
prompts longs peut dominer ce dernier classement. La phase choisie doit
contenir au moins une route.

Relancer la même commande serveur en ajoutant `--profile /bench/experts.json`
et garder `--profile-routes` pour la mesure. L'ordre est appliqué au démarrage
selon la VRAM disponible sur chaque carte. Rejouer le même jeu avec un autre
chemin de sortie, puis un jeu distinct représentatif des agents. Comparer les
champs observed des deux rapports et les débits du banc à placement comparable.
estimated_same_sample simule le classement appris sur le même échantillon et
ne constitue pas une mesure de vitesse.

```bash
curl -fsS http://127.0.0.1:8000/health | jq '.expert_routes | {routes,cold_routes,cold_fraction,prefill,decode,layers}'
```

Les compteurs int64 sont incrémentés sur GPU après le top-10 et avant
la séparation VRAM/UVA. Chaque choix vaut une activation, même si plusieurs
tokens appellent le même expert. La fraction cumulée vaut la somme des routes
froides divisée par celle des routes, avec null si aucune route. Les mêmes
champs existent pour chaque phase et chaque bloc dans layers. Le placement
effectif des IDs est utilisé, y compris si un profil est chargé. Les compteurs
couvrent le tronc, y compris les tokens spéculatifs vérifiés puis rejetés.
Les experts du draft et les experts partagés ne sont pas déportés par ce mécanisme.
Les préfixes réutilisés ne sont pas recomptés.

Les relevés synchronisent les deux cartes entre deux passages. Éviter les
lectures fréquentes de /health pendant les mesures de latence. Sans
`--profile-routes`, expert_routes vaut null et `--profile` reste utilisable
sans instrumentation. La fraction froide mesure les choix de routage, pas
les octets PCIe ni le temps passé dans Marlin.

## Sondes indépendantes • reproduction depuis la racine du fork

```bash
(cd nano && python -m unittest discover -s tests -v)
docker build --build-arg BASE_IMAGE="${BASE_IMAGE:?image vLLM épinglée requise}" -t nano-probe nano
```

Dans un conteneur où une seule carte autorisée est visible, depuis /opt/kaillm-nano
(ou directement depuis nano dans une image de test du fork), exécuter séparément les commandes suivantes.

```bash
python -m kaillm_nano.probe attention --context 4096 --batch 4
python -m kaillm_nano.probe paged
python -m kaillm_nano.probe marlin --batch 4
python -m kaillm_nano.probe marlin --batch 4 --uva
python -m kaillm_nano.probe attention --context 131072 --batch 4
python -m kaillm_nano.probe attention --context 131072 --batch 6
```

Avec l'ENTRYPOINT du Dockerfile, fournir uniquement les arguments à partir de
`attention`, `paged` ou `marlin`. Aucune carte n'est choisie par le code.
Retour attendu pour chaque essai, dernière ligne JSON, code de sortie, SHA du fork,
digest de la base et pilote. Garder la trace complète en cas d'échec.
Si Marlin local échoue, traiter ce problème avant UVA.

## Contrats

- Cache [pages, taille de page, 272] en uint8. Les 128 premiers octets
  contiennent K, les 128 suivants V, puis 8 échelles E8M0 de K et 8 de V.
  Le canal pair occupe les bits faibles. Arrondi au plus proche pair.
  Les entrées doivent être finies. L'appelant fournit des slots uniques ou -1.
- Indexeur BF16 à 4 têtes, poids déjà mis à l'échelle, positions causales inclusives.
  Les scores FP32 occupent au plus 32 Mio par morceau de 64 requêtes à 128k,
  hors temporaires du top-k. Les indices sont relatifs à la requête, -1 pour le padding.
  attention.py fournit une variante de référence Torch. kv.attend effectue le
  rassemblement paginé, la décompression et le softmax en ligne dans un noyau Triton.
- formats.iter_experts lit les deux morceaux GGUF sur disque, un expert à la fois.
  Les projections w1 et w2 sont découpées sur leurs axes intermédiaires respectifs.
  Consommer le générateur en entier pour contrôler la couverture des 28 couches.
- SplitExperts attend des lots de projections appariées sur le GPU courant,
  en ordre w1, w2, échelle w1, échelle w2. Il garde les propriétaires des vues UVA.
  Le plafond hôte est fourni par couche par l'appelant. Le calcul renvoie la contribution
  locale avant réduction TP. La sonde utilise 16 experts de dimension TP2 et top-10.
  Les seuils L2 relatifs de diagnostic sont 3 % face à la référence et 2 % entre placements.

## Limites de ces essais

Les timings CUDA sont par couche après trois échauffements. L'attention est comparée
au calcul dense sur les poids KV décompressés, pas à une mesure de qualité de génération.
Ces sondes isolées ne couvrent pas le chargement complet, GDP, le routeur, la MTP ni le service de conversations.
Un succès sur cette image ne garantit donc pas que le modèle entier tient sur deux cartes.

## Parcours paginé et contrôle des poids

La sonde `paged` utilise SparseMQAMetadata de vLLM, avec deux requêtes,
des pages physiques permutées, une zone sentinelle par page et trois appels
successifs de 63, 2 et 1 tokens par requête. Elle compare la sortie à une
attention causale dense sur les valeurs décompressées. Le stockage de cette
sonde regroupe les 272 octets de KV et 256 octets de clé d'indexeur BF16 dans
la même ligne. Son contenu est incompatible avec fp8_ds_mla. Le gestionnaire
vLLM doit encore réserver ce format dédié sans créer un second indexeur.

Pour contrôler les poids sans GPU, monter les deux morceaux GGUF en lecture seule
et exécuter depuis nano avec un paquet gguf connaissant le type MXFP4.

```bash
python -m kaillm_nano.checkpoint "$GGUF_1" "$GGUF_2" --block 3 --expert 17
python -m kaillm_nano.checkpoint "$GGUF_1" "$GGUF_2" --block 3 --expert 17 \
  --official "$MISTRAL_INDEX" --sublayer 6
```

La sous-couche 6 correspond au E immédiatement après l'étoile à la position 5
du motif M-M-M*E (indices à partir de zéro). Vérifier ce motif sur la révision
montée. Le second appel exige l'index JSON et ses morceaux safetensors locaux.
Il compare les octets des deux projections et des deux jeux d'échelles
pour cet expert uniquement. Le premier vérifie les formes des 56 tenseurs,
leur taille totale et imprime les empreintes des données converties.

## Réflexion du chat et mesures de décodage (p6)

Sur /v1/chat/completions, un effort absent, null, "none" ou
`chat_template_kwargs.enable_thinking=false` demande une réponse directe.
Le booléen false prime sur un effort explicite. Le modèle accepte low, high
et max. On traduit medium en high. Le constructeur de réglages de
mistral_common substitue sa valeur par défaut à null et refuse "none".
Pour la réponse directe, kaiLLM encode low, termine le prompt par un bloc
Tekken [THINK][/THINK] vide et masque les deux délimiteurs à la génération,
y compris en MTP. Vérifier sur le modèle réel que la réponse reste directe,
car le masque ne peut pas exclure une explication en texte libre.

En JSON et en SSE, les jetons entre délimiteurs alimentent reasoning_content.
Les délimiteurs sont exclus du texte et du compteur
`usage.completion_tokens_details.reasoning_tokens`. En SSE demander
`"stream_options":{"include_usage":true}`. Vérifier une réponse courte en
mode direct puis avec low, en laissant assez de place pour fermer le bloc.

Ajouter `--timing-window 64 --profile-routes` à la commande serveur.
Après échauffement, produire au moins 64 pas de décodage à charge constante
puis relever les deux réponses à vide.

```sh
curl -fsS http://127.0.0.1:8000/v1/timings
curl -fsS http://127.0.0.1:8000/health | jq '{moe_blocks,hot,q8_saved_bytes,allocated,expert_routes}'
```

`mean_ms` donne les moyennes par pas de lot terminé, hors prefill et émission
HTTP. Vérifier steps, pending et mean_batch. Un pas MTP peut produire plusieurs
jetons. Les événements CUDA encadrent le pas sur cuda:1 et chaque opération
sur sa carte. Les durées par catégorie sont cumulées sur les couches.
moe_cold_uva inclut calcul et lectures PCIe dans les mêmes noyaux Marlin.
Depuis p7, ffn_other mesure le temps des FFN hors appels Marlin
(routage, projections latentes, experts partagés, FFN denses et mise à jour
des flux). La copie entre GPU et certaines opérations de normalisation et
de mélange restent hors catégories.
Comparer bf16 et q8_0 à MTP, contexte, prompts et concurrence identiques,
puis remesurer le débit sans instrumentation (fenêtre 0 par défaut).

## Diagnostic du décodage à une place

Avec MTP 0, comparer d'abord la sonde existante sur une seule carte,
sans serveur sur cette carte. Lire les cas m=1, notamment n=3072 et 9216.

```sh
python -m kaillm_nano.probe q8 --batch 1 --steps 50
```

Pour isoler les coûts en service, conserver les mêmes prompts, le même
effort et la même longueur de génération après échauffement. Comparer
bf16 et q8_0 avec `--hot 366` sur les deux, puis q8_0 en placement automatique.
Vérifier le nombre réellement placé dans /health. Comparer séparément
avec et sans `--profile-routes`, fenêtre de timing identique. Interroger
/health entre les essais car la lecture des histogrammes copie les compteurs
sur le CPU. La rubrique gdp inclut les projections, la convolution et la
récurrence. Elle ne permet pas à elle seule d'attribuer un coût à la récurrence.

### Sonde optionnelle CPU AVX2 et FMA

Le Dockerfile compile la sonde au build et installe g++ si nécessaire.
Dans l’image p7, toutes les sondes Python fonctionnent depuis un répertoire
quelconque via PYTHONPATH. Aucun GPU requis pour cpu. Ajuster les threads
au quota CPU du job et lancer hors trafic.

```sh
for n in 2 4 8; do
  python -m kaillm_nano.probe cpu --threads "$n" --routes 53 --steps 30
done
```

Utiliser pour `--routes` l'arrondi de 280 × cold_fraction du décodage.
La sonde répartit les routes aussi uniformément que possible sur 28 couches,
lit des poids GGML MXFP4 synthétiques (3 342 336 octets par expert),
calcule les deux projections 768 → 4096 → 768 en FP32 avec activation
et somme pondérée à coefficients fixes. La première couche active est
vérifiée contre une référence scalaire. Le même ensemble de poids sert à
chaque pas, des effets de cache sont possibles. payload_GB_s est le volume
logique divisé par la médiane. Le programme ne mesure ni le trafic DRAM
réel, ni les copies et synchronisations GPU, ni le recouvrement avec le
calcul chaud. Comparer p50_ms et p95_ms à moe_cold_uva pour dimensionner
un éventuel essai intégré. Aucun changement de backend dans le serveur.


## p7 · Mesurer le GEMV et les graphes CUDA

Partir du lancement à 8k avec les fichiers GGUF et Tekken du PVC. Garder
`--ctx 8192 --places 1 --mtp 0 --linears q8_0 --profile-routes --timing-window 64`.
Les constantes FP32 sont préparées au chargement dans les trois essais.

| Options supplémentaires | Projections Q8 pour M de 1 à 4 | Tronc en décodage |
| --- | --- | --- |
| `--no-graph --no-q8-gemv` | Matrice p6 | Eager |
| `--no-graph` | GEMV | Eager |
| Aucune | GEMV | Graphes |

La sonde q8 donne bf16_ms, mm_ms (noyau p6), q8_ms (chemin sélectionné),
kernel et relative_l2. Le GEMV partage les poids entre les M lignes,
arrondit les poids en BF16 et accumule en FP32. Au-delà de quatre lignes,
le produit matriciel p6 reste actif.

Un graphe par taille de lot observée et par carte conserve les adresses des
entrées. Le tronc utilise la table fixe de chaque carte et actualise jetons,
places et positions. Le transfert entre cartes, la tête, l'échantillonnage
et la lecture CPU sont hors capture. En p7, le prefill et le mode MTP restent eager. Voir p8 ci-dessous.
Le changement de borne de contexte (puissance de deux, plafonnée à ctx)
remplace le graphe du lot pour conserver exactement la sélection causale
et limiter la mémoire. Les trois premiers pas réels de chaque forme servent
d'échauffement. Le quatrième capture puis rejoue une fois. En cas d'échec
de capture, conserver la trace et redémarrer avec `--no-graph`.

Vérifier dans /health que q8_gemv et graphs.enabled sont vrais et que
graphs.captures et graphs.replays augmentent (deux relectures par pas
capturé). Le champ allocated reste la mesure au chargement, avant capture.
Relever aussi la VRAM après capture. Contrôler en greedy les sorties avec
et sans graphes, y compris au passage de 2048 à 2049 jetons et en changeant
les places. Pour une requête isolée de L jetons générés sans MTP ni cache de
préfixe, vérifier que les routes decode augmentent de 280 × (L − 1).
Lire /v1/timings après 64 pas de même forme hors capture. Les événements
CUDA externes permettent les mesures dans les graphes. Pour le débit final,
relancer sans profilage et avec `--timing-window 0`.

## p8 · Placement par fréquence, évalué sur un autre jeu

Les instantanés p7 conviennent. Lancer avec `--profile-routes`, sans trafic
concurrent. Attendre la fin de chaque jeu avant de lire les compteurs.
Utiliser des prompts différents, de même nature et à réglages identiques.
Les fichiers ne contiennent pas les prompts, leur indépendance doit être
assurée au moment de la collecte.

```sh
url=http://127.0.0.1:8000/v1/expert-routes
curl -fsS "$url" -o /bench/before.json
# Exécuter le jeu d'apprentissage et attendre la fin des requêtes.
curl -fsS "$url" -o /bench/train.json
# Exécuter le jeu de test sur la même instance.
curl -fsS "$url" -o /bench/test.json
python -m kaillm_nano.placement /bench/train.json /bench/test.json \
  --before /bench/before.json --save-train /bench/fit.json | jq 'del(.layers)'
```

Si le serveur était vierge avant l'apprentissage, les deux derniers
instantanés suffisent et train.json s'utilise directement au démarrage.

```sh
python -m kaillm_nano.placement /bench/train.json /bench/test.json
```

Pour un même run_id, l'outil retranche train de test avant d'isoler
l'apprentissage. Pour deux instances différentes, test doit contenir
uniquement le jeu de test. Chaque couche reprend le nombre de places
chaudes de l'instantané de test. Comparer baseline_cold_fraction (placement
réel du test) et cold_fraction (placement simulé appris sur train).
Les deux sont pondérées par le nombre de routes. Le détail est dans layers.
Le résultat prédit une proportion de routes, pas un temps GPU.

Pour appliquer le classement, ajouter `--placement /bench/fit.json`
à la commande serveur. Le nombre d'experts chauds dépend de la VRAM
actuelle et de --hot. Les ex æquo sont départagés par ID croissant.
Par défaut, seuls les compteurs decode servent au classement. Pour changer
de phase, choisir la même valeur prefill ou all avec `--phase` dans
l'outil et `--placement-phase` au démarrage. L'ancienne option --profile
lit les permutations et reste exclusive de --placement. Le profilage
en ligne est facultatif pour utiliser un classement existant.

## p8 · Vérification MTP sous graphes CUDA

Ajouter `--mtp 2 --mtp-gguf "$MTP_GGUF" --timing-window 64` en remplaçant
le réglage MTP précédent. Comparer au même lancement avec `--no-graph`.
Le tronc cible est capturé par carte, taille de lot et largeur (jeton courant
plus propositions). Les propositions, le choix des jetons et la réparation
du cache draft restent eager. Les buffers GDP partagés entre largeurs sont
réservés avant le calcul du budget d'experts. Vérifier hot après chargement.

Dans /health, graphs.steps_by_width compte les pas rejoués par largeur,
hors échauffement. La clé "3" doit progresser sur les longues sorties
greedy à profondeur 2. Contrôler proposed, accepted, les sorties déterministes,
les fins de requêtes décalées et la réutilisation des places. Le compteur
des routes inclut les propositions vérifiées puis rejetées.
Dans /v1/timings, mtp_verify mesure le temps inclusif sur cuda:1 du passage
cible jusqu'à la validation des états GDP, hors réparation du draft.
Il recouvre notamment attention, GDP, MoE, tête et échantillonnage.
Ne pas l'additionner à ces rubriques. Les pas sans proposition comptent
pour zéro dans la moyenne. Comparer aussi les jetons émis par seconde.

## Essai du graphe draft

Ajouter `--draft-graph` au lancement MTP 2 avec graphes cibles actifs.
Comparer au même lancement sans ce drapeau. `--no-graph` coupe les deux.
À chaque proposition, la carte 1 rejoue le bloc draft avec l'embedding
et l'état caché du pas courant. La copie de l'embedding depuis la carte 0,
la tête, la sélection, la réparation et le prefill restent hors capture.
Contrôler draft_graphs dans /health, proposed, accepted, les sorties greedy
et la durée mtp_draft dans /v1/timings après échauffement. Cette durée inclut
aussi les appels de réparation. Tester au moins deux propositions successives,
un changement de place et un franchissement de borne de contexte.

## p9 · Deux ou quatre conversations à 32k et 128k

Le serveur appelle paged.forward puis indexer.select. Les groupes de 64
portent sur les lignes de requête. À quatre places et MTP 2, les 12 lignes
tiennent dans une itération, avec une matrice de scores FP32 de 6 Mio à
128k. Le contexte est parcouru par les blocs Triton. La référence Torch
dans attention.py utilise un autre découpage.

Pour isoler la sélection et l'attention sur une carte, la sonde utilise
désormais les 16 têtes du serveur. La largeur 3 reproduit la vérification
de deux propositions. Les temps des anciennes sondes à 8 têtes ne sont
donc pas directement comparables.

```sh
python -m kaillm_nano.probe attention --context 131072 --batch 4 --width 3 --steps 20
python -m kaillm_nano.probe q8 --batch 1 --steps 50
```

L'en-tête rapporte argv et les paramètres applicables. threads et routes
concernent uniquement cpu. Le champ m des cas Q8 est le nombre de lignes
réel du produit, qui peut différer du batch demandé.

Avec les chemins réels du PVC dans les variables suivantes, démarrer une
seule fois à la capacité maximale pour garder le placement constant.

```sh
kaillm serve --gguf "$GGUF1" "$GGUF2" --tokenizer "$TEKKEN" \
  --ctx 131072 --places 4 --chunk 64 --linears q8_0 --kv mxfp4 \
  --mtp 2 --mtp-gguf "$MTP_GGUF" --draft-graph --placement /bench/fit.json \
  --profile-routes --timing-window 64 --host-gib 24 --reserve-gib 2.5
python -m kaillm_nano.concurrency /bench/a.json /bench/b.json /bench/c.json /bench/d.json \
  --contexts 32768 131072 --batches 2 4 --output 256
```

Préparer quatre tableaux JSON distincts d'IDs de prompts valides avec au
moins 130816 jetons chacun. Le client coupe chaque entrée à contexte moins
sortie et attend un banc isolé. Pour un essai court de fins décalées,
utiliser `--contexts 8192 --batches 4 --output 128 --stagger 17`.
Chaque ligne JSON contient les empreintes des textes greedy, les débits
après premier événement SSE, les compteurs par différence, les timings de
la fenêtre glissante du serveur et les relevés mémoire. full_batch_steps
compte les pas où toutes les conversations ont réellement été décodées
ensemble. Vérifier decode_by_shape, notamment 4x3, et comparer avec
graphs.steps_by_shape pour les relectures seules. Une terminaison EOS
peut raccourcir la sortie. Comparer les empreintes avec et sans graphe
draft sur les mêmes entrées. Les TTFT incluent le coût du client HTTP.

La borne causale prend 10 valeurs de 64 à 32768, 12 jusqu'à 131072. Le
prefill ne capture aucun graphe. Une croissance monotone de bout en bout
pour un lot et une largeur fixes peut donc capturer au plus 20 ou 24
graphes cibles cumulés sur les deux cartes et 10 ou 12 pour le draft.
Les trois premiers appels par forme servent d'échauffement. Une forme
évincée peut être recapturée. Le cache LRU garde au plus
`--graph-cache-size 6` formes par carte pour le tronc et autant pour le
draft sur la seconde carte. Les compteurs resident, captures et evictions
distinguent les graphes résidents, les captures cumulées et les entrées
évincées, y compris les formes encore en échauffement.

Avec neuf couches d'attention dont celle du draft, les caches de 528 octets
par position et par couche occupent au total 297/594 Mio à 32k pour 2/4
places et 1188/2376 Mio à 128k. C'est la capacité configurée du serveur
qui fixe ces réservations. Le champ memory de /health est actualisé quand
le worker redevient inactif. Les valeurs sont par carte en octets, les
pics PyTorch sont cumulés depuis le démarrage. Comparer reserved, free
et hot après capture. Les graphes, les poids MTP et les états GDP sont
en supplément. La fraction froide mesurée à 8k avec 414 experts chauds
ne se transpose pas directement à un autre budget.

### p9 · Placement mixte et comparaison du draft via ai-gateway

Le classement `--placement-phase all` additionne les activations prefill et
decode de chaque expert. Les deux phases sont donc pondérées par leurs
volumes dans l'apprentissage. Le serveur conserve le début du classement
de chaque couche après allocation du draft et des caches. Le budget
est calculé par carte. Les 14 premières couches MoE résident sur GPU 0.

Sur la même paire d'instantanés cumulés, comparer les deux classements
avec les valeurs hot de /health, ici estimées pour 4 places à 128k.
Utiliser les instantanés bruts, avant soustraction du trafic initial.

```sh
for phase in decode all; do
  python -m kaillm_nano.placement /bench/train.json /bench/test.json \
    --before /bench/before.json --phase "$phase" --hot-per-gpu 386 305 \
    | jq '{phase,hot_per_gpu,by_phase,layer18:.layers["18"].by_phase,layer20:.layers["20"].by_phase}'
done
```

Comparer by_phase des deux essais à budget identique. baseline_by_phase
représente le placement réellement observé sur test. Le fichier fit.json
de p8 reste utilisable avec les deux classements. À 90k, constituer aussi
un jeu de prompts représentatif du trafic agent. Les huit prompts courts
ne suffisent pas à prédire la latence des contextes longs.

**Serveur.** Même image et même budget dans les deux passes. Fixer la
phase avant de commencer. Définir les chemins GGUF1, GGUF2, TEKKEN et
MTP_GGUF sur le PVC. Lancer à tour de rôle en réglant DRAFT sur off puis on.
Le graphe cible reste activé dans les deux cas.

```bash
extra=()
if [[ "$DRAFT" == on ]]; then extra+=(--draft-graph); fi
kaillm serve --host 0.0.0.0 --port 8000 --gguf "$GGUF1" "$GGUF2" \
  --tokenizer "$TEKKEN" --served-model-name nemochonk-nano \
  --ctx 131072 --places 4 --chunk 64 --linears q8_0 --kv mxfp4 \
  --mtp 2 --mtp-gguf "$MTP_GGUF" --placement /bench/fit.json \
  --placement-phase all --profile-routes --timing-window 64 \
  --reserve-gib 2.5 --host-gib 24 "${extra[@]}"
```

**Client.** NANO_URL est la racine HTTP du pod Nano testé, sans /v1.
GATEWAY_COMPLETIONS est l'URL complète de la route texte /v1/completions.
GATEWAY_MODEL est le nom qui route vers ce pod unique. Le jeton éventuel
est lu dans AI_GATEWAY_API_KEY. Seuls les POST de génération et leur SSE
traversent la gateway. Les GET /health et /v1/timings vont directement à
Nano. Vérifier que la gateway accepte les prompts en IDs, conserve le
streaming, les compteurs d'usage et la limite de sortie. Aucun basculement
automatique sur un autre backend. Le script ne prend pas en charge une
gateway qui expose uniquement le chat.

```bash
bench=(python -m kaillm_nano.concurrency /bench/{a,b,c,d}.json
       --url "$NANO_URL" --generation-url "$GATEWAY_COMPLETIONS"
       --model "$GATEWAY_MODEL" --timeout 7200)
if [[ -n "${AI_GATEWAY_API_KEY:-}" ]]; then bench+=(--api-key-env AI_GATEWAY_API_KEY); fi
"${bench[@]}" --contexts 8192 --batches 2 4 --output 128 --stagger 17
"${bench[@]}" --contexts 32768 --batches 2 4 --output 256 | tee "/bench/$DRAFT-32k.jsonl"
# Après correction du délai de la gateway
"${bench[@]}" --contexts 131072 --batches 2 4 --output 256 | tee "/bench/$DRAFT-128k.jsonl"
```

Le délai client ne prolonge pas les 90 s de la gateway. Si la limite
s'applique avant le premier événement, 4 × 32512 jetons demandent déjà
plus de 1445 jetons/s agrégés pour tenir dans 90 s, hors captures.
Un 504 invalide la mesure. Attendre la fin du trafic avant de relancer.
Pour un témoin direct distinct, si le protocole du banc l'autorise, omettre
--generation-url et --api-key-env et employer --model nemochonk-nano.

Les deux contextes et les deux lots représentent 979968 jetons de prompt
par passe, hors échauffement. Diviser par le débit de prefill agrégé
mesuré, puis ajouter la génération et le démarrage. Contrôler hot,
full_batch_steps, draft_graphs.replays, les empreintes des textes greedy,
les fins de requête, le rapport accepted/proposed, prefill.cold_fraction,
cold.cold_fraction, TTFT et débit. Les captures sont comptabilisées dans
le temps de la première génération de chaque forme. Répéter les mêmes
commandes à chaud pour les isoler.

## p10 · Tête MTP mixte sur SM86

Vérifier le GGUF du PVC avant de réserver deux cartes. L'inventaire CPU
lit l'en-tête et les vues mémoire sans charger les poids sur GPU.

```sh
python -m kaillm_nano.mtp "$MTP_GGUF" | tee /bench/mtp-inventory.json
```

Le rapport liste les noms, types GGML, dimensions logiques et octets du
bloc, ainsi que les tenseurs racine. Le moteur réutilise les embeddings
et la tête de sortie du tronc. Le suffixe du fichier ne détermine aucun
type. La paire ffn_up_exps et ffn_down_exps doit être homogène. Pour
MXFP4, les 512 experts du draft sont reconditionnés par groupes de huit
et conservés en W4A16 Marlin sur cuda:1. Q8_0 conserve son chemin Triton.
Les deux matrices MXFP4 occupent 1 632 Mio dans le fichier, contre
3 264 Mio en Q8_0. Le tronc est placé après cette allocation. Les essais
de placement hors ligne doivent utiliser les nouvelles valeurs hot.

Reprendre la commande p9 avec MTP 2. Contrôler d'abord sans --draft-graph,
puis avec ce drapeau. Le reconditionnement a lieu une fois avant les
captures. Les relectures LRU réutilisent les mêmes poids. Le temps du
Marlin draft est inclus dans mtp_draft sans ajouter de mesure moe_hot
au tronc. Les histogrammes de placement restent ceux des 28 blocs cibles.

```sh
curl -fsS "$NANO_URL/health" | jq '{hot,free_before_placement,memory,
  mtp_info:(.mtp_info | del(.tensors,.root)),draft_graphs,proposed,accepted}'
```

Vérifier backend=marlin_mxfp4, expert_gpu_bytes (poids reconditionnés),
allocated_bytes (delta PyTorch du draft complet, cache compris),
les sorties greedy, les taux d'acceptation et les relectures après
échauffement. Les octets libres avant placement sont mesurés après
libération du cache de l'allocateur. La réserve et --hot s'appliquent
encore à chaque carte.

## p11 · Diagnostic du prefill

Ajouter `--prefill-window 256` au lancement du serveur pour les 256
derniers morceaux, indépendamment de `--timing-window` qui mesure le
décodage. La collecte est désactivée par défaut. À placement, prompts et
concurrence fixes, essayer `--chunk 64`, puis 256 et 512. Commencer sans
MTP. Mesurer aussi le TTFT sans instrumentation. Pour isoler le premier
passage à froid, utiliser des requêtes sans préfixe réutilisé et séparer
la compilation initiale des temps de régime.

```sh
curl -fsS "$NANO_URL/v1/timings" | jq '.prefill | del(.series,.layers,.last)'
python -m kaillm_nano.probe q8-prefill --batch 1 --steps 20
python -m kaillm_nano.probe q8-prefill --batch 4 --steps 20
```

Lire pending à zéro. La fenêtre est glissante, toutes requêtes confondues.
series donne le contexte maximal et les volumes pour chaque morceau,
layers les moyennes par couche et last le dernier morceau. Les compteurs
sont produits par un histogramme GPU par carte suivi d'une copie asynchrone.
L'unicité porte sur le couple couche et expert dans tout le lot du morceau.
uva_payload_bytes suppose une lecture des poids Marlin par couple distinct.
Le trafic PCIe physique dépend du cache et des relectures des tuiles.

Les moyennes en ms de stage0 et stage1 incluent les sous-catégories du tronc.
handoff mesure sur le flux destinataire la copie inter-GPU et l'attente de
la source pendant cette copie. Ce champ peut recouvrir stage0. q8_linear
recouvre les projections Q8 du tronc dans attention, gdp et ffn_other.
gdp_recurrence isole la boucle des trois mises à jour par jeton dans gdp.
histogram donne le coût de la collecte des routes. Ne pas additionner ces
durées imbriquées. step encadre le morceau sur le flux GPU1, y compris
le draft éventuel et le choix du premier jeton sur le dernier morceau.
tokens_per_second est un débit de service sur cette fenêtre, distinct
du TTFT client qui inclut attente, encodage et réseau.

La sonde q8-prefill compare les mêmes poids pour M = batch × chunk,
chunk dans 64, 128, 256, 512. bf16_ms suppose les poids déjà déquantifiés.
expand_bf16_ms inclut la déquantification de chaque appel dans un tampon
BF16 réutilisé, puis F.linear. Comparer ce total à q8_ms, le noyau W8A16
actuel. Vérifier relative_l2 et temporary_bytes avant tout changement.

### p11 · Recouvrement expérimental sur deux cartes

Reprendre la configuration p9, sans MTP, sans réutilisation de préfixe,
avec `--ctx 32768 --places 4 --chunk 512 --placement-phase all`.
Comparer deux démarrages à paramètres identiques, le second avec
`--pipeline-prefill`. Ajouter aux deux `--prefill-window 64 --timing-window 64
--profile-routes` pour le diagnostic. Confirmer les débits sans ces trois
options, après préchauffage de chaque forme. Contrôler les empreintes greedy
à prompts, tailles de lots et longueurs identiques.

Le moteur prépare les métadonnées des deux cartes, lance le transfert k,
puis soumet le morceau k+1 sur GPU0 avant le calcul k sur GPU1. Chaque
carte conserve son flux et l'ordre des écritures GDP/KV. Une fenêtre
contient deux à quatre morceaux complets, ce qui borne le délai avant
réexamen des annulations et admissions. Retour au chemin séquentiel avec
MTP, en présence de décodage, pour les tailles disparates ou le dernier
morceau isolé. Dans /health, pipeline_prefill indique si le mode est actif
et pipelined_chunks compte les morceaux traités dans ces fenêtres.

Dans le pipeline, step mesure sur GPU1 le temps de service par sortie,
remplissage inclus sur le premier morceau. Le stage0 d'un morceau peut
avoir commencé pendant le step précédent. Comparer les fenêtres entières.
La somme stage0 + stage1 peut dépasser step en cas de recouvrement.
La fenêtre glissante de décodage exclut désormais les pas de chauffe et
de capture des graphes, comptés depuis le démarrage dans excluded_steps.
by_shape regroupe ces pas de régime par lot × largeur de vérification.
Avec --profile-routes et --timing-window, mean_per_step mesure l'union
des experts froids du lot par couche à partir des écarts de compteurs.
Les copies de diagnostic autour du pas peuvent ralentir le débit client.

Avec la variable bench de la section p9, lancer séparément les lots 1,
2 puis 4. Relever les compteurs entre les essais. Au-delà du délai de la
gateway utiliser le pod directement si le banc le permet.

```bash
"${bench[@]}" --contexts 16384 --batches 2 --output 256
curl -fsS "$NANO_URL/health" | jq '{pipeline_prefill,pipelined_chunks,memory,graphs}'
curl -fsS "$NANO_URL/v1/timings" | jq '{by_shape,excluded_steps,prefill:(.prefill|del(.layers,.last))}'
```

La limite de --chunk passe à 2048 par conversation. Tester 1024 puis
2048 à une place avant de monter en concurrence. Le pic des temporaires
GDP et MoE dépend du produit lot × morceau. Aucune réduction automatique
en cas de dépassement de VRAM.

### Diagnostic des experts au décodage après p11

Avec `--profile-routes --timing-window 64`, relever les données après
chaque essai à contexte égal. La fenêtre porte sur les 64 derniers pas
de régime toutes formes confondues. Un essai plus long peut donc évincer
entièrement la forme précédente.

```bash
curl -fsS "$NANO_URL/v1/timings" | jq '.by_shape["2x1"] | {steps,mean_ms,expert_totals,layers}'
```

Chaque couche donne des moyennes par pas. unique_total compte les experts
distincts touchés sur le pas, repeated_total ceux utilisés par au moins
deux positions. Les suffixes hot et cold distinguent les deux placements.
Pour 2x1, repeated_total est exactement la taille de l'intersection des
deux top-10, donc unique_total + repeated_total vaut 20 par couche.
Pour 4x1, un expert utilisé quatre fois compte une seule fois dans
repeated_total. Avec plusieurs positions par conversation, les répétitions
peuvent aussi provenir d'une seule conversation. expert_totals additionne
les moyennes des couches en gardant les identités d'experts propres à
chaque couche. À 2x1 sur les 28 couches du tronc, routes doit valoir 560.
Le volume UVA reste une estimation logique. Ces compteurs ne mesurent pas
les transactions mémoire du noyau Marlin.

## Mesures Prometheus et comparaison des essais

Conserver la référence p11 à `31f58268` pour terminer les essais A/B/C.
Sur l'image suivante, garder le placement, les prompts, la température,
la taille de morceau et le nombre de conversations identiques pour mesurer
le coût de l'instrumentation. Utiliser le SHA comme label de cible du
collecteur et conserver le digest de l'image avec les résultats.

Le serveur expose `GET /metrics` sur le port HTTP existant du pod.
Le client Prometheus est déjà une dépendance de l'image vLLM. Le point
de collecte lit les compteurs en mémoire CPU, même si le worker est en
échec. Il ne consulte ni les événements CUDA en attente ni les routes GPU.
Utiliser le réseau interne du banc. Aucun prompt, identifiant de requête
ou nom d'agent dans les labels. Configurer la collecte de chaque pod
séparément avec le chemin /metrics, par exemple toutes les 10 secondes.
La publication ne configure aucun collecteur dans le cluster.

```bash
curl -fsS "$NANO_URL/metrics" | grep '^kaillm_' | head -40
```

- kaillm_worker_up, kaillm_waiting et kaillm_running indiquent la santé,
  la file et le nombre de demandes actives, prefill compris.
- kaillm_requests_total distingue stop, length, cancelled, error et
  queue_full après validation. Les refus de validation HTTP sont exclus.
- kaillm_queue_seconds mesure l'attente avant admission. Le délai
  kaillm_engine_ttft_seconds part de la mise en file et finit au premier
  jeton échantillonné, même invisible, hors tokenisation et réseau.
  kaillm_request_seconds couvre le traitement API jusqu'à la lecture du
  dernier jeton des requêtes réussies.
- kaillm_generated_total et kaillm_prompt_tokens_total mesurent les
  jetons générés et ceux réellement traités au prefill.
  kaillm_prefix_reused_tokens_total compte les jetons restaurés.
  kaillm_last_memory_bytes est un relevé au démarrage ou au retour au
  repos. Pour l'activité instantanée des cartes, utiliser la télémétrie GPU.
- Les séries kaillm_profile_* exigent --timing-window pour le décodage,
  --prefill-window pour le prefill. Ajouter --profile-routes pour les
  experts du décodage. Seuls les pas terminés et dépouillés sont inclus.
  Le label shape donne le lot au prefill et lot × largeur au décodage.
  Les temps imbriqués ne doivent pas être additionnés. Les compteurs
  d'octets UVA représentent un volume logique.

Exemples pour une cible isolée dans VictoriaMetrics ou Prometheus,
sur une durée comprenant plusieurs collectes.

```promql
rate(kaillm_generated_total[2m])
histogram_quantile(0.95, rate(kaillm_engine_ttft_seconds_bucket[10m]))
1000 * rate(kaillm_profile_seconds_total{phase="decode",operation="step"}[2m])
  / ignoring(operation) rate(kaillm_profile_steps_total{phase="decode"}[2m])
```

Le JSON de `python -m kaillm_nano.concurrency` inclut trial_profile
pour chaque essai isolé. Ce champ calcule les moyennes par différence
des compteurs de /v1/timings avant et après génération, même si la
fenêtre glissante couvre plusieurs essais. Les moyennes de timings.by_shape
et timings.prefill restent glissantes. À la gateway, comparer ttft_ms
(premier événement avec choix), first_text_ms (premier texte non vide)
et p95_text_gap_ms (écart entre fragments de texte non vides, nul au sens
JSON si moins de deux). Un fragment SSE peut contenir plusieurs jetons.

### Première vérification de l'intégration vLLM native

Dans un processus séparé de l'image 9192bb29, sans poids ni carte réservée,
exécuter la sonde suivante et conserver son code retour et sa dernière
ligne JSON. Cette commande est indépendante du démarrage du serveur.

```bash
python -m kaillm_nano.native_probe
```

La sonde vérifie que CacheConfig accepte un type de cache personnalisé
uint8 et appelle le mécanisme de plafonnement du prefill de vLLM avec deux
étages et une file simulée. Pour 1537 jetons non calculés et un minimum de
512, le plafond attendu vaut 769. Il est désactivé si le scheduler impose
l'alignement hybride ou un découpage par multiples de 64. Ces cas simulés
ne déterminent pas les drapeaux effectifs de Nano. La sonde analyse
également la source du backend Mistral 5 installé. Un résultat ok avec
sm86=false signifie que les interfaces testées fonctionnent et que le
backend d'origine exclut encore Ampere.

La prochaine vérification native doit comparer les sorties sur des pages
non contiguës et un lot mixte prefill/décodage avec les métadonnées vLLM.
Dans cette révision, la couche de sparse_mqa.py choisit explicitement son
backend. Il faut prendre en charge le chemin de prefill et la disposition
Nano (272 octets KV MXFP4 et 256 octets d'index BF16) sans réinterpréter
les 528 octets comme une ligne KV FP8 ou allouer deux fois l'index.

## p12 · Attention sparse MQA sur Ampere

Conserver le chemin de référence par défaut. Ajouter `--tiled-attention`
pour tester la lecture commune des K/V MXFP4 par les 16 têtes BF16.
Le noyau décompresse une tuile de 16 positions sur place et utilise des
produits matriciels BF16 avec accumulation FP32. Sur les petites formes,
il répartit les positions sélectionnées entre plusieurs blocs CUDA
puis combine les maxima, sommes et numérateurs de softmax en FP32.
À 512 requêtes aplaties, il écrit le résultat sans étape de fusion.
Le format du cache et la sélection DSA restent identiques. Les réductions
changent d'ordre, une identité bit à bit des logits n'est pas garantie.

Avant le serveur, sur une seule carte visible, comparer les noyaux
dans le même processus, avec les mêmes pages permutées de stride 528.
La sonde vérifie toutes les sorties contre le noyau précédent, puis
échantillonne des lignes par conversation pour une référence dense sur
les KV sélectionnés. Elle vérifie aussi le cas entièrement masqué.

```bash
for b in 1 2 4; do
  python -m kaillm_nano.probe attention --context 16384 --batch "$b" --steps 20
done
python -m kaillm_nano.probe attention --context 131072 --batch 2 --steps 20
python -m kaillm_nano.probe attention --context 32768 --batch 1 --width 512 --steps 5
```

Comparer attention_ms (référence), tiled_ms, index_ms, splits et max_abs.
La durée d'indexation est extérieure aux deux mesures de sparse MQA.
En cas de succès, rejouer dans la même image le test A p11 à chaud,
puis ajouter uniquement --tiled-attention. Vérifier tiled_attention
et attention_blocks dans /health. Utiliser --prefill-window 64 et
--timing-window 64, --mtp 0, --chunk 512, les mêmes jetons de prompt
et le même placement. Comparer les empreintes greedy et les mesures
trial_profile de concurrency, à 16k puis 32k. Faire ensuite varier
--pipeline-prefill séparément. Les sous-mesures kv_write, dsa_select
(scores et top-k ou masque court) et sparse_mqa (fusion incluse)
sont incluses dans attention, qui comprend aussi les projections et
normalisations. Les étapes sur deux cartes peuvent se recouvrir.

## p14 · Isoler l’admission des requêtes et le transfert entre cartes

Conserver p13 (63ba6e2d) comme référence pour la décision sur l’attention.
Les deux nouvelles options sont indépendantes de --tiled-attention et
désactivées par défaut. Garder la même option d’attention dans toute la série.

1. Rejouer 2 × 16k avec --chunk 512, --mtp 0, --prefill-window 64 et
   --timing-window 64. Comparer les compteurs par essai dans concurrency.
2. Ajouter uniquement --prefill-join-ms 25. Après une période sans travail,
   attendre les autres requêtes au maximum 25 ms depuis la première admission.
   La date limite reste fixe, même avec quatre places. Aucune attente
   supplémentaire lors d'un décodage en cours.
3. Ajouter --pipeline-prefill avec la même attente. Cette variante utilise
   les flux habituels. Mesurer aussi 1 × 32k pour isoler le recouvrement.
4. Ajouter --pipeline-streams. Deux flux de calcul et deux de transfert
   persistants séparent les dépendances des copies inter-cartes. Les
   événements ordonnent la production, la copie puis la consommation.
   Le worker soumet toujours les opérations Python dans un seul thread.
   Surveiller la VRAM, les allocations temporaires peuvent varier par flux.
   Vérifier les empreintes greedy à formes de lots identiques.

Dans counters, prefill_by_batch et pipeline_by_batch comptent les morceaux
par taille de lot, le second étant un sous-ensemble du premier. Pour deux
prompts de 16128 jetons admis ensemble, attendre 32 morceaux de lot 2,
dont 31 pleins. mixed_decode_steps compte les passages de l'ordonnanceur
qui ont servi du décodage et du prefill dans la même itération.
Le pipeline reste désactivé sur ces passages. Les latences client y incluent
le temps du prefill intercalé entre deux jetons.

Dans trial_profile.prefill, comparer host_stage0, host_stage1 et
host_handoff aux durées CUDA stage0, stage1 et handoff. Les mesures host
chronomètrent la soumission CPU, y compris les blocages éventuels.
Les métadonnées sont préparées avant le premier étage de chaque fenêtre.
Les durées CUDA incluent les trous de soumission et les attentes du flux.
La baisse de handoff seule ne démontre aucun gain de débit. Comparer le
TTFT du dernier agent et les deux first_text_ms. Confirmer tout gain sans
profilage avant de changer les valeurs par défaut.

### Plafond de prefill pendant la génération

Avec `--chunk 512 --mixed-prefill-tokens 256`, une itération qui comporte
encore des décodeurs après échantillonnage traite au maximum 256 nouveaux
jetons de prompt au total. Les prompts restants avancent de la même largeur,
limitée par le plus court reste. Dès que les décodeurs ont terminé, le budget
habituel par conversation revient. Zéro conserve le comportement précédent.
C'est une borne en jetons, sans garantie de temps. Comparer un agent déjà
en génération et un second qui arrive ensuite avec un long prompt. Relever
mixed_decode_steps, p95_text_gap_ms du premier et first_text_ms du second.
Une paire de prompts simultanés qui terminent ensemble ne teste pas ce cas.

### Indexeur DSA expérimental

`--tiled-indexer` mutualise la lecture des clés BF16 pour 16 positions
d'une même conversation, sur des largeurs multiples de 16. Le décodage
ordinaire conserve le noyau précédent. Le top-k reste inchangé. Comparer
dsa_scores et dsa_topk (inclus dans dsa_select). Tester d'abord
`python -m kaillm_nano.probe attention --context 32768 --batch 2 --width 512 --steps 5`.
Comparer index_ms, index_tiled_ms et index_changed_rows. Ce dernier compte
les lignes dont l'ensemble sélectionné diffère même après tri des indices.
Contrôler les réponses greedy car l'ordre des réductions BF16 × BF16 avec
accumulation FP32 peut modifier le classement de scores voisins.

### Rejeu hors ligne à jetons imposés

Dans un Job avec deux GPU libres, charger une fois la cible et utiliser
deux places isolées. Les passes A et B sont séquentielles, en eager, avec
le même placement GPU. Ne pas lancer à côté d'un serveur chargé.
Fournir le tableau JSON des IDs exacts du prompt après template. Exemple
avec les options GGUF et tokenizer du serveur dans le tableau Bash model.

```bash
python -m kaillm_nano.teacher "${model[@]}" --ctx 32768 --places 4 \
  --linears q8_0 --placement /bench/fit.json --placement-phase all \
  --prompt-ids /bench/q1.json --steps 500 --no-thinking \
  --chunk 512 --variant chunk --candidate-chunk 1024
```

Utiliser --variant same pour le contrôle, ou --variant attention ou
--variant indexer sans --candidate-chunk pour inverser une seule option.
Par défaut les deux chemins consomment les choix greedy du premier.
--force-ids accepte une liste JSON de jetons de continuation à imposer
jusqu'à EOS ou la limite demandée. --no-thinking reproduit le blocage des
deux marqueurs et suppose un prompt déjà correctement encodé. first_change
indique le premier désaccord de top-1 (offset de sortie à partir de zéro),
les marges top-1/top-2 et les logits des deux gagnants dans chaque passe.
--trace écrit un nouveau JSONL par position dans un fichier inexistant.
Ce diagnostic ne teste ni les graphes CUDA ni l'ordonnancement concurrent.

### p15 · Essais sur la base de p13 B

Garder --tiled-attention, --chunk 512, --mtp 0, --places 4, le placement
en phase all et les mêmes entrées. L'indexeur tuilé est indépendant du
noyau d'attention. Les deux options de p15 sont inactives par défaut.
Le module teacher se lance en processus séparé, jamais au démarrage.

- Sur une carte, exécuter la sonde attention à --batch 2, d'abord avec
  --context 4096 --width 64 (masquage et pages), puis avec --context 32768
  --width 512 (coût du prefill). Comparer les ensembles d'indices et les
  temps d'indexation sur les mêmes données.
- Sur deux cartes, mesurer 1 × 16k, 2 × 16k, 1 × 32k puis 2 × 32k à
  chaud avec et sans --tiled-indexer. Garder les réglages p14 inchangés.
  Relever trial_profile.prefill par taille de lot, notamment dsa_scores,
  dsa_topk, dsa_select, sparse_mqa et moe_cold_uva. Les deux premiers
  temps sont inclus dans dsa_select. Comparer les empreintes des réponses.
- Isoler ensuite --mixed-prefill-tokens 256. Attendre le premier texte
  d'une génération longue avant de soumettre un second prompt de 16k.
  Mesurer aussi la plus longue interruption de la première génération,
  (max_text_gap_ms), car le p95 peut masquer quelques pauses longues. Relever les différences
  de mixed_decode_steps sur /health et le délai du second agent.
