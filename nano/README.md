# Nano sur SM86 • validation des noyaux

Cette image de développement teste des composants isolés sur des données synthétiques.
Elle ne démarre aucun serveur. Elle ne modifie ni Qwen4 ni le vLLM installé.
Les interfaces Marlin sont celles du [commit ca8a384c](https://github.com/vllm-project/vllm/tree/ca8a384c54e9f6dd680e9c79d8026667dd28de05).
Utiliser une image CUDA avec ce vLLM, Torch, Triton, NumPy et Python.
La lecture des poids réels via formats.iter_experts exige aussi le paquet gguf avec MXFP4.

## Reproduction depuis la racine du fork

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
Les tests ne couvrent pas encore le chargeur complet ML5, la réservation du cache hybride
vLLM, GDP, le routeur, NCCL, les graphes, la MTP ni le service de conversations.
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
