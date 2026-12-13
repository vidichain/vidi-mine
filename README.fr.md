# vidi-mine — le mineur GPU pour VIDI

**Français** · [English](README.md) · [العربية](README.ar.md) · [Bahasa Indonesia](README.id.md) · [Deutsch](README.de.md) · [Ελληνικά](README.el.md) · [Español](README.es.md) · [简体中文](README.zh.md) · [Hrvatski](README.hr.md) · [עברית](README.he.md) · [Italiano](README.it.md) · [日本語](README.ja.md) · [Nederlands](README.nl.md) · [한국어](README.ko.md) · [Polski](README.pl.md) · [Português](README.pt.md) · [Русский](README.ru.md) · [Română](README.ro.md) · [Türkçe](README.tr.md) · [Slovenčina](README.sk.md) · [Svenska](README.sv.md)

Minez du VIDI sur des GPU grand public : le travail de minage est une véritable passe avant int8
d'un Transformer sur le GPU, et chaque bloc est vérifié par des pairs qui le recalculent à
l'identique, bit pour bit. Voici l'application de minage du projet VIDI à lancement équitable ; la
base de kernels de la boucle de jugement vit dans [`vidi-kernels/`](https://github.com/vidichain/vidi-kernels/) et les règles
de la chaîne dans [`vidi-node/`](https://github.com/vidichain/vidi-node/).

> **Mine on the level. AI work, human vidi.**

Les jetons du testnet n'ont aucune valeur.

## Vue d'ensemble

VIDI se lance équitablement : pas de pré-minage, pas d'investisseurs, pas de pièces gratuites. La
seule façon pour de nouvelles pièces d'exister, c'est que le GPU de quelqu'un accomplit un vrai
travail d'IA — une passe avant int8 d'un Transformer — et que le réseau puisse réexécuter ce
travail exact pour le confirmer. Ce dépôt contient le programme qui accomplit ce travail sur votre
GPU.

Trois faits définissent la conception :

- **Le travail est réel.** Une tentative de minage est une inférence authentique sur un prompt
  déterministe, pas une boucle de hachage avec des étapes en plus.
- **La vérification est le même calcul.** Un bloc n'est accepté qu'après qu'un vérificateur
  indépendant a refait les calculs bit pour bit. Il n'y a rien à croire — seulement quelque chose à
  recalculer.
- **La récompense de bloc se répartit 70 / 30 / 0** : 70 % au mineur qui a trouvé le bloc, 30 %
  aux stakeurs, 0 % aux développeurs. Pour toujours.

## Comment fonctionne le minage

Une **unité** de minage est une inférence honnête :

```
prev hash + miner id + nonce + height
        → PCG64 prompt (deterministic, no ML framework, no floats)
        → int8 forward pass (5 steps, 4 committed tokens)
        → token draws + digests
        → difficulty check (leading zero bits ≥ target)
```

Une tentative se déroule ainsi :

1. Mélange la pointe de la chaîne, votre id de mineur, un nonce et la hauteur du bloc en un prompt
   déterministe (PCG64 — math entière pure, pas de framework de ML).
2. Exécute la passe avant int8 sur ce prompt : 5 étapes de décodeur, 4 tokens validés.
3. Tire les tokens et calcule leurs digests.
4. Compare le digest à la difficulté : assez de bits zéro en tête ?

La plupart des unités échouent. En cas de **succès (hit)**, le mineur assemble le bloc à partir du
modèle (template) du nœud, le signe (ML-DSA-87) et le soumet (submit-confirm : le nœud recalcule la
passe avant — demandant à ce GPU, quand il est libre, d'aider à vérifier son propre bloc). La
vérification est le même calcul, pas un contrôle ponctuel : un vérificateur incapable de refaire
les calculs bit pour bit ne peut pas accepter le bloc.

Le même binaire sert aussi un **verify RPC** : en attendant entre les unités, cette machine
revérifie des blocs distants pour le réseau. Un contexte GPU, des tâches en série — le minage
d'abord, la vérification dans les fenêtres libres.

Le mineur parle à trois faces du réseau :

```mermaid
flowchart LR
    M["mine_8b_net<br/>(your GPU)"]
    M -- "TN_NODE_RPC<br/>templates · hit submit" --> N["vidi-node"]
    M -- "TN_POOL_ADDR<br/>shares · hit relay · settlement" --> P["vidi-pool"]
    V["other verifiers"] -- "TN_MINER_RPC<br/>verify requests" --> M
```

## Ce que contient ce dépôt

| chemin | contenu |
|---|---|
| `crates/vidi-mine/src/bin/mine_8b_net.rs` | le code source du binaire du mineur (artefact généré — ne jamais modifier à la main) |
| `tools/gen_mine_8b_net.py` | le générateur — la source unique du mineur |
| `tools/mine_8b_net_tail.rs` | le segment de boucle réseau que le générateur consomme |
| `crates/vidi-mine/tests/p148_spawn_pins.rs` | pins : les faces des arguments sont jugées avant l'initialisation pack/GPU |
| `crates/vidi-mine/tests/gen_freshness.rs` | pins : l'artefact est frais à l'octet près par rapport au générateur |
| `tools/miner-ctl` | opérations de flotte : démarrer / arrêter / statut (sortie propre uniquement, pas de voie d'arrêt forcé) |
| `tools/gate_harness.py` | porte d'arrêt propre : détection de l'arrêt <5s, sortie nette, aucun panic |
| `tools/summarize_r3.py` | synthétiseur A/B de l'état de streaming (porte d'exactitude bit pour bit + verdict) |
| `tools/drive_r3.sh` | pilote les états A/B et alimente le synthétiseur |

Le binaire du mineur est **généré, pas écrit** — la contrainte directrice de ce code :

```mermaid
flowchart LR
    A["vidi-kernels:<br/>mine_8b.rs<br/>(frozen judge loop)"] --> G["tools/gen_mine_8b_net.py<br/>(mechanical generator)"]
    B["tools/mine_8b_net_tail.rs<br/>(network loop)"] --> G
    G --> C["mine_8b_net.rs<br/>(generated miner)"]
```

### La discipline du générateur (pourquoi on ne modifie jamais le mineur à la main)

`crates/vidi-mine/src/bin/mine_8b_net.rs` est assemblé mécaniquement par
[`tools/gen_mine_8b_net.py`](tools/gen_mine_8b_net.py) à partir de deux entrées :

| entrée | ce que c'est |
|---|---|
| `vidi-kernels/.../mine_8b.rs` | la base figée de la boucle de jugement (kernels WGSL, famille de samplers, pow_seed, chacha20) — copiée telle quelle, sans modification |
| [`tools/mine_8b_net_tail.rs`](tools/mine_8b_net_tail.rs) | le fragment de boucle réseau qui complète `main()` : RPC du nœud, client de pool, soumission des succès, serveur de vérification, mémoire des sceaux, réexpédition |

La génération impose l'invariant central : la boucle de jugement doit rester **identique bit
pour bit** entre le mineur qui mine et chaque vérificateur qui recontrôle. Le générateur localise
chaque segment par **ancres de contenu**, vérifie que chaque ancre apparaît exactement une fois
dans sa fenêtre de recherche, exécute des sondes d'intégrité de clones et des scans d'hygiène, et
seulement alors écrit le produit (vérifier-puis-écrire : un assert déclenché ne laisse jamais une
source de mineur cassée dans l'arbre). La dérive de la boucle de jugement casse le générateur
bruyamment au lieu de changer silencieusement ce que le mineur calcule.

Un test de régression fixe cela mécaniquement :
[`tests/gen_freshness.rs`](crates/vidi-mine/tests/gen_freshness.rs) exécute le générateur dans un
répertoire temporaire et compare l'octet par octet la sortie à l'artefact commis — un artefact
périmé rend la suite de tests rouge au lieu de passer inaperçue dans git.

Regénérer et compiler :

```sh
python tools/gen_mine_8b_net.py && cargo build --release
# CUDA performance backend (optional; needs nvcc + a matching host toolchain):
cargo build --release --features cuda
```

Dépendances de chemins inter-workspace (valables dans ce monorepo) : `tnet-core`
(`vidi-node`), `pow2-pcg64` + `vidi-kernels-ref` + `kernels-cuda` optionnel (`vidi-kernels`), Dans un clone autonome, gardez les checkouts voisins à côté de ce dépôt, aux chemins référencés par le manifeste : `vidi-kernels`, `vidi-node` et `vidi-sdk` (pour la suite de tests). La face TLS du RPC du nœud est une inclusion au niveau fichier, pas un crate : le mineur fait un path-include de `transport_tls.rs` directement depuis le checkout de `vidi-node`, le même voisin suffit donc.
`vidi-sdk` (dev-dependency : la face de conformité d'égalité d'octets pour le constructeur forward-tx autonome). La base figée est
lue depuis `vidi-kernels` au moment de la génération.

## Démarrage rapide

1. Récupérez et vérifiez le pack de poids et les fixtures avec [`vidi-models`](https://github.com/vidichain/vidi-models/)
   (`fetch`, puis `verify` ; les deux contrôlent les SHA256SUMS). Le pack est livré comme artefact
   de release — jamais dans git.
2. Générez, puis compilez (voir ci-dessus).
3. Démarrez un nœud et notez son adresse `--rpc`. La valeur par défaut du nœud est
   `127.0.0.1:9211`, tandis que ce mineur utilise par défaut `127.0.0.1:9111` — définissez
   `TN_NODE_RPC` explicitement ; les deux valeurs par défaut ne correspondent pas.
4. Exportez `TN_PACK_DIR` et `TN_U4DIR`, puis lancez `./target/release/mine_8b_net`.
5. La première exécution lit tout le pack et est limitée par l'I/O avant d'être limitée par le GPU
   — gardez le pack sur un SSD, ou préchauffez le cache de pages.

Arrêtez proprement en touchant le fichier sentinelle `TN_STOP_FILE` — le mineur le vérifie en tête
de boucle et à chaque frontière entre tâches en file (les drainages verify et spotcheck re-sondent,
donc une file occupée ne peut pas cacher une demande d'arrêt) — et laissez l'unité en cours se
terminer. Ne tuez jamais brutalement un processus GPU.

## Backends

| backend | quoi |
|---|---|
| `wgsl` | le cœur de référence, tout fabricant, pas de toolkit nécessaire — **c'est le réglage par défaut quand rien n'est défini** |
| `cuda` | le cœur de performance NVIDIA ; exigence explicite (une porte KAT au démarrage échoue de façon fermée — pas de repli silencieux vers wgsl) |
| `auto` | essaie cuda, retombe sur wgsl avec un WARN bruyant (la seule orthographe autorisée à retomber) |

Se règle avec `--backend wgsl|cuda|auto` ou `TN_BACKEND` (même face). Un `cuda` explicite détruit
toute la pile de buffers WGSL au démarrage (~9 GB de buffers que le chemin CUDA ne touche jamais)
pour que les deux ne partagent jamais la carte ; `auto` garde la pile WGSL vivante comme repli, si
bien que sur une carte juste il exécute les deux et la sonde remonte l'OOM comme le repli typé vers
wgsl.

Réglages d'exécution de la VRAM (lus par le `kernels-cuda` lié, tous désactivés par défaut,
`=0`/`=false` désactive) : `VRAM_LAYER_STREAM=1` diffuse les poids couche par couche via un staging
ancré côté hôte — la recette pour cartes de 8 GB (ensemble de travail mesuré ≈2.9 GiB ; avec
`VRAM_LAYER_HOST=pread`, une carte de 4 GB mine avec ≈2.5 GiB par mineur). `VRAM_LOGITS_I32=1`
réduit de moitié le workspace des logits. CUDA exige un GPU NVIDIA de classe Turing ou plus récent.
La face WGSL n'a pas de streaming — c'est le chemin de référence pour 12 GB et plus.

## Miner en solo ou vers un pool

Solo : sans `TN_POOL_ADDR` (non défini), chaque bloc trouvé paie directement le portefeuille du
mineur — la boucle est identique à l'octet près au comportement d'avant le pool.

Pool : définissez `TN_POOL_ADDR` (un `host:port`) et le mineur gère les parts (shares), la
retransmission des succès, les réponses aux contrôles ponctuels et la réexpédition des
règlements. Le mécanisme :

- chaque unité qui dépasse la cible de share du pool est rapportée comme une **part (share)**
  (crédit au prorata sur les 70 % de coinbase mineur de la manche) ;
- un **succès (hit)** de bloc est retransmis via le pool, ce qui ouvre une **obligation** de
  règlement — le mineur réexpédie alors la coinbase de cette manche vers le portefeuille du pool
  avec un paiement de financement à la fois, et le rapporte ;
- l'obligation survit à une coupure de connexion : à la reconnexion, le mineur rapporte à nouveau
  les paiements en vol avec leurs tx ids d'origine, et les réponses du pool sont idempotentes (déjà
  financée / déjà payée / manche inconnue sont toutes bénignes) ;
- cinq échecs réels de réexpédition consécutifs basculent le réexpéditeur dans un état
  d'intervention manuelle — il s'arrête plutôt que d'accumuler des strikes supplémentaires.

Avec `TN_POOL_WALLET`, le hello porte un engagement de réexpédition signé ; si le pool le refuse,
le mineur réessaie sans et reste en comptabilité solo, bruyamment.

## Vérifier les autres (le verify RPC)

Le mineur écoute sur `TN_MINER_RPC` (par défaut `127.0.0.1:9121`) et répond aux requêtes
`{"verify":{seed,nonce,height,miner}}` par un verdict de recalcul **signé** (la clé ML-DSA-87 signe
la réponse sur trois domaines indépendants : le verdict lui-même, une affirmation sur le pack en
cours d'exécution et un reçu de réexécution qui porte toute l'entrée pour qu'un tiers puisse
réexécuter et comparer). Les requêtes malformées reçoivent un refus typé — elles ne tuent jamais le
mineur. La file des tâches est bornée (16 ; au-delà : une réponse d'occupation), les connexions
sont plafonnées et les lignes sont plafonnées à 1 MiB.

## Référence d'exécution

| env | signification |
|---|---|
| `TN_PACK_DIR` | répertoire du pack de poids int8 (artefact de release, pas dans git) |
| `TN_U4DIR` | répertoire des fixtures de minage (artefact de release, pas dans git) |
| `TN_NODE_RPC` | endpoint RPC du nœud (par défaut `127.0.0.1:9111` ; le `--rpc` par défaut du nœud est `9211`, définissez donc ceci explicitement) |
| `TN_MINER_RPC` | adresse d'écoute locale du verify-RPC (par défaut `127.0.0.1:9121`) |
| `TN_MINER_ID` | étiquette du mineur (par défaut : le nom d'hôte) |
| `TN_KEY` | fichier de clé du mineur (secret ML-DSA-87 de 4896 octets ; généré automatiquement ; ne jamais committer — `*.key` est ignoré par git) |
| `TN_STOP_FILE` | fichier sentinelle d'arrêt propre (tête de boucle + chaque frontière entre tâches en file) |
| `TN_POOL_ADDR` | endpoint du pool `host:port` — non défini = solo |
| `TN_POOL_WALLET` | portefeuille du pool vers lequel vos coinbases réglées sont réexpédiées automatiquement (l'engagement signé voyage dans le hello) |
| `TN_NODE_TLS` | `1`/`true` appelle le nœud via le transport TLS propre du nœud ; non défini = texte brut ; toute autre valeur sort avec le code 2 |
| `TN_NODE_PIN` | empreintes de certificat séparées par des virgules (SHA256, hex) exigées par cette face TLS ; vide = la politique d'identité réseau du transport |
| `TN_VERIFY_HEARTBEAT` | diffuse des trames de progression `{"vrb"}` pendant le recalcul de vérification — **activé par défaut** ; le nœud réarme sa fenêtre de silence à chaque trame (sinon, un GPU lent perd son vote à la fenêtre de silence de 90s). Définissez `0`/`false` uniquement pour un nœud antérieur à la boucle de lignes qui ne peut pas ignorer les lignes de progression |
| `M8NET_ALIVE_SECS` | intervalle du battement de vivacité (par défaut `300`) : `M8NET alive tip=<h> hits=<n>` s'imprime en tête de boucle **et dans les drainages verify/spotcheck**, si bien que le mtime du log reflète la vivacité même si le nœud est tombé ou qu'un succès est en vol |
| `TN_BACKEND` | `wgsl` (par défaut) / `cuda` / `auto` — voir Backends ci-dessus |
| `TN_SEAL_TRIGGER` | construit un sceau tous les N blocs gagnés (par défaut `16`, plancher `1`) |
| `TN_SEAL_REBUILD` | `0` désactive la reconstruction des fixtures autoritaire par la chaîne au démarrage |
| `TN_HIT_SUBMIT_ATTEMPTS` | budget de tentatives de soumission par succès, 1..=5 (par défaut `3` ; backoff 2/4/8s) |
| `TN_HIT_REPLY_QUIET_S` | secondes pendant lesquelles une réponse à un succès peut rester silencieuse avant que la tentative soit comptée comme morte (par défaut `12`, borné 1..=600) |

Drapeaux : `--print-pk` imprime la clé publique du mineur + l'adresse et sort ;
`--backend wgsl|cuda|auto` (même face que `TN_BACKEND`). Les portes de debug internes `TN_B2C_TRACE` /
`TN_B2C_DUMP_L1` et les réglages de trace côté kernels `VRAM_*` / `P1_*` / `P2_*` existent dans le
binaire, mais ce sont des faces de diagnostic, pas des réglages d'exploitation.

Codes de sortie : `0` propre ; `1` refus local typé ; `2` argument invalide ou configuration TLS
(jugé en millisecondes, avant toute initialisation GPU) ; `3` échec de KAT/chargement CUDA (un cuda
explicite ne retombe jamais) ; `4` problème de clé/ACL ; `5`–`7` échecs d'encodage / face-wire /
construction de sceau — tous bruyants, tous avant ou entre les manches.

## Glossaire

| terme | signification |
|---|---|
| unité | une tentative de minage : une inférence int8 complète et honnête sur un prompt dérivé du nonce |
| prompt | l'entrée que l'unité traite, dérivée de façon déterministe de prev hash + miner id + nonce + height (PCG64) |
| succès (hit) | une unité dont le digest de sortie dépasse la difficulté du réseau (assez de bits zéro en tête) |
| difficulté | le nombre de bits zéro en tête que le digest d'un succès doit afficher ; fixé par la chaîne et réajusté dans le temps |
| part (share) | une unité qui dépasse la cible de share du pool (plus basse) — preuve de travail contribuée à la manche du pool |
| template | le squelette de bloc que le nœud remet au mineur ; une unité gagnante y est assemblée |
| coinbase | la sortie de nouvelles pièces du bloc : 70 % mineur / 30 % stakeurs / 0 % développeurs, pour toujours |
| sceau | la structure mémoire que le mineur construit tous les `TN_SEAL_TRIGGER` blocs gagnés et que le nœud vérifie |
| escrow | les pièces qu'un bloc scellé retient jusqu'à ce qu'un sceau ultérieur prouve que la mémoire de minage est honnête |
| submit-confirm | le nœud n'accepte un succès qu'après avoir recalculé la passe avant à l'identique bit pour bit |
| verify RPC | le petit serveur du mineur (`TN_MINER_RPC`) qui répond aux requêtes de recalcul par des verdicts signés |
| spot-check | une sonde légère confirmant qu'un mineur exécute réellement le calcul qu'il prétend exécuter |
| réexpéditeur (forwarder) | le composant qui règle un succès en pool en payant la coinbase de la manche au portefeuille du pool |
| boucle de jugement | le cœur de calcul figé (dans `vidi-kernels`) qui définit ce que tout mineur et tout vérificateur calculent |
| pack de poids (weight pack) | les poids int8 du modèle — un artefact de release via `vidi-models`, ancré par hachage, jamais dans git |
| fixtures | les entrées de minage par hauteur que la chaîne dérive (`TN_U4DIR`) |
| KAT | test à réponse connue : vecteurs fixes que les backends doivent reproduire au démarrage ou refuser de tourner |
| fail-closed | refuser plutôt que deviner : une entrée impossible arrête l'opération bruyamment au lieu d'improviser |

## Parcours de lecture (si vous voulez apprendre le code)

1. Ce README — la forme du système.
2. [`vidi-kernels/`](https://github.com/vidichain/vidi-kernels/) — la boucle de jugement (`mine_8b.rs`) : le calcul que tout
   mineur et tout vérificateur doivent reproduire à l'identique bit pour bit.
3. [`tools/gen_mine_8b_net.py`](tools/gen_mine_8b_net.py) — comment l'artefact est assemblé (lisez
   d'abord les commentaires d'en-tête).
4. [`tools/mine_8b_net_tail.rs`](tools/mine_8b_net_tail.rs) — la boucle réseau : RPC du nœud,
   client de pool, soumission des succès, serveur de vérification, réexpédition.
5. [`crates/vidi-mine/tests/`](crates/vidi-mine/tests/) — les pins qui gardent l'artefact honnête
   (fraîcheur + faces des arguments).
6. Voisins : [`vidi-node/`](https://github.com/vidichain/vidi-node/) (règles de la chaîne),
   [`vidi-models/`](https://github.com/vidichain/vidi-models/) (poids),
   [`vidi-pool/`](https://github.com/vidichain/vidi-pool/) (minage en pool),
   [`vidi-scan/`](https://github.com/vidichain/vidi-scan/) (observer la chaîne),
   [`vidi-wallet/`](https://github.com/vidichain/vidi-wallet/) (clés et paiements).

## Ce que le mineur refuse (faces fail-closed)

- Difficulté de template impossible (bits hors de `[1, BITS_MAX]`) — refuser la manche plutôt que
  de miner une chaîne imminable.
- Un sceau que le nœud refuse : bissection du candidat de tête (une entrée périmée coûte quelques
  manches, pas l'escrow du lot) — et seul un refus d'**origine nœud** déclenche cela ; les échecs
  locaux de parsing sautent la manche sans toucher la mémoire des sceaux.
- Hex malformé sur n'importe quelle face réseau (tip hash, prev du template, champs
  verify/spotcheck) : refus typé à ce pair ou un saut de manche bruyant — jamais une sortie du
  processus, jamais un panic sur des données distantes.
- Lignes endommagées du log de minage : sautées bruyamment au chargement (un sous-comptage honnête
  coûte de l'escrow ; un sur-comptage coûte tout — la mémoire échoue du côté sûr).
- Un template dont les sceaux/vouches ne se réencodent pas à l'octet près : saut de manche typé (le
  décalage d'encodeur est un problème de version, pas un crash).

## Paquets de publication

`tools/make_release_packages.ps1` (Windows) et `tools/make_release_packages.sh`
(Linux) produisent chacun un installateur à partir d'une build de release avec CUDA :

- `vidi-mine-<version>-x64.msi` — base de données Windows Installer (x64), installe dans
  `Program Files\vidi-mine` via un assistant standard.
- `vidi-mine_<version>-1_amd64.deb` — paquet Debian (amd64), installe `/usr/bin/mine_8b_net` plus
  la documentation sous `/usr/share/doc/vidi-mine/`.

Chaque installateur embarque un `BUILD-INFO.txt` (commit git, versions de la toolchain, matrice
des backends) pour que chaque téléchargement puisse être tracé jusqu'à l'arbre exact qui l'a
construit. Les poids du modèle ne font **pas** partie des installateurs — ils sont versionnés et
ancrés par hachage séparément via [`vidi-models`](https://github.com/vidichain/vidi-models/) (`fetch`, puis `verify`) avant
que le mineur ne démarre. Les kernels CUDA couvrent sm_86 / sm_89 / sm_120 (séries
RTX 30 / 40 / 50) ; tout le reste échoue de façon fermée au démarrage plutôt que de deviner, et le
backend de référence WGSL reste le repli portable.

## Licence

Apache-2.0 — voir [`LICENSE`](LICENSE) et le [`NOTICE`](NOTICE) tiers.

**Si vous utilisez ce code**, l'Apache-2.0 vous permet de l'utiliser, de le modifier et de le
redistribuer — y compris dans des produits fermés et commerciaux — sans publier vos propres
modifications. En contrepartie, gardez l'attribution visible : distribuez le
[`LICENSE`](LICENSE) et le [`NOTICE`](NOTICE) avec le code, conservez les mentions de
copyright/SPDX dans les fichiers sources écrits à la main (les deux entrées figées par le
générateur sont couvertes par le [`LICENSE`](LICENSE) fourni) et marquez les fichiers que vous avez
modifiés. Vous n'avez pas à créditer VIDI dans l'interface ou le marketing de votre produit ;
l'obligation s'attache au code distribué. Vous ne pouvez pas utiliser le nom ou le logo de VIDI
comme si votre produit était officiel.

---

> Note de traduction : cette traduction est synchronisée avec le texte [English](README.md), daté du 2026-12-13. Le texte anglais fait foi ; les traductions le suivent.
