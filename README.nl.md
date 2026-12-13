# vidi-mine — de GPU-miner voor VIDI

**Nederlands** · [English](README.md) · [العربية](README.ar.md) · [Bahasa Indonesia](README.id.md) · [Deutsch](README.de.md) · [Ελληνικά](README.el.md) · [Español](README.es.md) · [简体中文](README.zh.md) · [Hrvatski](README.hr.md) · [עברית](README.he.md) · [Français](README.fr.md) · [Italiano](README.it.md) · [日本語](README.ja.md) · [한국어](README.ko.md) · [Polski](README.pl.md) · [Português](README.pt.md) · [Русский](README.ru.md) · [Română](README.ro.md) · [Türkçe](README.tr.md) · [Slovenčina](README.sk.md) · [Svenska](README.sv.md)

Mijn VIDI op consumenten-GPU's: het mijnbouwwerk is een echte int8 Transformer-forward-pass op de
GPU, en elk blok wordt geverifieerd doordat peers het bit voor bit exact herberekenen. Dit is de
miner-applicatie van het fair-launch-project VIDI; de kernelbasis van de beoordelingslus (judge
loop) leeft in [`vidi-kernels/`](https://github.com/vidichain/vidi-kernels/) en de ketenregels in
[`vidi-node/`](https://github.com/vidichain/vidi-node/).

> **Mine on the level. AI work, human vidi.**

Testnet-tokens hebben geen waarde.

## Het grote plaatje

VIDI lanceert eerlijk: geen premine, geen investeerders, geen gratis munten. De enige manier waarop
nieuwe munten ontstaan, is dat iemands GPU een echt stuk AI-werk verricht — één int8
Transformer-forward-pass — en dat het netwerk dat exacte werk opnieuw kan uitvoeren om het te
bevestigen. Deze repository bevat het programma dat dat werk op jouw GPU verricht.

Drie feiten bepalen het ontwerp:

- **Het werk is echt.** Een mijnpoging is een echte inferentie over een deterministische prompt,
  geen hash-lus met extra stappen.
- **Verificatie is dezelfde berekening.** Een blok wordt pas geaccepteerd nadat een onafhankelijke
  verifier de rekensom bit voor bit overdoet. Er is niets om te vertrouwen — alleen iets om te
  herberekenen.
- **De blokbeloning verdeelt 70 / 30 / 0**: 70% naar de mijnwerker die het blok vond, 30% naar de
  stakers, 0% naar de ontwikkelaars. Voor altijd.

## Hoe mijnbouw werkt

Eén mijn-**eenheid** is één eerlijke inferentie:

```
prev hash + miner id + nonce + height
        → PCG64 prompt (deterministic, no ML framework, no floats)
        → int8 forward pass (5 steps, 4 committed tokens)
        → token draws + digests
        → difficulty check (leading zero bits ≥ target)
```

Een poging verloopt als volgt:

1. Meng de ketentip, je miner-id, een nonce en de blokhoogte tot een deterministische prompt
   (PCG64 — gewone rekenkunde met gehele getallen, geen ML-framework).
2. Voer de int8-forward-pass uit op die prompt: 5 decoderstappen, 4 vastgelegde tokens.
3. Trek de tokens en neem hun digests.
4. Toets de digest aan de moeilijkheidsgraad: genoeg voorloopnullen in bits?

De meeste eenheden missen. Bij een **treffer (hit)** stelt de miner het blok samen uit het sjabloon
van de node, ondertekent het (ML-DSA-87) en dient het in (submit-confirm: de node herberekent de
forward-pass — en vraagt deze GPU, als hij vrij is, om mee te helpen zijn eigen blok te
verifiëren). Verificatie is dezelfde berekening, geen steekproef: een verifier die de rekensom niet
bit voor bit over kan doen, kan het blok niet accepteren.

Dezelfde binary biedt ook een **verify RPC** aan: terwijl hij tussen eenheden wacht, verifieert
deze machine opnieuw externe blokken voor het netwerk. Eén GPU-context, taken in serie — mijnbouw
eerst, verificatie in de niet-actieve vensters.

De miner spreekt met drie netwerkvlakken:

```mermaid
flowchart LR
    M["mine_8b_net<br/>(your GPU)"]
    M -- "TN_NODE_RPC<br/>templates · hit submit" --> N["vidi-node"]
    M -- "TN_POOL_ADDR<br/>shares · hit relay · settlement" --> P["vidi-pool"]
    V["other verifiers"] -- "TN_MINER_RPC<br/>verify requests" --> M
```

## Wat er in deze repo zit

| pad | inhoud |
|---|---|
| `crates/vidi-mine/src/bin/mine_8b_net.rs` | de broncode van de miner-binary (gegenereerd artefact — nooit met de hand bewerken) |
| `tools/gen_mine_8b_net.py` | de generator — de enige bron van de miner |
| `tools/mine_8b_net_tail.rs` | het netwerklus-segment dat de generator verbruikt |
| `crates/vidi-mine/tests/p148_spawn_pins.rs` | pins: de argumentvlakken worden beoordeeld vóór pack/GPU-initialisatie |
| `crates/vidi-mine/tests/gen_freshness.rs` | pins: het artefact is bytegewijs vers ten opzichte van de generator |
| `tools/miner-ctl` | vlootbeheer: starten / stoppen / status (alleen nette afsluiting, geen forceer-route) |
| `tools/gate_harness.py` | poort voor netjes stoppen: stopdetectie <5s, schone afsluiting, geen panics |
| `tools/summarize_r3.py` | A/B-samenvatter voor de streaming-status (poort voor bit-exactheid + oordeel) |
| `tools/drive_r3.sh` | bestuurt de A/B-statussen en voedt de samenvatter |

De miner-binary is **gegenereerd, niet geschreven** — de bepalende randvoorwaarde van deze
codebase:

```mermaid
flowchart LR
    A["vidi-kernels:<br/>mine_8b.rs<br/>(frozen judge loop)"] --> G["tools/gen_mine_8b_net.py<br/>(mechanical generator)"]
    B["tools/mine_8b_net_tail.rs<br/>(network loop)"] --> G
    G --> C["mine_8b_net.rs<br/>(generated miner)"]
```

### De discipline van de generator (waarom je de miner nooit met de hand bewerkt)

`crates/vidi-mine/src/bin/mine_8b_net.rs` wordt mechanisch samengesteld door
[`tools/gen_mine_8b_net.py`](tools/gen_mine_8b_net.py) uit twee invoeren:

| invoer | wat het is |
|---|---|
| `vidi-kernels/.../mine_8b.rs` | de bevroren basis van de beoordelingslus (WGSL-kernels, samplerfamilie, pow_seed, chacha20) — woordelijk gekopieerd, ongewijzigd |
| [`tools/mine_8b_net_tail.rs`](tools/mine_8b_net_tail.rs) | het netwerklus-fragment dat `main()` voltooit: node-RPC, pool-client, hit-aanbieding, verify-server, verzegelgeheugen, doorsturen |

Genereren dwingt de centrale invariant af: de beoordelingslus **bit-identiek** moet blijven
tussen de miner die mijnt en elke verifier die opnieuw controleert. De generator lokaliseert elk
segment via **inhoudsankers**, stelt vast dat elke anker exact één keer voorkomt binnen zijn
zoekvenster, draait kloon-integriteitsproeven en hygiënescans, en pas daarna schrijft hij het
product weg (eerst-verifiëren-dan-schrijven: een afgaande assert laat nooit een kapotte
miners-broncode in de boom achter). Drift in de beoordelingslus breekt de generator luid, in plaats
van stilletjes te veranderen wat de miner berekent.

Een regressietest zet dit mechanisch vast:
[`tests/gen_freshness.rs`](crates/vidi-mine/tests/gen_freshness.rs) draait de generator in een
scratch-map en vergelijkt de uitvoer bytegewijs met het vastgelegde artefact — een verouderd
artefact maakt de testsuite rood in plaats van ongezien in git mee te rijden.

Opnieuw genereren en bouwen:

```sh
python tools/gen_mine_8b_net.py && cargo build --release
# CUDA performance backend (optional; needs nvcc + a matching host toolchain):
cargo build --release --features cuda
```

Padafhankelijkheden tussen workspaces (geldig binnen deze monorepo): `tnet-core`
(`vidi-node`), `pow2-pcg64` + `vidi-kernels-ref` + `kernels-cuda` optioneel (`vidi-kernels`), Bij een zelfstandige kloon plaats je de checkouts van de zuster-repository's naast deze repository, op de paden die het manifest aanroept: `vidi-kernels`, `vidi-node` en `vidi-sdk` (voor de testsuite). De TLS-face van de node-RPC is een include op bestandsniveau, geen crate: de miner doet een path-include van `transport_tls.rs` rechtstreeks uit de `vidi-node`-checkout, dus dezelfde zuster dekt het.
`vidi-sdk` (dev-dependency: het byte-gelijkheid-conformiteits-vlak voor de zelfstandige forward-tx-builder). De bevroren basis wordt bij de
generatie uit `vidi-kernels` gelezen.

## Snelstart

1. Haal het gewichtspakket en de fixtures op en verifieer ze met
   [`vidi-models`](https://github.com/vidichain/vidi-models/) (`fetch`, daarna `verify`; beide controleren de SHA256SUMS).
   Het pakket wordt geleverd als release-artefact — nooit in git.
2. Genereer en bouw daarna (zie boven).
3. Start een node en noteer het `--rpc`-adres. De standaard van de node is `127.0.0.1:9211`,
   terwijl deze miner standaard `127.0.0.1:9111` gebruikt — stel `TN_NODE_RPC` expliciet in;
   de twee standaardwaarden komen niet overeen.
4. Exporteer `TN_PACK_DIR` en `TN_U4DIR`, en voer daarna `./target/release/mine_8b_net` uit.
5. De eerste run leest het hele pakket en is I/O-gebonden voordat hij GPU-gebonden is — houd het
   pakket op een SSD, of verwarm de page cache voor.

Stop netjes door het sentinelbestand `TN_STOP_FILE` aan te raken — de miner controleert het boven
aan de lus en bij elke grens tussen taken in de wachtrij (de verify- en spotcheck-drains peilen
opnieuw, dus een drukke wachtrij kan een stopverzoek niet verbergen) — en laat de huidige eenheid
afmaken. Dood een GPU-proces nooit met geweld.

## Backends

| backend | wat |
|---|---|
| `wgsl` | de referentiekern, elke fabrikant, geen toolkit nodig — **dit is de standaard wanneer niets is ingesteld** |
| `cuda` | de NVIDIA-prestatiekern; expliciete eis (een KAT-poort bij het opstarten faalt gesloten — geen stille fallback naar wgsl) |
| `auto` | probeert cuda en valt bij falen terug op wgsl met een luidruchtige WARN (de enige schrijfwijze die mag terugvallen) |

In te stellen met `--backend wgsl|cuda|auto` of `TN_BACKEND` (hetzelfde vlak). Een expliciete
`cuda` vernietigt bij het opstarten de hele WGSL-bufferstapel (~9 GB aan buffers die het CUDA-pad
nooit aanraakt) zodat de twee de kaart nooit delen; `auto` houdt de WGSL-stapel in leven als
terugvaloptie, dus op een krappe kaart draait hij beide en meldt de proef de OOM als de getypeerde
wgsl-terugval.

VRAM-regelaars tijdens de runtime (gelezen door de gelinkte `kernels-cuda`, allemaal standaard uit,
`=0`/`=false` schakelt uit): `VRAM_LAYER_STREAM=1` streamt de gewichten laag voor laag door een op
de host verankerde staging — het recept voor kaarten van 8 GB (gemeten working set ≈2.9 GiB; met
`VRAM_LAYER_HOST=pread` mijnt een kaart van 4 GB met ≈2.5 GiB per miner). `VRAM_LOGITS_I32=1`
halveert de logits-werkruimte. CUDA heeft een NVIDIA GPU van Turing-klasse of nieuwer nodig. Het
WGSL-vlak heeft geen streaming — het is het referentiepad voor 12 GB en meer.

## Solo mijnen vs mijnen in een pool

Solo: stel `TN_POOL_ADDR` niet in en elk gevonden blok betaalt direct uit aan de wallet van de
mijnwerker — de lus is byte-identiek aan het gedrag van vóór de pool.

Pool: stel `TN_POOL_ADDR` in (een `host:port`) en de miner regelt shares, hit-doorgifte,
antwoorden op spot-checks en het doorsturen van vereffeningen. De werking:

- elke eenheid die de share-doelwaarde van de pool haalt, wordt gerapporteerd als een
  **aandeel (share)** (pro-rata credit op de 70% mijnwerker-coinbase van de ronde);
- een blok-**treffer (hit)** wordt via de pool doorgestuurd, wat een vereffenings**verplichting**
  opent — de miner stuurt dan de coinbase van die ronde naar de pool-wallet, telkens met één
  financieringsbetaling, en rapporteert dat;
- de verplichting overleeft een verbindingshik: bij het opnieuw verbinden rapporteert de miner de
  betalingen onderweg opnieuw met hun oorspronkelijke tx ids, en de antwoorden van de pool zijn
  idempotent (al gefinancierd / al betaald / onbekende ronde zijn allemaal goedaardig);
- vijf opeenvolgende echte doorstuurfouten zetten de doorstuurder in een staat van handmatige
  ingreep — hij stopt in plaats van verder strikes te accumuleren.

Met `TN_POOL_WALLET` draagt de hello een ondertekende doorstuurverbintenis; als de pool die
weigert, probeert de miner het zonder opnieuw en blijft hij luidruchtig op solo-boekhouding.

## Anderen verifiëren (de verify RPC)

De miner luistert op `TN_MINER_RPC` (standaard `127.0.0.1:9121`) en beantwoordt
`{"verify":{seed,nonce,height,miner}}`-verzoeken met een **ondertekend** herberekeningsvonnis (de
ML-DSA-87-sleutel ondertekent het antwoord over drie onafhankelijke domeinen: het vonnis zelf, een
claim over het draaiende pack, en een heruitvoeringsbewijs dat de volledige invoer meedraagt zodat
een derde kan heruitvoeren en vergelijken). Misvormde verzoeken krijgen een getypeerde weigering —
ze doden de miner nooit. De takenwachtrij is begrensd (16; daarboven: een druk-antwoord),
verbindingen zijn gemaximeerd en regels zijn gemaximeerd op 1 MiB.

## Referentie bij gebruik

| env | betekenis |
|---|---|
| `TN_PACK_DIR` | map van het int8-gewichtspakket (release-artefact, niet in git) |
| `TN_U4DIR` | map van de mijnfixtures (release-artefact, niet in git) |
| `TN_NODE_RPC` | node-RPC-eindpunt (standaard `127.0.0.1:9111`; de standaard `--rpc` van de node is `9211`, dus stel dit expliciet in) |
| `TN_MINER_RPC` | lokaal listen-adres van de verify-RPC (standaard `127.0.0.1:9121`) |
| `TN_MINER_ID` | mijnwerker-label (standaard de hostnaam) |
| `TN_KEY` | sleutelbestand van de miner (4896-byte ML-DSA-87-geheim; automatisch gegenereerd; nooit committen — `*.key` staat in git-ignore) |
| `TN_STOP_FILE` | sentinelbestand voor netjes stoppen (bovenaan de lus + elke grens tussen taken in de wachtrij) |
| `TN_POOL_ADDR` | pool-eindpunt `host:port` — niet ingesteld = solo |
| `TN_POOL_WALLET` | pool-wallet waarnaar je vereffende coinbases automatisch worden doorgestuurd (de ondertekende verbintenis reist mee in de hello) |
| `TN_NODE_TLS` | `1`/`true` belt de node via de eigen TLS-transportlaag van de node; niet ingesteld = platte tekst; elke andere waarde eindigt met code 2 |
| `TN_NODE_PIN` | met komma's gescheiden certificaat-vingerafdrukken (SHA256, hex) die dat TLS-vlak vereist; leeg = het netwerkidentiteitsbeleid van de transportlaag |
| `TN_VERIFY_HEARTBEAT` | streamt `{"vrb"}`-voortgangsframes tijdens de herberekening bij verificatie — **standaard aan**; de node herbewapent zijn stiltevenster bij elk frame (anders verliest een trage GPU zijn stem in het stiltevenster van 90s). Stel `0`/`false` alleen in voor een node van vóór de line-loop die geen voortgangsregels kan overslaan |
| `M8NET_ALIVE_SECS` | interval van de levendigheidshartslag (standaard `300`): `M8NET alive tip=<h> hits=<n>` wordt bovenaan de lus afgedrukt **én binnen de verify/spotcheck-drains**, zodat de mtime van het log levendigheid weerspiegelt zelfs als de node neer is of een treffer onderweg is |
| `TN_BACKEND` | `wgsl` (standaard) / `cuda` / `auto` — zie Backends hierboven |
| `TN_SEAL_TRIGGER` | bouwt elke N gewonnen blokken een verzegeling (standaard `16`, minimum `1`) |
| `TN_SEAL_REBUILD` | `0` schakelt de keten-authoritatieve fixture-herbouw bij het opstarten uit |
| `TN_HIT_SUBMIT_ATTEMPTS` | budget aan pogingen om een treffer aan te bieden per treffer, 1..=5 (standaard `3`; backoff 2/4/8s) |
| `TN_HIT_REPLY_QUIET_S` | seconden die een hit-antwoord stil mag blijven voordat de poging als dood telt (standaard `12`, begrensd op 1..=600) |

Vlaggen: `--print-pk` drukt de openbare sleutel van de miner + adres af en stopt;
`--backend wgsl|cuda|auto` (hetzelfde vlak als `TN_BACKEND`). De interne debugdeuren `TN_B2C_TRACE` /
`TN_B2C_DUMP_L1` en de trace-regelaars aan de kernels-kant `VRAM_*` / `P1_*` / `P2_*` bestaan in
de binary, maar zijn diagnostiekvlakken, geen bedieningsregelaars.

Exitcodes: `0` schoon; `1` getypeerde lokale weigering; `2` foutief argument of TLS-configuratie
(beoordeeld in milliseconden, vóór enige GPU-initialisatie); `3` CUDA KAT/load-fout (expliciete
cuda valt nooit terug); `4` sleutel/ACL-probleem; `5`–`7` encodeer- / wire-vlak- /
verzegelbouw-fouten — allemaal luid, allemaal voor of tussen de rondes.

## Woordenlijst

| term | betekenis |
|---|---|
| eenheid | één mijnpoging: één complete, eerlijke int8-inferentie over een prompt die uit de nonce is afgeleid |
| prompt | de invoer die de eenheid verwerkt, deterministisch afgeleid uit prev hash + miner id + nonce + height (PCG64) |
| treffer (hit) | een eenheid waarvan de uitvoer-digest de moeilijkheidsgraad van het netwerk haalt (genoeg voorloopnullen in bits) |
| moeilijkheidsgraad | het aantal voorloopnullen in bits dat de digest van een treffer moet tonen; door de keten bepaald en in de loop der tijd bijgesteld |
| aandeel (share) | een eenheid die de (lagere) share-doelwaarde van de pool haalt — bewijs van werk dat aan de ronde van de pool is bijgedragen |
| sjabloon | het blokskelet dat de node aan de miner geeft; een winnende eenheid wordt daarin samengesteld |
| coinbase | de uitvoer van nieuwe munten van het blok: 70% mijnwerker / 30% stakers / 0% ontwikkelaars, voor altijd |
| verzegeling | de geheugenstructuur die een miner elke `TN_SEAL_TRIGGER` gewonnen blokken bouwt en die de node controleert |
| escrow | munten die een verzegeld blok inhoudt totdat een latere verzegeling bewijst dat het mijngeheugen eerlijk is |
| submit-confirm | de node accepteert een treffer pas na het herberekenen van de forward-pass bit-exact |
| verify RPC | de kleine server van de miner (`TN_MINER_RPC`) die herberekeningsverzoeken beantwoordt met ondertekende vonnissen |
| spot-check | een lichte proef die bevestigt dat een miner echt de berekening uitvoert die hij claimt |
| doorstuurder (forwarder) | het onderdeel dat een pooltreffer vereffent door de coinbase van de ronde naar de pool-wallet te betalen |
| beoordelingslus (judge loop) | de bevroren rekenkern (in `vidi-kernels`) die bepaalt wat elke miner en verifier berekent |
| gewichtspakket (weight pack) | de int8-modelgewichten — een release-artefact via `vidi-models`, verankerd met een hash, nooit in git |
| fixtures | de mijninvoeren per hoogte die de keten afleidt (`TN_U4DIR`) |
| KAT | known-answer test: vaste vectoren die backends bij het opstarten moeten reproduceren of weigeren te draaien |
| fail-closed | weigeren in plaats van gissen: onmogelijke invoer stopt de bewerking luidruchtig in plaats van te improviseren |

## Leesroute (als je de code wilt leren kennen)

1. Deze README — de vorm van het systeem.
2. [`vidi-kernels/`](https://github.com/vidichain/vidi-kernels/) — de beoordelingslus (`mine_8b.rs`): de berekening die elke
   miner en verifier bit-exact moet reproduceren.
3. [`tools/gen_mine_8b_net.py`](tools/gen_mine_8b_net.py) — hoe het artefact wordt samengesteld
   (lees eerst de kopcommentaren).
4. [`tools/mine_8b_net_tail.rs`](tools/mine_8b_net_tail.rs) — de netwerklus: node-RPC, pool-client,
   hit-aanbieding, verify-server, doorsturen.
5. [`crates/vidi-mine/tests/`](crates/vidi-mine/tests/) — de pins die het artefact eerlijk houden
   (versheid + argumentvlakken).
6. Zusterprojecten: [`vidi-node/`](https://github.com/vidichain/vidi-node/) (ketenregels),
   [`vidi-models/`](https://github.com/vidichain/vidi-models/) (gewichten),
   [`vidi-pool/`](https://github.com/vidichain/vidi-pool/) (poolmijnbouw),
   [`vidi-scan/`](https://github.com/vidichain/vidi-scan/) (bekijk de keten),
   [`vidi-wallet/`](https://github.com/vidichain/vidi-wallet/) (sleutels en betalingen).

## Wat de miner weigert (fail-closed-vlakken)

- Onmogelijke sjabloon-moeilijkheidsgraad (bits buiten `[1, BITS_MAX]`) — wijst de ronde af in
  plaats van een onmijnbare keten te mijnen.
- Een verzegeling die de node weigert: bisectie van de voorste kandidaat (één verlopen invoer kost
  enkele rondes, niet de escrow van de batch) — en alleen een weigering met **node-oorsprong**
  triggert dat; lokale parsefouten slaan de ronde over zonder het verzegelgeheugen aan te raken.
- Misvormde hex op elk netwerkvlak (tip-hash, sjabloon-prev, verify/spotcheck-velden): getypeerde
  weigering naar die peer of een luidruchtige ronde-overgang — nooit een procesbeëindiging, nooit
  een panic op externe data.
- Beschadigde mijnlog-regels: luidruchtig overgeslagen bij het laden (een eerlijk te laag aantal
  kost escrow; een te hoog aantal kost alles — het geheugen faalt naar de veilige kant).
- Een sjabloon waarvan de verzegelingen/vouches niet byte voor byte her-encoderen: getypeerde
  ronde-overgang (encoderafwijking is een versieprobleem, geen crash).

## Releasepakketten

`tools/make_release_packages.ps1` (Windows) en `tools/make_release_packages.sh`
(Linux) maken elk één installatieprogramma uit een CUDA-enabled release-build:

- `vidi-mine-<version>-x64.msi` — Windows Installer-database (x64), installeert in
  `Program Files\vidi-mine` via een standaardwizard.
- `vidi-mine_<version>-1_amd64.deb` — Debian-pakket (amd64), installeert `/usr/bin/mine_8b_net`
  plus documentatie onder `/usr/share/doc/vidi-mine/`.

Elk installatieprogramma bevat een `BUILD-INFO.txt` (git-commit, toolchain-versies,
backendmatrix) zodat elke download kan worden teruggevoerd naar de exacte boom die hem bouwde. De
modelgewichten maken **geen** deel uit van enig installatieprogramma — ze worden apart
geversioneerd en met een hash verankerd via [`vidi-models`](https://github.com/vidichain/vidi-models/) (`fetch`, daarna
`verify`) voordat de miner start. De CUDA-kernels dekken sm_86 / sm_89 / sm_120
(RTX 30 / 40 / 50 serie); al het andere faalt gesloten bij het opstarten in plaats van te gissen,
en de WGSL-referentiebackend blijft de draagbare terugvaloptie.

## Licentie

Apache-2.0 — zie [`LICENSE`](LICENSE) en de derdepartijen-[`NOTICE`](NOTICE).

**Als je deze code gebruikt**, laat Apache-2.0 je hem gebruiken, wijzigen en herdistribueren —
ook in closed-source en commerciële producten — zonder je eigen wijzigingen te publiceren. In ruil
daarvoor houd je de naamsvermelding zichtbaar: lever de [`LICENSE`](LICENSE) en de
[`NOTICE`](NOTICE) mee met de code, houd de copyright/SPDX-kennisgevingen in de met de hand
geschreven bronbestanden (de twee door de generator bevroren invoeren vallen onder de meegeleverde
[`LICENSE`](LICENSE)) en markeer de bestanden die je wijzigde. Je hoeft VIDI niet te vermelden in
de UI of het marketingmateriaal van je product; de verplichting kleeft aan de gedistribueerde
code. Je mag de naam of het logo van VIDI niet gebruiken alsof jouw product officieel is.

---

> Vertaalnotitie: deze vertaling is gesynchroniseerd met de tekst in [English](README.md), gedateerd 2026-12-13. De Engelse tekst is leidend; vertalingen volgen die.
