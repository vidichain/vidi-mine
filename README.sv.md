# vidi-mine — GPU-minern för VIDI

**Svenska** · [English](README.md) · [العربية](README.ar.md) · [Bahasa Indonesia](README.id.md) · [Deutsch](README.de.md) · [Ελληνικά](README.el.md) · [Español](README.es.md) · [简体中文](README.zh.md) · [Hrvatski](README.hr.md) · [עברית](README.he.md) · [Français](README.fr.md) · [Italiano](README.it.md) · [日本語](README.ja.md) · [Nederlands](README.nl.md) · [한국어](README.ko.md) · [Polski](README.pl.md) · [Português](README.pt.md) · [Русский](README.ru.md) · [Română](README.ro.md) · [Türkçe](README.tr.md) · [Slovenčina](README.sk.md)

Minera VIDI på konsument-GPU:er: gruvdriftsarbetet är en verklig int8-Transformer forward pass på GPU:n, och varje block verifieras av peers som räknar om det bit för bit. Det här är minerapplikationen i VIDI:s projekt med rättvis lansering; judge-loop-kärnbasen ligger i [`vidi-kernels/`](https://github.com/vidichain/vidi-kernels/) och kedjereglerna i [`vidi-node/`](https://github.com/vidichain/vidi-node/).

> **Mine on the level. AI work, human vidi.**

Testnätets tokens har inget värde.

## Den stora bilden

VIDI lanseras rättvist: ingen premine, inga investorer, inga gratis mynt. Det enda sättet nya mynt uppstår på är att någons GPU gör ett verkligt stycke AI-arbete — en int8-Transformer forward pass — och att nätverket kan köra om exakt det arbetet för att bekräfta det. Det här repot innehåller programmet som gör det arbetet på ditt GPU.

Tre fakta definierar designen:

- **Arbetet är verkligt.** Ett mineringsförsök är en genuin inferens över en deterministisk prompt, inte en hashloop med extra steg.
- **Verifieringen är samma beräkning.** Ett block accepteras först efter att en oberoende verifierare har gjort om matematiken bit för bit. Det finns inget att lita på — bara något att räkna om.
- **Blockbelöningen delas 70 / 30 / 0**: 70 % till gruvarbetaren som fann blocket, 30 % till stakare, 0 % till utvecklare. För alltid.

## Hur gruvdriften fungerar

En **enhet** i gruvdriften är en ärlig inferens:

```
prev hash + miner id + nonce + height
        → PCG64 prompt (deterministic, no ML framework, no floats)
        → int8 forward pass (5 steps, 4 committed tokens)
        → token draws + digests
        → difficulty check (leading zero bits ≥ target)
```

Ett försök går till på följande sätt:

1. Blanda samman kedjans spets, ditt miner-id, en nonce och blockhöjden till en deterministisk prompt (PCG64 — ren heltalsmatematik, inget ML-ramverk).
2. Kör int8-forward pass på den prompten: 5 dekaratorsteg, 4 committade token.
3. Sampla tokenen och ta deras digestar.
4. Kontrollera digesten mot svårighetsgraden: tillräckligt många inledande nollbitar?

De flesta enheter missar. Vid en **träff** monterar minern blocket från nodens mall, signerar det (ML-DSA-87) och skickar in det (submit-confirm: noden räknar om forwarden — ber denna GPU, när den är ledig, att hjälpa till att verifiera sitt eget block). Verifieringen är samma beräkning, inte en stickprovskontroll: en verifierare som inte kan göra om matematiken bit för bit kan inte acceptera blocket.

Samma binär tjänar också en **verify-RPC**: medan den väntar mellan enheterna omverifierar den här maskinen fjärrblock för nätverket. En GPU-kontext, seriella jobb — gruvdrift först, verifiering i lediga fönster.

Minern talar med tre nätverksytor:

```mermaid
flowchart LR
    M["mine_8b_net<br/>(your GPU)"]
    M -- "TN_NODE_RPC<br/>templates · hit submit" --> N["vidi-node"]
    M -- "TN_POOL_ADDR<br/>shares · hit relay · settlement" --> P["vidi-pool"]
    V["other verifiers"] -- "TN_MINER_RPC<br/>verify requests" --> M
```

## Vad som finns i det här repot

| sökväg | innehåll |
|---|---|
| `crates/vidi-mine/src/bin/mine_8b_net.rs` | minerbinärens källkod (genererad artefakt — redigera aldrig för hand) |
| `tools/gen_mine_8b_net.py` | generatorn — minerens enda källa |
| `tools/mine_8b_net_tail.rs` | nätverksloop-segmentet som generatorn konsumerar |
| `crates/vidi-mine/tests/p148_spawn_pins.rs` | pinnar: argumentytor bedöms före pack-/GPU-init |
| `crates/vidi-mine/tests/gen_freshness.rs` | pinnar: artefakten är byte-färsk mot generatorn |
| `tools/miner-ctl` | flottoperationer: start / stopp / status (endast mjuk avslutning, ingen kill-väg) |
| `tools/gate_harness.py` | mjukstopp-porten: stopp-detektering <5s, ren avslutning, inga paniker |
| `tools/summarize_r3.py` | A/B-sammanställare för streamingtillstånd (bitexakthetsport + dom) |
| `tools/drive_r3.sh` | kör A/B-tillstånden och matar sammanställaren |

Minerbinären är **genererad, inte skriven** — den styrande begränsningen för den här kodbasen:

```mermaid
flowchart LR
    A["vidi-kernels:<br/>mine_8b.rs<br/>(frozen judge loop)"] --> G["tools/gen_mine_8b_net.py<br/>(mechanical generator)"]
    B["tools/mine_8b_net_tail.rs<br/>(network loop)"] --> G
    G --> C["mine_8b_net.rs<br/>(generated miner)"]
```

### Generatorns disciplin (varför du aldrig redigerar minern för hand)

`crates/vidi-mine/src/bin/mine_8b_net.rs` monteras mekaniskt av [`tools/gen_mine_8b_net.py`](tools/gen_mine_8b_net.py) från två indata:

| indata | vad det är |
|---|---|
| `vidi-kernels/.../mine_8b.rs` | den frysta judge-loop-basen (WGSL-kärnor, samplerfamiljen, pow_seed, chacha20) — kopierad ordagrant, omodifierad |
| [`tools/mine_8b_net_tail.rs`](tools/mine_8b_net_tail.rs) | nätverksloop-fragmentet som fullbordar `main()`: nod-RPC, poolklient, träffinlämning, verifieringsserver, seal-minne, vidarebefordran |

Genereringen tvingar fram den centrala invarianten: judge-loopen måste förbli **bitidentisk** mellan minern som gräver och varje verifierare som kontrollerar om. Generatorn lokaliserar varje segment via **innehållsankare**, intygar med assertioner att varje ankare förekommer exakt en gång i sitt sökfönster, kör klonintegritetsprober och hygienskanningar och skriver först därefter produkten (verify-then-write: en utlösd assertion lämnar aldrig en trasig minerkälla i trädet). Drift i judge-loopen bryter generatorn högljutt i stället för att i tysthet ändra vad minern beräknar.

Ett regressionstest pinnar detta mekaniskt: [`tests/gen_freshness.rs`](crates/vidi-mine/tests/gen_freshness.rs) kör generatorn in i en scratch-katalog och bytejämför utdata mot den incheckade artefakten — en inaktuell artefakt gör testsviten röd i stället för att åka genom git obemärkt.

Regenerera och bygg:

```sh
python tools/gen_mine_8b_net.py && cargo build --release
# CUDA performance backend (optional; needs nvcc + a matching host toolchain):
cargo build --release --features cuda
```

Sökvägsberoenden över workspace (giltiga inuti detta monorepo): `tnet-core` (`vidi-node`), `pow2-pcg64` + `vidi-kernels-ref` + `kernels-cuda` valfria (`vidi-kernels`), `vidi-sdk` (dev-dependency: bytejämlikhetens överensstämmelseyta för den självständiga byggaren av vidarebefordringstransaktioner). Den frysta basen läses från `vidi-kernels` vid genereringstidpunkten. I en fristående klon har du syskonprojektens checkouts bredvid det här repot, på de sökvägar som manifestet refererar till: `vidi-kernels`, `vidi-node` och `vidi-sdk` (för testsviten). TLS-faset för node-RPC är en include på filnivå, inte en crate: minern gör path-include av `transport_tls.rs` direkt från `vidi-node`-checkouten, så samma syskonrepo täcker den.

## Snabbstart

1. Hämta och verifiera viktpaketet och fixtures med [`vidi-models`](https://github.com/vidichain/vidi-models/) (`fetch`, sedan `verify`; båda kontrollerar SHA256SUMS). Paketet levereras som en release-artefakt — aldrig i git.
2. Generera, sedan bygg (se ovan).
3. Starta en nod och notera dess `--rpc`-adress. Nodens standard är `127.0.0.1:9211` medan denna miner har standard `127.0.0.1:9111` — sätt `TN_NODE_RPC` explicit; de två standardvärdena stämmer inte överens.
4. Exportera `TN_PACK_DIR` och `TN_U4DIR`, kör sedan `./target/release/mine_8b_net`.
5. Den första körningen läser hela paketet och är I/O-bunden innan den är GPU-bunden — håll paketet på en SSD, eller värm upp page cachen i förväg.

Stanna mjukt genom att röra sentinel-filen `TN_STOP_FILE` — minern kontrollerar den vid loopens topp och vid varje gräns mellan köade jobb (verify- och spotcheck-dräneringarna sonderar om, så en upptagen kö kan inte gömma ett stoppönskemål) — och låt den pågående enheten slutföras. Döda aldrig en GPU-process hårt.

## Backender

| backend | vad |
|---|---|
| `wgsl` | referenskärnan, valfri tillverkare, ingen toolkit behövs — **detta är standard när inget är satt** |
| `cuda` | NVIDIA:s prestandakärna; explicit krav (en KAT-port vid start failar stängt — ingen tyst fallback till wgsl) |
| `auto` | prova cuda, fall tillbaka till wgsl med en högljudd WARN (den enda stavning som tillåts falla tillbaka) |

Sätt med `--backend wgsl|cuda|auto` eller `TN_BACKEND` (samma yta). En explicit `cuda` förstör hela WGSL-bufferstacken vid start (~9 GB buffrar som CUDA-vägen aldrig rör) så att de två aldrig delar kortet; `auto` håller WGSL-stacken levande som sin fallback, så på ett trångt kort kör den båda och probern förer fram ett OOM som det typade wgsl-fallbacket.

VRAM-runtimeknoppar (lästa av den länkade `kernels-cuda`, alla av som standard, `=0`/`=false` inaktiverar): `VRAM_LAYER_STREAM=1` strömmar vikter lager för lager genom pinned host staging — receptet för 8 GB-kortet (uppmätt working set ≈2.9 GiB; med `VRAM_LAYER_HOST=pread` gräver ett 4 GB-kort vid ≈2.5 GiB per miner). `VRAM_LOGITS_I32=1` halverar logits-arbetsytan. CUDA kräver ett NVIDIA Turing-klass-GPU eller nyare. WGSL-ytan har ingen streaming — det är referensvägen på 12 GB+.

## Gruvdrift solo kontra gruvdrift i en pool

Solo: sätt inte `TN_POOL_ADDR` och varje hittat block betalar direkt till minerplånboken — loopen är byteidentisk med beteendet före poolen.

Pool: sätt `TN_POOL_ADDR` (en `host:port`) och minern hanterar shares, träffrelä, spotcheck-svar och uppgörelsevidarebefordran. Mekaniken:

- varje enhet som klarar poolens share-mål rapporteras som en **share** (pro-rata-kredit för rondens 70 % miner-coinbase);
- en block-**träff** vidarebefordras genom poolen, vilket öppnar ett uppgörelses**åtagande** — minern vidarebefordrar sedan rondens coinbase till poolplånboken med en finansieringsbetalning i taget och rapporterar det;
- åtagandet överlever ett anslutningshack: vid återanslutning rapporterar minern om pågående betalningar med sina ursprungliga tx-id:n, och poolens svar är idempotenta (already funded / already paid / unknown round är alla benigna);
- fem riktiga vidarebefordringsfel i rad vänder vidarebefordraren till ett tillstånd av manuellt ingripande — den stannar i stället för att ackumulera ytterligare överträdelser.

Med `TN_POOL_WALLET` bär hello:t ett signerat vidarebefordringsåtagande; om poolen avslår det försöker minern igen utan det och stannar kvar på solo-redovisning, högljutt.

## Verifiera andra (verify-RPC:n)

Minern lyssnar på `TN_MINER_RPC` (standard `127.0.0.1:9121`) och svarar på `{"verify":{seed,nonce,height,miner}}`-förfrågningar med en **signerad** omräkningsdom (ML-DSA-87-nyckeln signerar svaret över tre oberoende domäner: domen själv, ett påstående om det paket som kör och ett återkörningskvitto som bär hela indata så att en tredje part kan köra om och jämföra). Felformade förfrågningar får ett typat avslag — de dödar aldrig minern. Jobbkön är avgränsad (16; utöver den: ett busy-svar), anslutningar är begränsade och rader är kapade vid 1 MiB.

## Driftreferens

| env | betydelse |
|---|---|
| `TN_PACK_DIR` | katalog för int8-viktpaketet (release-artefakt, inte i git) |
| `TN_U4DIR` | katalog för gruvfixtures (release-artefakt, inte i git) |
| `TN_NODE_RPC` | nodens RPC-endpoint (standard `127.0.0.1:9111`; nodens egen standard `--rpc` är `9211`, så sätt denna explicit) |
| `TN_MINER_RPC` | lyssningsadress för lokal verify-RPC (standard `127.0.0.1:9121`) |
| `TN_MINER_ID` | mineretikett (standard: hostname) |
| `TN_KEY` | minerens nyckelfil (4896-byte ML-DSA-87-hemlighet; autogenererad; committa aldrig — `*.key` är git-ignorerad) |
| `TN_STOP_FILE` | sentinel-fil för mjukt stopp (looptopp + varje gräns för köade jobb) |
| `TN_POOL_ADDR` | poolendpoint `host:port` — osatt = solo |
| `TN_POOL_WALLET` | poolplånboken som dina uppgjorda coinbase automatiskt vidarebefordras till (signerat åtagande rider med i hello:t) |
| `TN_NODE_TLS` | `1`/`true` ringer noden via nodens egen TLS-transport; osatt = plaintext; alla andra värden avslutar med kod 2 |
| `TN_NODE_PIN` | certifikatfingeravtryck separerade med komma (SHA256, hex) som den TLS-ytan kräver; tomt = transportens nätverksidentitetspolicy |
| `TN_VERIFY_HEARTBEAT` | strömma `{"vrb"}`-progressramar under verify-omräkningen — **på som standard**; noden armar om sitt tysta fönster vid varje ram (annars förlorar en långsam GPU sin röst i det tysta fönstret på 90s). Sätt `0`/`false` endast för en nod från före line-loop som inte kan hoppa över progressrader |
| `M8NET_ALIVE_SECS` | liveness-heartbeat-intervall (standard `300`): `M8NET alive tip=<h> hits=<n>` skrivs vid looptoppen **och inne i verify/spotcheck-dräneringarna**, så loggens mtime speglar livheten även när noden är nere eller en träff är på väg |
| `TN_BACKEND` | `wgsl` (standard) / `cuda` / `auto` — se Backender ovan |
| `TN_SEAL_TRIGGER` | bygg ett seal var N vunna block (standard `16`, golv `1`) |
| `TN_SEAL_REBUILD` | `0` inaktiverar kedjeauktoritativ fixture-ombyggnad vid start |
| `TN_HIT_SUBMIT_ATTEMPTS` | träffinlämningsförsöksbudget per träff, 1..=5 (standard `3`; backoff 2/4/8s) |
| `TN_HIT_REPLY_QUIET_S` | sekunder som ett träffsvar får vara tyst innan försöket räknas som dött (standard `12`, klamrat 1..=600) |

Flaggor: `--print-pk` skriver ut minerens publika nyckel + adress och avslutar; `--backend wgsl|cuda|auto` (samma yta som `TN_BACKEND`). Interna debugdörrar `TN_B2C_TRACE` / `TN_B2C_DUMP_L1` och kernelsidans `VRAM_*` / `P1_*` / `P2_*` trace-knoppar finns i binären men är felsökningsytor, inte operatörsknoppar.

Exitkoder: `0` rent; `1` typat lokalt avslag; `2` dåligt argument eller TLS-konfiguration (bedöms på millisekunder, före någon GPU-init); `3` CUDA KAT/laddfel (explicit cuda faller aldrig tillbaka); `4` nyckel-/ACL-problem; `5`–`7` kodnings-/ wire-yt-/ sealbyggnadsfel — alla högljudda, alla före eller mellan ronder.

## Ordlista

| term | betydelse |
|---|---|
| enhet | ett gruvförsök: en komplett, ärlig int8-inferens över en nonce-härledd prompt |
| prompt | indata som enheten processar, deterministiskt härledd från prev hash + miner-id + nonce + höjd (PCG64) |
| träff | en enhet vars utdatadigest klarar nätverkets svårighetsgrad (tillräckligt många inledande nollbitar) |
| svårighetsgrad | antalet inledande nollbitar som en träffs digest måste visa; sätts av kedjan och retargetas över tid |
| share | en enhet som klarar poolens (lägre) share-mål — arbetsbevis bidraget till poolens rond |
| mall | blockskelletten som noden räcker minern; en vinnande enhet monteras in i den |
| coinbase | blockets nya-mynt-utgång: 70 % gruvarbetare / 30 % stakare / 0 % utvecklare, för alltid |
| seal | minnesstrukturen en miner bygger var `TN_SEAL_TRIGGER` vunna block och som noden kontrollerar |
| escrow | mynt ett förseglat block håller tillbaka tills ett senare seal bevisar att gruvminnet är ärligt |
| submit-confirm | noden accepterar en träff först efter att ha räknat om forward pass bitexakt |
| verify-RPC | minerens lilla server (`TN_MINER_RPC`) som svarar omräkningsförfrågningar med signerade domar |
| spot-check | en lättsond som bekräftar att en miner verkligen kör beräkningen den påstår |
| vidarebefordraren | komponenten som uppgör en poolad träff genom att betala rondens coinbase till poolplånboken |
| judge-loopen | den frysta beräkningskärnan (i `vidi-kernels`) som definierar vad varje miner och verifierare beräknar |
| viktpaketet | int8-modellvikterna — en release-artefakt via `vidi-models`, hashankrad, aldrig i git |
| fixtures | gruvindata per höjd som kedjan härleder (`TN_U4DIR`) |
| KAT | känt-svar-test: fasta vektorer backender måste reproducera vid start eller vägra att köra |
| fail-closed | vägra i stället för att gissa: omöjlig indata stoppar operationen högljutt i stället för att improvisera |

## Läsväg (om du vill lära dig koden)

1. Detta README — systemets form.
2. [`vidi-kernels/`](https://github.com/vidichain/vidi-kernels/) — judge-loopen (`mine_8b.rs`): beräkningen varje miner och verifierare måste reproducera bitexakt.
3. [`tools/gen_mine_8b_net.py`](tools/gen_mine_8b_net.py) — hur artefakten monteras (läs rubrikkommentarerna först).
4. [`tools/mine_8b_net_tail.rs`](tools/mine_8b_net_tail.rs) — nätverksloopen: nod-RPC, poolklient, träffinlämning, verifieringsserver, vidarebefordran.
5. [`crates/vidi-mine/tests/`](crates/vidi-mine/tests/) — pinnarna som håller artefakten ärlig (färskhet + argumentytor).
6. Syskon: [`vidi-node/`](https://github.com/vidichain/vidi-node/) (kedjereglerna), [`vidi-models/`](https://github.com/vidichain/vidi-models/) (vikterna), [`vidi-pool/`](https://github.com/vidichain/vidi-pool/) (poolad gruvdrift), [`vidi-scan/`](https://github.com/vidichain/vidi-scan/) (bevaka kedjan), [`vidi-wallet/`](https://github.com/vidichain/vidi-wallet/) (nycklar och betalningar).

## Vad minern vägrar (fail-closed-ytor)

- Omöjlig mallsvårighetsgrad (bitar utanför `[1, BITS_MAX]`) — vägra ronden i stället för att gräva en kedja som inte går att gräva.
- Ett seal som noden avslår: bisektera främsta kandidaten (en inaktuell post kostar några ronder, inte partiets escrow) — och bara ett avslag **med ursprung i noden** utlöser det; lokala parsningsfel hoppar över ronden i stället för att röra seal-minnet.
- Felformad hex på valfri nätverksyta (spetshash, mallens prev, verify/spotcheck-fält): typat avslag till den peeren eller ett högljuddt rondhopp — aldrig en processexit, aldrig en panic på fjärrdata.
- Skadade mined-log-rader: hoppas över högljutt vid laddning (en ärlig underräkning kostar escrow; en överräkning kostar allt — minnet failar mot den säkra sidan).
- En mall vars seals/vouches inte omkodas byte för byte: typat rondhopp (kodarskevning är ett versionsproblem, inte en crash).

## Releasepaket

`tools/make_release_packages.ps1` (Windows) och `tools/make_release_packages.sh` (Linux) producerar var för sig ett installationsprogram från en CUDA-aktiverad release-build:

- `vidi-mine-<version>-x64.msi` — Windows Installer-databas (x64), installerar till `Program Files\vidi-mine` via en standardguide.
- `vidi-mine_<version>-1_amd64.deb` — Debianpaket (amd64), installerar `/usr/bin/mine_8b_net` plus dokumentation under `/usr/share/doc/vidi-mine/`.

Varje installationsprogram medföljs av en `BUILD-INFO.txt` (git-commit, toolchain-versioner, backendmatris) så att varje nedladdning kan spåras till exakt det träd som byggde den. Modellvikterna är **inte** en del av något installationsprogram — de versionshanteras och hashankras separat via [`vidi-models`](https://github.com/vidichain/vidi-models/) (`fetch`, sedan `verify`) innan minern startar. CUDA-kärnorna täcker sm_86 / sm_89 / sm_120 (RTX 30 / 40 / 50-serierna); allt annat failar stängt vid start i stället för att gissa, och WGSL-referensbackenden förblir den portabla fallbacken.

## Licens

Apache-2.0 — se [`LICENSE`](LICENSE) och tredjeparts[`NOTICE`](NOTICE).

**Om du använder den här koden** låter Apache-2.0 dig använda, ändra och redistribuera den — inklusive i closed-source- och kommersiella produkter — utan att publicera dina egna ändringar. I gengäld: håll attributionen synlig: leverera [`LICENSE`](LICENSE) och [`NOTICE`](NOTICE) tillsammans med koden, behåll copyright/SPDX-notiserna i de handskrivna källfilerna (de två generatorfrysta indatan täcks av den bifogade [`LICENSE`](LICENSE)) och märk filerna du ändrat. Du behöver inte kreditera VIDI i din produkts UI eller marknadsföring; skyldigheten fäster vid den distribuerade koden. Du får inte använda VIDI:s namn eller logotyp som om din produkt vore officiell.

---

> Översättningsnot: denna översättning är synkad med [English](README.md)-texten daterad 2026-12-13. Den engelska texten är kanonisk; översättningar följer den.
