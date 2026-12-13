# vidi-mine — minerul GPU pentru VIDI

**Română** · [English](README.md) · [العربية](README.ar.md) · [Bahasa Indonesia](README.id.md) · [Deutsch](README.de.md) · [Ελληνικά](README.el.md) · [Español](README.es.md) · [简体中文](README.zh.md) · [Hrvatski](README.hr.md) · [עברית](README.he.md) · [Français](README.fr.md) · [Italiano](README.it.md) · [日本語](README.ja.md) · [Nederlands](README.nl.md) · [한국어](README.ko.md) · [Polski](README.pl.md) · [Português](README.pt.md) · [Русский](README.ru.md) · [Türkçe](README.tr.md) · [Slovenčina](README.sk.md) · [Svenska](README.sv.md)

Minează VIDI pe GPU-uri de consum: munca de minerit este o trecere înainte Transformer int8 reală pe GPU, iar fiecare bloc este verificat de peers care îl recalculează bit cu bit. Aceasta este aplicația de miner a proiectului VIDI cu lansare corectă; baza de kerneluri a buclei judge locuiește în [`vidi-kernels/`](https://github.com/vidichain/vidi-kernels/), iar regulile lanțului în [`vidi-node/`](https://github.com/vidichain/vidi-node/).

> **Mine on the level. AI work, human vidi.**

Tokenii de testnet nu au valoare.

## Imaginea de ansamblu

VIDI se lansează corect: fără premine, fără investitori, fără monete gratuite. Singura modalitate prin care apar monete noi este ca GPU-ul cuiva să facă o bucată reală de muncă AI — o trecere înainte Transformer int8 — iar rețeaua poate rula din nou exact acea muncă pentru a o confirma. Acest depozit conține programul care face acea muncă pe GPU-ul tău.

Trei fapte definesc designul:

- **Munca este reală.** O încercare de minerit este o inferență autentică peste un prompt determinist, nu o buclă de hash cu pași în plus.
- **Verificarea este același calcul.** Un bloc este acceptat doar după ce un verificator independent reface matematica bit cu bit. Nu există nimic în care să te încrezi — există doar ceva de recalculat.
- **Recompensa blocului se împarte 70 / 30 / 0**: 70% minerului care a găsit blocul, 30% stakerilor, 0% dezvoltatorilor. Pentru totdeauna.

## Cum funcționează mineritul

O **unitate** de minerit este o inferență onestă:

```
prev hash + miner id + nonce + height
        → PCG64 prompt (deterministic, no ML framework, no floats)
        → int8 forward pass (5 steps, 4 committed tokens)
        → token draws + digests
        → difficulty check (leading zero bits ≥ target)
```

O încercare rulează după cum urmează:

1. Amestecă vârful lanțului, id-ul minerului tău, un nonce și înălțimea blocului într-un prompt determinist (PCG64 — matematică pură pe numere întregi, fără framework ML).
2. Rulează trecerea înainte int8 pe acel prompt: 5 pași de decoder, 4 tokeni confirmați.
3. Extrage tokenii și ia digesturile lor.
4. Verifică digestul față de difficulty: destui biți de zero inițiali?

Cea mai mare parte a unităților ratează. La un **hit**, minerul asamblează blocul din șablonul nodului, îl semnează (ML-DSA-87) și îl trimite (submit-confirm: nodul recalculează trecerea înainte — cerând acestui GPU, când e liber, să ajute la verificarea propriului său bloc). Verificarea este același calcul, nu un control punctual: un verificator care nu poate reface matematica bit cu bit nu poate accepta blocul.

Același binar deservește și un **verify RPC**: în așteptarea dintre unități, această mașină reverifică blocuri de la distanță pentru rețea. Un singur context GPU, joburi în serie — întâi minerit, verificarea în ferestrele libere.

Minerul vorbește cu trei fețe de rețea:

```mermaid
flowchart LR
    M["mine_8b_net<br/>(your GPU)"]
    M -- "TN_NODE_RPC<br/>templates · hit submit" --> N["vidi-node"]
    M -- "TN_POOL_ADDR<br/>shares · hit relay · settlement" --> P["vidi-pool"]
    V["other verifiers"] -- "TN_MINER_RPC<br/>verify requests" --> M
```

## Ce este în acest depozit

| cale | conținut |
|---|---|
| `crates/vidi-mine/src/bin/mine_8b_net.rs` | sursa binarului minerului (artefact generat — nu edita niciodată de mână) |
| `tools/gen_mine_8b_net.py` | generatorul — singura sursă a minerului |
| `tools/mine_8b_net_tail.rs` | segmentul buclei de rețea consumat de generator |
| `crates/vidi-mine/tests/p148_spawn_pins.rs` | pini: fețele argumentelor sunt judecate înainte de inițializarea pachetului/GPU |
| `crates/vidi-mine/tests/gen_freshness.rs` | pini: artefactul este proaspăt byte cu byte față de generator |
| `tools/miner-ctl` | operații de flotă: start / stop / status (doar ieșire graceful, fără cale de kill) |
| `tools/gate_harness.py` | poarta opririi graceful: detectarea opririi <5s, ieșire curată, zero panicuri |
| `tools/summarize_r3.py` | rezumator A/B al stărilor de streaming (poarta bit-exactității + verdict) |
| `tools/drive_r3.sh` | conduce stările A/B și hrănește rezumatorul |

Binarul minerului este **generat, nu scris** — constrângerea conducătoare a acestei baze de cod:

```mermaid
flowchart LR
    A["vidi-kernels:<br/>mine_8b.rs<br/>(frozen judge loop)"] --> G["tools/gen_mine_8b_net.py<br/>(mechanical generator)"]
    B["tools/mine_8b_net_tail.rs<br/>(network loop)"] --> G
    G --> C["mine_8b_net.rs<br/>(generated miner)"]
```

### Disciplina generatorului (de ce nu editezi niciodată minerul de mână)

`crates/vidi-mine/src/bin/mine_8b_net.rs` este asamblat mecanic de [`tools/gen_mine_8b_net.py`](tools/gen_mine_8b_net.py) din două intrări:

| intrare | ce este |
|---|---|
| `vidi-kernels/.../mine_8b.rs` | baza înghețată a buclei judge (kerneluri WGSL, familia de samplere, pow_seed, chacha20) — copiată verbatim, nemodificată |
| [`tools/mine_8b_net_tail.rs`](tools/mine_8b_net_tail.rs) | fragmentul buclei de rețea care completează `main()`: RPC nod, client de pool, trimitere de hit-uri, server de verificare, memorie de seal, înaintare |

Generarea impune invariantul central: bucla judge trebuie să rămână **identică bit cu bit** între minerul care minează și fiecare verificator care reverifică. Generatorul localizează fiecare segment după **ancore de conținut**, afirmă prin aserțiuni că fiecare ancoră apare exact o dată în fereastra sa de căutare, rulează sonde de integritate a clonelor și scanări de igienă, și abia apoi scrie produsul (verify-then-write: o aserțiune declanșată nu lasă niciodată o sursă de miner ruptă în arbore). Deriva buclei judge rupe generatorul zgomotos în loc să schimbe în tăcere ce calculează minerul.

Un test de regresie fixează asta mecanic: [`tests/gen_freshness.rs`](crates/vidi-mine/tests/gen_freshness.rs) rulează generatorul într-un director de lucru temporar și compară byte cu byte ieșirea cu artefactul comis — un artefact învechit face suita de test roșie în loc să treacă prin git neobservată.

Regenerează și compilează:

```sh
python tools/gen_mine_8b_net.py && cargo build --release
# CUDA performance backend (optional; needs nvcc + a matching host toolchain):
cargo build --release --features cuda
```

Dependențe de căi între workspace-uri (valabile în acest monorepo): `tnet-core` (`vidi-node`), `pow2-pcg64` + `vidi-kernels-ref` + `kernels-cuda` opțional (`vidi-kernels`), `vidi-sdk` (dev-dependency: fața de conformitate a egalității byte cu byte pentru constructorul autosuficient de tranzacții de înaintare). Baza înghețată este citită din `vidi-kernels` la momentul generării. Într-un clon independent, păstrați checkout-urile depozitelor surori lângă acest depozit, la căile la care face referință manifestul: `vidi-kernels`, `vidi-node` și `vidi-sdk` (pentru suita de teste). Fața TLS a RPC-ului de nod este un include la nivel de fișier, nu un crate: minerul face path-include `transport_tls.rs` direct din checkoutul `vidi-node`, deci același depozit soră îl acoperă.

## Pornire rapidă

1. Descarcă (fetch) și verifică pachetul de ponderi și fixture-urile cu [`vidi-models`](https://github.com/vidichain/vidi-models/) (`fetch`, apoi `verify`; ambele verifică SHA256SUMS). Pachetul vine ca artefact de release — niciodată în git.
2. Generează, apoi compilează (vezi mai sus).
3. Pornește un nod și notează-i adresa `--rpc`. Implicitul nodului este `127.0.0.1:9211`, în timp ce acest miner are implicit `127.0.0.1:9111` — setează `TN_NODE_RPC` explicit; cele două valori implicite nu coincid.
4. Exportă `TN_PACK_DIR` și `TN_U4DIR`, apoi rulează `./target/release/mine_8b_net`.
5. Prima rulare citește tot pachetul și este limitată de I/O înainte de a fi limitată de GPU — ține pachetul pe un SSD sau preîncălzește page cache-ul.

Oprește grațios atingând sentinelul `TN_STOP_FILE` — minerul îl verifică la vârful buclei și la fiecare limită de job din coadă (golirile verify și spotcheck re-sondează, deci o coadă ocupată nu poate ascunde o cerere de oprire) — și lasă unitatea curentă să termine. Nu ucide niciodată cu forța un proces GPU.

## Backenduri

| backend | ce |
|---|---|
| `wgsl` | nucleul de referință, orice producător, fără toolkit — **acesta este implicitul când nu e setat nimic** |
| `cuda` | nucleul de performanță NVIDIA; cerință explicită (poarta KAT de la pornire eșuează fail-closed — fără fallback silențios către wgsl) |
| `auto` | încearcă cuda, revino la wgsl cu un WARN zgomotos (singura scriere căreia i se permite să revină) |

Setează cu `--backend wgsl|cuda|auto` sau `TN_BACKEND` (aceeași față). Un `cuda` explicit distruge întreaga stivă de buffere WGSL la pornire (~9 GB de buffere pe care calea CUDA nu le atinge niciodată), astfel încât cele două nu împart niciodată placa; `auto` ține stiva WGSL vie ca fallback-ul său, deci pe o placă strânsă rulează ambele și sonda scoate la suprafață un OOM ca fallback wgsl tipizat.

Butonașele runtime VRAM (citite de `kernels-cuda` legat, toate oprite implicit, `=0`/`=false` dezactivează): `VRAM_LAYER_STREAM=1` fluxează ponderile strat cu strat prin staging host fixat — rețeta pentru placa de 8 GB (working set măsurat ≈2.9 GiB; cu `VRAM_LAYER_HOST=pread` o placă de 4 GB minează la ≈2.5 GiB per miner). `VRAM_LOGITS_I32=1` înjumătățește spațiul de lucru al logiților. CUDA are nevoie de un GPU de clasă NVIDIA Turing sau mai nou. Fața WGSL nu are streaming — este calea de referință 12 GB+.

## Minerit solo versus minerit într-un pool

Solo: lasă `TN_POOL_ADDR` nesetat și fiecare bloc găsit plătește direct portofelul minerului — bucla este identică byte cu byte cu comportamentul dinainte de pool.

Pool: setează `TN_POOL_ADDR` (un `host:port`) și minerul gestionează share-uri, retransmisia hit-urilor, răspunsurile spot-check și înaintarea settlement-urilor. Mecanismul:

- fiecare unitate care trece de ținta de share a pool-ului este raportată ca un **share** (credit pro-rata la coinbase-ul de 70% al minerului din runda respectivă);
- un **hit** de bloc este retransmis prin pool, ceea ce deschide o **obligație** de settlement — minerul apoi înaintează coinbase-ul rundei către portofelul pool-ului cu o singură plată de finanțare odată, și o raportează;
- obligația supraviețuiește unei întreruperi de conexiune: la reconectare minerul re-raportează plățile în zbor cu id-urile tx originale, iar răspunsurile pool-ului sunt idempotente (already funded / already paid / unknown round — toate benigne);
- cinci eșecuri reale consecutive de înaintare răsturnacă forwarderul într-o stare de intervenție manuală — se oprește în loc să acumuleze lovituri suplimentare.

Cu `TN_POOL_WALLET`, hello-ul poartă un angajament de înaintare semnat; dacă pool-ul îl refuză, minerul reîncearcă fără el și rămâne pe contabilitate solo, zgomotos.

## Verificarea altora (verify RPC)

Minerul ascultă pe `TN_MINER_RPC` (implicit `127.0.0.1:9121`) și răspunde cererilor `{"verify":{seed,nonce,height,miner}}` cu un verdict de recalculare **semnat** (cheia ML-DSA-87 semnează răspunsul pe trei domenii independente: verdictul însuși, o afirmație despre pachetul în rulare și o chitanță de re-executare care poartă întreaga intrare, astfel încât o terță parte să poată rula din nou și compara). Cererile malformate primesc un refuz tipizat — ele nu omoară niciodată minerul. Coada de joburi este mărginită (16; peste ea: un răspuns busy), conexiunile sunt limitate, iar liniile sunt limitate la 1 MiB.

## Referință de rulare

| env | sens |
|---|---|
| `TN_PACK_DIR` | directorul pachetului de ponderi int8 (artefact de release, nu în git) |
| `TN_U4DIR` | directorul de fixture-uri de minerit (artefact de release, nu în git) |
| `TN_NODE_RPC` | endpoint-ul RPC al nodului (implicit `127.0.0.1:9111`; `--rpc`-ul implicit al nodului însuși este `9211`, deci setează asta explicit) |
| `TN_MINER_RPC` | adresa de ascultare a verify-RPC-ului local (implicit `127.0.0.1:9121`) |
| `TN_MINER_ID` | eticheta minerului (implicit hostname) |
| `TN_KEY` | fișierul de cheie al minerului (secret ML-DSA-87 de 4896 bytes; generat automat; nu comite niciodată — `*.key` este ignorat de git) |
| `TN_STOP_FILE` | fișierul sentinel de oprire graceful (vârful buclei + fiecare limită de job din coadă) |
| `TN_POOL_ADDR` | endpoint-ul pool-ului `host:port` — nesetat = solo |
| `TN_POOL_WALLET` | portofelul pool-ului către care coinbase-urile settle-uite se înaintează automat (angajamentul semnat călărește în hello) |
| `TN_NODE_TLS` | `1`/`true` formează numărul către nod prin transportul TLS propriu al nodului; nesetat = plaintext; orice altă valoare iese cu codul 2 |
| `TN_NODE_PIN` | amprentele certificatelor separate prin virgulă (SHA256, hex) cerute de acea față TLS; gol = politica de identitate de rețea a transportului |
| `TN_VERIFY_HEARTBEAT` | fluxuie cadre de progres `{"vrb"}` în timpul recalculării verify — **pornit implicit**; nodul își re-armează fereastra liniștită la fiecare cadru (altfel un GPU lent își pierde votul la fereastra liniștită de 90s). Setează `0`/`false` doar pentru un nod de dinainte de line-loop care nu poate sări liniile de progres |
| `M8NET_ALIVE_SECS` | intervalul de heartbeat de liveness (implicit `300`): `M8NET alive tip=<h> hits=<n>` se tipărește la vârful buclei **și în interiorul golirilor verify/spotcheck**, astfel încât mtime-ul logului reflectă liveness-ul chiar și când nodul e jos sau un hit e în zbor |
| `TN_BACKEND` | `wgsl` (implicit) / `cuda` / `auto` — vezi Backenduri mai sus |
| `TN_SEAL_TRIGGER` | construiește un seal la fiecare N blocuri câștigate (implicit `16`, podea `1`) |
| `TN_SEAL_REBUILD` | `0` dezactivează reconstrucția fixture-urilor sub autoritatea lanțului la pornire |
| `TN_HIT_SUBMIT_ATTEMPTS` | bugetul de reîncercări de trimitere per hit, 1..=5 (implicit `3`; backoff 2/4/8s) |
| `TN_HIT_REPLY_QUIET_S` | secundele cât un răspuns la hit poate rămâne liniștit înainte ca încercarea să conteze ca moartă (implicit `12`, limitat 1..=600) |

Steaguri: `--print-pk` tipărește cheia publică a minerului + adresa și iese; `--backend wgsl|cuda|auto` (aceeași față ca `TN_BACKEND`). Ușile de debug interne `TN_B2C_TRACE` / `TN_B2C_DUMP_L1` și butonașele de trace din partea kernelurilor `VRAM_*` / `P1_*` / `P2_*` există în binar, dar sunt fețe de depanare, nu butonașe de operator.

Coduri de ieșire: `0` curat; `1` refuz local tipizat; `2` argument greșit sau configurație TLS (judecat în milisecunde, înainte de orice inițializare GPU); `3` eșec KAT/încărcare CUDA (cuda explicit nu revine niciodată); `4` problemă de cheie/ACL; `5`–`7` eșecuri de codare / față wire / construcție seal — toate zgomotoase, toate înaintea rundelor sau între ele.

## Glosar

| termen | sens |
|---|---|
| unitate | o încercare de minerit: o inferență int8 completă și onestă peste un prompt derivat din nonce |
| prompt | intrarea pe care unitatea o procesează, derivată determinist din prev hash + id miner + nonce + înălțime (PCG64) |
| hit | o unitate al cărei digest de ieșire trece de difficulty rețelei (destui biți de zero inițiali) |
| difficulty | numărul de biți de zero inițiali pe care digestul unui hit trebuie să-i arate; stabilit de lanț și retargetat în timp |
| share | o unitate care trece de ținta (mai joasă) de share a pool-ului — dovada muncii contribuite rundei pool-ului |
| șablon | scheletul blocului pe care nodul îl dă minerului; o unitate câștigătoare este asamblată în el |
| coinbase | ieșirea de monete noi a blocului: 70% miner / 30% stakeri / 0% dezvoltatori, pentru totdeauna |
| seal | structura de memorie pe care un miner o construiește la fiecare `TN_SEAL_TRIGGER` blocuri câștigate și pe care nodul o verifică |
| escrow | monetele pe care un bloc sigilat le reține până când un seal ulterior dovedește că memoria de minerit este onestă |
| submit-confirm | nodul acceptă un hit doar după recalcularea trecerii înainte bit-exact |
| verify RPC | micul server al minerului (`TN_MINER_RPC`) care răspunde cererilor de recalculare cu verdicturi semnate |
| spot-check | o sondă ușoară care confirmă că un miner chiar rulează calculul pe care îl pretinde |
| forwarder | componenta care settlează un hit din pool plătind coinbase-ul rundei către portofelul pool-ului |
| bucla judge | nucleul de calcul înghețat (în `vidi-kernels`) care definește ce calculează fiecare miner și verificator |
| pachetul de ponderi | ponderile modelului int8 — artefact de release via `vidi-models`, ancorat prin hash, niciodată în git |
| fixture-uri | intrările de minerit per înălțime pe care lanțul le derivă (`TN_U4DIR`) |
| KAT | test cu răspuns cunoscut: vectori fixi pe care backendurile trebuie să-i reproducă la pornire sau să refuze rularea |
| fail-closed | refuză în loc să ghicești: o intrare imposibilă oprește operația zgomotos în loc să improvizeze |

## Traseu de citire (dacă vrei să înveți codul)

1. Acest README — forma sistemului.
2. [`vidi-kernels/`](https://github.com/vidichain/vidi-kernels/) — bucla judge (`mine_8b.rs`): calculul pe care fiecare miner și verificator trebuie să-l reproducă bit-exact.
3. [`tools/gen_mine_8b_net.py`](tools/gen_mine_8b_net.py) — cum este asamblat artefactul (citește mai întâi comentariile din antet).
4. [`tools/mine_8b_net_tail.rs`](tools/mine_8b_net_tail.rs) — bucla de rețea: RPC nod, client de pool, trimitere de hit-uri, server de verificare, înaintare.
5. [`crates/vidi-mine/tests/`](crates/vidi-mine/tests/) — pinii care țin artefactul onest (prospermie + fețele argumentelor).
6. Surori: [`vidi-node/`](https://github.com/vidichain/vidi-node/) (regulile lanțului), [`vidi-models/`](https://github.com/vidichain/vidi-models/) (ponderile), [`vidi-pool/`](https://github.com/vidichain/vidi-pool/) (minerit în pool), [`vidi-scan/`](https://github.com/vidichain/vidi-scan/) (privește lanțul), [`vidi-wallet/`](https://github.com/vidichain/vidi-wallet/) (chei și plăți).

## Ce refuză minerul (fețe fail-closed)

- O difficulty a șablonului imposibilă (biți în afara `[1, BITS_MAX]`) — refuză runda în loc să minezi un lanț iminabil.
- Un seal refuzat de nod: bisectează candidatul din față (o intrare învechită costă câteva runde, nu escrow-ul lotului) — și doar un refuz **de origine-nod** declanșează asta; eșecurile locale de parsare sar runda în loc să atingă memoria de seal.
- Hex malformat pe orice față de rețea (hash-ul vârfului, prev-ul șablonului, câmpurile verify/spotcheck): refuz tipizat către acel peer sau o săritură de rundă zgomotoasă — niciodată o ieșire a procesului, niciodată un panic pe date de la distanță.
- Linii mined-log deteriorate: sărite zgomotos la încărcare (o sub-numărare onestă costă escrow; o supra-numărare costă tot — memoria eșuează spre partea sigură).
- Un șablon ale cărui sealuri/vouches nu se re-codifică byte cu byte: săritură de rundă tipizată (derivarea encoderului este o problemă de versiune, nu un crash).

## Pachete de release

`tools/make_release_packages.ps1` (Windows) și `tools/make_release_packages.sh` (Linux) produc fiecare câte un instalator dintr-un build de release cu CUDA:

- `vidi-mine-<version>-x64.msi` — bază de date Windows Installer (x64), instalează în `Program Files\vidi-mine` printr-un wizard standard.
- `vidi-mine_<version>-1_amd64.deb` — pachet Debian (amd64), instalează `/usr/bin/mine_8b_net` plus documentația sub `/usr/share/doc/vidi-mine/`.

Fiecare instalator livrează un `BUILD-INFO.txt` (commit git, versiuni de toolchain, matrice de backenduri), astfel încât fiecare descărcare poate fi urmărită până la arborele exact care l-a construit. Ponderile modelului **nu** fac parte din niciun instalator — ele sunt versionate și ancorate prin hash separat prin [`vidi-models`](https://github.com/vidichain/vidi-models/) (`fetch`, apoi `verify`) înainte ca minerul să pornească. Kernelurile CUDA acoperă sm_86 / sm_89 / sm_120 (seriile RTX 30 / 40 / 50); orice altceva eșuează fail-closed la pornire în loc să ghicească, iar backendul de referință WGSL rămâne fallback-ul portabil.

## Licență

Apache-2.0 — vezi [`LICENSE`](LICENSE) și [`NOTICE`](NOTICE) terți.

**Dacă folosești acest cod**, Apache-2.0 îți permite să-l folosești, să-l modifici și să-l redistribui — inclusiv în produse closed-source și comerciale — fără a publica propriile modificări. În schimb, păstrează atribuirea vizibilă: livrează [`LICENSE`](LICENSE) și [`NOTICE`](NOTICE) împreună cu codul, păstrează notele de copyright/SPDX în fișierele sursă scrise de mână (cele două intrări înghețate ale generatorului sunt acoperite de [`LICENSE`](LICENSE) inclus) și marchează fișierele pe care le-ai schimbat. Nu trebuie să dai credit VIDI în UI-ul produsului sau în marketing; obligația se atașează codului distribuit. Nu ai voie să folosești numele sau logo-ul VIDI de parcă produsul tău ar fi oficial.

---

> Notă de traducere: această traducere este sincronizată cu textul [English](README.md) din 2026-12-13. Textul englez este canonic; traducerile îl urmează.
