# vidi-mine — GPU miner pre VIDI

**Slovenčina** · [English](README.md) · [العربية](README.ar.md) · [Bahasa Indonesia](README.id.md) · [Deutsch](README.de.md) · [Ελληνικά](README.el.md) · [Español](README.es.md) · [简体中文](README.zh.md) · [Hrvatski](README.hr.md) · [עברית](README.he.md) · [Français](README.fr.md) · [Italiano](README.it.md) · [日本語](README.ja.md) · [Nederlands](README.nl.md) · [한국어](README.ko.md) · [Polski](README.pl.md) · [Português](README.pt.md) · [Русский](README.ru.md) · [Română](README.ro.md) · [Türkçe](README.tr.md) · [Svenska](README.sv.md)

Ťažte VIDI na spotrebiteľských GPU: ťažobná práca je skutočný int8 forward priechod Transformer na GPU a každý blok je overený peermi, ktorí ho prepočítajú presne, bit po bite. Toto je aplikácia minera projektu VIDI s férovým spustením; zamrznutá základňa kernelov judge-slučky býva v [`vidi-kernels/`](https://github.com/vidichain/vidi-kernels/) a pravidlá reťazca v [`vidi-node/`](https://github.com/vidichain/vidi-node/).

> **Mine on the level. AI work, human vidi.**

Tokeny testnetu nemajú hodnotu.

## Veľký obraz

VIDI sa spúšťa férovo: žiadny premine, žiadni investori, žiadne mince zadarmo. Jediný spôsob, ako vznikajú nové mince, je ten, že GPU niekoho vykoná skutočný kus práce AI — jeden int8 forward priechod Transformer — a sieť môže túto presnú prácu spustiť znova, aby ju potvrdila. Tento repozitár obsahuje program, ktorý túto prácu vykonáva na vašom GPU.

Tri fakty definujú dizajn:

- **Práca je skutočná.** Pokus o ťažbu je skutočná inferencia nad deterministickým promptom, nie hash slučka s extra krokmi.
- **Overenie je ten istý výpočet.** Blok je prijatý až potom, čo nezávislý overovač prepočíta matematiku bit po bite. Nie je nič, čomu veriť — je len niečo, čo prepočítať.
- **Odmena za blok sa delí 70 / 30 / 0**: 70 % minerovi, ktorý blok našiel, 30 % stakerom, 0 % vývojárom. Navždy.

## Ako funguje ťažba

Jedna ťažobná **jednotka** je jedna čestná inferencia:

```
prev hash + miner id + nonce + height
        → PCG64 prompt (deterministic, no ML framework, no floats)
        → int8 forward pass (5 steps, 4 committed tokens)
        → token draws + digests
        → difficulty check (leading zero bits ≥ target)
```

Jeden pokus prebieha nasledovne:

1. Zmiešajte špičku reťazca, svoje id minera, nonce a výšku bloku do deterministického promptu (PCG64 — čistá celočíselná matematika, žiadny ML framework).
2. Spustite int8 forward priechod na tomto prompte: 5 krokov dekodéra, 4 potvrdené tokeny.
3. Vykonajte žrebovania tokenov a vezmite ich digesty.
4. Skontrolujte digest voči obtiažnosti: dostatok úvodných nulových bitov?

Väčšina jednotiek míňa. Pri **zásahu** miner zloží blok zo šablóny uzla, podpíše ho (ML-DSA-87) a odovzdá ho (submit-confirm: uzol prepočítava forward — žiada toto GPU, keď je voľné, aby pomohlo overiť jeho vlastný blok). Overenie je ten istý výpočet, nie bodová kontrola: overovač, ktorý nedokáže prepočítať matematiku bit po bite, nemôže blok prijať.

Ten istý binár obsluhuje aj **verify RPC**: počas čakania medzi jednotkami tento stroj znovu overuje vzdialené bloky pre sieť. Jeden GPU kontext, sériové úlohy — najprv ťažba, overovanie vo voľných oknách.

Miner rozpráva s tromi sieťovými tvárami:

```mermaid
flowchart LR
    M["mine_8b_net<br/>(your GPU)"]
    M -- "TN_NODE_RPC<br/>templates · hit submit" --> N["vidi-node"]
    M -- "TN_POOL_ADDR<br/>shares · hit relay · settlement" --> P["vidi-pool"]
    V["other verifiers"] -- "TN_MINER_RPC<br/>verify requests" --> M
```

## Čo je v tomto repozitári

| cesta | obsah |
|---|---|
| `crates/vidi-mine/src/bin/mine_8b_net.rs` | zdrojový kód binárky minera (generovaný artefakt — nikdy needitovať ručne) |
| `tools/gen_mine_8b_net.py` | generátor — jediný zdroj minera |
| `tools/mine_8b_net_tail.rs` | segment sieťovej slučky, ktorý generátor konzumuje |
| `crates/vidi-mine/tests/p148_spawn_pins.rs` | piny: tváre argumentov sú posudzované pred inicializáciou balíka/GPU |
| `crates/vidi-mine/tests/gen_freshness.rs` | piny: artefakt je bajtovo čerstvý voči generátoru |
| `tools/miner-ctl` | operácie flotily: start / stop / status (iba graceful ukončenie, žiadna kill cesta) |
| `tools/gate_harness.py` | brána graceful zastavenia: detekcia zastavenia <5s, čisté ukončenie, žiadne paniky |
| `tools/summarize_r3.py` | zhrňovač A/B streamingových stavov (brána bit-exactnosti + verdikt) |
| `tools/drive_r3.sh` | riadi A/B stavy a kŕmi zhrňovač |

Binárka minera je **generovaná, nie písaná** — riadiace obmedzenie tejto kódovej základne:

```mermaid
flowchart LR
    A["vidi-kernels:<br/>mine_8b.rs<br/>(frozen judge loop)"] --> G["tools/gen_mine_8b_net.py<br/>(mechanical generator)"]
    B["tools/mine_8b_net_tail.rs<br/>(network loop)"] --> G
    G --> C["mine_8b_net.rs<br/>(generated miner)"]
```

### Disciplína generátora (prečo nikdy needitujete minera ručne)

`crates/vidi-mine/src/bin/mine_8b_net.rs` sa skladá mechanicky cez [`tools/gen_mine_8b_net.py`](tools/gen_mine_8b_net.py) z dvoch vstupov:

| vstup | čo je |
|---|---|
| `vidi-kernels/.../mine_8b.rs` | zamrznutá základňa judge-slučky (WGSL kernele, rodina samplerov, pow_seed, chacha20) — kopírovaná verbatim, bez úprav |
| [`tools/mine_8b_net_tail.rs`](tools/mine_8b_net_tail.rs) | fragment sieťovej slučky, ktorý dopĺňa `main()`: RPC uzla, klient poolu, odosielanie zásahov, verify server, pamäť sealov, preposielanie |

Generovanie vynucuje centrálny invariant: judge-slučka musí zostať **bit identická** medzi minerom, ktorý ťaží, a každým overovačom, ktorý znovu kontroluje. Generátor lokalizuje každý segment podľa **kotiev obsahu**, asertuje, že každá kotva sa objaví presne raz vo svojom vyhľadávacom okne, spúšťa sondy integrity klonovania a hygienické skeny, a až potom zapíše produkt (verify-then-write: spustený assert nikdy nenechá pokazený zdroj minera v strome). Odchýlka judge-slučky rozbije generátor nahlas namiesto toho, aby potichu zmenila, čo miner počíta.

Regresný test to pinuje mechanicky: [`tests/gen_freshness.rs`](crates/vidi-mine/tests/gen_freshness.rs) spustí generátor do šrotového adresára a bajtovo porovná výstup s uloženým artefaktom — zatuchnutý artefakt zafarbí testovaciu sadu na červeno namiesto toho, aby prešiel gitom nepovšimnutý.

Regenerujte a zostavte:

```sh
python tools/gen_mine_8b_net.py && cargo build --release
# CUDA performance backend (optional; needs nvcc + a matching host toolchain):
cargo build --release --features cuda
```

Závislosti ciest naprieč workspace (platné v tomto monorepozitári): `tnet-core` (`vidi-node`), `pow2-pcg64` + `vidi-kernels-ref` + `kernels-cuda` voliteľné (`vidi-kernels`), `vidi-sdk` (dev-dependency: tvár zhody bajtovej rovnosti pre samostatného zostavovača preposielacích transakcií). Zamrznutá základňa sa číta z `vidi-kernels` v čase generovania. V samostatnom klone udržujte checkouty sesterských repozitárov vedľa tohto repozitára, na cestách, na ktoré odkazuje manifest: `vidi-kernels`, `vidi-node` a `vidi-sdk` (pre testovaciu sadu). TLS strana node RPC je include na úrovni súboru, nie crate: miner robí path-include `transport_tls.rs` priamo z checkoutu `vidi-node`, takže ten istý sesterský repozitár ju pokrýva.

## Rýchly štart

1. Stiahnite (fetch) a overte balík váh a fixtures cez [`vidi-models`](https://github.com/vidichain/vidi-models/) (`fetch`, potom `verify`; obe kontrolujú SHA256SUMS). Balík sa dodáva ako release artefakt — nikdy v gite.
2. Generujte, potom zostavte (pozri vyššie).
3. Spustite uzol a zapíšte si jeho `--rpc` adresu. Predvolená hodnota uzla je `127.0.0.1:9211`, kým tento miner má predvolené `127.0.0.1:9111` — nastavte `TN_NODE_RPC` explicitne; obe predvolené hodnoty sa nezhodujú.
4. Exportujte `TN_PACK_DIR` a `TN_U4DIR`, potom spustite `./target/release/mine_8b_net`.
5. Prvý beh číta celý balík a je viazaný na I/O skôr, než je viazaný na GPU — držte balík na SSD alebo vopred zohrejte page cache.

Zastavte graceful dotykom sentinela `TN_STOP_FILE` — miner ho kontroluje na vrchole slučky a na každej hranici zaradených úloh (odpusty verify a spotcheck znovu sondujú, takže zaneprázdnená fronta nemôže skryť žiadosť o zastavenie) — a nechajte aktuálnu jednotku dokončiť. Nikdy nezabíjajte GPU proces násilím.

## Backendy

| backend | čo |
|---|---|
| `wgsl` | referenčné jadro, akýkoľvek výrobca, toolkit nepotrebný — **toto je predvolené, keď nie je nič nastavené** |
| `cuda` | výkonnostné jadro NVIDIA; explicitná požiadavka (KAT brána pri štarte zlyhá fail-closed — žiadny tichý fallback na wgsl) |
| `auto` | skúsiť cuda, vrátiť sa na wgsl s hlasným WARN (jediný pravopis, ktorému je dovolené robiť fallback) |

Nastavte cez `--backend wgsl|cuda|auto` alebo `TN_BACKEND` (tá istá tvár). Explicitné `cuda` zničí celý WGSL buffer stack pri štarte (~9 GB bufferov, ktorých sa CUDA cesta nikdy nedotkne), takže oba nikdy nezdieľajú kartu; `auto` drží WGSL stack nažive ako svoj fallback, takže na tesnej karte beží obe a sonda vynáša OOM ako typovaný wgsl fallback.

VRAM runtime gombíky (čítané linkovaným `kernels-cuda`, všetky štandardne vypnuté, `=0`/`=false` vypína): `VRAM_LAYER_STREAM=1` streamuje váhy vrstvu po vrstve cez pripnutý host staging — recept pre 8 GB kartu (nameraný working set ≈2.9 GiB; s `VRAM_LAYER_HOST=pread` ťaží 4 GB karta pri ≈2.5 GiB na minera). `VRAM_LOGITS_I32=1` zníži logits pracovnú plochu na polovicu. CUDA potrebuje NVIDIA Turing-class GPU alebo novší. WGSL tvár nemá streaming — to je referenčná cesta 12 GB+.

## Ťažba solo verzus ťažba do poolu

Solo: nenastavujte `TN_POOL_ADDR` a každý nájdený blok platí priamo peňaženke minera — slučka je bajtovo identická so správaním pred poolom.

Pool: nastavte `TN_POOL_ADDR` (`host:port`) a miner obsluhuje sharey, relé zásahov, odpovede spot-check a preposielanie vyrovnaní. Mechanizmus:

- každá jednotka, ktorá prekročí share cieľ poolu, sa hlási ako **share** (pro-rata kredit k 70 % coinbase minera v danom kole);
- **zásah** bloku sa preposieta cez pool, čo otvára **záväzok** vyrovnania — miner potom preposieta coinbase toho kola do peňaženky poolu jednou financujúcou platbou naraz a hlási to;
- záväzok prežije zaváhanie spojenia: po opätovnom pripojení miner znovu hlási platby v letu s ich pôvodnými tx id a odpovede poolu sú idempotentné (already funded / already paid / unknown round — všetky benígne);
- päť po sebe idúcich skutočných zlyhaní preposielania prevráti forwardera do stavu manuálnej intervencie — zastaví sa namiesto toho, aby hromadil ďalšie tresty.

S `TN_POOL_WALLET` nesie hello podpísaný záväzok preposielania; ak pool ho odmietne, miner skúša znova bez neho a zostáva na solo účtovníctve, nahlas.

## Overovanie iných (verify RPC)

Miner počúva na `TN_MINER_RPC` (predvolené `127.0.0.1:9121`) a odpovedá na požiadavky `{"verify":{seed,nonce,height,miner}}` **podpísaným** verdiktom prepočtu (kľúč ML-DSA-87 podpisuje odpoveď naprieč tromi nezávislými doménami: samotný verdikt, tvrdenie o bežiacom balíku a potvrdenka o znovuvykonaní, ktorá nesie celý vstup, takže tretia strana môže spustiť znova a porovnať). Malformované požiadavky dostávajú typované odmietnutie — nikdy nezabíjajú minera. Fronta úloh je ohraničená (16; nad ňu: busy odpoveď), spojenia sú obmedzené a riadky sú obmedzené na 1 MiB.

## Referencia behu

| env | význam |
|---|---|
| `TN_PACK_DIR` | adresár int8 balíka váh (release artefakt, nie v gite) |
| `TN_U4DIR` | adresár ťažobných fixtures (release artefakt, nie v gite) |
| `TN_NODE_RPC` | RPC endpoint uzla (predvolené `127.0.0.1:9111`; vlastné predvolené `--rpc` uzla je `9211`, takže to nastavte explicitne) |
| `TN_MINER_RPC` | adresa počúvania lokálneho verify-RPC (predvolené `127.0.0.1:9121`) |
| `TN_MINER_ID` | štítok minera (predvolené hostname) |
| `TN_KEY` | súbor kľúča minera (4896-bajtové ML-DSA-87 tajomstvo; automaticky generované; nikdy necommitujte — `*.key` je git-ignorované) |
| `TN_STOP_FILE` | súbor sentinela graceful zastavenia (vrchol slučky + každá hranica zaradených úloh) |
| `TN_POOL_ADDR` | endpoint poolu `host:port` — nenastavené = solo |
| `TN_POOL_WALLET` | peňaženka poolu, do ktorej sa vyrovnané coinbase automaticky preposielajú (podpísaný záväzok cestuje v hello) |
| `TN_NODE_TLS` | `1`/`true` volá uzol cez vlastný TLS transport uzla; nenastavené = plaintext; akákoľvek iná hodnota končí s kódom 2 |
| `TN_NODE_PIN` | otlačky certifikátov oddelené čiarkou (SHA256, hex) vyžadované touto TLS tvárou; prázdne = network-identity politika transportu |
| `TN_VERIFY_HEARTBEAT` | streamujte `{"vrb"}` progress rámce počas prepočtu verify — **štandardne zapnuté**; uzol znovu ozbrojuje svoje tiché okno pri každom rámci (inak pomalý GPU prichádza o svoj hlas v tichom okne 90s). Nastavte `0`/`false` iba pre uzol z čias pred line-loop, ktorý nevie preskočiť progress riadky |
| `M8NET_ALIVE_SECS` | interval liveness heartbeat (predvolené `300`): `M8NET alive tip=<h> hits=<n>` sa tlačí na vrchole slučky **a vnútri verify/spotcheck odpustov**, takže mtime logu odráža životnosť aj keď uzol leží alebo je zásah v letu |
| `TN_BACKEND` | `wgsl` (predvolené) / `cuda` / `auto` — pozri Backendy vyššie |
| `TN_SEAL_TRIGGER` | stavať seal každých N vyhraných blokov (predvolené `16`, podlaha `1`) |
| `TN_SEAL_REBUILD` | `0` vypína štartovnú znovuvýstavbu fixtures pod reťazcovou autoritou |
| `TN_HIT_SUBMIT_ATTEMPTS` | rozpočet pokusov odoslania zásahu na zásah, 1..=5 (predvolené `3`; backoff 2/4/8s) |
| `TN_HIT_REPLY_QUIET_S` | sekundy, po ktoré môže odpoveď na zásah mlčať, kým pokus sa počíta za mŕtvy (predvolené `12`, zovreté 1..=600) |

Príznaky: `--print-pk` vytlačí verejný kľúč minera + adresu a skončí; `--backend wgsl|cuda|auto` (tá istá tvár ako `TN_BACKEND`). Interné debug dvere `TN_B2C_TRACE` / `TN_B2C_DUMP_L1` a kernels-side `VRAM_*` / `P1_*` / `P2_*` trace gombíky existujú v binárke, ale sú to troubleshooting tváre, nie operátorské gombíky.

Návratové kódy: `0` čisto; `1` typované lokálne odmietnutie; `2` zlý argument alebo TLS konfigurácia (posúdené v milisekundách, pred akoukoľvek GPU inicializáciou); `3` zlyhanie CUDA KAT/načítania (explicitné cuda nikdy nerobí fallback); `4` problém kľúča/ACL; `5`–`7` zlyhania encode / wire-tváre / stavby sealu — všetky nahlas, všetky pred kolami alebo medzi nimi.

## Slovník

| pojem | význam |
|---|---|
| jednotka | jeden pokus o ťažbu: jedna kompletná, čestná int8 inferencia nad promptom odvodeným z nonce |
| prompt | vstup, ktorý jednotka spracováva, deterministicky odvodený z prev hash + id minera + nonce + výška (PCG64) |
| zásah | jednotka, ktorej výstupný digest prekročí obtiažnosť siete (dostatok úvodných nulových bitov) |
| obtiažnosť | počet úvodných nulových bitov, ktoré musí digest zásahu ukázať; stanovený reťazcom a retargetovaný v čase |
| share | jednotka, ktorá prekročí (nižší) share cieľ poolu — dôkaz práce prispenej do kola poolu |
| šablóna | kostra bloku, ktorú uzol podá minerovi; víťazná jednotka sa do nej skladá |
| coinbase | nové mince bloku: 70 % miner / 30 % stakeri / 0 % vývojári, navždy |
| seal | pamäťová štruktúra, ktorú miner stavia každých `TN_SEAL_TRIGGER` vyhraných blokov a uzol kontroluje |
| escrow | mince, ktoré zapečatený blok zadrží, kým neskorší seal nepreukáže, že ťažobná pamäť je čestná |
| submit-confirm | uzol prijíma zásah až po prepočte forward priechodu bit presne |
| verify RPC | malý server minera (`TN_MINER_RPC`) odpovedajúci na požiadavky prepočtu podpísanými verdiktmi |
| spot-check | ľahká sonda potvrdzujúca, že miner skutočne beží výpočet, ktorý tvrdí |
| forwarder | komponent, ktorý vyrovnáva poolovaný zásah zaplatením coinbase kola do peňaženky poolu |
| judge-slučka | zamrznuté výpočtové jadro (v `vidi-kernels`), ktoré definuje, čo počíta každý miner a overovač |
| balík váh | int8 váhy modelu — release artefakt cez `vidi-models`, ukotvený hashom, nikdy v gite |
| fixtures | ťažobné vstupy na výšku, ktoré reťazec odvodzuje (`TN_U4DIR`) |
| KAT | test známej odpovede: pevné vektory, ktoré musia backendy reprodukovať pri štarte, alebo odmietnuť beh |
| fail-closed | odmietnuť namiesto hádať: nemožný vstup zastaví operáciu nahlas namiesto improvizovania |

## Čítacia cesta (ak chcete spoznať kód)

1. Tento README — tvar systému.
2. [`vidi-kernels/`](https://github.com/vidichain/vidi-kernels/) — judge-slučka (`mine_8b.rs`): výpočet, ktorý musí každý miner a overovač reprodukovať bit presne.
3. [`tools/gen_mine_8b_net.py`](tools/gen_mine_8b_net.py) — ako sa artefakt skladá (najprv si prečítajte hlavičkové komentáre).
4. [`tools/mine_8b_net_tail.rs`](tools/mine_8b_net_tail.rs) — sieťová slučka: RPC uzla, klient poolu, odosielanie zásahov, verify server, preposielanie.
5. [`crates/vidi-mine/tests/`](crates/vidi-mine/tests/) — piny, ktoré držia artefakt čestný (čerstvosť + tváre argumentov).
6. Súrodenci: [`vidi-node/`](https://github.com/vidichain/vidi-node/) (pravidlá reťazca), [`vidi-models/`](https://github.com/vidichain/vidi-models/) (váhy), [`vidi-pool/`](https://github.com/vidichain/vidi-pool/) (poolovaná ťažba), [`vidi-scan/`](https://github.com/vidichain/vidi-scan/) (sledujte reťazec), [`vidi-wallet/`](https://github.com/vidichain/vidi-wallet/) (kľúče a platby).

## Čo miner odmietá (fail-closed tváre)

- Nemožná obtiažnosť šablóny (bity mimo `[1, BITS_MAX]`) — odmietnite kolo namiesto ťažby neťažiteľného reťazca.
- Seal, ktorý uzol odmietne: rozpoľte predného kandidáta (jeden zatuchnutý záznam stojí pár kôl, nie escrow dávky) — a len odmietnutie **pôvodom z uzla** to spúšťa; lokálne zlyhania parsovania preskočia kolo namiesto dotyku seal pamäte.
- Malformovaný hex na akejkoľvek sieťovej tvári (hash špičky, template prev, verify/spotcheck polia): typované odmietnutie tomuto peerovi alebo nahlasné preskočenie kola — nikdy nie ukončenie procesu, nikdy nie panic na vzdialených dátach.
- Poškodené mined-log riadky: preskočené nahlas pri načítaní (čestné podpočítanie stojí escrow; nadpočítanie stojí všetko — pamäť zlyháva k bezpečnej strane).
- Šablóna, ktorej sealy/vouches sa neenkódujú znova bajt po bajte: typované preskočenie kola (skosenie enkódéra je problém verzie, nie crash).

## Release balíky

`tools/make_release_packages.ps1` (Windows) a `tools/make_release_packages.sh` (Linux) každý vyrobí jeden inštalátor z CUDA-povoleného release buildu:

- `vidi-mine-<version>-x64.msi` — Windows Installer databáza (x64), inštaluje do `Program Files\vidi-mine` cez štandardného sprievodcu.
- `vidi-mine_<version>-1_amd64.deb` — Debian balík (amd64), inštaluje `/usr/bin/mine_8b_net` plus dokumentáciu pod `/usr/share/doc/vidi-mine/`.

Každý inštalátor vezie `BUILD-INFO.txt` (git commit, verzie toolchain, matica backendov), takže každé stiahnutie sa dá vystopovať k presnému stromu, ktorý ho postavil. Váhy modelu **nie sú** súčasťou žiadneho inštalátora — sú verziované a hashom ukotvené oddelene cez [`vidi-models`](https://github.com/vidichain/vidi-models/) (`fetch`, potom `verify`) skôr, než miner štartuje. CUDA kernele pokrývajú sm_86 / sm_89 / sm_120 (radové RTX 30 / 40 / 50); čokoľvek iné zlyhá fail-closed pri štarte namiesto hádania a WGSL referenčný backend zostáva prenosným fallbackom.

## Licencia

Apache-2.0 — pozri [`LICENSE`](LICENSE) a [`NOTICE`](NOTICE) tretích strán.

**Ak používate tento kód**, Apache-2.0 vám dovoľuje ho používať, upravovať a redistribuovať — vrátane v uzavretých a komerčných produktoch — bez publikovania vlastných zmien. Naoplatu držte atribúciu viditeľnú: vezte [`LICENSE`](LICENSE) a [`NOTICE`](NOTICE) spolu s kódom, držte copyright/SPDX upozornenia v ručne písaných zdrojových súboroch (dva zamrznuté vstupy generátora sú kryté pripojeným [`LICENSE`](LICENSE)) a označujte súbory, ktoré ste zmenili. Nemusíte uvádzať VIDI v UI produktu ani v marketingu; povinnosť sa viaže na distribuovaný kód. Nesmiete používať meno ani logo VIDI, ako keby váš produkt bol oficiálny.

---

> Poznámka prekladu: tento preklad je synchronizovaný s textom [English](README.md) z 2026-12-13. Anglický text je kanonický; preklady ho nasledujú.
