# vidi-mine — GPU rudar za VIDI

**Hrvatski** · [English](README.md) · [العربية](README.ar.md) · [Bahasa Indonesia](README.id.md) · [Deutsch](README.de.md) · [Ελληνικά](README.el.md) · [Español](README.es.md) · [简体中文](README.zh.md) · [עברית](README.he.md) · [Français](README.fr.md) · [Italiano](README.it.md) · [日本語](README.ja.md) · [Nederlands](README.nl.md) · [한국어](README.ko.md) · [Polski](README.pl.md) · [Português](README.pt.md) · [Русский](README.ru.md) · [Română](README.ro.md) · [Türkçe](README.tr.md) · [Slovenčina](README.sk.md) · [Svenska](README.sv.md)

Rudarite VIDI na GPU-ima za krajnje korisnike: rudarski posao je pravi int8 Transformer prolaz unaprijed na GPU-u, a svaki blok provjeravaju vršnjaci koji ga ponovno računaju bit-po-bit. Ovo je rudarska aplikacija projekta poštenog lansiranja VIDI; baza kernela suditeljske petlje živi u [`vidi-kernels/`](https://github.com/vidichain/vidi-kernels/), a pravila lanca u [`vidi-node/`](https://github.com/vidichain/vidi-node/).

> **Mine on the level. AI work, human vidi.**

Tokeni testne mreže nemaju vrijednost.

## Velika slika

VIDI starta pošteno: bez premine, bez ulagača, bez besplatnih kovanica. Jedini način na koji nastaju nove kovanice jest da nečiji GPU izvede pravi komad AI posla — jedan int8 Transformer prolaz unaprijed — i da točno taj posao mreža može ponovno odvrnuti kako bi ga potvrdila. Ovo repozitorij sadrži program koji taj posao izvodi na vašem GPU-u.

Tri činjenice određuju dizajn:

- **Posao je stvaran.** Pokušaj rudarenja je prava inferencija nad determinističkim promptom, a ne petlja hashiranja s dodanim koracima.
- **Provjera je isti račun.** Blok se prihvaća tek nakon što neovisni provjeravatelj ponovno napravi matematiku bit-po-bit. Nema ničega čemu vjerovati — samo nečega što se ponovno računa.
- **Nagrada bloka dijeli se 70 / 30 / 0**: 70% rudaru koji je našao blok, 30% stakerima, 0% programerima. Zauvijek.

## Kako radi rudarenje

Jedna rudarska **jedinica** je jedna poštena inferencija:

```
prev hash + miner id + nonce + height
        → PCG64 prompt (deterministic, no ML framework, no floats)
        → int8 forward pass (5 steps, 4 committed tokens)
        → token draws + digests
        → difficulty check (leading zero bits ≥ target)
```

Jedan pokušaj teče na sljedeći način:

1. Pomiješajte vrh lanca, svoj rudarski id, nonce i visinu bloka u deterministički prompt (PCG64 — čista cjelobrojna matematika, bez ML okvira).
2. Pokrenite int8 prolaz unaprijed nad tim promptom: 5 koraka dekodera, 4 predana tokena.
3. Izvucite tokene i uzmite njihove digest-ove.
4. Provjerite digest prema težini: dovoljno nula-bitova na početku?

Većina jedinica promašuje. Kod **pogotka (hit)**, rudar sastavlja blok iz predloška čvora, potpisuje ga (ML-DSA-87) i predaje (submit-confirm: čvor ponovno računa prolaz unaprijed — traži od ovog GPU-a, kad je slobodan, da pomogne provjeriti vlastiti blok). Provjera je isti račun, nije spot-check: provjeravatelj koji ne može ponovno napraviti matematiku bit-po-bit ne može prihvatiti blok.

Isti binarni program služi i **verify RPC**: dok čeka između jedinica, ovaj stroj ponovno provjerava udaljene blokove za mrežu. Jedan GPU kontekst, serijalizirani poslovi — prvo rudarenje, provjera u praznim prozorima.

Rudar razgovara s trima mrežnim sučeljima:

```mermaid
flowchart LR
    M["mine_8b_net<br/>(your GPU)"]
    M -- "TN_NODE_RPC<br/>templates · hit submit" --> N["vidi-node"]
    M -- "TN_POOL_ADDR<br/>shares · hit relay · settlement" --> P["vidi-pool"]
    V["other verifiers"] -- "TN_MINER_RPC<br/>verify requests" --> M
```

## Što je u ovom repozitoriju

| put | sadržaj |
|---|---|
| `crates/vidi-mine/src/bin/mine_8b_net.rs` | izvorni kod rudarske binarne datoteke (generirani artefakt — nikad ne uređujte rukom) |
| `tools/gen_mine_8b_net.py` | generator — jedini izvor rudara |
| `tools/mine_8b_net_tail.rs` | segment mrežne petlje koji generator troši |
| `crates/vidi-mine/tests/p148_spawn_pins.rs` | pinovi: argumentna sučelja sude se prije inicijalizacije pack/GPU |
| `crates/vidi-mine/tests/gen_freshness.rs` | pinovi: artefakt je svjež po bajtove naspram generatora |
| `tools/miner-ctl` | operacije flote: pokreni / zaustavi / status (samo graciozni izlaz, nema puta za ubijanje) |
| `tools/gate_harness.py` | kapija graciozne zaustave: detekcija zaustave <5s, čist izlaz, bez panic-a |
| `tools/summarize_r3.py` | sažimač A/B stanja strujanja (kapija bit-točnosti + presuda) |
| `tools/drive_r3.sh` | pogoni A/B stanja i hrani sažimača |

Rudarska binarna datoteka je **generirana, ne napisana** — upravljačko ograničenje ove baze koda:

```mermaid
flowchart LR
    A["vidi-kernels:<br/>mine_8b.rs<br/>(frozen judge loop)"] --> G["tools/gen_mine_8b_net.py<br/>(mechanical generator)"]
    B["tools/mine_8b_net_tail.rs<br/>(network loop)"] --> G
    G --> C["mine_8b_net.rs<br/>(generated miner)"]
```

### Disciplina generatora (zašto rudara nikad ne uređujete rukom)

`crates/vidi-mine/src/bin/mine_8b_net.rs` mehanički sastavlja [`tools/gen_mine_8b_net.py`](tools/gen_mine_8b_net.py) iz dvaju ulaza:

| ulaz | što je |
|---|---|
| `vidi-kernels/.../mine_8b.rs` | smrznuta baza suditeljske petlje (WGSL kerneli, obitelj sampler, pow_seed, chacha20) — kopira se doslovno, neizmijenjena |
| [`tools/mine_8b_net_tail.rs`](tools/mine_8b_net_tail.rs) | segment mrežne petlje koji dovršava `main()`: RPC čvora, klijent poola, predaja pogodaka, poslužitelj provjere, pečatna memorija, prosljeđivanje |

Generiranje nameće središnju invarijantu: suditeljska petlja mora ostati **bit-identična** između rudara koji rudari i svakog provjeravatelja koji ponovno provjerava. Generator svaki segment locira **sidrima sadržaja**, tvrdi da se svako sidro pojavljuje točno jednom unutar svog prozora pretraživanja, izvodi probe integriteta klona i higijenske skenove, i tek onda piše proizvod (provjeri-pa-piši: pala tvrdnja nikad ne ostavlja pokvaren rudarski izvor u stablu). Odmetanje suditeljske petlje razbija generator naglas umjesto da tiho mijenja što rudar računa.

Regresijski test to mehanički pribija: [`tests/gen_freshness.rs`](crates/vidi-mine/tests/gen_freshness.rs) pokreće generator u radnu privremenu mapu i bajt-po-bajt uspoređuje izlaz s predanim artefaktom — zastarjeli artefakt oboji testnu garnituru crveno umjesto da jaha po gitu neopažen.

Ponovno generirajte i gradite:

```sh
python tools/gen_mine_8b_net.py && cargo build --release
# CUDA performance backend (optional; needs nvcc + a matching host toolchain):
cargo build --release --features cuda
```

Među-prostorni putni ovisnosti (važeće unutar ovog monorepo-a): `tnet-core` (`vidi-node`), `pow2-pcg64` + `vidi-kernels-ref` + `kernels-cuda` neobavezno (`vidi-kernels`), `vidi-sdk` (dev-dependency: sučelje sukladnosti jednakosti bajt-po-bajt za samodovoljni graditelj transakcija prosljeđivanja). Smrznuta baza čita se iz `vidi-kernels` u trenutku generiranja. U samostalnom klonu držite checkoutove sestrinskih repozitorija uz ovo spremište, na putanjama koje manifest referencira: `vidi-kernels`, `vidi-node` i `vidi-sdk` (za testni paket). TLS-strana node RPC-a je uključivanje na razini datoteke, a ne crate: miner radi path-include `transport_tls.rs` izravno iz checkouta `vidi-node`, pa isto sestrinsko spremište to pokriva.

## Brzi početak

1. Dohvatite i provjerite paket težina i fiksature pomoću [`vidi-models`](https://github.com/vidichain/vidi-models/) (`fetch`, pa `verify`; oba provjeravaju SHA256SUMS). Paket se isporučuje kao artefakt izdanja — nikad u gitu.
2. Generirajte, pa gradite (vidi gore).
3. Pokrenite čvor i zabilježite njegovu `--rpc` adresu. Uobičajeno čvora je `127.0.0.1:9211`, dok ovaj rudar ima zadanu `127.0.0.1:9111` — postavite `TN_NODE_RPC` izričito; dvije zadane vrijednosti se ne podudaraju.
4. Izvezite `TN_PACK_DIR` i `TN_U4DIR`, pa pokrenite `./target/release/mine_8b_net`.
5. Prvi rad čita cijeli paket i ograničen je na I/O prije nego postane ograničen na GPU — držite paket na SSD-ju ili prethodno ugrijte predmemoriju stranica.

Zaustavite graciozno diranjem osandučene datoteke `TN_STOP_FILE` — rudar je provjerava na vrhu petlje i na svakoj granici posla u redu čekanja (iscrpljivanja verify i spotcheck ponovno provjeravaju, pa zauzet red čekanja ne može sakriti zahtjev zaustave) — i pustite trenutačnu jedinicu da završi. Nikad ne ubijajte silom GPU proces.

## Backendi

| backend | što |
|---|---|
| `wgsl` | referentna jezgra, svaki proizvođač, bez alata — **ovo je zadano kad ništa nije postavljeno** |
| `cuda` | NVIDIA performantna jezgra; izričit zahtjev (KAT kapija pri pokretanju zakazuje se zatvoreno — nema tihe povratka na wgsl) |
| `auto` | pokušaj cuda, povratak na wgsl s glasnim WARN-om (jedini pravopis kojemu je dopušten povratak) |

Postavlja se s `--backend wgsl|cuda|auto` ili `TN_BACKEND` (isto sučelje). Izričit `cuda` pri pokretanju uništi čitav WGSL slog međuspremnika (~9 GB međuspremnika kojih se CUDA put nikad ne dotiče) da dvojica nikad ne dijele karticu; `auto` drži WGSL slog živim kao svoj povratak, pa na uskoj kartici pokreće oboje i sonda izbacuje OOM kao tipizirani wgsl povratak.

VRAM upravljački elementi rada (čita ih povezani `kernels-cuda`, svi su zadano ugašeni, `=0`/`=false` isključuje): `VRAM_LAYER_STREAM=1` struji težine sloj-po-sloj kroz pribode domaćina — recept za karticu od 8 GB (izmjereno radno stanje ≈2.9 GiB; s `VRAM_LAYER_HOST=pread` kartica od 4 GB rudari uz ≈2.5 GiB po rudaru). `VRAM_LOGITS_I32=1` prepolovljuje radni prostor logitova. CUDA traži GPU klase NVIDIA Turing ili noviji. WGSL sučelje nema strujanje — to je referentni put od 12 GB i više.

## Rudarenje solo protiv rudarenja u poolu

Solo: maknite postavljanje `TN_POOL_ADDR` i svaki nađeni blok isplaćuje izravno rudarski novčanik — petlja je bajt-identična ponašanju prije poola.

Pool: postavite `TN_POOL_ADDR` (u obliku `host:port`) i rudar upravlja udjelima, prosljeđivanjem pogodaka, odgovorima spot-check i naplatnim prosljeđivanjem. Mehanika:

- svaka jedinica koja prijeđe share cilj poola prijavljuje se kao **udjel** (proporcionalni kredit na rudar-coinbase runde od 70%);
- **pogodak** bloka prosljeđuje se kroz pool, čime se otvara **obveza** naplate — rudar tada prosljeđuje coinbase te runde u pool-ov novčanik jednim plaćanjem financiranja u jednom trenutku, i prijavljuje ga;
- obveza preživi trzaj veze: po ponovnom spajanju rudar ponovno prijavljuje plaćanja u letu s njihovim izvornim tx id-ovima, a odgovori poola idempotentni su (već financirano / već plaćeno / nepoznata runda — sve su bezopasne);
- pet uzastopnih pravih kvarova prosljeđivanja prevrće prosljeđivača u stanje ručne intervencije — zastaje umjesto da dodatno nagomilava udarce.

S `TN_POOL_WALLET` hello nosi potpisanu obvezu prosljeđivanja; ako je pool odbije, rudar ponavlja bez nje i ostaje na solo računovodstvu, glasno.

## Provjera drugih (verify RPC)

Rudar sluša na `TN_MINER_RPC` (zadano `127.0.0.1:9121`) i odgovara na zahtjeve `{"verify":{seed,nonce,height,miner}}` s **potpisanom** presudom ponovnog računanja (ML-DSA-87 ključ potpisuje odgovor kroz tri neovisna područja: sama presuda, tvrdnja o paketu u radu i potvrda ponovnog izvršavanja koja nosi cijeli ulaz da treća strana može ponovno odvrnuti i usporediti). Deformirani zahtjevi dobivaju tipizirano odbijanje — nikad ne ubijaju rudara. Red poslova ograničen je (16; iznad njega: odgovor zauzetog), veze se ograničavaju, a retci na 1 MiB.

## Referenca pokretanja

| env | značenje |
|---|---|
| `TN_PACK_DIR` | mapa paketa int8 težina (artefakt izdanja, nije u gitu) |
| `TN_U4DIR` | mapa rudarskih fiksatura (artefakt izdanja, nije u gitu) |
| `TN_NODE_RPC` | RPC točka čvora (zadano `127.0.0.1:9111`; čvorova vlastita zadana `--rpc` je `9211`, pa ovo postavite izričito) |
| `TN_MINER_RPC` | adresa lokalnog slušanja verify-RPC-a (zadano `127.0.0.1:9121`) |
| `TN_MINER_ID` | oznaka rudara (zadano: hostname) |
| `TN_KEY` | datoteka rudarskog ključa (ML-DSA-87 tajna, 4896-byte; generira se automatski; nikad ne predajte — `*.key` je u git-ignore-u) |
| `TN_STOP_FILE` | osandučena datoteka graciozne zaustave (vrh petlje + svaka granica posla u redu čekanja) |
| `TN_POOL_ADDR` | pool krajnja točka `host:port` — nepostavljeno = solo |
| `TN_POOL_WALLET` | pool-ov novčanik u koji se naplaćene coinbase-ove automatski prosljeđuju (potpisana obveza jaše na hello) |
| `TN_NODE_TLS` | `1`/`true` bira čvor kroz čvorov vlastiti TLS prijenos; nepostavljeno = čisti tekst; svaka druga vrijednost izlazi s 2 |
| `TN_NODE_PIN` | otisci certifikata odvojeni zarezima (SHA256, hex) koje to TLS sučelje traži; prazno = mrežno-identitetska politika prijenosa |
| `TN_VERIFY_HEARTBEAT` | struji `{"vrb"}` okvire napretka tijekom ponovnog računanja provjere — **zadano uključeno**; čvor ponovno naoružava svoje tiho okno na svaki okvir (inače spor GPU gubi svoj glas u tihom oknu od 90s). Postavite `0`/`false` samo za čvor koji prethodi petlji redaka i ne može preskočiti retke napretka |
| `M8NET_ALIVE_SECS` | razmak otkucaja živosti (zadano `300`): `M8NET alive tip=<h> hits=<n>` ispisuje se na vrhu petlje **i unutar iscrpljivanja verify/spotcheck**, pa log mtime odražava živost i dok je čvor dolje ili je pogodak u letu |
| `TN_BACKEND` | `wgsl` (zadano) / `cuda` / `auto` — vidi Backendi gore |
| `TN_SEAL_TRIGGER` | gradite pečat svakih N osvojenih blokova (zadano `16`, pod `1`) |
| `TN_SEAL_REBUILD` | `0` isključuje lanac-ovlastenu obnovu fiksatura pri pokretanju |
| `TN_HIT_SUBMIT_ATTEMPTS` | proračun ponovnih pokušaja predaje pogotka po pogotku, 1..=5 (zadano `3`; odmaci 2/4/8s) |
| `TN_HIT_REPLY_QUIET_S` | sekunde koliko smije odgovor pogotka ostati tih da se pokušaj računa mrtvim (zadano `12`, stisnuto u 1..=600) |

Zastavice: `--print-pk` ispisuje javni ključ rudara + adresu i izlazi; `--backend wgsl|cuda|auto` (isto sučelje kao `TN_BACKEND`). Interna vrata za otklanjanje `TN_B2C_TRACE` / `TN_B2C_DUMP_L1` i kernels-side elementi za trag `VRAM_*` / `P1_*` / `P2_*` postoje u binarnoj datoteci ali su sučelja za ispravljanje nevolja, ne upravljački elementi operatera.

Izlazni kodovi: `0` čisto; `1` tipizirano lokalno odbijanje; `2` loš argument ili TLS postava (sudi se u milisekundama, prije bilo kakve inicijalizacije GPU-a); `3` CUDA KAT/učitavanje kvar (izričit cuda se nikad ne vraća); `4` problem ključa/ACL-a; `5`–`7` kvarovi kodiranja / wire-sučelja / gradnje pečata — svi glasni, svi prije rundi ili među njima.

## Pojmovnik

| pojam | značenje |
|---|---|
| jedinica | jedan pokušaj rudarenja: jedna potpuna, poštena int8 inferencija nad promptom izvedenim iz nonce-a |
| prompt | ulaz koji jedinica obrađuje, deterministički izveden iz prev hash + rudarski id + nonce + visina (PCG64) |
| pogodak (hit) | jedinica čiji izlazni digest prelazi težinu mreže (dovoljno nula-bitova na početku) |
| težina (difficulty) | broj nula-bitova na početku koji digest pogotka mora pokazati; postavlja ga lanac i kroz vrijeme premeta |
| udjel (share) | jedinica koja prelazi (niži) share cilj poola — dokaz posla priloženog rundi poola |
| predložak (template) | kostur bloka koji čvor predaje rudaru; u njega se sastavlja pobjednička jedinica |
| coinbase | izlaz novih kovanica bloka: 70% rudar / 30% stakeri / 0% programeri, zauvijek |
| pečat (seal) | struktura memorije koju rudar gradi svakih `TN_SEAL_TRIGGER` osvojenih blokova i koju čvor provjerava |
| escrow | kovanice koje zapečaćeni blok zadržava dok kasniji pečat ne dokaže da je rudarska memorija poštena |
| submit-confirm | čvor prima pogodak tek nakon što ponovno izračuna prolaz unaprijed bit-točno |
| verify RPC | rudarov mali poslužitelj (`TN_MINER_RPC`) koji odgovara na zahtjeve ponovnog računanja potpisanim presudama |
| spot-check | laka sonda koja potvrđuje da rudar doista odvrće račun koji tvrdi |
| prosljeđivač (forwarder) | sastavnica koja naplaćuje grupirani pogodak isplatom coinbase runde u pool-ov novčanik |
| suditeljska petlja (judge loop) | smrznuta računska jezgra (u `vidi-kernels`) koja određuje što svaki rudar i provjeravatelj računaju |
| paket težina (weight pack) | int8 težine modela — artefakt izdanja putem `vidi-models`, sidren hash-om, nikad u gitu |
| fiksature (fixtures) | rudarski ulazi po visini koje lanac izvodi (`TN_U4DIR`) |
| KAT | test poznatog odgovora: fiksirani vektori koje backendi moraju ponoviti pri pokretanju ili odbiti raditi |
| fail-closed | odbiti radije nego nagađati: nemogući ulaz naglas zaustavlja operaciju umjesto improvizirati |

## Put čitanja (ako želite upoznati kod)

1. Ovaj README — oblik sustava.
2. [`vidi-kernels/`](https://github.com/vidichain/vidi-kernels/) — suditeljska petlja (`mine_8b.rs`): račun koji svaki rudar i provjeravatelj moraju ponoviti bit-po-bit.
3. [`tools/gen_mine_8b_net.py`](tools/gen_mine_8b_net.py) — kako se artefakt sastavlja (prvo pročitajte komentare zaglavlja).
4. [`tools/mine_8b_net_tail.rs`](tools/mine_8b_net_tail.rs) — mrežna petlja: RPC čvora, klijent poola, predaja pogodaka, poslužitelj provjere, prosljeđivanje.
5. [`crates/vidi-mine/tests/`](crates/vidi-mine/tests/) — pinovi koji drže artefakt poštenim (svježina + argumentna sučelja).
6. Braća: [`vidi-node/`](https://github.com/vidichain/vidi-node/) (pravila lanca), [`vidi-models/`](https://github.com/vidichain/vidi-models/) (težine), [`vidi-pool/`](https://github.com/vidichain/vidi-pool/) (grupirano rudarenje), [`vidi-scan/`](https://github.com/vidichain/vidi-scan/) (promatrajte lanac), [`vidi-wallet/`](https://github.com/vidichain/vidi-wallet/) (ključevi i plaćanja).

## Što rudar odbija (fail-closed sučelja)

- Nemoguća težina predloška (bitovi izvan `[1, BITS_MAX]`) — odbijte rundu umjesto rudariti lanac koji se ne da rudariti.
- Pečat koji čvor odbija: dijeljenje pola prednjeg kandidata (jedan zastarjeli zapis košta par rundi, ne escrow serije) — i to pokreće samo odbijanje **čvorova-podrijetla**; lokalni kvarovi raščlambe preskaču rundu umjesto da dodirnu pečatnu memoriju.
- Deformirani hex na bilo kojem mrežnom sučelju (tip hash, template prev, polja verify/spotcheck): tipizirano odbijanje tom vršnjaku ili glasno preskakanje runde — nikad izlaz procesa, nikad panic nad udaljenim podacima.
- Oštećeni redci mined-loga: preskaču se glasno pri učitavanju (pošteno podbrojavanje košta escrow; nadbrojavanje košta sve — memorija zakazuje prema sigurnoj strani).
- Predložak čiji se pečati/vouchesovi ne re-enkodiraju bajt-po-bajt: tipizirano preskakanje runde (odmetnost enkodera je problem inačice, ne rušenje).

## Paketi izdanja

`tools/make_release_packages.ps1` (Windows) i `tools/make_release_packages.sh` (Linux) svaki proizvede jednog instalatera iz CUDA-omogućene građe izdanja:

- `vidi-mine-<version>-x64.msi` — baza podataka Windows Installer-a (x64), instalira u `Program Files\vidi-mine` standardnim čarobnjakom.
- `vidi-mine_<version>-1_amd64.deb` — Debian paket (amd64), instalira `/usr/bin/mine_8b_net` i dokumentaciju pod `/usr/share/doc/vidi-mine/`.

Svaki instalater isporučuje `BUILD-INFO.txt` (git commit, inačice alatnog lanca, matrica backenda) da se svako preuzimanje može pratiti do točnog stabla koje ga je sagradilo. Težine modela **nisu** dio ijednog instalatera — inačice se vode i hash-om sidre odvojeno putem [`vidi-models`](https://github.com/vidichain/vidi-models/) (`fetch`, pa `verify`) prije nego rudar krene. CUDA kerneli pokrivaju sm_86 / sm_89 / sm_120 (RTX 30 / 40 / 50 serije); sve ostalo zakazuje se zatvoreno pri pokretanju umjesto nagađati, a WGSL referentni backend ostaje prijenosni povratak.

## Licenca

Apache-2.0 — vidi [`LICENSE`](LICENSE) i treću-stranu [`NOTICE`](NOTICE).

**Ako koristite ovaj kod**, Apache-2.0 dopušta vam ga koristiti, mijenjati i redistribuirati — uključujući u zatvoreno-kodnim i komercijalnim proizvodima — bez objavljivanja vlastitih izmjena. Uzvrat: držite pripisivanje vidljivim — isporučujte [`LICENSE`](LICENSE) i [`NOTICE`](NOTICE) uz kod, držite obavijesti copyright/SPDX u ručno-pisanim izvornim datotekama (dva generatorom-smrznuta ulaza podliježu priloženom [`LICENSE`](LICENSE)), i označite datoteke koje ste mijenjali. Ne morate davati zasluge VIDI-ju u UI-u ili marketingu vašeg proizvoda; obveza se veže na distribuirani kod. Ne smijete koristiti ime VIDI ili njegov logo kao da je vaš proizvod služben.

---

> Napomena o prijevodu: Ovaj je prijevod sinkroniziran s engleskim tekstom u [English](README.md) (datum 2026-12-13). Engleski je tekst kanonski; prijevodi ga slijede.
