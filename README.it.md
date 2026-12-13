# vidi-mine — il miner GPU per VIDI

**Italiano** · [English](README.md) · [العربية](README.ar.md) · [Bahasa Indonesia](README.id.md) · [Deutsch](README.de.md) · [Ελληνικά](README.el.md) · [Español](README.es.md) · [简体中文](README.zh.md) · [Hrvatski](README.hr.md) · [עברית](README.he.md) · [Français](README.fr.md) · [日本語](README.ja.md) · [Nederlands](README.nl.md) · [한국어](README.ko.md) · [Polski](README.pl.md) · [Português](README.pt.md) · [Русский](README.ru.md) · [Română](README.ro.md) · [Türkçe](README.tr.md) · [Slovenčina](README.sk.md) · [Svenska](README.sv.md)

Minare VIDI su GPU consumer: il lavoro di mining è un vero forward pass int8 di un Transformer sulla
GPU, e ogni blocco viene verificato dai peer che lo ricalcolano in modo identico bit per bit. Questa
è l'applicazione di mining del progetto VIDI a lancio equo; la base di kernel del judge loop vive in
[`vidi-kernels/`](https://github.com/vidichain/vidi-kernels/) e le regole della catena in [`vidi-node/`](https://github.com/vidichain/vidi-node/).

> **Mine on the level. AI work, human vidi.**

I token del testnet non hanno valore.

## Il quadro generale

VIDI nasce con un lancio equo: niente premine, niente investitori, niente monete gratuite. L'unico
modo in cui nascono monete nuove è che la GPU di qualcuno faccia un vero lavoro di IA — un forward
pass int8 di un Transformer — e che la rete possa rieseguire esattamente quel lavoro per
confermarlo. Questo repository contiene il programma che fa quel lavoro sulla tua GPU.

Tre fatti definiscono il design:

- **Il lavoro è reale.** Un tentativo di mining è una vera inferenza su un prompt deterministico,
  non un loop di hash con passaggi in più.
- **La verifica è lo stesso calcolo.** Un blocco viene accettato solo dopo che un verificatore
  indipendente rifà i conti bit per bit. Non c'è nulla di cui fidarsi — solo qualcosa da ricalcolare.
- **La ricompensa di blocco si divide 70 / 30 / 0**: 70% al miner che ha trovato il blocco, 30%
  agli staker, 0% agli sviluppatori. Per sempre.

## Come funziona il mining

Una **unità** di mining è una sola inferenza onesta:

```
prev hash + miner id + nonce + height
        → PCG64 prompt (deterministic, no ML framework, no floats)
        → int8 forward pass (5 steps, 4 committed tokens)
        → token draws + digests
        → difficulty check (leading zero bits ≥ target)
```

Un tentativo procede come segue:

1. Mescola la punta della catena, il tuo miner id, un nonce e l'altezza del blocco in un prompt
   deterministico (PCG64 — pura matematica intera, niente framework di ML).
2. Esegue il forward pass int8 su quel prompt: 5 passi di decoder, 4 token confermati.
3. Estrae i token e calcola i loro digest.
4. Confronta il digest con la difficoltà: abbastanza bit a zero iniziali?

La maggior parte delle unità manca. Su un **colpo (hit)**, il miner assembla il blocco dal template
del nodo, lo firma (ML-DSA-87) e lo invia (submit-confirm: il nodo ricalcola il forward pass —
chiedendo a questa GPU, quando è libera, di aiutare a verificare il proprio blocco). La verifica è
lo stesso calcolo, non un controllo a campione: un verificatore che non riesce a rifare i conti bit
per bit non può accettare il blocco.

Lo stesso binario offre anche un **verify RPC**: mentre aspetta tra un'unità e l'altra, questa
macchina riverifica blocchi remoti per la rete. Un contesto GPU, lavori in serie — prima il mining,
la verifica nelle finestre di inattività.

Il miner parla con tre facce della rete:

```mermaid
flowchart LR
    M["mine_8b_net<br/>(your GPU)"]
    M -- "TN_NODE_RPC<br/>templates · hit submit" --> N["vidi-node"]
    M -- "TN_POOL_ADDR<br/>shares · hit relay · settlement" --> P["vidi-pool"]
    V["other verifiers"] -- "TN_MINER_RPC<br/>verify requests" --> M
```

## Cosa contiene questo repository

| percorso | contenuto |
|---|---|
| `crates/vidi-mine/src/bin/mine_8b_net.rs` | il sorgente del binario del miner (artefatto generato — non modificarlo mai a mano) |
| `tools/gen_mine_8b_net.py` | il generatore — l'unica fonte del miner |
| `tools/mine_8b_net_tail.rs` | il segmento di loop di rete che il generatore consuma |
| `crates/vidi-mine/tests/p148_spawn_pins.rs` | pin: le facce degli argomenti sono giudicate prima dell'inizializzazione pack/GPU |
| `crates/vidi-mine/tests/gen_freshness.rs` | pin: l'artefatto è fresco a livello di byte rispetto al generatore |
| `tools/miner-ctl` | operazioni di flotta: avvio / arresto / stato (solo uscita pulita, nessuna via di terminazione forzata) |
| `tools/gate_harness.py` | porta di arresto pulito: rilevamento dell'arresto <5s, uscita pulita, nessun panic |
| `tools/summarize_r3.py` | riassuntore A/B dello stato di streaming (porta di esattezza bit per bit + verdetto) |
| `tools/drive_r3.sh` | guida gli stati A/B e alimenta il riassuntore |

Il binario del miner è **generato, non scritto** — il vincolo che governa questo codebase:

```mermaid
flowchart LR
    A["vidi-kernels:<br/>mine_8b.rs<br/>(frozen judge loop)"] --> G["tools/gen_mine_8b_net.py<br/>(mechanical generator)"]
    B["tools/mine_8b_net_tail.rs<br/>(network loop)"] --> G
    G --> C["mine_8b_net.rs<br/>(generated miner)"]
```

### La disciplina del generatore (perché il miner non si modifica mai a mano)

`crates/vidi-mine/src/bin/mine_8b_net.rs` viene assemblato meccanicamente da
[`tools/gen_mine_8b_net.py`](tools/gen_mine_8b_net.py) a partire da due input:

| input | che cosa è |
|---|---|
| `vidi-kernels/.../mine_8b.rs` | la base congelata del judge loop (kernel WGSL, famiglia di sampler, pow_seed, chacha20) — copiata alla lettera, senza modifiche |
| [`tools/mine_8b_net_tail.rs`](tools/mine_8b_net_tail.rs) | il frammento di loop di rete che completa `main()`: RPC del nodo, client del pool, invio dei colpi, server di verifica, memoria dei sigilli, inoltro |

La generazione impone l'invariante centrale: il judge loop deve restare **identico bit per bit** tra
il miner che mina e ogni verificatore che ricontrolla. Il generatore individua ogni segmento tramite
**ancore di contenuto**, verifica che ogni ancora compaia esattamente una volta dentro la sua
finestra di ricerca, esegue sonde di integrità dei cloni e scansioni di igiene, e solo allora
scrive il prodotto (verifica-poi-scrivi: un assert scattato non lascia mai nel ramo un sorgente del
miner rotto). La deriva del judge loop rompe il generatore rumorosamente invece di cambiare
silenziosamente ciò che il miner calcola.

Un test di regressione fissa questo meccanicamente:
[`tests/gen_freshness.rs`](crates/vidi-mine/tests/gen_freshness.rs) esegue il generatore in una
directory di lavoro temporanea e confronta byte per byte l'output con l'artefatto committato — un
artefatto non aggiornato manda in rosso la suite di test invece di passare inosservato in git.

Rigenerare e compilare:

```sh
python tools/gen_mine_8b_net.py && cargo build --release
# CUDA performance backend (optional; needs nvcc + a matching host toolchain):
cargo build --release --features cuda
```

Dipendenze di percorso tra workspace (valide dentro questo monorepo): `tnet-core`
(`vidi-node`), `pow2-pcg64` + `vidi-kernels-ref` + `kernels-cuda` opzionale (`vidi-kernels`), In un clone autonomo, tieni i checkout dei repository fratelli accanto a questo repository, nei percorsi referenziati dal manifest: `vidi-kernels`, `vidi-node` e `vidi-sdk` (per la suite di test). La face TLS dell'RPC del nodo è un include a livello di file, non un crate: il miner fa il path-include di `transport_tls.rs` direttamente dal checkout di `vidi-node`, quindi lo stesso fratello lo copre.
`vidi-sdk` (dev-dependency: la faccia di conformità di uguaglianza di byte per il builder forward-tx autocontenuto). La base congelata
viene letta da `vidi-kernels` al momento della generazione.

## Avvio rapido

1. Scarica e verifica il pacchetto di pesi e i fixture con [`vidi-models`](https://github.com/vidichain/vidi-models/)
   (`fetch`, poi `verify`; entrambi controllano gli SHA256SUMS). Il pacchetto viene distribuito
   come artefatto di release — mai nel git.
2. Genera, poi compila (vedi sopra).
3. Avvia un nodo e annota il suo indirizzo `--rpc`. Il valore predefinito del nodo è
   `127.0.0.1:9211`, mentre questo miner usa per impostazione predefinita `127.0.0.1:9111` —
   imposta `TN_NODE_RPC` esplicitamente; i due valori predefiniti non coincidono.
4. Esporta `TN_PACK_DIR` e `TN_U4DIR`, poi esegui `./target/release/mine_8b_net`.
5. La prima esecuzione legge tutto il pacchetto ed è limitata dall'I/O prima di essere limitata
   dalla GPU — tieni il pacchetto su un SSD, o preriscalda la cache delle pagine.

Ferma con eleganza toccando il file sentinella `TN_STOP_FILE` — il miner lo controlla in cima al
loop e a ogni confine tra lavori in coda (i drenaggi verify e spotcheck ri-sondano, quindi una coda
occupata non può nascondere una richiesta di arresto) — e lascia finire l'unità in corso. Non
uccidere mai bruscamente un processo GPU.

## Backend

| backend | cosa |
|---|---|
| `wgsl` | il core di riferimento, qualsiasi produttore, senza toolkit — **questo è il predefinito quando non si imposta nulla** |
| `cuda` | il core prestazionale NVIDIA; richiede selezione esplicita (una porta KAT all'avvio fallisce in modo chiuso — nessun fallback silenzioso a wgsl) |
| `auto` | prova cuda e, in caso di fallimento, torna a wgsl con un WARN rumoroso (l'unica grafia autorizzata a fare fallback) |

Si imposta con `--backend wgsl|cuda|auto` o `TN_BACKEND` (la stessa faccia). Un `cuda` esplicito
distrugge l'intera pila di buffer WGSL all'avvio (~9 GB di buffer che il percorso CUDA non tocca
mai) così che i due non condividano mai la scheda; `auto` mantiene viva la pila WGSL come proprio
fallback, quindi su una scheda piccola esegue entrambi e la sonda riporta l'OOM come fallback tipato
a wgsl.

Manopole runtime della VRAM (lette dal `kernels-cuda` collegato, tutte spente per impostazione
predefinita, `=0`/`=false` disattiva): `VRAM_LAYER_STREAM=1` trasmette i pesi strato per strato
attraverso uno staging ancorato sull'host — la ricetta per schede da 8 GB (working set misurato
≈2.9 GiB; con `VRAM_LAYER_HOST=pread` una scheda da 4 GB mina con ≈2.5 GiB per miner).
`VRAM_LOGITS_I32=1` dimezza il workspace dei logits. CUDA richiede una GPU NVIDIA di classe Turing
o più recente. La faccia WGSL non ha streaming — è il percorso di riferimento per 12 GB o più.

## Mining solo vs mining in un pool

Solo: senza `TN_POOL_ADDR` (non impostato), ogni blocco trovato paga direttamente il wallet del
miner — il loop è identico byte per byte al comportamento precedente al pool.

Pool: imposta `TN_POOL_ADDR` (un `host:port`) e il miner gestisce share, ritrasmissione dei colpi,
risposte agli spot-check e inoltro dei saldi. La meccanica:

- ogni unità che supera l'obiettivo di share del pool viene riportata come uno **share** (credito
  pro-rata sul 70% di coinbase per i miner della round);
- un **colpo (hit)** di blocco viene ritrasmesso attraverso il pool, il che apre un
  **obbligo** di saldo — il miner quindi inoltra la coinbase di quella round al wallet del pool con
  un pagamento di finanziamento alla volta, e lo riporta;
- l'obbligo sopravvive a un'interruzione di connessione: alla riconnessione il miner ri-riporta i
  pagamenti in volo con i loro tx id originali, e le risposte del pool sono idempotenti (già
  finanziata / già pagata / round sconosciuta sono tutte benigne);
- cinque veri fallimenti di inoltro consecutivi mandano l'inoltratore in uno stato di intervento
  manuale — si ferma invece di accumulare ulteriori strike.

Con `TN_POOL_WALLET`, il saluto iniziale (hello) porta un impegno di inoltro firmato; se il pool lo
rifiuta, il miner riprova senza e resta sulla contabilità solo, rumorosamente.

## Verificare gli altri (il verify RPC)

Il miner ascolta su `TN_MINER_RPC` (predefinito `127.0.0.1:9121`) e risponde alle richieste
`{"verify":{seed,nonce,height,miner}}` con un verdetto di ricalcolo **firmato** (la chiave ML-DSA-87
firma la risposta su tre domini indipendenti: il verdetto stesso, un'affermazione sul pack in
esecuzione e una ricevuta di riesecuzione che porta l'intero input perché un terzo possa rieseguire
e confrontare). Le richieste malformate ricevono un rifiuto tipato — non uccidono mai il miner. La
coda dei lavori è limitata (16; oltre: una risposta di occupato), le connessioni sono plafondate e
le linee sono limitate a 1 MiB.

## Riferimento di esecuzione

| env | significato |
|---|---|
| `TN_PACK_DIR` | directory del pacchetto di pesi int8 (artefatto di release, non nel git) |
| `TN_U4DIR` | directory dei fixture di mining (artefatto di release, non nel git) |
| `TN_NODE_RPC` | endpoint RPC del nodo (predefinito `127.0.0.1:9111`; il `--rpc` predefinito del nodo è `9211`, quindi imposta questo esplicitamente) |
| `TN_MINER_RPC` | indirizzo di ascolto locale del verify-RPC (predefinito `127.0.0.1:9121`) |
| `TN_MINER_ID` | etichetta del miner (predefinita: il nome host) |
| `TN_KEY` | file di chiave del miner (segreto ML-DSA-87 di 4896 byte; generato automaticamente; non committare mai — `*.key` è ignorato dal git) |
| `TN_STOP_FILE` | file sentinella di arresto pulito (cima del loop + ogni confine tra lavori in coda) |
| `TN_POOL_ADDR` | endpoint del pool `host:port` — non impostato = solo |
| `TN_POOL_WALLET` | wallet del pool a cui le tue coinbase saldate vengono inoltrate automaticamente (l'impegno firmato viaggia nel hello) |
| `TN_NODE_TLS` | `1`/`true` chiama il nodo attraverso il trasporto TLS proprio del nodo; non impostato = testo in chiaro; qualsiasi altro valore esce con codice 2 |
| `TN_NODE_PIN` | impronte dei certificati separate da virgole (SHA256, hex) richieste da quella faccia TLS; vuoto = la policy di identità di rete del trasporto |
| `TN_VERIFY_HEARTBEAT` | trasmette frame di avanzamento `{"vrb"}` durante il ricalcolo di verifica — **attivo per impostazione predefinita**; il nodo riarma la sua finestra di silenzio a ogni frame (in caso contrario, una GPU lenta perde il suo voto nella finestra di silenzio di 90s). Impostare `0`/`false` solo per un nodo precedente al ciclo di righe che non può saltare le righe di avanzamento |
| `M8NET_ALIVE_SECS` | intervallo del battito di vitalità (predefinito `300`): `M8NET alive tip=<h> hits=<n>` viene stampato in cima al loop **e dentro i drenaggi verify/spotcheck**, così il mtime del log riflette la vitalità anche con il nodo giù o un colpo in volo |
| `TN_BACKEND` | `wgsl` (predefinito) / `cuda` / `auto` — vedi Backend sopra |
| `TN_SEAL_TRIGGER` | costruisce un sigillo ogni N blocchi vinti (predefinito `16`, minimo `1`) |
| `TN_SEAL_REBUILD` | `0` disattiva la ricostruzione dei fixture autoritativa della catena all'avvio |
| `TN_HIT_SUBMIT_ATTEMPTS` | budget di tentativi di invio per colpo, 1..=5 (predefinito `3`; backoff 2/4/8s) |
| `TN_HIT_REPLY_QUIET_S` | secondi durante i quali la risposta a un colpo può restare silenziosa prima che il tentativo conti come morto (predefinito `12`, limitato a 1..=600) |

Flag: `--print-pk` stampa la chiave pubblica del miner + indirizzo ed esce;
`--backend wgsl|cuda|auto` (la stessa faccia di `TN_BACKEND`). Le porte di debug interne `TN_B2C_TRACE` /
`TN_B2C_DUMP_L1` e le manopole di trace lato kernel `VRAM_*` / `P1_*` / `P2_*` esistono nel
binario, ma sono facce di diagnostica, non manopole operative.

Codici di uscita: `0` pulito; `1` rifiuto locale tipato; `2` argomento errato o configurazione TLS
(giudicato in millisecondi, prima di qualsiasi inizializzazione GPU); `3` fallimento di KAT/load
CUDA (un cuda esplicito non fa mai fallback); `4` problema di chiave/ACL; `5`–`7` fallimenti di
codifica / faccia-wire / costruzione del sigillo — tutti rumorosi, tutti prima o tra le round.

## Glossario

| termine | significato |
|---|---|
| unità | un tentativo di mining: una sola inferenza int8 completa e onesta su un prompt derivato dal nonce |
| prompt | l'input che l'unità elabora, derivato deterministicamente da prev hash + miner id + nonce + height (PCG64) |
| colpo (hit) | un'unità il cui digest di output supera la difficoltà della rete (abbastanza bit a zero iniziali) |
| difficoltà | il numero di bit a zero iniziali che il digest di un colpo deve mostrare; fissato dalla catena e riaggiustato nel tempo |
| share | un'unità che supera l'obiettivo di share del pool (più basso) — prova di lavoro contribuita alla round del pool |
| template | lo scheletro di blocco che il nodo consegna al miner; un'unità vincente vi viene assemblata dentro |
| coinbase | l'output di monete nuove del blocco: 70% miner / 30% staker / 0% sviluppatori, per sempre |
| sigillo | la struttura di memoria che il miner costruisce ogni `TN_SEAL_TRIGGER` blocchi vinti e che il nodo controlla |
| escrow | le monete che un blocco sigillato trattiene finché un sigillo successivo non prova che la memoria di mining è onesta |
| submit-confirm | il nodo accetta un colpo solo dopo aver ricalcolato il forward pass in modo identico bit per bit |
| verify RPC | il piccolo server del miner (`TN_MINER_RPC`) che risponde alle richieste di ricalcolo con verdetti firmati |
| spot-check | una sonda leggera che conferma che un miner esegue davvero il calcolo che dichiara |
| inoltratore (forwarder) | il componente che salda un colpo in pool pagando la coinbase della round al wallet del pool |
| judge loop | il nucleo di calcolo congelato (in `vidi-kernels`) che definisce ciò che ogni miner e verificatore calcola |
| pacchetto di pesi (weight pack) | i pesi int8 del modello — un artefatto di release via `vidi-models`, ancorato per hash, mai nel git |
| fixture | gli input di mining per altezza che la catena deriva (`TN_U4DIR`) |
| KAT | test a risposta nota: vettori fissi che i backend devono riprodurre all'avvio o rifiutarsi di girare |
| fail-closed | rifiutare invece di indovinare: un input impossibile ferma l'operazione rumorosamente invece di improvvisare |

## Percorso di lettura (se vuoi imparare il codice)

1. Questo README — la forma del sistema.
2. [`vidi-kernels/`](https://github.com/vidichain/vidi-kernels/) — il judge loop (`mine_8b.rs`): il calcolo che ogni miner e
   verificatore deve riprodurre in modo identico bit per bit.
3. [`tools/gen_mine_8b_net.py`](tools/gen_mine_8b_net.py) — come viene assemblato l'artefatto (leggi
   prima i commenti dell'intestazione).
4. [`tools/mine_8b_net_tail.rs`](tools/mine_8b_net_tail.rs) — il loop di rete: RPC del nodo, client
   del pool, invio dei colpi, server di verifica, inoltro.
5. [`crates/vidi-mine/tests/`](crates/vidi-mine/tests/) — i pin che mantengono onesto l'artefatto
   (freschezza + facce degli argomenti).
6. Fratelli: [`vidi-node/`](https://github.com/vidichain/vidi-node/) (regole della catena),
   [`vidi-models/`](https://github.com/vidichain/vidi-models/) (pesi),
   [`vidi-pool/`](https://github.com/vidichain/vidi-pool/) (mining in pool),
   [`vidi-scan/`](https://github.com/vidichain/vidi-scan/) (osserva la catena),
   [`vidi-wallet/`](https://github.com/vidichain/vidi-wallet/) (chiavi e pagamenti).

## Ciò che il miner rifiuta (facce fail-closed)

- Difficoltà di template impossibile (bit fuori da `[1, BITS_MAX]`) — rifiuta la round invece di
  minare una catena imminabile.
- Un sigillo che il nodo rifiuta: bisezione del candidato in testa (una voce obsoleta costa poche
  round, non l'escrow del lotto) — e solo un rifiuto di **origine nodo** innesca questo; i fallimenti
  locali di parsing saltano la round senza toccare la memoria dei sigilli.
- Hex malformato su qualsiasi faccia di rete (tip hash, prev del template, campi
  verify/spotcheck): rifiuto tipato a quel peer o un salto di round rumoroso — mai un'uscita del
  processo, mai un panic su dati remoti.
- Righe danneggiate del log minato: saltate rumorosamente al caricamento (un sottoconteggio onesto
  costa escrow; un sovraconteggio costa tutto — la memoria fallisce verso il lato sicuro).
- Un template i cui sigilli/vouches non si ricodificano byte per byte: salto di round tipato (lo
  scostamento dell'encoder è un problema di versione, non un crash).

## Pacchetti di rilascio

`tools/make_release_packages.ps1` (Windows) e `tools/make_release_packages.sh`
(Linux) producono ciascuno un installatore da una build di release con CUDA:

- `vidi-mine-<version>-x64.msi` — database di Windows Installer (x64), installa in
  `Program Files\vidi-mine` tramite una procedura guidata standard.
- `vidi-mine_<version>-1_amd64.deb` — pacchetto Debian (amd64), installa `/usr/bin/mine_8b_net`
  più la documentazione sotto `/usr/share/doc/vidi-mine/`.

Ogni installatore include un `BUILD-INFO.txt` (commit git, versioni della toolchain, matrice dei
backend) così ogni download può essere ricondotto all'albero esatto che lo ha costruito. I pesi del
modello **non** fanno parte di alcun installatore — sono versionati e ancorati per hash separatamente
tramite [`vidi-models`](https://github.com/vidichain/vidi-models/) (`fetch`, poi `verify`) prima che il miner parta. I kernel
CUDA coprono sm_86 / sm_89 / sm_120 (serie RTX 30 / 40 / 50); qualsiasi altra cosa fallisce in modo
chiuso all'avvio invece di indovinare, e il backend di riferimento WGSL resta il fallback portatile.

## Licenza

Apache-2.0 — vedi [`LICENSE`](LICENSE) e il [`NOTICE`](NOTICE) di terze parti.

**Se usi questo codice**, l'Apache-2.0 ti permette di usarlo, modificarlo e ridistribuirlo —
anche in prodotti closed-source e commerciali — senza pubblicare le tue modifiche. In cambio,
mantieni visibile l'attribuzione: distribuisci il [`LICENSE`](LICENSE) e il [`NOTICE`](NOTICE)
insieme al codice, conserva gli avvisi di copyright/SPDX nei file sorgente scritti a mano (i due
input congelati dal generatore sono coperti dal [`LICENSE`](LICENSE) incluso) e marca i file che
hai modificato. Non devi accreditare VIDI nella UI o nel marketing del tuo prodotto; l'obbligo si
lega al codice distribuito. Non puoi usare il nome o il logo di VIDI come se il tuo prodotto fosse
ufficiale.

---

> Nota sulla traduzione: questa traduzione è sincronizzata con il testo [English](README.md), datato 2026-12-13. Il testo inglese è quello canonico; le traduzioni lo seguono.
