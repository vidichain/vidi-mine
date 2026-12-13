# vidi-mine — der GPU-Miner für VIDI

**Deutsch** · [English](README.md) · [العربية](README.ar.md) · [Bahasa Indonesia](README.id.md) · [Ελληνικά](README.el.md) · [Español](README.es.md) · [简体中文](README.zh.md) · [Hrvatski](README.hr.md) · [עברית](README.he.md) · [Français](README.fr.md) · [Italiano](README.it.md) · [日本語](README.ja.md) · [Nederlands](README.nl.md) · [한국어](README.ko.md) · [Polski](README.pl.md) · [Português](README.pt.md) · [Русский](README.ru.md) · [Română](README.ro.md) · [Türkçe](README.tr.md) · [Slovenčina](README.sk.md) · [Svenska](README.sv.md)

Mine VIDI auf Consumer-GPUs: die Mining-Arbeit ist ein echter int8-Transformer-Forward-Pass auf der GPU, und jeder Block wird verifiziert, indem Peers ihn bit-genau neu berechnen. Das ist die Miner-Anwendung des Fair-Launch-Projekts VIDI; die Kernel-Basis der Judge-Loop liegt in [`vidi-kernels/`](https://github.com/vidichain/vidi-kernels/), die Chain-Regeln in [`vidi-node/`](https://github.com/vidichain/vidi-node/).

> **Mine on the level. AI work, human vidi.**

Testnet-Token haben keinen Wert.

## Das große Bild

VIDI startet fair: kein premine, keine Investoren, keine Gratis-Coins. Der einzige Weg, auf dem neue Coins entstehen, ist, dass der GPU von jemandem ein echtes Stück KI-Arbeit leistet — ein int8-Transformer-Forward-Pass — und das Netzwerk exakt diese Arbeit erneut ausführen kann, um sie zu bestätigen. Dieses Repository enthält das Programm, das diese Arbeit auf Ihrer GPU leistet.

Drei Fakten definieren den Entwurf:

- **Die Arbeit ist echt.** Ein Mining-Versuch ist eine echte Inferenz über einen deterministischen Prompt, kein Hash-Loop mit Zusatzschritten.
- **Verifizierung ist dieselbe Berechnung.** Ein Block wird erst akzeptiert, nachdem ein unabhängiger Verifizierer die Mathematik bit für bit neu ausführt. Es gibt nichts zu vertrauen — nur etwas neu zu berechnen.
- **Die Blockbelohnung teilt sich 70 / 30 / 0**: 70 % an den Miner, der den Block gefunden hat, 30 % an Staker, 0 % an Entwickler. Für immer.

## Wie Mining funktioniert

Eine Mining-**Einheit** ist eine ehrliche Inferenz:

```
prev hash + miner id + nonce + height
        → PCG64 prompt (deterministic, no ML framework, no floats)
        → int8 forward pass (5 steps, 4 committed tokens)
        → token draws + digests
        → difficulty check (leading zero bits ≥ target)
```

Ein Versuch läuft wie folgt ab:

1. Vermische Chain-Tip, Ihre Miner-ID, eine Nonce und die Blockhöhe zu einem deterministischen Prompt (PCG64 — schlichte Integer-Mathematik, kein ML-Framework).
2. Führe den int8-Forward-Pass auf diesem Prompt aus: 5 Decoder-Schritte, 4 committed Tokens.
3. Ziehe die Tokens und nimm ihre Digests.
4. Prüfe den Digest gegen die Schwierigkeit: genügend führende Null-Bits?

Die meisten Einheiten verfehlen das Ziel. Bei einem **Treffer** baut der Miner den Block aus dem Template des Knotens zusammen, signiert ihn (ML-DSA-87) und reicht ihn ein (submit-confirm: der Knoten berechnet den Forward-Pass neu — und bittet diese GPU, wenn sie frei ist, bei der Verifizierung ihres eigenen Blocks zu helfen). Verifizierung ist dieselbe Berechnung, keine Stichprobe: Ein Verifizierer, der die Mathematik nicht bit für bit neu ausführen kann, kann den Block nicht annehmen.

Dasselbe Binary stellt auch einen **Verify-RPC** bereit: In der Wartezeit zwischen Einheiten verifiziert diese Maschine ferne Blöcke für das Netzwerk erneut. Ein GPU-Kontext, serielle Jobs — Mining zuerst, Verifizierung in den Leerfenstern.

Der Miner spricht mit drei Netzwerk-Faces:

```mermaid
flowchart LR
    M["mine_8b_net<br/>(your GPU)"]
    M -- "TN_NODE_RPC<br/>templates · hit submit" --> N["vidi-node"]
    M -- "TN_POOL_ADDR<br/>shares · hit relay · settlement" --> P["vidi-pool"]
    V["other verifiers"] -- "TN_MINER_RPC<br/>verify requests" --> M
```

## Was in diesem Repository liegt

| Pfad | Inhalt |
|---|---|
| `crates/vidi-mine/src/bin/mine_8b_net.rs` | der Quellcode des Miner-Binarys (generiertes Artefakt — niemals von Hand bearbeiten) |
| `tools/gen_mine_8b_net.py` | der Generator — die alleinige Quelle des Miners |
| `tools/mine_8b_net_tail.rs` | das Netzwerk-Loop-Segment, das der Generator einliest |
| `crates/vidi-mine/tests/p148_spawn_pins.rs` | Pins: Argument-Faces werden vor Pack/GPU-Init geprüft |
| `crates/vidi-mine/tests/gen_freshness.rs` | Pins: das Artefakt ist gegenüber dem Generator byte-frisch |
| `tools/miner-ctl` | Flottenbetrieb: Start / Stopp / Status (nur graceful-exit, kein Kill-Pfad) |
| `tools/gate_harness.py` | Graceful-Stop-Gate: Stopp-Erkennung <5s, sauberes Beenden, keine Panics |
| `tools/summarize_r3.py` | A/B-Summarizer für Streaming-Zustände (Bit-Exaktheits-Gate + Urteil) |
| `tools/drive_r3.sh` | treibt die A/B-Zustände an und füttert den Summarizer |

Das Miner-Binary ist **generiert, nicht geschrieben** — die maßgebliche Randbedingung dieser Codebasis:

```mermaid
flowchart LR
    A["vidi-kernels:<br/>mine_8b.rs<br/>(frozen judge loop)"] --> G["tools/gen_mine_8b_net.py<br/>(mechanical generator)"]
    B["tools/mine_8b_net_tail.rs<br/>(network loop)"] --> G
    G --> C["mine_8b_net.rs<br/>(generated miner)"]
```

### Die Generator-Disziplin (warum man den Miner niemals von Hand bearbeitet)

`crates/vidi-mine/src/bin/mine_8b_net.rs` wird von [`tools/gen_mine_8b_net.py`](tools/gen_mine_8b_net.py) mechanisch aus zwei Eingaben zusammengesetzt:

| Eingabe | was es ist |
|---|---|
| `vidi-kernels/.../mine_8b.rs` | die eingefrorene Basis der Judge-Loop (WGSL-Kernel, Sampler-Familie, pow_seed, chacha20) — wortwörtlich kopiert, unverändert |
| [`tools/mine_8b_net_tail.rs`](tools/mine_8b_net_tail.rs) | das Fragment des Netzwerk-Loops, das `main()` vervollständigt: Node-RPC, Pool-Client, Treffer-Einreichung, Verify-Server, Seal-Gedächtnis, Forwarding |

Die Generierung erzwingt die zentrale Invariante: die Judge-Loop muss zwischen dem Miner, der mint, und jedem Verifizierer, der nachprüft, **bit-identisch** bleiben. Der Generator findet jedes Segment über **Inhaltsanker**, stellt sicher, dass jeder Anker in seinem Suchfenster exakt einmal vorkommt, fährt Klon-Integritätsprobes und Hygiene-Scans und schreibt das Produkt erst danach (verify-then-write: ein ausgelöster Assert hinterlässt nie eine kaputte Miner-Quelle im Baum). Drift der Judge-Loop bricht den Generator laut, statt still zu verändern, was der Miner berechnet.

Ein Regressionstest pinnt das mechanisch fest: [`tests/gen_freshness.rs`](crates/vidi-mine/tests/gen_freshness.rs) lässt den Generator in ein Scratch-Verzeichnis laufen und vergleicht die Ausgabe byte-weise mit dem eingecheckten Artefakt — ein veraltetes Artefakt färbt die Testsuite rot, statt unbemerkt im Git mitzufahren.

Neu generieren und bauen:

```sh
python tools/gen_mine_8b_net.py && cargo build --release
# CUDA performance backend (optional; needs nvcc + a matching host toolchain):
cargo build --release --features cuda
```

Workspace-übergreifende Pfadabhängigkeiten (innerhalb dieses Monorepos gültig): `tnet-core` (`vidi-node`), `pow2-pcg64` + `vidi-kernels-ref` + optional `kernels-cuda` (`vidi-kernels`), `vidi-sdk` (Dev-Dependency: das Byte-Gleichheits-Konformitäts-Face für den eigenständigen Forward-Tx-Builder). Die eingefrorene Basis wird zur Generierungszeit aus `vidi-kernels` gelesen. Bei einem eigenständigen Klon liegen die Geschwister-Checkouts neben diesem Repository, unter den Pfaden, die das Manifest referenziert: `vidi-kernels`, `vidi-node` und `vidi-sdk` (für die Testsuite). Die TLS-Face des Node-RPC ist ein Include auf Dateiebene, kein Crate: der Miner bindet `transport_tls.rs` direkt aus dem `vidi-node`-Checkout per path-include ein, derselbe Geschwister-Checkout deckt sie also ab.

## Schnellstart

1. Weight-Pack und Fixtures mit [`vidi-models`](https://github.com/vidichain/vidi-models/) holen und verifizieren (`fetch`, dann `verify`; beide prüfen SHA256SUMS). Das Pack kommt als Release-Artefakt — nie in Git.
2. Generieren, dann bauen (siehe oben).
3. Einen Knoten starten und seine `--rpc`-Adresse notieren. Der Default des Knotens ist `127.0.0.1:9211`, während dieser Miner auf `127.0.0.1:9111` defaulted — setzen Sie `TN_NODE_RPC` explizit; die beiden Defaults stimmen nicht überein.
4. `TN_PACK_DIR` und `TN_U4DIR` exportieren, dann `./target/release/mine_8b_net` ausführen.
5. Der erste Lauf liest das ganze Pack und ist I/O-gebunden, bevor er GPU-gebunden ist — halten Sie das Pack auf einer SSD oder wärmen Sie den Page Cache vor.

Beenden Sie gracefully, indem Sie die `TN_STOP_FILE`-Sentinel-Datei anlegen — der Miner prüft sie am Loop-Anfang und an jeder Queued-Job-Grenze (verify- und spotcheck-Drains proben erneut nach, sodass eine beschäftigte Queue eine Stopp-Anfrage nicht verstecken kann) — und lassen Sie die laufende Einheit fertig werden. Töten Sie einen GPU-Prozess niemals hart.

## Backends

| Backend | was |
|---|---|
| `wgsl` | der Referenzkern, jeder Hersteller, kein Toolkit nötig — **das ist der Default, wenn nichts gesetzt ist** |
| `cuda` | der NVIDIA-Performance-Kern; explizite Anforderung (eine Startup-KAT-Gate scheitert geschlossen — kein stiller Fallback zu wgsl) |
| `auto` | cuda versuchen, bei Misserfolg mit lautem WARN auf wgsl zurückfallen (die einzige Schreibweise, der ein Fallback erlaubt ist) |

Gesetzt wird mit `--backend wgsl|cuda|auto` oder `TN_BACKEND` (gleiches Face). Ein explizites `cuda` zerstört beim Start den gesamten WGSL-Buffer-Stapel (~9 GB Buffer, die der CUDA-Pfad nie anfasst), sodass die beiden nie die Karte teilen; `auto` hält den WGSL-Stapel als Fallback am Leben, sodass er auf einer knappen Karte beide laufen lässt und die Probe einen OOM als typisierten wgsl-Fallback zutage fördert.

VRAM-Laufzeit-Knöpfe (vom gelinkten `kernels-cuda` gelesen, alle standardmäßig aus, `=0`/`=false` deaktiviert): `VRAM_LAYER_STREAM=1` streamt Gewichte Schicht für Schicht durch gepinnte Host-Staging-Bereiche — das Rezept für 8-GB-Karten (gemessener Working Set ≈2.9 GiB; mit `VRAM_LAYER_HOST=pread` mint eine 4-GB-Karte bei ≈2.5 GiB pro Miner). `VRAM_LOGITS_I32=1` halbiert den Logits-Workspace. CUDA braucht eine NVIDIA-GPU der Turing-Klasse oder neuer. Das WGSL-Face hat kein Streaming — es ist der Referenzpfad ab 12 GB.

## Solo-Mining versus Mining in einen Pool

Solo: `TN_POOL_ADDR` absetzen, und jeder gefundene Block zahlt direkt in die Miner-Wallet — der Loop ist byte-identisch mit dem Verhalten vor dem Pool.

Pool: `TN_POOL_ADDR` setzen (ein `host:port`), und der Miner behandelt Shares, Treffer-Relay, Stichproben-Antworten und Settlement-Forwarding. Der Mechanismus:

- jede Einheit, die das Share-Target des Pools überschreitet, wird als **Share** gemeldet (pro-rata-Gutschrift auf die 70-%-Miner-Coinbase der Runde);
- ein Block-**Treffer** wird über den Pool relaid, was eine Settlement-**Verpflichtung** eröffnet — der Miner forwardet dann die Coinbase dieser Runde mit je einer Funding-Zahlung nach der anderen in die Pool-Wallet und meldet es;
- die Verpflichtung übersteht einen Verbindungs-Aussetzer: Beim Reconnect meldet der Miner laufende Zahlungen mit ihren ursprünglichen tx ids erneut, und die Antworten des Pools sind idempotent (schon finanziert / schon bezahlt / unbekannte Runde — alles harmlos);
- fünf echte Forwarding-Fehler hintereinander kippen den Forwarder in einen Zustand manueller Intervention — er hält an, statt weitere Fehlschläge anzuhäufen.

Mit `TN_POOL_WALLET` trägt das hello ein signiertes Forwarding-Versprechen; lehnt der Pool es ab, versucht der Miner es ohne erneut und bleibt — laut kundgetan — auf Solo-Abrechnung.

## Andere verifizieren (der Verify-RPC)

Der Miner lauscht auf `TN_MINER_RPC` (Default `127.0.0.1:9121`) und beantwortet `{"verify":{seed,nonce,height,miner}}`-Anfragen mit einem **signierten** Neuberechnungs-Urteil (der ML-DSA-87-Schlüssel signiert die Antwort über drei unabhängige Domänen hinweg: das Urteil selbst, eine Claim über das laufende Pack und eine Wieder-Ausführungs-Quittung, die die gesamte Eingabe trägt, damit ein Dritter nachlaufend vergleichen kann). Missgestaltete Anfragen erhalten eine typisierte Ablehnung — sie töten den Miner nie. Die Job-Queue ist begrenzt (16; darüber hinaus: eine busy-Antwort), Verbindungen sind gedeckelt, Zeilen sind auf 1 MiB gedeckelt.

## Referenz zum Betrieb

| env | Bedeutung |
|---|---|
| `TN_PACK_DIR` | Verzeichnis des int8-Weight-Packs (Release-Artefakt, nicht in Git) |
| `TN_U4DIR` | Verzeichnis der Mining-Fixtures (Release-Artefakt, nicht in Git) |
| `TN_NODE_RPC` | RPC-Endpunkt des Knotens (Default `127.0.0.1:9111`; der eigene `--rpc`-Default des Knotens ist `9211`, also explizit setzen) |
| `TN_MINER_RPC` | lokale Listen-Adresse des Verify-RPC (Default `127.0.0.1:9121`) |
| `TN_MINER_ID` | Miner-Label (defaultet auf den Hostnamen) |
| `TN_KEY` | Schlüsseldatei des Miners (4896-Byte-ML-DSA-87-Secret; automatisch erzeugt; niemals committen — `*.key` ist git-ignored) |
| `TN_STOP_FILE` | Sentinel-Datei für graceful-stop (Loop-Anfang + jede Queued-Job-Grenze) |
| `TN_POOL_ADDR` | Pool-Endpunkt `host:port` — unset = Solo |
| `TN_POOL_WALLET` | Pool-Wallet, in die Ihre abgerechneten Coinbases automatisch forwarded werden (signiertes Versprechen reitet auf dem hello) |
| `TN_NODE_TLS` | `1`/`true` wählt den Knoten über seinen eigenen TLS-Transport an; unset = Klartext; jeder andere Wert beendet mit Exit 2 |
| `TN_NODE_PIN` | kommagetrennte Zertifikats-Fingerprints (SHA256, hex), die jenes TLS-Face verlangt; leer = die Netzwerk-Identitäts-Policy des Transports |
| `TN_VERIFY_HEARTBEAT` | streamt `{"vrb"}`-Fortschrittsframes während der Verify-Neuberechnung — **standardmäßig aktiviert**; der Knoten bewaffnet sein Quiet-Fenster bei jedem Frame neu (andernfalls verliert eine langsame GPU ihre Stimme im 90-Sekunden-Stillefenster). Setzen Sie `0`/`false` nur für einen Knoten vor der Zeilenschleife, der keine Fortschrittszeilen überspringen kann |
| `M8NET_ALIVE_SECS` | Intervall des Liveness-Heartbeats (Default `300`): `M8NET alive tip=<h> hits=<n>` druckt am Loop-Anfang **und innerhalb der verify-/spotcheck-Drains**, sodass die log-mtime Liveness spiegelt, selbst während der Knoten down ist oder ein Treffer unterwegs ist |
| `TN_BACKEND` | `wgsl` (Default) / `cuda` / `auto` — siehe Backends oben |
| `TN_SEAL_TRIGGER` | alle N gewonnenen Blöcke einen Seal bauen (Default `16`, Untergrenze `1`) |
| `TN_SEAL_REBUILD` | `0` deaktiviert den chain-authoritativen Fixture-Rebuild beim Start |
| `TN_HIT_SUBMIT_ATTEMPTS` | Retry-Budget der Treffer-Einreichung pro Treffer, 1..=5 (Default `3`; Backoff 2/4/8s) |
| `TN_HIT_REPLY_QUIET_S` | Sekunden, die eine Treffer-Antwort still bleiben darf, bevor der Versuch als tot zählt (Default `12`, geklemmt auf 1..=600) |

Flags: `--print-pk` druckt den öffentlichen Miner-Schlüssel + Adresse und beendet; `--backend wgsl|cuda|auto` (gleiches Face wie `TN_BACKEND`). Interne Debug-Türen `TN_B2C_TRACE` / `TN_B2C_DUMP_L1` und die Kernel-seitigen Trace-Knöpfe `VRAM_*` / `P1_*` / `P2_*` existieren im Binary, sind aber Troubleshooting-Faces, keine Operator-Knöpfe.

Exit-Codes: `0` sauber; `1` typisierte lokale Ablehnung; `2` schlechtes Argument oder TLS-Konfiguration (in Millisekunden geurteilt, vor jeder GPU-Init); `3` CUDA-KAT/Ladefehler (explizites cuda fällt nie zurück); `4` Schlüssel-/ACL-Problem; `5`–`7` Encode-/Wire-Face-/Seal-Build-Fehler — alle laut, alle vor oder zwischen den Runden.

## Glossar

| Begriff | Bedeutung |
|---|---|
| Einheit | ein Mining-Versuch: eine vollständige, ehrliche int8-Inferenz über einen aus der Nonce abgeleiteten Prompt |
| Prompt | die Eingabe, die die Einheit verarbeitet, deterministisch abgeleitet aus prev hash + miner id + nonce + height (PCG64) |
| Treffer | eine Einheit, deren Output-Digest die Netzwerk-Schwierigkeit überschreitet (genügend führende Null-Bits) |
| Schwierigkeit | die Zahl der führenden Null-Bits, die der Digest eines Treffers zeigen muss; von der Chain gesetzt und über die Zeit neu justiert |
| Share | eine Einheit, die das (niedrigere) Share-Target des Pools überschreitet — Nachweis der in die Pool-Runde eingebrachten Arbeit |
| Template | das Blockskelett, das der Knoten dem Miner reicht; eine gewinnende Einheit wird hineingebaut |
| Coinbase | der New-Coin-Output des Blocks: 70 % Miner / 30 % Staker / 0 % Entwickler, für immer |
| Seal | die Speicherstruktur, die ein Miner alle `TN_SEAL_TRIGGER` gewonnenen Blöcke baut und die der Knoten prüft |
| Escrow | Coins, die ein versiegelter Block zurückhält, bis ein späterer Seal beweist, dass das Mining-Gedächtnis ehrlich ist |
| Submit-Confirm | der Knoten nimmt einen Treffer erst an, nachdem er den Forward-Pass bit-exakt neu berechnet hat |
| Verify-RPC | der kleine Server des Miners (`TN_MINER_RPC`), der Neuberechnungs-Anfragen mit signierten Urteilen beantwortet |
| Stichprobe | eine leichte Probe, die bestätigt, dass ein Miner wirklich die Berechnung ausführt, die er behauptet |
| Forwarder | die Komponente, die einen Pool-Treffer abrechnet, indem sie die Coinbase der Runde in die Pool-Wallet zahlt |
| Judge-Loop | der eingefrorene Berechnungskern (in `vidi-kernels`), der definiert, was jeder Miner und Verifizierer berechnet |
| Weight-Pack | die int8-Modellgewichte — ein Release-Artefakt über `vidi-models`, hash-verankert, nie in Git |
| Fixtures | die Mining-Eingaben pro Blockhöhe, die die Chain ableitet (`TN_U4DIR`) |
| KAT | Known-Answer-Test: feste Vektoren, die Backends beim Start reproduzieren müssen oder die Ausführung verweigern |
| Fail-closed | verweigern statt raten: unmögliche Eingabe stoppt die Operation laut, statt sich etwas zu improvisieren |

## Lesepfad (wenn Sie den Code lernen wollen)

1. Dieses README — die Form des Systems.
2. [`vidi-kernels/`](https://github.com/vidichain/vidi-kernels/) — die Judge-Loop (`mine_8b.rs`): die Berechnung, die jeder Miner und Verifizierer bit-exakt reproduzieren muss.
3. [`tools/gen_mine_8b_net.py`](tools/gen_mine_8b_net.py) — wie das Artefakt zusammengesetzt wird (zuerst die Header-Kommentare lesen).
4. [`tools/mine_8b_net_tail.rs`](tools/mine_8b_net_tail.rs) — der Netzwerk-Loop: Node-RPC, Pool-Client, Treffer-Einreichung, Verify-Server, Forwarding.
5. [`crates/vidi-mine/tests/`](crates/vidi-mine/tests/) — die Pins, die das Artefakt ehrlich halten (Frische + Argument-Faces).
6. Geschwister: [`vidi-node/`](https://github.com/vidichain/vidi-node/) (Chain-Regeln), [`vidi-models/`](https://github.com/vidichain/vidi-models/) (Gewichte), [`vidi-pool/`](https://github.com/vidichain/vidi-pool/) (Pool-Mining), [`vidi-scan/`](https://github.com/vidichain/vidi-scan/) (die Chain beobachten), [`vidi-wallet/`](https://github.com/vidichain/vidi-wallet/) (Schlüssel und Zahlungen).

## Was der Miner verweigert (Fail-closed-Faces)

- Unmögliche Template-Schwierigkeit (Bits außerhalb von `[1, BITS_MAX]`) — die Runde verweigern, statt eine unmintbare Chain zu minten.
- Ein Seal, das der Knoten verweigert: den vorderen Kandidaten binär halbieren (ein veralteter Eintrag kostet ein paar Runden, nicht das Escrow der Charge) — und nur eine Ablehnung **aus dem Knoten** löst das aus; lokale Parse-Fehler überspringen die Runde, statt das Seal-Gedächtnis anzufassen.
- Missgestalteter Hex auf jedem Netzwerk-Face (Tip-Hash, Template-prev, verify-/spotcheck-Felder): typisierte Ablehnung an jenen Peer oder ein lauter Runden-Skip — nie ein Prozess-Exit, nie eine Panic auf fremden Daten.
- Beschädigte Mined-Log-Zeilen: beim Laden laut übersprungen (ein ehrliches Zu-gerade-Zählen kostet Escrow; ein Zu-viel-Zählen kostet alles — das Gedächtnis fällt auf die sichere Seite).
- Ein Template, dessen Seals/Vouches sich nicht byte-weise neu encodieren lassen: typisierter Runden-Skip (Encoder-Schiefe ist ein Versionsproblem, kein Crash).

## Release-Pakete

`tools/make_release_packages.ps1` (Windows) und `tools/make_release_packages.sh` (Linux) erzeugen jeweils einen Installer aus einem CUDA-aktivierten Release-Build:

- `vidi-mine-<version>-x64.msi` — Windows-Installer-Datenbank (x64), installiert über einen Standard-Assistenten nach `Program Files\vidi-mine`.
- `vidi-mine_<version>-1_amd64.deb` — Debian-Paket (amd64), installiert `/usr/bin/mine_8b_net` plus Doku unter `/usr/share/doc/vidi-mine/`.

Jeder Installer liefert eine `BUILD-INFO.txt` (git commit, Toolchain-Versionen, Backend-Matrix) mit, sodass jeder Download bis zu dem exakten Baum zurückverfolgt werden kann, der ihn gebaut hat. Die Modellgewichte sind **nicht** Teil irgendeines Installers — sie werden separat versioniert und hash-verankert über [`vidi-models`](https://github.com/vidichain/vidi-models/) (`fetch`, dann `verify`), bevor der Miner startet. Die CUDA-Kernel decken sm_86 / sm_89 / sm_120 ab (RTX 30 / 40 / 50 Serie); alles andere scheitert geschlossen beim Start, statt zu raten, und das WGSL-Referenz-Backend bleibt der portable Fallback.

## Lizenz

Apache-2.0 — siehe [`LICENSE`](LICENSE) und die Drittanbieter-[`NOTICE`](NOTICE).

**Wenn Sie diesen Code verwenden**, gestattet Ihnen Apache-2.0, ihn zu verwenden, zu ändern und weiterzuverteilen — auch in Closed-Source- und kommerziellen Produkten — ohne Ihre eigenen Änderungen zu veröffentlichen. Dafür halten Sie die Zuschreibung sichtbar: liefern Sie [`LICENSE`](LICENSE) und [`NOTICE`](NOTICE) mit dem Code aus, halten Sie die Copyright-/SPDX-Hinweise in den handgeschriebenen Quelldateien bei (die beiden generator-frozen Eingaben sind durch das beiliegende [`LICENSE`](LICENSE) abgedeckt), und markieren Sie Dateien, die Sie geändert haben. Sie müssen VIDI weder in Ihrer Produkt-UI noch im Marketing nennen; die Pflicht hängt am verteilten Code. Sie dürfen den Namen oder das Logo von VIDI nicht so verwenden, als wäre Ihr Produkt offiziell.

---

> Anmerkung zur Übersetzung: Diese Übersetzung ist mit dem englischen README vom 2026-12-13 synchron gehalten ([English](README.md)). Der englische Text ist kanonisch; Übersetzungen folgen ihm.
