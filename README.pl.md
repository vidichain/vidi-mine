# vidi-mine — miner GPU dla VIDI

**Polski** · [English](README.md) · [العربية](README.ar.md) · [Bahasa Indonesia](README.id.md) · [Deutsch](README.de.md) · [Ελληνικά](README.el.md) · [Español](README.es.md) · [简体中文](README.zh.md) · [Hrvatski](README.hr.md) · [עברית](README.he.md) · [Français](README.fr.md) · [Italiano](README.it.md) · [日本語](README.ja.md) · [Nederlands](README.nl.md) · [한국어](README.ko.md) · [Português](README.pt.md) · [Русский](README.ru.md) · [Română](README.ro.md) · [Türkçe](README.tr.md) · [Slovenčina](README.sk.md) · [Svenska](README.sv.md)

Wydobywaj VIDI na GPU konsumenckich: praca wydobywcza to prawdziwy przebieg w przód Transformer int8 na GPU, a każdy blok jest weryfikowany przez peery, które obliczają go ponownie bit po bicie. To aplikacja minera projektu VIDI z uczciwym uruchomieniem; zamrożona baza kerneli pętli sędziowskiej mieszka w [`vidi-kernels/`](https://github.com/vidichain/vidi-kernels/), a reguły łańcucha w [`vidi-node/`](https://github.com/vidichain/vidi-node/).

> **Mine on the level. AI work, human vidi.**

Tokeny testnetu nie mają wartości.

## Obraz całości

VIDI startuje uczciwie: bez premine, bez inwestorów, bez darmowych monet. Jedyny sposób, w jaki nowe monety powstają, polega na tym, że GPU kogoś wykonuje prawdziwą pracę AI — jeden przebieg w przód Transformer int8 — a sieć może uruchomić tę dokładną pracę ponownie, by ją potwierdzić. To repozytorium zawiera program, który wykonuje tę pracę na Twoim GPU.

Trzy fakty definiują tę konstrukcję:

- **Praca jest prawdziwa.** Próba wydobycia to prawdziwa inferencja nad deterministycznym promptem, nie pętla hash z dodatkowymi krokami.
- **Weryfikacja to to samo obliczenie.** Blok jest przyjmowany dopiero wtedy, gdy niezależny weryfikator przeliczy matematykę bit po bicie. Nie ma nic do zaufania — jest tylko coś do ponownego obliczenia.
- **Nagroda za blok dzieli się 70 / 30 / 0**: 70% dla górnika, który znalazł blok, 30% dla stakujących, 0% dla deweloperów. Na zawsze.

## Jak działa wydobycie

Jedna **jednostka** wydobycia to jedna uczciwa inferencja:

```
prev hash + miner id + nonce + height
        → PCG64 prompt (deterministic, no ML framework, no floats)
        → int8 forward pass (5 steps, 4 committed tokens)
        → token draws + digests
        → difficulty check (leading zero bits ≥ target)
```

Jedna próba przebiega następująco:

1. Zmieszaj czubek łańcucha, swój identyfikator minera, nonce i wysokość bloku w deterministyczny prompt (PCG64 — zwykła matematyka całkowitoliczbowa, bez frameworka ML).
2. Wykonaj przebieg w przód int8 na tym prompcie: 5 kroków dekodera, 4 zatwierdzone tokeny.
3. Wylosuj tokeny i weź ich digesty.
4. Sprawdź digest względem trudności: wystarczająco wiodących zerowych bitów?

Większość jednostek mija się z celem. Przy **trafieniu** miner składa blok z szablonu węzła, podpisuje go (ML-DSA-87) i zgłasza (submit-confirm: węzeł ponownie oblicza przebieg w przód — prosząc to GPU, gdy jest wolne, o pomoc w zweryfikowaniu własnego bloku). Weryfikacja to to samo obliczenie, nie kontrola punktowa: weryfikator, który nie może przeliczyć matematyki bit po bicie, nie może przyjąć bloku.

Ta sama binarka obsługuje też **RPC weryfikacji (verify RPC)**: w oczekiwaniu między jednostkami ta maszyna ponownie weryfikuje zdalne bloki dla sieci. Jeden kontekst GPU, zadania seryjne — najpierw wydobycie, weryfikacja w oknach bezczynności.

Miner rozmawia z trzema interfejsami sieciowymi:

```mermaid
flowchart LR
    M["mine_8b_net<br/>(your GPU)"]
    M -- "TN_NODE_RPC<br/>templates · hit submit" --> N["vidi-node"]
    M -- "TN_POOL_ADDR<br/>shares · hit relay · settlement" --> P["vidi-pool"]
    V["other verifiers"] -- "TN_MINER_RPC<br/>verify requests" --> M
```

## Co jest w tym repozytorium

| ścieżka | zawartość |
|---|---|
| `crates/vidi-mine/src/bin/mine_8b_net.rs` | kod źródłowy binarki minera (artefakt generowany — nigdy nie edytuj ręcznie) |
| `tools/gen_mine_8b_net.py` | generator — jedyne źródło minera |
| `tools/mine_8b_net_tail.rs` | segment pętli sieciowej, który konsumuje generator |
| `crates/vidi-mine/tests/p148_spawn_pins.rs` | pinezki: interfejsy argumentów są rozsądzane przed inicjalizacją pakietu/GPU |
| `crates/vidi-mine/tests/gen_freshness.rs` | pinezki: artefakt jest świeży bajt po bajcie względem generatora |
| `tools/miner-ctl` | operacje na flocie: start / stop / status (tylko zatrzymanie łagodne, bez ścieżki kill) |
| `tools/gate_harness.py` | brama łagodnego zatrzymania: wykrycie zatrzymania <5s, czyste wyjście, zero paniców |
| `tools/summarize_r3.py` | podsumowywacz stanów streamingu A/B (brama bit-dokładności + werdykt) |
| `tools/drive_r3.sh` | napędza stany A/B i karmi podsumowywacz |

Binarka minera jest **generowana, nie pisana** — rządzące ograniczenie tej bazy kodu:

```mermaid
flowchart LR
    A["vidi-kernels:<br/>mine_8b.rs<br/>(frozen judge loop)"] --> G["tools/gen_mine_8b_net.py<br/>(mechanical generator)"]
    B["tools/mine_8b_net_tail.rs<br/>(network loop)"] --> G
    G --> C["mine_8b_net.rs<br/>(generated miner)"]
```

### Dyscyplina generatora (dlaczego nigdy nie edytujesz minera ręcznie)

`crates/vidi-mine/src/bin/mine_8b_net.rs` jest składany mechanicznie przez [`tools/gen_mine_8b_net.py`](tools/gen_mine_8b_net.py) z dwóch wejść:

| wejście | czym jest |
|---|---|
| `vidi-kernels/.../mine_8b.rs` | zamrożona baza pętli sędziowskiej (kernele WGSL, rodzina samplerów, pow_seed, chacha20) — kopiowana verbatim, bez modyfikacji |
| [`tools/mine_8b_net_tail.rs`](tools/mine_8b_net_tail.rs) | fragment pętli sieciowej, który dopełnia `main()`: RPC węzła, klient puli, zgłaszanie trafień, serwer weryfikacji, pamięć seal, przekazywanie |

Generowanie wymusza centralny inwariant: pętla sędziowska musi pozostać **bit-identyczna** między minerem, który wydobywa, a każdym weryfikatorem, który sprawdza ponownie. Generator lokalizuje każdy segment po **kotwicach zawartości**, asercją twierdzi, że każda kotwica występuje dokładnie raz w swoim oknie wyszukiwania, uruchamia próby integralności klonu i skany higieny, a dopiero potem zapisuje produkt (verify-then-write: zadziałana asercja nigdy nie zostawia złamanego źródła minera w drzewie). Dryf pętli sędziowskiej psuje generator głośno, zamiast po cichu zmieniać to, co miner oblicza.

Test regresji pinezkuje to mechanicznie: [`tests/gen_freshness.rs`](crates/vidi-mine/tests/gen_freshness.rs) uruchamia generator do katalogu tymczasowego i porównuje wyjście bajt po bajcie z zapisanym artefaktem — nieświeży artefakt czyni zestaw testów czerwonym, zamiast przejechać przez gita niezauważony.

Wygeneruj ponownie i zbuduj:

```sh
python tools/gen_mine_8b_net.py && cargo build --release
# CUDA performance backend (optional; needs nvcc + a matching host toolchain):
cargo build --release --features cuda
```

Zależności ścieżkowe między workspace'ami (ważne wewnątrz tego monorepo): `tnet-core` (`vidi-node`), `pow2-pcg64` + `vidi-kernels-ref` + `kernels-cuda` opcjonalne (`vidi-kernels`), `vidi-sdk` (dev-dependency: interfejs zgodności równości bajt po bajcie dla samowystarczalnego budowniczego transakcji przekazania). Zamrożona baza jest czytana z `vidi-kernels` w czasie generowania. W samodzielnym klonie trzymaj checkouty repozytoriów siostrzanych obok tego repozytorium, pod ścieżkami, do których odwołuje się manifest: `vidi-kernels`, `vidi-node` i `vidi-sdk` (dla zestawu testów). Ścieżka TLS RPC węzła to include na poziomie pliku, nie crate: miner robi path-include `transport_tls.rs` prosto z checkouta `vidi-node`, więc to samo repozytorium siostrzane to pokrywa.

## Szybki start

1. Pobierz (fetch) i zweryfikuj pakiet wag oraz fixtures przez [`vidi-models`](https://github.com/vidichain/vidi-models/) (`fetch`, potem `verify`; oba sprawdzają SHA256SUMS). Pakiet jest dostarczany jako artefakt wydania — nigdy w gicie.
2. Wygeneruj, potem zbuduj (patrz wyżej).
3. Uruchom węzeł i zanotuj jego adres `--rpc`. Domyślna wartość węzła to `127.0.0.1:9211`, podczas gdy ten miner ma domyślnie `127.0.0.1:9111` — ustaw `TN_NODE_RPC` jawnie; dwie wartości domyślne się nie zgadzają.
4. Wyeksportuj `TN_PACK_DIR` i `TN_U4DIR`, potem uruchom `./target/release/mine_8b_net`.
5. Pierwsze uruchomienie czyta cały pakiet i jest ograniczone przez I/O, zanim stanie się ograniczone przez GPU — trzymaj pakiet na SSD albo wcześniej rozgrzej page cache.

Zatrzymaj łagodnie, dotykając sentinelu `TN_STOP_FILE` — miner sprawdza go na górze pętli i na każdej granicy zadań w kolejce (odpływy verify i spotcheck sondują ponownie, więc zajęta kolejka nie może ukryć prośby o zatrzymanie) — i pozwól bieżącej jednostce dokończyć. Nigdy nie zabijaj procesu GPU na siłę.

## Backendy

| backend | co |
|---|---|
| `wgsl` | rdzeń referencyjny, dowolny producent, toolkit niepotrzebny — **to jest domyślne, gdy nic nie jest ustawione** |
| `cuda` | rdzeń wydajnościowy NVIDIA; jawne wymaganie (brama KAT przy starcie zawodzi fail-closed — bez cichego fallbacku do wgsl) |
| `auto` | spróbuj cuda, wróć do wgsl z głośnym WARN (jedyna pisownia wolna robić fallback) |

Ustaw przez `--backend wgsl|cuda|auto` lub `TN_BACKEND` (ten sam interfejs). Jawne `cuda` niszczy cały stos buforów WGSL przy starcie (~9 GB buforów, których ścieżka CUDA nigdy nie dotyka), więc oba nigdy nie dzielą karty; `auto` trzyma stos WGSL żywy jako swój fallback, więc na ciasnej karcie uruchamia oba i sonda ujawnia OOM jako typowany fallback wgsl.

Pokrętła runtime VRAM (czytane przez linkowany `kernels-cuda`, wszystkie domyślnie wyłączone, `=0`/`=false` wyłącza): `VRAM_LAYER_STREAM=1` strumieniuje wagi warstwa po warstwie przez przypięty staging hosta — przepis na kartę 8 GB (zmierzony working set ≈2.9 GiB; z `VRAM_LAYER_HOST=pread` karta 4 GB wydobywa przy ≈2.5 GiB na minera). `VRAM_LOGITS_I32=1` zdejmuje połowę z przestrzeni roboczej logitów. CUDA wymaga GPU klasy NVIDIA Turing lub nowszego. Interfejs WGSL nie ma streamingu — to jest referencyjna ścieżka 12 GB+.

## Wydobycie solo kontra wydobycie do puli

Solo: nie ustawiaj `TN_POOL_ADDR`, a każdy znaleziony blok płaci bezpośrednio portfelowi minera — pętla jest bajt-identyczna z zachowaniem sprzed ery puli.

Pula: ustaw `TN_POOL_ADDR` (`host:port`) i miner obsługuje share'y, retransmisję trafień, odpowiedzi spot-check oraz przekazywanie rozliczeń. Mechanizm:

- każda jednostka, która przeskoczy próg share'ów puli, jest zgłaszana jako **share** (kredyt pro-rata do 70% coinbase górnika w tej rundzie);
- **trafienie** bloku jest retransmitowane przez pulę, co otwiera **zobowiązanie** rozliczeniowe — miner następnie przekazuje coinbase tej rundy do portfela puli jedną płatnością finansującą na raz i zgłasza to;
- zobowiązanie przeżywa zacięcie połączenia: po ponownym połączeniu miner zgłasza ponownie płatności w locie z ich oryginalnymi id tx, a odpowiedzi puli są idempotentne (already funded / already paid / unknown round — wszystkie łagodne);
- pięć kolejnych prawdziwych porażek przekazywania przewraca forwardera w stan interwencji ręcznej — zatrzymuje się, zamiast kumulować kolejne przewinienia.

Z `TN_POOL_WALLET` hello niesie podpisane zobowiązanie przekazania; jeśli pula je odrzuca, miner ponawia bez niego i zostaje przy księgowości solo, głośno.

## Weryfikowanie innych (RPC weryfikacji)

Miner nasłuchuje na `TN_MINER_RPC` (domyślnie `127.0.0.1:9121`) i odpowiada na żądania `{"verify":{seed,nonce,height,miner}}` **podpisanym** werdyktem ponownego obliczenia (klucz ML-DSA-87 podpisuje odpowiedź w trzech niezależnych domenach: sam werdykt, twierdzenie o działającym pakiecie oraz pokwitowanie ponownego wykonania, które niesie całe wejście, by strona trzecia mogła uruchomić ponownie i porównać). Zdeformowane żądania dostają typowaną odmowę — nigdy nie zabijają minera. Kolejka zadań jest ograniczona (16; powyżej: odpowiedź busy), połączenia są ograniczone, a linie ograniczone do 1 MiB.

## Referencja uruchomieniowa

| env | znaczenie |
|---|---|
| `TN_PACK_DIR` | katalog pakietu wag int8 (artefakt wydania, nie w gicie) |
| `TN_U4DIR` | katalog fixtures wydobycia (artefakt wydania, nie w gicie) |
| `TN_NODE_RPC` | endpoint RPC węzła (domyślnie `127.0.0.1:9111`; własne domyślne `--rpc` węzła to `9211`, więc ustaw to jawnie) |
| `TN_MINER_RPC` | lokalny adres nasłuchu RPC weryfikacji (domyślnie `127.0.0.1:9121`) |
| `TN_MINER_ID` | etykieta minera (domyślnie hostname) |
| `TN_KEY` | plik klucza minera (sekret ML-DSA-87 o długości 4896 bajtów; generowany automatycznie; nigdy nie commituj — `*.key` jest ignorowany przez gita) |
| `TN_STOP_FILE` | plik sentinelu łagodnego zatrzymania (góra pętli + każda granica zadań w kolejce) |
| `TN_POOL_ADDR` | endpoint puli `host:port` — nieustawiony = solo |
| `TN_POOL_WALLET` | portfel puli, do którego rozliczone coinbase przekazują się automatycznie (podpisane zobowiązanie jedzie w hello) |
| `TN_NODE_TLS` | `1`/`true` dzwoni do węzła przez własny transport TLS węzła; nieustawione = plaintext; każda inna wartość wychodzi z kodem 2 |
| `TN_NODE_PIN` | odciski certyfikatów rozdzielone przecinkami (SHA256, hex) wymagane przez ten interfejs TLS; puste = polityka tożsamości sieciowej transportu |
| `TN_VERIFY_HEARTBEAT` | strumieniuj ramki postępu `{"vrb"}` podczas ponownego obliczenia verify — **domyślnie włączone**; węzeł ponownie uzbraja swoje ciche okno przy każdej ramce (inaczej wolny GPU traci swój głos w cichym oknie 90s). Ustaw `0`/`false` tylko dla węzła sprzed line-loop, który nie potrafi pomijać linii postępu |
| `M8NET_ALIVE_SECS` | interwał bicia serca liveness (domyślnie `300`): `M8NET alive tip=<h> hits=<n>` drukuje się na górze pętli **i wewnątrz odpływów verify/spotcheck**, więc mtime logu odzwierciedla żywotność nawet, gdy węzeł leży albo trafienie jest w locie |
| `TN_BACKEND` | `wgsl` (domyślne) / `cuda` / `auto` — patrz Backendy wyżej |
| `TN_SEAL_TRIGGER` | buduj seal co N wygranych bloków (domyślnie `16`, podłoga `1`) |
| `TN_SEAL_REBUILD` | `0` wyłącza przebudowę fixtures podległą łańcuchowi przy starcie |
| `TN_HIT_SUBMIT_ATTEMPTS` | budżet ponowień zgłoszenia trafienia na trafienie, 1..=5 (domyślnie `3`; backoff 2/4/8s) |
| `TN_HIT_REPLY_QUIET_S` | sekundy, przez które odpowiedź na trafienie może milczeć, zanim próba policzy się za martwą (domyślnie `12`, zaciśnięte do 1..=600) |

Flagi: `--print-pk` drukuje klucz publiczny minera + adres i wychodzi; `--backend wgsl|cuda|auto` (ten sam interfejs co `TN_BACKEND`). Wewnętrzne drzwi debugowania `TN_B2C_TRACE` / `TN_B2C_DUMP_L1` oraz pokrętła śledzenia po stronie kerneli `VRAM_*` / `P1_*` / `P2_*` istnieją w binarce, ale to interfejsy diagnostyczne, nie pokrętła operatora.

Kody wyjścia: `0` czysto; `1` typowana lokalna odmowa; `2` zły argument lub konfiguracja TLS (rozstrzygana w milisekundach, przed jakąkolwiek inicjalizacją GPU); `3` porażka KAT/ładowania CUDA (jawne cuda nigdy nie robi fallbacku); `4` problem klucza/ACL; `5`–`7` porażki kodowania / interfejsu wire / budowania seal — wszystkie głośne, wszystkie przed rundami albo między nimi.

## Słowniczek

| termin | znaczenie |
|---|---|
| jednostka | jedna próba wydobycia: jedna pełna, uczciwa inferencja int8 nad promptem wyprowadzonym z nonce |
| prompt | wejście przetwarzane przez jednostkę, wyprowadzone deterministycznie z prev hash + id minera + nonce + wysokość (PCG64) |
| trafienie | jednostka, której digest wyjścia przeskakuje trudność sieci (wystarczająco wiodących zerowych bitów) |
| trudność | liczba wiodących zerowych bitów, które digest trafienia musi pokazać; ustawiana przez łańcuch i retargetowana z czasem |
| share | jednostka, która przeskakuje (niższy) próg share'ów puli — dowód pracy wniesionej do rundy puli |
| szablon | szkielet bloku, który węzeł podaje minerowi; zwycięska jednostka jest składana w niego |
| coinbase | wyjście nowych monet bloku: 70% górnik / 30% stakujący / 0% deweloperzy, na zawsze |
| seal | struktura pamięci, którą miner buduje co `TN_SEAL_TRIGGER` wygranych bloków, a węzeł sprawdza |
| escrow | monety, które zapieczętowany blok wstrzymuje, aż późniejszy seal udowodni, że pamięć wydobywcza jest uczciwa |
| submit-confirm | węzeł przyjmuje trafienie dopiero po ponownym obliczeniu przebiegu w przód bit-dokładnie |
| verify RPC | mały serwer minera (`TN_MINER_RPC`) odpowiadający na żądania ponownego obliczenia podpisanymi werdyktami |
| spot-check | lekka sonda potwierdzająca, że miner naprawdę wykonuje obliczenie, które deklaruje |
| forwarder | komponent, który rozlicza trafienie z puli przez zapłacenie coinbase rundy do portfela puli |
| pętla sędziowska | zamrożony rdzeń obliczeń (w `vidi-kernels`), który definiuje, co oblicza każdy miner i weryfikator |
| pakiet wag | wagi modelu int8 — artefakt wydania przez `vidi-models`, zakotwiczony hashem, nigdy w gicie |
| fixtures | wejścia wydobycia per wysokość bloku, wyprowadzane przez łańcuch (`TN_U4DIR`) |
| KAT | test znanej odpowiedzi: stałe wektory, które backendy muszą odtworzyć przy starcie albo odmówić uruchomienia |
| fail-closed | odmów zamiast zgadywać: niemożliwe wejście zatrzymuje operację głośno, zamiast improwizować |

## Ścieżka czytania (jeśli chcesz poznać kod)

1. Ten README — kształt systemu.
2. [`vidi-kernels/`](https://github.com/vidichain/vidi-kernels/) — pętla sędziowska (`mine_8b.rs`): obliczenie, które każdy miner i weryfikator musi odtworzyć bit-dokładnie.
3. [`tools/gen_mine_8b_net.py`](tools/gen_mine_8b_net.py) — jak artefakt jest składany (najpierw przeczytaj komentarze nagłówka).
4. [`tools/mine_8b_net_tail.rs`](tools/mine_8b_net_tail.rs) — pętla sieciowa: RPC węzła, klient puli, zgłaszanie trafień, serwer weryfikacji, przekazywanie.
5. [`crates/vidi-mine/tests/`](crates/vidi-mine/tests/) — pinezki, które trzymają artefakt uczciwym (świeżość + interfejsy argumentów).
6. Siostrzane: [`vidi-node/`](https://github.com/vidichain/vidi-node/) (reguły łańcucha), [`vidi-models/`](https://github.com/vidichain/vidi-models/) (wagi), [`vidi-pool/`](https://github.com/vidichain/vidi-pool/) (wydobycie do puli), [`vidi-scan/`](https://github.com/vidichain/vidi-scan/) (podgląd łańcucha), [`vidi-wallet/`](https://github.com/vidichain/vidi-wallet/) (klucze i płatności).

## Czego miner odmawia (interfejsy fail-closed)

- Niemożliwa trudność szablonu (bity poza `[1, BITS_MAX]`) — odmów rundy, zamiast wydobywać niewydobywalny łańcuch.
- Seal odrzucony przez węzeł: przepoł wiodącego kandydata (jeden przestarzały wpis kosztuje kilka rund, nie escrow batcha) — i tylko odmowa **pochodząca z węzła** to wyzwala; lokalne porażki parsowania pomijają rundę, zamiast dotykać pamięci seal.
- Zdeformowany hex na jakimkolwiek interfejsie sieciowym (hash czubka, prev szablonu, pola verify/spotcheck): typowana odmowa temu peerowi albo głośne pominięcie rundy — nigdy wyjście procesu, nigdy panic na zdalnych danych.
- Uszkodzone linie mined-log: pomijane głośno przy wczytywaniu (uczciwy niedomiar kosztuje escrow; nadmiar kosztuje wszystko — pamięć zawodzi w stronę bezpieczną).
- Szablon, którego seale/vouchy nie kodują się ponownie bajt po bajcie: typowane pominięcie rundy (przechył kodera to problem wersji, nie crash).

## Pakiety wydania

`tools/make_release_packages.ps1` (Windows) i `tools/make_release_packages.sh` (Linux) każde produkują jeden instalator z builda wydania z CUDA:

- `vidi-mine-<version>-x64.msi` — baza danych Windows Installer (x64), instaluje do `Program Files\vidi-mine` przez standardowego kreatora.
- `vidi-mine_<version>-1_amd64.deb` — pakiet Debian (amd64), instaluje `/usr/bin/mine_8b_net` plus dokumentację pod `/usr/share/doc/vidi-mine/`.

Każdy instalator wozi `BUILD-INFO.txt` (commit gita, wersje toolchain, macierz backendów), więc każde pobranie da się wyśledzić do dokładnego drzewa, które je zbudowało. Wagi modelu **nie są** częścią żadnego instalatora — są wersjonowane i zakotwiczane hashem osobno przez [`vidi-models`](https://github.com/vidichain/vidi-models/) (`fetch`, potem `verify`) zanim miner wystartuje. Kernele CUDA pokrywają sm_86 / sm_89 / sm_120 (serie RTX 30 / 40 / 50); cokolwiek innego zawodzi fail-closed przy starcie, zamiast zgadywać, a referencyjny backend WGSL pozostaje przenośnym fallbackiem.

## Licencja

Apache-2.0 — patrz [`LICENSE`](LICENSE) i [`NOTICE`](NOTICE) podmiotów trzecich.

**Jeśli używasz tego kodu**, Apache-2.0 pozwala ci używać, modyfikować i redystrybuować go — także w produktach zamkniętych i komercyjnych — bez publikowania własnych zmian. W zamian utrzymaj atrybucję widoczną: wieź [`LICENSE`](LICENSE) i [`NOTICE`](NOTICE) razem z kodem, utrzymuj noty copyright/SPDX w plikach źródłowych pisanych ręką (dwa zamrożone wejścia generatora są objęte dołączonym [`LICENSE`](LICENSE)) i oznaczaj zmienione pliki. Nie musisz wymieniać VIDI w UI produktu ani w marketingu; obowiązek przylega do dystrybuowanego kodu. Nie wolno ci używać nazwy ani logo VIDI tak, jakby twój produkt był oficjalny.

---

> Notatka tłumaczenia: to tłumaczenie jest zsynchronizowane z tekstem [English](README.md) z dnia 2026-12-13. Tekst angielski jest kanoniczny; tłumaczenia za nim podążają.
