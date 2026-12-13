# vidi-mine — VIDI için GPU madencisi

**Türkçe** · [English](README.md) · [العربية](README.ar.md) · [Bahasa Indonesia](README.id.md) · [Deutsch](README.de.md) · [Ελληνικά](README.el.md) · [Español](README.es.md) · [简体中文](README.zh.md) · [Hrvatski](README.hr.md) · [עברית](README.he.md) · [Français](README.fr.md) · [Italiano](README.it.md) · [日本語](README.ja.md) · [Nederlands](README.nl.md) · [한국어](README.ko.md) · [Polski](README.pl.md) · [Português](README.pt.md) · [Русский](README.ru.md) · [Română](README.ro.md) · [Slovenčina](README.sk.md) · [Svenska](README.sv.md)

VIDI'yi tüketici GPU'larında madenleştirin: madencilik işi, GPU üzerinde gerçek bir int8 Transformer ileri geçişidir ve her blok, akranların onu bit düzeyinde birebir yeniden hesaplamasıyla doğrulanır. Bu, VIDI'nin adil lansman projesinin madenci uygulamasıdır; hakem döngüsü kernel tabanı [`vidi-kernels/`](https://github.com/vidichain/vidi-kernels/) içinde, zincir kuralları ise [`vidi-node/`](https://github.com/vidichain/vidi-node/) içinde yaşar.

> **Mine on the level. AI work, human vidi.**

Testnet tokenları değersizdir.

## Büyük resim

VIDI adil başlar: ön kazım yok, yatırımcı yok, bedava coin yok. Yeni coinlerin var oluşunun tek yolu, birinin GPU'sunun gerçek bir AI işi parçası yapması — tek bir int8 Transformer ileri geçişi — ve ağın, onu teyit etmek için o tam işi yeniden koşturabilmesidir. Bu depo, o işi sizin GPU'nuzda yapan programı içerir.

Tasarımı üç gerçek tanımlar:

- **İş gerçektir.** Bir madencilik denemesi, deterministik bir prompt üzerine gerçek bir çıkarımdır; ekstra adımlı bir hash döngüsü değil.
- **Doğrulama, aynı hesaptır.** Bir blok, bağımsız bir doğrulayıcı matematiği bit düzeyinde birebir yeniden yaptıktan sonra kabul edilir. Güvenilecek bir şey yoktur — yalnızca yeniden hesaplanacak bir şey vardır.
- **Blok ödülü 70 / 30 / 0 ayrılır**: %70 bloğu bulan madenciye, %30 stake yapanlara, %0 geliştiricilere. Sonsuza dek.

## Madencilik nasıl çalışır

Bir madencilik **birimi**, tek bir dürüst çıkarımdır:

```
prev hash + miner id + nonce + height
        → PCG64 prompt (deterministic, no ML framework, no floats)
        → int8 forward pass (5 steps, 4 committed tokens)
        → token draws + digests
        → difficulty check (leading zero bits ≥ target)
```

Bir deneme şöyle ilerler:

1. Zincir ucu, madenci kimliğiniz, bir nonce ve blok yüksekliğini deterministik bir prompta harmanlayın (PCG64 — düz tamsayı matematiği, ML çerçevesi yok).
2. O prompt üzerinde int8 ileri geçişini koşturun: 5 kod çözücü adımı, 4 taahhüt edilmiş token.
3. Tokenları çekin ve digest'lerini alın.
4. Digest'i zorlukla karşılaştırın: yeterli sıfır başında biti var mı?

Çoğu birim ıskalar. Bir **isabette (hit)**, madenci bloğu düğümün şablonundan kurar, imzalar (ML-DSA-87) ve sunar (submit-confirm: düğüm ileri geçişi yeniden hesaplar — bu GPU'dan, boş olduğunda, kendi bloğunu doğrulamasına yardım ister). Doğrulama aynı hesaptır, örnek bir kontrol değil: matematiği bit düzeyinde birebir yeniden yapamayan bir doğrulayıcı, bloğu kabul edemez.

Aynı ikili dosya bir **verify RPC**'ye de hizmet eder: birimler arası bekleme sırasında bu makine, ağ için uzak blokları yeniden doğrular. Tek GPU bağlamı, seri işler — önce madencilik, doğrulama boş pencerede.

Madenci üç ağ yüzüyle konuşur:

```mermaid
flowchart LR
    M["mine_8b_net<br/>(your GPU)"]
    M -- "TN_NODE_RPC<br/>templates · hit submit" --> N["vidi-node"]
    M -- "TN_POOL_ADDR<br/>shares · hit relay · settlement" --> P["vidi-pool"]
    V["other verifiers"] -- "TN_MINER_RPC<br/>verify requests" --> M
```

## Bu depoda ne var

| yol | içerik |
|---|---|
| `crates/vidi-mine/src/bin/mine_8b_net.rs` | madenci ikili dosyasının kaynağı (üretilmiş artefakt — asla elle düzenlemeyin) |
| `tools/gen_mine_8b_net.py` | üreteci — madencinin tek kaynağı |
| `tools/mine_8b_net_tail.rs` | üretecin tükettiği ağ döngüsü parçası |
| `crates/vidi-mine/tests/p148_spawn_pins.rs` | pin'ler: argüman yüzleri, pack/GPU başlatılmadan önce yargılanır |
| `crates/vidi-mine/tests/gen_freshness.rs` | pin'ler: artefakt, üretece karşı bayt-taze |
| `tools/miner-ctl` | filo operasyonları: başlat / durdur / durum (yalnızca zarif çıkış, kill yolu yok) |
| `tools/gate_harness.py` | zarif durdurma kapısı: durdurma algılama <5s, temiz çıkış, panic yok |
| `tools/summarize_r3.py` | akış-durumu A/B özetleyici (bit-tamlık kapısı + hüküm) |
| `tools/drive_r3.sh` | A/B durumlarını sürer ve özetleyiciyi besler |

Madenci ikili dosyası **üretilir, yazılmaz** — bu kod tabanını yöneten kısıt:

```mermaid
flowchart LR
    A["vidi-kernels:<br/>mine_8b.rs<br/>(frozen judge loop)"] --> G["tools/gen_mine_8b_net.py<br/>(mechanical generator)"]
    B["tools/mine_8b_net_tail.rs<br/>(network loop)"] --> G
    G --> C["mine_8b_net.rs<br/>(generated miner)"]
```

### Üreteci disiplini (madenciyi neden asla elle düzenlemezsiniz)

`crates/vidi-mine/src/bin/mine_8b_net.rs`, iki girdiden [`tools/gen_mine_8b_net.py`](tools/gen_mine_8b_net.py) tarafından mekanik olarak birleştirilir:

| girdi | nedir |
|---|---|
| `vidi-kernels/.../mine_8b.rs` | donmuş hakem döngüsü tabanı (WGSL kernel'ları, sampler ailesi, pow_seed, chacha20) — kelimesi kelimesine kopyalanır, değiştirilmez |
| [`tools/mine_8b_net_tail.rs`](tools/mine_8b_net_tail.rs) | `main()`'i tamamlayan ağ döngüsü parçası: düğüm RPC'si, pool istemcisi, isabet sunumu, doğrulama sunucusu, mühür belleği, iletme |

Üretim, merkezi değişmezi uygular: hakem döngüsü, maden çıkaran madenci ile yeniden kontrol eden her doğrulayıcı arasında **bit-düzeyinde özdeş** kalmalıdır. Üreteci her parçayı **içerik çapalarıyla** konumlar, her çapanın arama penceresi içinde tam bir kez gerçekleştiğini doğrular, klon-bütünlüğü prob'ları ve hijyen taramaları çalıştırır, ancak ondan sonra ürünü yazar (doğrula-sonra-yaz: tetiklenen bir onaylama, ağaçta kırık bir madenci kaynağı bırakmaz). Hakem döngüsü kayması, üreteci gürültüyle kırar; madencinin hesapladığını sessizce değiştirmez.

Bir regresyon testi bunu mekanik olarak sabitler: [`tests/gen_freshness.rs`](crates/vidi-mine/tests/gen_freshness.rs), üreteci geçici bir dizinde koşturur ve çıktıyı işlenen artefaktla bayt-bayt karşılaştırır — bayat bir artefakt, git'te fark edilmeden gezmek yerine test süitini kızartır.

Yeniden üretin ve derleyin:

```sh
python tools/gen_mine_8b_net.py && cargo build --release
# CUDA performance backend (optional; needs nvcc + a matching host toolchain):
cargo build --release --features cuda
```

Çalışma-alanı-üstü yol bağımlılıkları (bu monorepo içinde geçerli): `tnet-core` (`vidi-node`), `pow2-pcg64` + `vidi-kernels-ref` + `kernels-cuda` isteğe bağlı (`vidi-kernels`), `vidi-sdk` (dev-dependency: kendi kendine yeterli iletim işlemi kurucusu için bayt-bayt eşitlik uyum yüzü). Donmuş taban, üretim zamanında `vidi-kernels`'tan okunur. Bağımsız bir klonda, kardeş depoların checkout'lerini bu deponun yanında, manifestın atıf yaptığı yollarda tutun: `vidi-kernels`, `vidi-node` ve `vidi-sdk` (test paketi için). Düğüm RPC'nin TLS yüzü bir crate değil dosya düzeyinde bir include: miner, `transport_tls.rs`'i doğrudan `vidi-node` checkout'ından path-include eder, yani aynı kardeş depo onu karşılar.

## Hızlı başlangıç

1. Ağırlık paketini ve fixture'ları [`vidi-models`](https://github.com/vidichain/vidi-models/) ile çekin ve doğrulayın (`fetch`, sonra `verify`; ikisi de SHA256SUMS'u denetler). Paket bir sürüm artefaktı olarak gelir — asla git'te değil.
2. Üretin, sonra derleyin (yukarıya bakın).
3. Bir düğüm başlatın ve `--rpc` adresini not edin. Düğümün varsayılanı `127.0.0.1:9211` iken bu madencinin varsayılanı `127.0.0.1:9111`'dir — iki varsayılan birbirini tutmaz; `TN_NODE_RPC`'yi açıkça ayarlayın.
4. `TN_PACK_DIR` ve `TN_U4DIR`'i dışa aktarın, sonra `./target/release/mine_8b_net` koşturun.
5. İlk koşum tüm paketi okur ve GPU'ya bağımlı olmadan önce G/Ç'ye bağımlıdır — paketi SSD'de tutun ya da sayfa önbelleğini önceden ısıtın.

`TN_STOP_FILE` nöbetçi dosyasına dokunarak zarifçe durdurun — madenci onu döngünün tepesinde ve her kuyruğa alınmış iş sınırında kontrol eder (verify ve spotcheck boşaltımları yeniden yoklar; meşgul bir kuyruk durdurma isteğini gizleyemez) — ve mevcut birimin bitmesini bekleyin. Bir GPU sürecini asla zorla öldürmeyin.

## Backend'ler

| backend | ne |
|---|---|
| `wgsl` | referans çekirdek, herhangi bir üretici, araç seti gerekmez — **hiçbir şey ayarlanmadığında varsayılan budur** |
| `cuda` | NVIDIA performans çekirdeği; açık gereklilik (başlangıçta bir KAT kapısı kapanarak başarısız olur — wgsl'ye sessiz düşüş yok) |
| `auto` | cuda dene, yüksek sesli WARN ile wgsl'ye düş (düşmeye izin verilen tek yazım) |

`--backend wgsl|cuda|auto` veya `TN_BACKEND` ile ayarlayın (aynı yüz). Açık bir `cuda`, başlangıçta tüm WGSL tampon yığınını imha eder (~9 GB, CUDA yolunun hiç dokunmadığı tamponlar) ki ikisi kartı hiç paylaşmasın; `auto` WGSL yığınını yedeği olarak canlı tutar, böylece dar bir kartta ikisini birden koşturur ve prob, OOM'u tipli wgsl düşüşü olarak dışarı verir.

VRAM çalışma-zamanı düğmeleri (bağlı `kernels-cuda` okur; tümü varsayılan olarak kapalı, `=0`/`=false` devre dışı bırakır): `VRAM_LAYER_STREAM=1`, ağırlıkları sabitlenmiş host staging üzerinden katman katman akıtır — 8 GB kart tarifi (ölçülen çalışma seti ≈2.9 GiB; `VRAM_LAYER_HOST=pread` ile 4 GB kart, madenci başına ≈2.5 GiB ile madenler). `VRAM_LOGITS_I32=1`, logits çalışma alanını yarıya böler. CUDA, NVIDIA Turing sınıfı ya da daha yeni bir GPU ister. WGSL yüzünün akışı yoktur — o, 12 GB+ referans yoludur.

## Solo madencilik ve havuza madencilik

Solo: `TN_POOL_ADDR`'i kaldırın ve bulunan her blok doğrudan madenci cüzdanını öder — döngü, havuz-öncesi davranışla bayt-bayt özdeştir.

Havuz: `TN_POOL_ADDR`'i ayarlayın (bir `host:port`) ve madenci payları, isabet aktarımını, spot-check yanıtlarını ve ödeme iletmesini yönetir. Mekanizma:

- havuzun pay hedefini geçen her birim bir **pay (share)** olarak raporlanır (turun %70'lik madenci coinbase'ine orantılı kredi);
- bir blok **isabeti** havuz üzerinden aktarılır, bu da bir ödeme **yükümlülüğü** açar — madenci sonra o turun coinbase'ini havuz cüzdanına bir seferde bir finansman ödemesiyle iletir ve raporlar;
- yükümlülük bir bağlantı çakmasından sağ çıkar: yeniden bağlanınca madenci, uçuştaki ödemeleri özgün tx id'leriyle yeniden raporlar ve havuzun yanıtları idempotenttir (zaten finanse edildi / zaten ödendi / bilinmeyen tur — hepsi zararsız);
- üst üste beş gerçek iletme başarısızlığı, ileteci manuel müdahale durumuna çevirir — daha fazla vuruş biriktirmek yerine durur.

`TN_POOL_WALLET` ile hello, imzalı bir iletme taahhüdü taşır; havuz onu reddederse madenci onsuz yeniden dener ve solo muhasebede kalır, yüksek sesle.

## Başkalarını doğrulama (verify RPC)

Madenci `TN_MINER_RPC` üzerinde dinler (varsayılan `127.0.0.1:9121`) ve `{"verify":{seed,nonce,height,miner}}` isteklerini **imzalı** bir yeniden-hesap hükmüyle yanıtlar (ML-DSA-87 anahtarı yanıtı üç bağımsız alan üzerinden imzalar: hükmün kendisi, koşan-paket iddiası ve tüm girdiyi taşıyan bir yeniden-işletme makbuzu — böylece üçüncü taraf yeniden koşturup karşılaştırabilir). Hatalı biçimli istekler tipli bir ret alır — madenciyi asla öldürmezler. İş kuyruğu sınırlıdır (16; ötesi: meşgul yanıtı), bağlantılar sınırlanır ve satırlar 1 MiB ile sınırlanır.

## Çalıştırma referansı

| env | anlam |
|---|---|
| `TN_PACK_DIR` | int8 ağırlık paketi dizini (sürüm artefaktı, git'te değil) |
| `TN_U4DIR` | madencilik fixture dizini (sürüm artefaktı, git'te değil) |
| `TN_NODE_RPC` | düğüm RPC uç noktası (varsayılan `127.0.0.1:9111`; düğümün kendi `--rpc` varsayılanı `9211`'dir, bu yüzden bunu açıkça ayarlayın) |
| `TN_MINER_RPC` | yerel verify-RPC dinleme adresi (varsayılan `127.0.0.1:9121`) |
| `TN_MINER_ID` | madenci etiketi (varsayılan: hostname) |
| `TN_KEY` | madenci anahtar dosyası (4896-byte ML-DSA-87 sırrı; otomatik üretilir; asla commit etmeyin — `*.key` git-ignore'dadır) |
| `TN_STOP_FILE` | zarif durdurma nöbetçi dosyası (döngü tepesi + her kuyruk iş sınırı) |
| `TN_POOL_ADDR` | havuz uç noktası `host:port` — ayarlanmamış = solo |
| `TN_POOL_WALLET` | ödenen coinbase'lerin otomatik iletildiği havuz cüzdanı (imzalı taahhüt hello'ya biner) |
| `TN_NODE_TLS` | `1`/`true` düğüme, düğümün kendi TLS taşıması üzerinden bağlanır; ayarlanmamış = düz metin; başka her değer 2 ile çıkar |
| `TN_NODE_PIN` | o TLS yüzünün gerektirdiği, virgülle ayrılmış sertifika parmak izleri (SHA256, hex); boş = taşımanın ağ-kimliği politikası |
| `TN_VERIFY_HEARTBEAT` | verify yeniden-hesabı sırasında `{"vrb"}` ilerleme çerçeveleri akıtır — **varsayılan olarak açıktır**; düğüm sessizlik penceresini her çerçevede yeniden kurar (aksi takdirde yavaş bir GPU, 90s sessizlik penceresinde oyununu kaybeder). `0`/`false` değerini yalnızca ilerleme satırlarını atlayamayan, satır-döngüsü öncesi bir düğüm için ayarlayın |
| `M8NET_ALIVE_SECS` | canlılık-nabız aralığı (varsayılan `300`): `M8NET alive tip=<h> hits=<n>`, döngü tepesinde **ve verify/spotcheck boşaltımlarının içinde** basılır; düğüm aşağıda ya da bir isabet yoldayken bile log mtime'ı canlılığı yansıtır |
| `TN_BACKEND` | `wgsl` (varsayılan) / `cuda` / `auto` — yukarıdaki Backend'lere bakın |
| `TN_SEAL_TRIGGER` | her N kazanılan blokta bir mühür kur (varsayılan `16`, taban `1`) |
| `TN_SEAL_REBUILD` | `0`, başlangıçtaki zincir-otoriteli fixture yeniden kurulumunu devre dışı bırakır |
| `TN_HIT_SUBMIT_ATTEMPTS` | isabet başına isabet-sunum yeniden deneme bütçesi, 1..=5 (varsayılan `3`; geri çekilmeler 2/4/8s) |
| `TN_HIT_REPLY_QUIET_S` | deneme ölü sayılmadan önce isabet yanıtının sessiz kalabileceği saniyeler (varsayılan `12`, 1..=600'e kelepçeli) |

Bayraklar: `--print-pk` madenci açık anahtarını + adresi basar ve çıkar; `--backend wgsl|cuda|auto` (`TN_BACKEND` ile aynı yüz). İç hata ayıklama kapıları `TN_B2C_TRACE` / `TN_B2C_DUMP_L1` ve kernels-tarafı `VRAM_*` / `P1_*` / `P2_*` izleme düğmeleri ikili dosyada mevcuttur ama sorun-giderme yüzleridir, operatör düğmesi değildir.

Çıkış kodları: `0` temiz; `1` tipli yerel ret; `2` kötü argüman ya da TLS yapılandırması (milisaniyeler içinde yargılanır, herhangi bir GPU başlatmasından önce); `3` CUDA KAT/yükleme başarısızlığı (açık cuda asla düşmez); `4` anahtar/ACL sorunu; `5`–`7` kodlama / wire-yüzü / mühür-kurma başarısızlıkları — hepsi gürültülü, hepsi turların öncesinde ya da arasında.

## Sözlük

| terim | anlam |
|---|---|
| birim | tek bir madencilik denemesi: nonce'tan türetilmiş prompt üzerinde tek bir tam, dürüst int8 çıkarımı |
| prompt | birimin işlediği girdi; prev hash + madenci kimliği + nonce + yükseklikten deterministik türetilir (PCG64) |
| isabet (hit) | çıktı digest'i ağ zorluğunu geçen birim (yeterli sıfır başında bit) |
| zorluk (difficulty) | bir isabetin digest'inin göstermesi gereken sıfır başında bit sayısı; zincir tarafından belirlenir ve zamanla yeniden hedeflenir |
| pay (share) | havuzun (daha düşük) pay hedefini geçen birim — havuzun turuna katkılanan iş kanıtı |
| şablon (template) | düğümün madenciye uzattığı blok iskeleti; kazanan birim ona kurulur |
| coinbase | bloğun yeni-coin çıktısı: %70 madenci / %30 stake yapanlar / %0 geliştiriciler, sonsuza dek |
| mühür (seal) | madencinin her `TN_SEAL_TRIGGER` kazanan blokta kurduğu ve düğümün denetlediği bellek yapısı |
| emanet (escrow) | mühürlü bir bloğun, sonradan bir mühür madencilik belleğinin dürüst olduğunu kanıtlayana dek geride tuttuğu coin'ler |
| submit-confirm | düğüm, ileri geçişi bit-tamlıkla yeniden hesapladıktan sonra isabeti kabul eder |
| verify RPC | madencinin küçük sunucusu (`TN_MINER_RPC`); yeniden-hesap isteklerini imzalı hükümlerle yanıtlar |
| spot-check | madencinin iddia ettiği hesabı gerçekten koşturduğunu teyit eden hafif bir prob |
| ileteci (forwarder) | havuzlu bir isabeti, turun coinbase'ini havuz cüzdanına ödeyerek tamamlayan bileşen |
| hakem döngüsü (judge loop) | her madencinin ve doğrulayıcının hesapladığını tanımlayan donmuş hesap çekirdeği (`vidi-kernels` içinde) |
| ağırlık paketi (weight pack) | int8 model ağırlıkları — `vidi-models` üzerinden bir sürüm artefaktı, hash'le çıpalanmış, asla git'te değil |
| fixture'lar (fixtures) | zincirin türettiği yükseklik-başına madencilik girdileri (`TN_U4DIR`) |
| KAT | bilinen-yanıt testi: backend'lerin başlangıçta yeniden üretmesi ya da koşmayı reddetmesi gereken sabit vektörler |
| fail-closed | tahmin etmek yerine reddet: imkânsız girdi, sezgisel çözüm yerine işlemi gürültüyle durdurur |

## Okuma yolu (kodu öğrenmek isterseniz)

1. Bu README — sistemin biçimi.
2. [`vidi-kernels/`](https://github.com/vidichain/vidi-kernels/) — hakem döngüsü (`mine_8b.rs`): her madencinin ve doğrulayıcının bit düzeyinde birebir yeniden üretmesi gereken hesap.
3. [`tools/gen_mine_8b_net.py`](tools/gen_mine_8b_net.py) — artefaktın nasıl birleştirildiği (önce başlık yorumlarını okuyun).
4. [`tools/mine_8b_net_tail.rs`](tools/mine_8b_net_tail.rs) — ağ döngüsü: düğüm RPC'si, pool istemcisi, isabet sunumu, doğrulama sunucusu, iletme.
5. [`crates/vidi-mine/tests/`](crates/vidi-mine/tests/) — artefaktı dürüst tutan pin'ler (tazelik + argüman yüzleri).
6. Kardeşler: [`vidi-node/`](https://github.com/vidichain/vidi-node/) (zincir kuralları), [`vidi-models/`](https://github.com/vidichain/vidi-models/) (ağırlıklar), [`vidi-pool/`](https://github.com/vidichain/vidi-pool/) (havuzlu madencilik), [`vidi-scan/`](https://github.com/vidichain/vidi-scan/) (zinciri izleyin), [`vidi-wallet/`](https://github.com/vidichain/vidi-wallet/) (anahtarlar ve ödemeler).

## Madencinin reddettikleri (fail-closed yüzler)

- İmkânsız şablon zorluğu (`[1, BITS_MAX]` dışında bitler) — madencilik yapılamayan bir zinciri madenleştirmek yerine turu reddedin.
- Düğümün reddettiği mühür: ön adayı ikili aramayla böl (tek bayat kayıt birkaç tura mal olur, partinin emanetine değil) — ve bunu yalnızca **düğüm-kaynaklı** bir ret tetikler; yerel ayrıştırma başarısızlıkları mühür belleğine dokunmak yerine turu atlar.
- Herhangi bir ağ yüzünde hatalı biçimli hex (tip hash'i, şablon prev'i, verify/spotcheck alanları): o akranın tipli reddi ya da gürültülü bir tur atlama — asla süreç çıkışı, uzak veri üzerinde asla panic yok.
- Hasarlı mined-log satırları: yüklemede yüksek sesle atlanır (dürüst bir eksik-sayım emanete mal olur; fazla-sayım her şeye mal olur — bellek güvenli tarafa doğru başarısız olur).
- Mühüllerin/vouches'ları bayt-bayt yeniden kodlanmayan bir şablon: tipli tur atlama (kodlayıcı kayması bir sürüm sorunudur, çökme değil).

## Sürüm paketleri

`tools/make_release_packages.ps1` (Windows) ve `tools/make_release_packages.sh` (Linux), her biri CUDA etkin bir sürüm derlemesinden tek bir kurucu üretir:

- `vidi-mine-<version>-x64.msi` — Windows Installer veritabanı (x64), standart bir sihirbazla `Program Files\vidi-mine` altına kurar.
- `vidi-mine_<version>-1_amd64.deb` — Debian paketi (amd64), `/usr/bin/mine_8b_net`'i ve `/usr/share/doc/vidi-mine/` altındaki belgeleri kurar.

Her kurucu bir `BUILD-INFO.txt` (git commit'i, araç zinciri sürümleri, backend matrisi) taşır, böylece her indirme onu derleyen tam ağaca izlenebilir. Model ağırlıkları hiçbir kurucunun parçası **değildir** — madenci başlamadan önce [`vidi-models`](https://github.com/vidichain/vidi-models/) üzerinden ayrıca sürümlenir ve hash'le çıpalanır (`fetch`, sonra `verify`). CUDA kernel'ları sm_86 / sm_89 / sm_120'yi kapsar (RTX 30 / 40 / 50 serileri); başka her şey tahmin etmek yerine başlangıçta kapanarak başarısız olur ve WGSL referans backend'i taşınabilir yedek olarak kalır.

## Lisans

Apache-2.0 — [`LICENSE`](LICENSE)'e ve üçüncü taraf [`NOTICE`](NOTICE)'a bakın.

**Bu kodu kullanıyorsanız**, Apache-2.0 onu kullanmanıza, değiştirmenize ve yeniden dağıtmanıza izin verir — kapalı-kaynak ve ticari ürünler dahil — kendi değişikliklerinizi yayımlamadan. Karşılığında, atıfı görünür tutun: [`LICENSE`](LICENSE) ve [`NOTICE`](NOTICE)'ı kodla birlikte gönderin, el yazması kaynak dosyalardaki telif/SPDX bildirimlerini koruyun (iki üretici-donmuş girdi, paketlenmiş [`LICENSE`](LICENSE) kapsamındadır) ve değiştirdiğiniz dosyaları işaretleyin. Ürününüzün arayüzünde veya pazarlamasında VIDI'yi adını anmak zorunda değilsiniz; yükümlülük dağıtılan koda bağlıdır. Ürününüz resmîymiş gibi VIDI adını ya da logosunu kullanamazsınız.

---

> Çeviri notu: Bu çeviri, [English](README.md) içindeki 2026-12-13 tarihli İngilizce metinle eşitlenmiştir. İngilizce metin esas alınır; çeviriler onu izler.
