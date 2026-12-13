# vidi-mine — penambang GPU untuk VIDI

**Bahasa Indonesia** · [English](README.md) · [العربية](README.ar.md) · [Deutsch](README.de.md) · [Ελληνικά](README.el.md) · [Español](README.es.md) · [简体中文](README.zh.md) · [Hrvatski](README.hr.md) · [עברית](README.he.md) · [Français](README.fr.md) · [Italiano](README.it.md) · [日本語](README.ja.md) · [Nederlands](README.nl.md) · [한국어](README.ko.md) · [Polski](README.pl.md) · [Português](README.pt.md) · [Русский](README.ru.md) · [Română](README.ro.md) · [Türkçe](README.tr.md) · [Slovenčina](README.sk.md) · [Svenska](README.sv.md)

Tambang VIDI pada GPU konsumen: kerja penambangannya adalah forward pass Transformer int8 yang sungguhan pada GPU, dan setiap blok diverifikasi oleh peer yang menghitungnya ulang secara bit-exact. Ini adalah aplikasi penambang dari proyek peluncuran adil VIDI; basis kernel judge-loop berada di [`vidi-kernels/`](https://github.com/vidichain/vidi-kernels/) dan aturan rantai di [`vidi-node/`](https://github.com/vidichain/vidi-node/).

> **Mine on the level. AI work, human vidi.**

Token testnet tidak memiliki nilai.

## Gambaran besar

VIDI diluncurkan secara adil: tanpa premine, tanpa investor, tanpa koin gratis. Satu-satunya cara koin baru muncul adalah GPU seseorang mengerjakan sepotong pekerjaan AI yang sungguhan — satu forward pass Transformer int8 — dan jaringan dapat menjalankan ulang pekerjaan persis itu untuk mengonfirmasinya. Repositori ini berisi program yang melakukan pekerjaan itu pada GPU Anda.

Tiga fakta mendefinisikan desain ini:

- **Pekerjaannya nyata.** Satu upaya penambangan adalah inferensi sungguhan atas sebuah prompt deterministik, bukan loop hash dengan langkah-langkah tambahan.
- **Verifikasi adalah perhitungan yang sama.** Sebuah blok diterima hanya setelah verifier independen mengulang matematikanya bit demi bit. Tidak ada yang perlu dipercaya — hanya ada yang perlu dihitung ulang.
- **Hadiah blok terbagi 70 / 30 / 0**: 70% bagi penambang yang menemukan blok, 30% bagi staker, 0% bagi pengembang. Selamanya.

## Cara kerja penambangan

Satu **unit** penambangan adalah satu inferensi yang jujur:

```
prev hash + miner id + nonce + height
        → PCG64 prompt (deterministic, no ML framework, no floats)
        → int8 forward pass (5 steps, 4 committed tokens)
        → token draws + digests
        → difficulty check (leading zero bits ≥ target)
```

Satu upaya berjalan sebagai berikut:

1. Campur chain tip, id penambang Anda, sebuah nonce, dan tinggi blok menjadi sebuah prompt deterministik (PCG64 — matematika integer murni, tanpa framework ML).
2. Jalankan forward pass int8 pada prompt itu: 5 langkah decoder, 4 token yang dikomit.
3. Ambil token-tokennya dan hitung digest-nya.
4. Periksa digest terhadap difficulty: apakah bit nol-terdepannya cukup?

Sebagian besar unit meleset. Pada sebuah **hit**, penambang merakit blok dari templat milik node, menandatanganinya (ML-DSA-87), dan mengirimkannya (submit-confirm: node menghitung ulang forward-nya — meminta GPU ini, saat sedang senggang, membantu memverifikasi bloknya sendiri). Verifikasi adalah perhitungan yang sama, bukan pemeriksaan sekilas: verifier yang tidak bisa mengulang matematikanya bit demi bit tidak bisa menerima blok.

Biner yang sama juga melayani sebuah **verify RPC**: sambil menunggu di antara unit-unit, mesin ini memverifikasi ulang blok-blok jarak jauh untuk jaringan. Satu konteks GPU, pekerjaan serial — penambangan dulu, verifikasi di jendela senggang.

Penambang berbicara dengan tiga sisi jaringan:

```mermaid
flowchart LR
    M["mine_8b_net<br/>(your GPU)"]
    M -- "TN_NODE_RPC<br/>templates · hit submit" --> N["vidi-node"]
    M -- "TN_POOL_ADDR<br/>shares · hit relay · settlement" --> P["vidi-pool"]
    V["other verifiers"] -- "TN_MINER_RPC<br/>verify requests" --> M
```

## Apa yang ada di repositori ini

| jalur | isi |
|---|---|
| `crates/vidi-mine/src/bin/mine_8b_net.rs` | kode sumber biner penambang (artefak hasil generasi — jangan pernah diedit dengan tangan) |
| `tools/gen_mine_8b_net.py` | generatornya — satu-satunya sumber penambang |
| `tools/mine_8b_net_tail.rs` | segmen loop jaringan yang dikonsumsi generator |
| `crates/vidi-mine/tests/p148_spawn_pins.rs` | pin: sisi argumen dihakimi sebelum inisialisasi pack/GPU |
| `crates/vidi-mine/tests/gen_freshness.rs` | pin: artefak harus segar byte demi byte terhadap generator |
| `tools/miner-ctl` | operasi armada: start / stop / status (hanya keluar angun, tanpa jalur kill) |
| `tools/gate_harness.py` | gerbang penghentian angun: deteksi berhenti <5s, keluar bersih, tanpa panic |
| `tools/summarize_r3.py` | perangkum A/B keadaan streaming (gerbang bit-exactness + vonis) |
| `tools/drive_r3.sh` | menjalankan keadaan A/B dan memberi makan perangkum |

Biner penambang **dihasilkan, bukan ditulis** — kendala yang mengatur basis kode ini:

```mermaid
flowchart LR
    A["vidi-kernels:<br/>mine_8b.rs<br/>(frozen judge loop)"] --> G["tools/gen_mine_8b_net.py<br/>(mechanical generator)"]
    B["tools/mine_8b_net_tail.rs<br/>(network loop)"] --> G
    G --> C["mine_8b_net.rs<br/>(generated miner)"]
```

### Disiplin generator (mengapa Anda tidak pernah mengedit penambang dengan tangan)

`crates/vidi-mine/src/bin/mine_8b_net.rs` dirakit secara mekanis oleh [`tools/gen_mine_8b_net.py`](tools/gen_mine_8b_net.py) dari dua masukan:

| masukan | apa itu |
|---|---|
| `vidi-kernels/.../mine_8b.rs` | basis judge-loop beku (kernel WGSL, keluarga sampler, pow_seed, chacha20) — disalin verbatim, tanpa modifikasi |
| [`tools/mine_8b_net_tail.rs`](tools/mine_8b_net_tail.rs) | fragmen loop jaringan yang melengkapi `main()`: RPC node, klien pool, submit hit, server verify, memori seal, penerusan |

Generasi menegakkan invarian utama: judge loop harus tetap **bit-identik** antara penambang yang menambang dan setiap verifier yang memeriksa ulang. Generator menemukan setiap segmen dengan **jangkar konten**, menegaskan (assert) bahwa setiap jangkar muncul tepat satu kali di dalam jendela pencariannya, menjalankan probe integritas klon dan pemindaian higiene, dan hanya setelah itu menulis produknya (verify-then-write: assert yang terpicu tidak pernah meninggalkan kode sumber penambang yang rusak di dalam pohon). Drift pada judge loop mematahkan generator dengan keras, bukan mengubah diam-diam apa yang dihitung penambang.

Sebuah tes regresi mematok ini secara mekanis: [`tests/gen_freshness.rs`](crates/vidi-mine/tests/gen_freshness.rs) menjalankan generator ke direktori goresan dan membandingkan keluarannya byte demi byte dengan artefak yang di-commit — artefak yang basi membuat suite tes menjadi merah, bukan lewat di git tanpa terlihat.

Regenerasi dan bangun:

```sh
python tools/gen_mine_8b_net.py && cargo build --release
# CUDA performance backend (optional; needs nvcc + a matching host toolchain):
cargo build --release --features cuda
```

Dependensi path lintas-workspace (berlaku di dalam monorepo ini): `tnet-core` (`vidi-node`), `pow2-pcg64` + `vidi-kernels-ref` + `kernels-cuda` opsional (`vidi-kernels`), `vidi-sdk` (dev-dependency: sisi kesesuaian kesetaraan byte demi byte untuk pembangun transaksi penerusan yang mandiri). Basis beku dibaca dari `vidi-kernels` pada saat generasi. Pada klon mandiri, simpan checkout repositori saudara di samping repositori ini, pada jalur yang dirujuk manifes: `vidi-kernels`, `vidi-node`, dan `vidi-sdk` (untuk rangkaian pengujian). Wajah TLS RPC node adalah include tingkat berkas, bukan crate: miner melakukan path-include `transport_tls.rs` langsung dari checkout `vidi-node`, jadi repo saudara yang sama sudah mencakupnya.

## Mulai cepat

1. Ambil (fetch) dan verifikasi paket bobot serta fixtures dengan [`vidi-models`](https://github.com/vidichain/vidi-models/) (`fetch`, lalu `verify`; keduanya memeriksa SHA256SUMS). Paket dikirim sebagai artefak rilis — tidak pernah di git.
2. Generasi, lalu bangun (lihat di atas).
3. Jalankan sebuah node dan catat alamat `--rpc`-nya. Baku node adalah `127.0.0.1:9211` sedangkan penambang ini baku ke `127.0.0.1:9111` — atur `TN_NODE_RPC` secara eksplisit; kedua nilai baku tidak cocok.
4. Ekspor `TN_PACK_DIR` dan `TN_U4DIR`, lalu jalankan `./target/release/mine_8b_net`.
5. Jalankan pertama membaca seluruh paket dan dibatasi I/O sebelum dibatasi GPU — simpan paket di SSD, atau hangatkan page cache lebih dulu.

Berhenti dengan anggun dengan menyentuh sentinel `TN_STOP_FILE` — penambang memeriksanya di puncak loop dan di setiap batas pekerjaan yang mengantre (drain verify dan spotcheck memeriksa ulang, sehingga antrean yang sibuk tidak bisa menyembunyikan permintaan berhenti) — dan biarkan unit yang sedang berjalan selesai. Jangan pernah mematikan proses GPU secara paksa.

## Backend

| backend | apa |
|---|---|
| `wgsl` | inti referensi, vendor apa pun, tanpa toolkit — **ini bakunya ketika tidak ada yang diatur** |
| `cuda` | inti performa NVIDIA; harus diminta eksplisit (gerbang KAT saat startup bersifat fail-closed — tanpa fallback diam-diam ke wgsl) |
| `auto` | coba cuda, kembali ke wgsl dengan WARN yang keras (satu-satunya ejaan yang diizinkan untuk fallback) |

Atur dengan `--backend wgsl|cuda|auto` atau `TN_BACKEND` (sisi yang sama). `cuda` eksplisit menghancurkan seluruh tumpukan buffer WGSL saat startup (~9 GB buffer yang tak pernah disentuh jalur CUDA) sehingga keduanya tidak pernah berbagi kartu; `auto` menjaga tumpukan WGSL tetap hidup sebagai fallback-nya, sehingga pada kartu yang sempit ia menjalankan keduanya dan probe memunculkan OOM sebagai fallback wgsl bertipe.

Kenop runtime VRAM (dibaca oleh `kernels-cuda` yang ditautkan, semuanya mati secara baku, `=0`/`=false` menonaktifkan): `VRAM_LAYER_STREAM=1` mengalirkan bobot lapis demi lapis melalui staging host yang di-pin — resep kartu 8 GB (working set terukur ≈2.9 GiB; dengan `VRAM_LAYER_HOST=pread` kartu 4 GB menambang pada ≈2.5 GiB per penambang). `VRAM_LOGITS_I32=1` membagi dua area kerja logits. CUDA membutuhkan GPU kelas NVIDIA Turing atau lebih baru. Sisi WGSL tidak punya streaming — itulah jalur referensi 12 GB+.

## Menambang solo vs menambang ke pool

Solo: kosongkan `TN_POOL_ADDR` dan setiap blok yang ditemukan membayar wallet penambang secara langsung — loop-nya identik byte demi byte dengan perilaku sebelum ada pool.

Pool: atur `TN_POOL_ADDR` (sebuah `host:port`) dan penambang menangani share, relai hit, jawaban spot-check, dan penerusan settlement. Mekanismenya:

- setiap unit yang melampaui target share pool dilaporkan sebagai sebuah **share** (kredit pro-rata untuk coinbase 70% penambang pada ronde tersebut);
- sebuah **hit** blok direlai melalui pool, yang membuka sebuah **kewajiban** settlement — penambang kemudian meneruskan coinbase ronde itu ke wallet pool dengan satu pembayaran pendanaan pada satu waktu, dan melaporkannya;
- kewajiban itu bertahan melawan gangguan koneksi: saat tersambung kembali, penambang melaporkan ulang pembayaran yang sedang berjalan dengan id tx aslinya, dan jawaban pool bersifat idempoten (already funded / already paid / unknown round semuanya benign);
- lima kegagalan penerusan yang sungguhan berturut-turut membalikkan forwarder ke keadaan intervensi manual — ia berhenti daripada mengumpulkan pelanggaran tambahan.

Dengan `TN_POOL_WALLET`, hello membawa komitmen penerusan yang ditandatangani; jika pool menolaknya, penambang mencoba lagi tanpa itu dan tetap pada pembukuan solo, dengan keras.

## Memverifikasi orang lain (verify RPC)

Penambang mendengarkan pada `TN_MINER_RPC` (baku `127.0.0.1:9121`) dan menjawab permintaan `{"verify":{seed,nonce,height,miner}}` dengan vonis penghitungan ulang yang **ditandatangani** (kunci ML-DSA-87 menandatangani jawaban melintasi tiga domain independen: vonisnya sendiri, klaim pack yang sedang berjalan, dan sebuah resi eksekusi-ulang yang membawa seluruh masukan sehingga pihak ketiga dapat menjalankan ulang dan membandingkan). Permintaan yang cacat mendapat penolakan bertipe — mereka tidak pernah mematikan penambang. Antrean pekerjaan dibatasi (16; di atasnya: balasan sibuk), koneksi dibatasi, dan baris dibatasi 1 MiB.

## Referensi operasi

| env | arti |
|---|---|
| `TN_PACK_DIR` | direktori paket bobot int8 (artefak rilis, tidak di git) |
| `TN_U4DIR` | direktori fixtures penambangan (artefak rilis, tidak di git) |
| `TN_NODE_RPC` | endpoint RPC node (baku `127.0.0.1:9111`; baku `--rpc` milik node sendiri adalah `9211`, jadi atur ini secara eksplisit) |
| `TN_MINER_RPC` | alamat listen verify-RPC lokal (baku `127.0.0.1:9121`) |
| `TN_MINER_ID` | label penambang (bakunya hostname) |
| `TN_KEY` | berkas kunci penambang (rahasia ML-DSA-87 sepanjang 4896 byte; dibuat otomatis; jangan pernah di-commit — `*.key` diabaikan git) |
| `TN_STOP_FILE` | berkas sentinel penghentian angun (puncak loop + setiap batas pekerjaan mengantre) |
| `TN_POOL_ADDR` | endpoint pool `host:port` — kosong = solo |
| `TN_POOL_WALLET` | wallet pool ke mana coinbase hasil settlement Anda diteruskan otomatis (komitmen bertanda tangan ikut dalam hello) |
| `TN_NODE_TLS` | `1`/`true` mendial node melalui transport TLS milik node sendiri; kosong = plaintext; nilai lain apa pun keluar dengan kode 2 |
| `TN_NODE_PIN` | fingerprint sertifikat terpisah koma (SHA256, hex) yang disyaratkan sisi TLS itu; kosong = kebijakan identitas jaringan milik transport |
| `TN_VERIFY_HEARTBEAT` | alirkan frame progres `{"vrb"}` selama penghitungan ulang verify — **aktif secara baku**; node memasang ulang jendela senyapnya pada setiap frame (jika tidak, GPU yang lambat kehilangan suaranya pada jendela senyap 90s). Atur `0`/`false` hanya untuk node pra-line-loop yang tidak dapat melewati baris progres |
| `M8NET_ALIVE_SECS` | interval heartbeat liveness (baku `300`): `M8NET alive tip=<h> hits=<n>` tercetak di puncak loop **dan di dalam drain verify/spotcheck**, sehingga mtime log mencerminkan liveness bahkan saat node sedang mati atau sebuah hit sedang berjalan |
| `TN_BACKEND` | `wgsl` (baku) / `cuda` / `auto` — lihat bagian Backend di atas |
| `TN_SEAL_TRIGGER` | bangun sebuah seal setiap N blok yang dimenangkan (baku `16`, dasar `1`) |
| `TN_SEAL_REBUILD` | `0` menonaktifkan pembangunan ulang fixture bersumber-chain saat startup |
| `TN_HIT_SUBMIT_ATTEMPTS` | anggaran percobaan ulang submit hit per hit, 1..=5 (baku `3`; backoff 2/4/8s) |
| `TN_HIT_REPLY_QUIET_S` | detik yang boleh dihabiskan balasan hit dalam senyap sebelum percobaan dianggap mati (baku `12`, dijepit 1..=600) |

Flag: `--print-pk` mencetak kunci publik + alamat penambang lalu keluar; `--backend wgsl|cuda|auto` (sisi yang sama dengan `TN_BACKEND`). Pintu debug internal `TN_B2C_TRACE` / `TN_B2C_DUMP_L1` dan kenop trace sisi kernels `VRAM_*` / `P1_*` / `P2_*` ada di dalam biner tetapi merupakan sisi penroubahan, bukan kenop operator.

Kode keluar: `0` bersih; `1` penolakan lokal bertipe; `2` argumen buruk atau konfigurasi TLS (dihakimi dalam milidetik, sebelum inisialisasi GPU apa pun); `3` kegagalan KAT/muat CUDA (cuda eksplisit tidak pernah fallback); `4` masalah kunci/ACL; `5`–`7` kegagalan encode / sisi wire / pembangunan seal — semuanya keras, semuanya sebelum atau di antara ronde.

## Glosarium

| istilah | arti |
|---|---|
| unit | satu upaya penambangan: satu inferensi int8 yang lengkap dan jujur atas prompt yang diturunkan dari nonce |
| prompt | masukan yang diproses unit, diturunkan secara deterministik dari prev hash + id penambang + nonce + tinggi blok (PCG64) |
| hit | unit yang digest keluarannya melampaui difficulty jaringan (bit nol-terdepan yang cukup) |
| difficulty | jumlah bit nol-terdepan yang harus ditunjukkan digest sebuah hit; ditetapkan oleh rantai dan di-retarget seiring waktu |
| share | unit yang melampaui target share (yang lebih rendah) milik pool — bukti pekerjaan yang disumbangkan ke ronde pool |
| templat | kerangka blok yang node serahkan ke penambang; unit pemenang dirakit ke dalamnya |
| coinbase | keluaran koin-baru milik blok: 70% penambang / 30% staker / 0% pengembang, selamanya |
| seal | struktur memori yang dibangun penambang setiap `TN_SEAL_TRIGGER` blok yang dimenangkan dan diperiksa node |
| escrow | koin yang ditahan sebuah blok ter-seal sampai seal yang lebih belakang membuktikan memori penambangannya jujur |
| submit-confirm | node menerima sebuah hit hanya setelah menghitung ulang forward pass secara bit-exact |
| verify RPC | server kecil milik penambang (`TN_MINER_RPC`) yang menjawab permintaan penghitungan ulang dengan vonis bertanda tangan |
| spot-check | probe ringan yang mengonfirmasi sebuah penambang benar-benar menjalankan perhitungan yang ia klaim |
| forwarder | komponen yang menyelesaikan (settle) sebuah hit pooled dengan membayar coinbase ronde itu ke wallet pool |
| judge loop | inti perhitungan beku (di `vidi-kernels`) yang mendefinisikan apa yang dihitung setiap penambang dan verifier |
| paket bobot | bobot model int8 — artefak rilis lewat `vidi-models`, dijangkarkan hash, tidak pernah di git |
| fixtures | masukan penambangan per tinggi blok yang diturunkan rantai (`TN_U4DIR`) |
| KAT | uji jawaban-dikenal: vektor tetap yang harus direproduksi backend saat startup, atau menolak berjalan |
| fail-closed | menolak daripada menebak: masukan yang mustahil menghentikan operasi dengan keras, bukan berimprovisasi |

## Jalur membaca (jika Anda ingin mempelajari kodenya)

1. README ini — bentuk sistemnya.
2. [`vidi-kernels/`](https://github.com/vidichain/vidi-kernels/) — judge loop (`mine_8b.rs`): perhitungan yang harus direproduksi secara bit-exact oleh setiap penambang dan verifier.
3. [`tools/gen_mine_8b_net.py`](tools/gen_mine_8b_net.py) — bagaimana artefak dirakit (baca komentar header lebih dulu).
4. [`tools/mine_8b_net_tail.rs`](tools/mine_8b_net_tail.rs) — loop jaringan: RPC node, klien pool, submit hit, server verify, penerusan.
5. [`crates/vidi-mine/tests/`](crates/vidi-mine/tests/) — pin-pin yang menjaga artefak tetap jujur (kesegaran + sisi argumen).
6. Saudara: [`vidi-node/`](https://github.com/vidichain/vidi-node/) (aturan rantai), [`vidi-models/`](https://github.com/vidichain/vidi-models/) (bobot), [`vidi-pool/`](https://github.com/vidichain/vidi-pool/) (penambangan ter-pool), [`vidi-scan/`](https://github.com/vidichain/vidi-scan/) (mengamati rantai), [`vidi-wallet/`](https://github.com/vidichain/vidi-wallet/) (kunci dan pembayaran).

## Apa yang ditolak penambang (sisi-sisi fail-closed)

- Difficulty templat yang mustahil (bit di luar `[1, BITS_MAX]`) — tolak rondenya daripada menambang rantai yang tak bisa ditambang.
- Seal yang ditolak node: bagi-dua kandidat terdepan (satu entri basi menghabiskan beberapa ronde, bukan escrow batch) — dan hanya penolakan **bersumber-node** yang memicu itu; kegagalan parse lokal melewati ronde alih-alih menyentuh memori seal.
- Hex cacat pada sisi jaringan mana pun (hash tip, prev templat, field verify/spotcheck): penolakan bertipe kepada peer itu atau pelonjongan ronde yang keras — tidak pernah keluar proses, tidak pernah panic karena data jarak jauh.
- Baris mined-log yang rusak: dilewati dengan keras saat memuat (kekurangan hitungan yang jujur menghabiskan escrow; kelebihan hitungan menghabiskan segalanya — memorinya gagal ke sisi yang aman).
- Templat yang seal/vouch-nya tidak ter-encode ulang byte demi byte: pelonjongan ronde bertipe (kemiringan encoder adalah masalah versi, bukan crash).

## Paket rilis

`tools/make_release_packages.ps1` (Windows) dan `tools/make_release_packages.sh` (Linux) masing-masing menghasilkan satu penginstal dari build rilis ber-CUDA:

- `vidi-mine-<version>-x64.msi` — basis data Windows Installer (x64), memasang ke `Program Files\vidi-mine` melalui wizard standar.
- `vidi-mine_<version>-1_amd64.deb` — paket Debian (amd64), memasang `/usr/bin/mine_8b_net` plus dokumen di bawah `/usr/share/doc/vidi-mine/`.

Setiap penginstal membawa `BUILD-INFO.txt` (commit git, versi toolchain, matriks backend) sehingga setiap unduhan dapat dilacak ke pohon persis yang membangunnya. Bobot model **bukan** bagian dari penginstal mana pun — bobot dibuat versi dan dijangkarkan hash secara terpisah melalui [`vidi-models`](https://github.com/vidichain/vidi-models/) (`fetch`, lalu `verify`) sebelum penambang mulai. Kernel CUDA mencakup sm_86 / sm_89 / sm_120 (seri RTX 30 / 40 / 50); apa pun di luar itu fail-closed saat startup alih-alih menebak, dan backend referensi WGSL tetap menjadi fallback portabel.

## Lisensi

Apache-2.0 — lihat [`LICENSE`](LICENSE) dan [`NOTICE`](NOTICE) pihak ketiga.

**Jika Anda menggunakan kode ini**, Apache-2.0 mengizinkan Anda memakai, memodifikasi, dan mendistribusikan ulangnya — termasuk di dalam produk closed-source dan komersial — tanpa menerbitkan perubahan Anda sendiri. Sebagai imbalannya, jaga atribusi tetap terlihat: sertakan [`LICENSE`](LICENSE) dan [`NOTICE`](NOTICE) bersama kodenya, pertahankan pemberitahuan copyright/SPDX di berkas sumber yang ditulis tangan (kedua masukan beku generator tercakup oleh [`LICENSE`](LICENSE) yang disertakan), dan tandai berkas yang Anda ubah. Anda tidak harus mencantumkan VIDI di UI produk atau pemasaran Anda; kewajibannya melekat pada kode yang didistribusikan. Anda tidak boleh memakai nama atau logo VIDI seolah-olah produk Anda resmi.

---

> Catatan terjemahan: terjemahan ini disinkronkan dengan teks [English](README.md) bertanggal 2026-12-13. Teks bahasa Inggris bersifat kanonik; terjemahan mengikutinya.
