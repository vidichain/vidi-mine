# vidi-mine — VIDI의 GPU 채굴기

**한국어** · [English](README.md) · [العربية](README.ar.md) · [Bahasa Indonesia](README.id.md) · [Deutsch](README.de.md) · [Ελληνικά](README.el.md) · [Español](README.es.md) · [简体中文](README.zh.md) · [Hrvatski](README.hr.md) · [עברית](README.he.md) · [Français](README.fr.md) · [Italiano](README.it.md) · [日本語](README.ja.md) · [Nederlands](README.nl.md) · [Polski](README.pl.md) · [Português](README.pt.md) · [Русский](README.ru.md) · [Română](README.ro.md) · [Türkçe](README.tr.md) · [Slovenčina](README.sk.md) · [Svenska](README.sv.md)

소비자용 GPU에서 VIDI를 채굴하세요: 채굴 작업은 GPU에서 수행되는 실제 int8 Transformer 순전파이며, 모든 블록은 피어들이 비트 단위로 재계산하여 검증합니다. 이것은 VIDI 공정 발행 프로젝트의 채굴기 애플리케이션입니다. 판정 루프의 커널 기반은 [`vidi-kernels/`](https://github.com/vidichain/vidi-kernels/)에, 체인 규칙은 [`vidi-node/`](https://github.com/vidichain/vidi-node/)에 있습니다.

> **Mine on the level. AI work, human vidi.**

테스트넷 토큰에는 가치가 없습니다.

## 전체 그림

VIDI는 공정하게 출시합니다: 프리마인 없음, 투자자 없음, 공짜 코인 없음. 새 코인이 생겨나는 유일한 길은 누군가의 GPU가 실제 AI 작업 한 조각—int8 Transformer 순전파 한 번—을 수행하고, 네트워크가 그 정확히 같은 작업을 다시 실행하여 확인할 수 있어야 한다는 것입니다. 이 저장소에는 여러분의 GPU에서 그 작업을 수행하는 프로그램이 들어 있습니다.

세 가지 사실이 이 설계를 정의합니다:

- **작업은 실제입니다.** 채굴 시도 한 번은 결정론적 프롬프트에 대한 진짜 추론이지, 불필요한 절차를 얹은 해시 루프가 아닙니다.
- **검증은 같은 계산입니다.** 블록은 독립적인 검증자가 계산을 비트 단위로 다시 수행한 후에만 승인됩니다. 믿을 것은 아무것도 없습니다—다시 계산할 것만 있을 뿐입니다.
- **블록 보상은 70 / 30 / 0으로 나뉩니다**: 블록을 발견한 채굴자에게 70%, 스테이커에게 30%, 개발자에게 0%. 영구히.

## 채굴의 작동 방식

채굴 **단위** 하나는 정직한 추론 한 번입니다:

```
prev hash + miner id + nonce + height
        → PCG64 prompt (deterministic, no ML framework, no floats)
        → int8 forward pass (5 steps, 4 committed tokens)
        → token draws + digests
        → difficulty check (leading zero bits ≥ target)
```

시도 한 번은 다음과 같이 진행됩니다:

1. 체인 팁, 여러분의 채굴자 id, 논스, 블록 높이를 섞어 결정론적 프롬프트를 만듭니다(PCG64 — 순수 정수 연산, ML 프레임워크 없음).
2. 그 프롬프트로 int8 순전파를 실행합니다: 디코더 5단계, 커밋되는 토큰 4개.
3. 토큰을 뽑고 그 다이제스트를 취합니다.
4. 다이제스트를 난이도와 대조합니다: 선행 영비트가 충분한가?

대부분의 단위는 빗나갑니다. **히트**가 나면, 채굴기는 노드의 템플릿으로 블록을 조립하고, 서명하고(ML-DSA-87), 제출합니다(제출-확인: 노드가 순전파를 재계산—이 GPU가 한가할 때, 자신의 블록 검증을 돕도록 요청하는 것). 검증은 같은 계산이지 표본 검사가 아닙니다: 계산을 비트 단위로 다시 수행할 수 없는 검증자는 블록을 승인할 수 없습니다.

같은 바이너리는 **검증 RPC**도 수행합니다: 단위 사이의 대기 시간에, 이 머신은 네트워크를 위해 원격 블록을 다시 검증합니다. GPU 컨텍스트 하나, 직렬 작업—채굴이 먼저, 검증은 한가한 창에.

채굴기는 세 개의 네트워크 면과 통신합니다:

```mermaid
flowchart LR
    M["mine_8b_net<br/>(your GPU)"]
    M -- "TN_NODE_RPC<br/>templates · hit submit" --> N["vidi-node"]
    M -- "TN_POOL_ADDR<br/>shares · hit relay · settlement" --> P["vidi-pool"]
    V["other verifiers"] -- "TN_MINER_RPC<br/>verify requests" --> M
```

## 이 저장소에 있는 것

| 경로 | 내용 |
|---|---|
| `crates/vidi-mine/src/bin/mine_8b_net.rs` | 채굴기 바이너리의 소스(생성 산출물 — 손으로 수정 금지) |
| `tools/gen_mine_8b_net.py` | 제너레이터 — 채굴기의 유일한 원천 |
| `tools/mine_8b_net_tail.rs` | 제너레이터가 취하는 네트워크 루프 세그먼트 |
| `crates/vidi-mine/tests/p148_spawn_pins.rs` | 핀: 인자 면은 pack/GPU 초기화 전에 판정된다 |
| `crates/vidi-mine/tests/gen_freshness.rs` | 핀: 산출물은 제너레이터 대비 바이트 단위로 신선하다 |
| `tools/miner-ctl` | 플릿 운용: 시작 / 정지 / 상태(정상 종료만, 강제 종료 경로 없음) |
| `tools/gate_harness.py` | 정상 정지 게이트: 정지 감지 <5s, 깨끗한 종료, panic 없음 |
| `tools/summarize_r3.py` | 스트리밍 상태 A/B 요약기(비트 일치 게이트 + 판정) |
| `tools/drive_r3.sh` | A/B 상태를 구동하고 요약기에 공급 |

채굴기 바이너리는 **쓰여진 것이 아니라 생성된 것입니다** — 이 코드베이스를 지배하는 제약:

```mermaid
flowchart LR
    A["vidi-kernels:<br/>mine_8b.rs<br/>(frozen judge loop)"] --> G["tools/gen_mine_8b_net.py<br/>(mechanical generator)"]
    B["tools/mine_8b_net_tail.rs<br/>(network loop)"] --> G
    G --> C["mine_8b_net.rs<br/>(generated miner)"]
```

### 제너레이터 규율(채굴기를 절대 손으로 수정하지 않는 이유)

`crates/vidi-mine/src/bin/mine_8b_net.rs`는 [`tools/gen_mine_8b_net.py`](tools/gen_mine_8b_net.py)가 두 입력으로부터 기계적으로 조립한 것입니다:

| 입력 | 그것이 무엇인가 |
|---|---|
| `vidi-kernels/.../mine_8b.rs` | 동결된 판정 루프 기반(WGSL 커널, 샘플러 패밀리, pow_seed, chacha20) — 한 글자도 바꾸지 않고 그대로 복사 |
| [`tools/mine_8b_net_tail.rs`](tools/mine_8b_net_tail.rs) | `main()`을 완성하는 네트워크 루프 조각: 노드 RPC, 풀 클라이언트, 히트 제출, 검증 서버, seal 메모리, 포워딩 |

생성은 핵심 불변 조건을 강제합니다: 판정 루프는 채굴하는 채굴기와 재검사하는 모든 검증자 사이에서 **비트 단위로 동일**해야 합니다. 제너레이터는 **콘텐츠 앵커**로 모든 세그먼트를 찾아내고, 각 앵커가 검색 창 안에서 정확히 한 번 나타남을 단언하며, 클론 무결성 프로브와 위생 스캔을 실행한 뒤에야 산출물을 씁니다(검증-후-쓰기: 단언이 트리거되어도 깨진 채굴기 소스가 트리에 남지 않습니다). 판정 루프의 드리프트는 채굴기가 계산하는 내용을 조용히 바꾸는 대신, 제너레이터를 큰 소리로 부숩니다.

회귀 테스트가 이것을 기계적으로 핀으로 고정합니다: [`tests/gen_freshness.rs`](crates/vidi-mine/tests/gen_freshness.rs)는 제너레이터를 스크래치 디렉터리에 실행하고 출력을 커밋된 산출물과 바이트 비교합니다 — 낡은 산출물은 git 속에 눈에 띄지 않고 타는 대신, 테스트 스위트를 붉게 물들입니다.

재생성 후 빌드:

```sh
python tools/gen_mine_8b_net.py && cargo build --release
# CUDA performance backend (optional; needs nvcc + a matching host toolchain):
cargo build --release --features cuda
```

워크스페이스 간 경로 의존성(이 모노레포 안에서 유효): `tnet-core`(`vidi-node`), `pow2-pcg64` + `vidi-kernels-ref` + `kernels-cuda`(선택, `vidi-kernels`), `vidi-sdk`(dev-dependency: 자체 완결형 forward-tx 빌더를 위한 바이트 동등성 적합성 면). 동결된 기반은 생성 시점에 `vidi-kernels`에서 읽힙니다. 단독으로 클론한 경우에는 매니페스트가 참조하는 경로에 맞춰 형제 저장소 체크아웃(`vidi-kernels`, `vidi-node`, 테스트 스위트용 `vidi-sdk`)을 이 저장소 옆에 두십시오. 노드 RPC의 TLS 페이스는 crate가 아니라 파일 단위 포함입니다. 마이너는 `vidi-node` 체크아웃에서 `transport_tls.rs`를 직접 path-include하므로 같은 형제 저장소로 충분합니다.

## 빠른 시작

1. [`vidi-models`](https://github.com/vidichain/vidi-models/)로 가중치 팩과 픽스처를 받아 검증하세요(`fetch` 후 `verify`; 둘 다 SHA256SUMS를 확인). 팩은 릴리스 아티팩트로 배포됩니다 — git에는 절대 들어가지 않습니다.
2. 생성한 뒤 빌드(위 참조).
3. 노드를 시작하고 그 `--rpc` 주소를 적어 둡니다. 노드의 기본값은 `127.0.0.1:9211`인 반면 이 채굴기는 `127.0.0.1:9111`이 기본값 — 두 기본값은 일치하지 않으므로 `TN_NODE_RPC`를 명시적으로 설정하세요.
4. `TN_PACK_DIR`과 `TN_U4DIR`을 내보내고 `./target/release/mine_8b_net`을 실행합니다.
5. 첫 실행은 팩 전체를 읽어들이므로 GPU 한도에 걸리기 전에 I/O 한도에 걸립니다 — 팩을 SSD에 두거나 페이지 캐시를 미리 데워 두세요.

`TN_STOP_FILE` 센티널 파일을 만져주면 정상 종료됩니다 — 채굴기는 루프 상단과 큐에 쌓인 작업의 모든 경계에서 이것을 확인합니다(검증과 스폿체크 배출 중에도 다시 확인하므로, 바쁜 큐가 정지 요청을 숨길 수 없습니다) — 그리고 현재 단위가 끝나도록 둡니다. GPU 프로세스를 강제로 죽이는 일은 없어야 합니다.

## 백엔드

| 백엔드 | 설명 |
|---|---|
| `wgsl` | 참조 코어, 어떤 벤더든, 툴킷 불필요 — **아무것도 설정하지 않았을 때의 기본값이 바로 이것** |
| `cuda` | NVIDIA 성능 코어; 명시적 지정 필요(시작 KAT 게이트는 fail-closed — wgsl로의 조용한 폴백 없음) |
| `auto` | 먼저 cuda를 시도, 실패 시 큰 WARN과 함께 wgsl로 폴백(폴백이 허용되는 유일한 철자) |

`--backend wgsl|cuda|auto` 또는 `TN_BACKEND`(같은 면)으로 설정합니다. 명시적 `cuda`는 시작 시 WGSL 버퍼 스택 전체를 파괴합니다(CUDA 경로가 결코 만지지 않는 약 ~9 GB의 버퍼) — 두 것이 같은 카드를 공유하는 일이 없도록요; `auto`는 폴백으로 WGSL 스택을 살려두므로, 빠듯한 카드에서는 둘이 함께 상주하고 프로브가 감지한 OOM은 타입이 붙은 wgsl 폴백으로 표면화됩니다.

VRAM 런타임 노브(링크된 `kernels-cuda`가 읽음, 기본값은 모두 꺼짐, `=0`/`=false`가 비활성화): `VRAM_LAYER_STREAM=1`은 핀으로 고정된 호스트 스테이징을 통해 가중치를 층별로 스트리밍합니다 — 8 GB 카드용 조리법(실측 작업 집합 ≈2.9 GiB; `VRAM_LAYER_HOST=pread`이면 4 GB 카드에서 채굴기당 ≈2.5 GiB로 채굴). `VRAM_LOGITS_I32=1`은 logits 작업 공간을 절반으로 줄입니다. CUDA에는 NVIDIA Turing급 이상의 GPU가 필요합니다. WGSL 면에는 스트리밍이 없습니다 — 그것이 12 GB+ 참조 경로입니다.

## 솔로 채굴과 풀 채굴

솔로: `TN_POOL_ADDR`을 해제하면 발견된 모든 블록이 채굴기 지갑에 직접 지급됩니다 — 루프는 풀 이전의 동작과 바이트 단위로 동일합니다.

풀: `TN_POOL_ADDR`(a `host:port`)을 설정하면 채굴기가 셰어, 히트 릴레이, 스폿체크 응답, 정산 포워딩을 처리합니다. 그 작동 방식:

- 풀의 셰어 목표를 넘은 단위는 각각 **셰어**로 보고됩니다(해당 라운드 70% 채굴자 코인베이스에 대한 비례 크레딧);
- 블록 **히트**는 풀을 통해 릴레이되며, 여기서 정산 **의무**가 열립니다 — 채굴기는 그 라운드의 코인베이스를 한 번에 하나의 펀딩 지급으로 풀 지갑에 포워드하고, 그것을 보고합니다;
- 이 의무는 연결 끊김을 견뎌냅니다: 재접속 시 채굴기는 진행 중인 지급을 원래 tx id로 다시 보고하고, 풀의 응답은 멱등합니다(이미 펀딩됨 / 이미 지급됨 / 미지 라운드 모두 무해);
- 실제 포워딩 실패가 5회 연속되면 포워더는 수동 개입 상태로 전환됩니다 — 추가 실점을 쌓는 대신 멈춥니다.

`TN_POOL_WALLET`을 설정하면 hello가 서명된 포워딩 커밋먼트를 실어 나릅니다; 풀이 이를 거부하면 채굴기는 이것 없이 재시도하고 솔로 회계에 머무르며, 큰 소리로 알립니다.

## 타인 검증하기(검증 RPC)

채굴기는 `TN_MINER_RPC`(기본 `127.0.0.1:9121`)에서 수신 대기하며 `{"verify":{seed,nonce,height,miner}}` 요청에 **서명된** 재계산 판정으로 답합니다(ML-DSA-87 키가 판정 자체, 실행 중인 팩에 대한 클레임, 그리고 전체 입력을 실어 나르는 재실행 영수증—제3자가 다시 실행해 비교할 수 있는—이라는 세 개의 독립 도메인에 걸쳐 응답에 서명합니다). 형식이 틀린 요청에는 타입이 붙은 거부를 돌려줍니다 — 채굴기를 죽이는 일은 결코 없습니다. 작업 큐에는 한도가 있고(16; 초과 시 busy 응답), 연결 수에 상한이 있으며, 한 줄은 1 MiB로 제한됩니다.

## 실행 레퍼런스

| 환경변수 | 의미 |
|---|---|
| `TN_PACK_DIR` | int8 가중치 팩 디렉터리(릴리스 아티팩트, git 미포함) |
| `TN_U4DIR` | 채굴 픽스처 디렉터리(릴리스 아티팩트, git 미포함) |
| `TN_NODE_RPC` | 노드 RPC 엔드포인트(기본 `127.0.0.1:9111`; 노드 자체의 `--rpc` 기본값은 `9211`이므로 명시적으로 설정할 것) |
| `TN_MINER_RPC` | 로컬 검증 RPC 수신 주소(기본 `127.0.0.1:9121`) |
| `TN_MINER_ID` | 채굴자 라벨(기본값은 호스트명) |
| `TN_KEY` | 채굴기 키 파일(4896바이트 ML-DSA-87 시크릿; 자동 생성; 커밋 금지 — `*.key`는 git-ignored) |
| `TN_STOP_FILE` | 정상 정지 센티널 파일(루프 상단 + 큐에 쌓인 작업의 모든 경계) |
| `TN_POOL_ADDR` | 풀 엔드포인트 `host:port` — 미설정 = 솔로 |
| `TN_POOL_WALLET` | 정산된 코인베이스가 자동 포워드되는 풀 지갑(서명된 커밋먼트가 hello에 실림) |
| `TN_NODE_TLS` | `1`/`true`는 노드 자체의 TLS 전송으로 다이얼; 미설정 = 평문; 그 외 값은 종료 코드 2 |
| `TN_NODE_PIN` | 그 TLS 면이 요구하는 쉼표 구분 인증서 지문(SHA256, hex); 비어 있으면 = 전송 계층의 네트워크 신원 정책 |
| `TN_VERIFY_HEARTBEAT` | 검증 재계산 중 `{"vrb"}` 진행 프레임을 스트림합니다——**기본 켜짐**; 노드는 프레임마다 침묵 창을 다시 무장합니다(그렇지 않으면 느린 GPU는 90초 침묵 창에서 투표를 잃습니다). 진행 줄을 건너뛸 수 없는 라인 루프 이전 노드에만 `0`/`false`를 설정하십시오 |
| `M8NET_ALIVE_SECS` | 생존 하트비트 간격(기본 `300`): `M8NET alive tip=<h> hits=<n>`이 루프 상단에서, **그리고 검증/스폿체크 배출 내부에서도** 찍히므로, 노드가 내려가 있거나 히트가 진행 중이어도 로그 mtime은 생존을 반영합니다 |
| `TN_BACKEND` | `wgsl`(기본) / `cuda` / `auto` — 위의 백엔드 참조 |
| `TN_SEAL_TRIGGER` | 이긴 블록 N개마다 seal 하나를 작성(기본 `16`, 하한 `1`) |
| `TN_SEAL_REBUILD` | `0`은 시작 시 체인 권위 픽스처 재구축을 비활성화 |
| `TN_HIT_SUBMIT_ATTEMPTS` | 히트당 제출 재시도 예산, 1..=5(기본 `3`; 백오프 2/4/8s) |
| `TN_HIT_REPLY_QUIET_S` | 히트 응답이 몇 초 침묵하면 그 시도를 죽은 것으로 세는가(기본 `12`, 1..=600으로 클램프) |

플래그: `--print-pk`는 채굴기 공개키 + 주소를 찍고 종료합니다; `--backend wgsl|cuda|auto`(`TN_BACKEND`와 같은 면). 내부 디버그 문 `TN_B2C_TRACE` / `TN_B2C_DUMP_L1`과 커널 쪽 `VRAM_*` / `P1_*` / `P2_*` 추적 노브는 바이너리 안에 존재하지만, 그것은 문제 해결용 면이지 운용자용 노브가 아닙니다.

종료 코드: `0` 깨끗함; `1` 타입 붙은 로컬 거부; `2` 잘못된 인자 또는 TLS 설정(밀리초 내에 판정, GPU 초기화 전); `3` CUDA KAT/로드 실패(명시적 cuda는 절대 폴백하지 않음); `4` 키/ACL 문제; `5`–`7` 인코딩 / wire 면 / seal 작성 실패 — 모두 큰 소리로, 모두 라운드 전이나 사이에 발생합니다.

## 용어집

| 용어 | 의미 |
|---|---|
| 단위 | 채굴 시도 한 번: 논스에서 파생된 프롬프트에 대한 완전하고 정직한 int8 추론 한 번 |
| 프롬프트 | 단위가 처리하는 입력. prev hash + miner id + nonce + height에서 결정론적으로 파생됨(PCG64) |
| 히트 | 출력 다이제스트가 네트워크 난이도를 넘은(선행 영비트가 충분한) 단위 |
| 난이도 | 히트의 다이제스트가 보여야 할 선행 영비트의 수; 체인이 정하고 시간에 따라 리타기트됨 |
| 셰어 | 풀의 (더 낮은) 셰어 목표를 넘은 단위 — 풀의 라운드에 기여한 작업의 증명 |
| 템플릿 | 노드가 채굴기에 건네주는 블록의 뼈대; 이긴 단위가 여기에 조립됨 |
| coinbase | 블록의 신규 코인 출력: 70% 채굴자 / 30% 스테이커 / 0% 개발자, 영구히 |
| seal | 채굴기가 `TN_SEAL_TRIGGER` 이긴 블록마다 작성하고 노드가 검사하는 메모리 구조 |
| 에스크로 | 나중의 seal이 채굴 메모리의 정직함을 증명할 때까지 봉인된 블록이 보류하는 코인 |
| 제출-확인 | 노드는 순전파를 비트 단위로 재계산한 후에만 히트를 승인함 |
| 검증 RPC | 채굴기의 작은 서버(`TN_MINER_RPC`); 재계산 요청에 서명된 판정으로 답함 |
| 스폿체크 | 채굴기가 자신이 주장하는 계산을 실제로 돌리고 있는지 확인하는 가벼운 프로브 |
| 포워더 | 풀에 들어온 히트를, 그 라운드의 코인베이스를 풀 지갑에 지급하여 정산하는 컴포넌트 |
| 판정 루프 | 모든 채굴기와 검증자가 계산할 내용을 정의하는 동결된 계산 코어(`vidi-kernels` 안) |
| 가중치 팩 | int8 모델 가중치 — `vidi-models` 경유의 릴리스 아티팩트, 해시로 앵커됨, git에는 결코 없음 |
| 픽스처 | 체인이 블록 높이별로 도출하는 채굴 입력(`TN_U4DIR`) |
| KAT | 기지정답 테스트: 백엔드가 시작 시 재현해야 할 고정 벡터, 못 하면 실행을 거부 |
| fail-closed | 추측 대신 거부: 불가능한 입력은 즉흥으로 넘어가는 대신 큰 소리로 작업을 멈춤 |

## 읽는 길(코드를 배우고 싶다면)

1. 이 README — 시스템의 형태.
2. [`vidi-kernels/`](https://github.com/vidichain/vidi-kernels/) — 판정 루프(`mine_8b.rs`): 모든 채굴기와 검증자가 비트 단위로 재현해야 할 계산.
3. [`tools/gen_mine_8b_net.py`](tools/gen_mine_8b_net.py) — 산출물의 조립 방법(먼저 헤더 주석을 읽을 것).
4. [`tools/mine_8b_net_tail.rs`](tools/mine_8b_net_tail.rs) — 네트워크 루프: 노드 RPC, 풀 클라이언트, 히트 제출, 검증 서버, 포워딩.
5. [`crates/vidi-mine/tests/`](crates/vidi-mine/tests/) — 산출물을 정직하게 지키는 핀(신선도 + 인자 면).
6. 형제 저장소: [`vidi-node/`](https://github.com/vidichain/vidi-node/)(체인 규칙), [`vidi-models/`](https://github.com/vidichain/vidi-models/)(가중치), [`vidi-pool/`](https://github.com/vidichain/vidi-pool/)(풀 채굴), [`vidi-scan/`](https://github.com/vidichain/vidi-scan/)(체인 구경), [`vidi-wallet/`](https://github.com/vidichain/vidi-wallet/)(키와 결제).

## 채굴기가 거부하는 것들(fail-closed 면)

- 불가능한 템플릿 난이도(`[1, BITS_MAX]` 밖의 비트 수) — 채굴할 수 없는 체인을 채굴하는 대신 라운드를 거부.
- 노드가 거부한 seal: 선두 후보를 이분 탐색(낡은 항목 하나는 몇 라운드의 손해일 뿐, 배치의 에스크로가 아님) — 그리고 그것을 촉발하는 것은 **노드 기원**의 거부뿐; 로컬 파스 실패는 seal 메모리를 건드리지 않고 라운드를 건너뜀.
- 어떤 네트워크 면에서든 뒤틀린 hex(팁 해시, 템플릿 prev, 검증/스폿체크 필드): 그 피어에 타입 붙은 거부 또는 큰 소리의 라운드 건너뜀 — 프로세스 종료는 결코, 원격 데이터에 대한 panic도 결코 없음.
- 손상된 채굴 로그 줄: 적재 시 큰 소리로 건너뜀(정직한 과소 계상은 에스크로를 잃고; 과대 계상은 모든 것을 잃는다 — 메모리는 안전한 쪽으로 잘못되게 됨).
- seal/vouch가 바이트 단위로 재인코딩되지 않는 템플릿: 타입 붙은 라운드 건너뜀(인코더 어긋남은 버전 문제지, 크래시가 아님).

## 릴리스 패키지

`tools/make_release_packages.ps1`(Windows)과 `tools/make_release_packages.sh`(Linux)는 각각 CUDA 활성 릴리스 빌드에서 인스톨러 하나를 만듭니다:

- `vidi-mine-<version>-x64.msi` — Windows Installer 데이터베이스(x64), 표준 마법사로 `Program Files\vidi-mine`에 설치.
- `vidi-mine_<version>-1_amd64.deb` — Debian 패키지(amd64), `/usr/bin/mine_8b_net`과 `/usr/share/doc/vidi-mine/` 아래 문서를 설치.

모든 인스톨러는 `BUILD-INFO.txt`(git 커밋, 툴체인 버전, 백엔드 매트릭스)를 싣고 나가므로, 각 다운로드를 그것을 빌드한 정확한 트리까지 추적할 수 있습니다. 모델 가중치는 **어떤 인스톨러의 일부도 아닙니다** — 그것들은 [`vidi-models`](https://github.com/vidichain/vidi-models/)(`fetch` 후 `verify`)를 통해 별도로 버전 관리되고 해시 앵커되며, 채굴기가 시작하기 전에 갖춰집니다. CUDA 커널은 sm_86 / sm_89 / sm_120(RTX 30 / 40 / 50 시리즈)을 커버합니다; 그 외의 것은 추측하는 대신 시작 시 fail-closed가 되고, WGSL 참조 백엔드는 이식 가능한 폴백으로 남습니다.

## 라이선스

Apache-2.0 — [`LICENSE`](LICENSE)와 서드파티 [`NOTICE`](NOTICE) 참조.

**이 코드를 사용한다면**, Apache-2.0은 여러분 자신의 변경을 공개하지 않고도 — 클로즈드 소스와 상용 제품을 포함해 — 사용, 수정, 재배포를 허합니다. 그 보답으로, 귀속을 보이는 상태로 유지하세요: [`LICENSE`](LICENSE)와 [`NOTICE`](NOTICE)를 코드와 함께 싣고, 손으로 쓴 소스 파일 안의 저작권/SPDX 고지를 지키며(제너레이터가 동결하는 두 입력은 동봉된 [`LICENSE`](LICENSE)가 커버합니다), 변경한 파일에는 표시를 남기세요. 제품 UI나 마케팅에서 VIDI를 크레딧할 필요는 없습니다; 의무는 배포되는 코드에 붙습니다. 여러분의 제품이 공식인 것처럼 VIDI라는 이름이나 로고를 쓸 수는 없습니다.

---

> 번역 노트: 이 번역은 2026-12-13자 영문 README([English](README.md))와 동기화됩니다. 영문 원문이 정본이며, 번역은 그것을 따릅니다.
