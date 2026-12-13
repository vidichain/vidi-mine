# vidi-mine — o minerador GPU para VIDI

**Português** · [English](README.md) · [العربية](README.ar.md) · [Bahasa Indonesia](README.id.md) · [Deutsch](README.de.md) · [Ελληνικά](README.el.md) · [Español](README.es.md) · [简体中文](README.zh.md) · [Hrvatski](README.hr.md) · [עברית](README.he.md) · [Français](README.fr.md) · [Italiano](README.it.md) · [日本語](README.ja.md) · [Nederlands](README.nl.md) · [한국어](README.ko.md) · [Polski](README.pl.md) · [Русский](README.ru.md) · [Română](README.ro.md) · [Türkçe](README.tr.md) · [Slovenčina](README.sk.md) · [Svenska](README.sv.md)

Minea VIDI em GPUs de consumo: o trabalho de mineração é uma passagem direta int8 real de um
Transformer na GPU, e cada bloco é verificado porque pares o recalculam de forma bit a bit exata.
Este é o aplicativo de mineração do projeto de lançamento justo VIDI; a base de kernels do loop de
julgamento vive em [`vidi-kernels/`](https://github.com/vidichain/vidi-kernels/) e as regras da cadeia em
[`vidi-node/`](https://github.com/vidichain/vidi-node/).

> **Mine on the level. AI work, human vidi.**

Os tokens da testnet não têm valor.

## O panorama geral

A VIDI lança de forma justa: sem pré-mineração, sem investidores, sem moedas de graça. A única
maneira de novas moedas entrarem em existência é a GPU de alguém fazer um trabalho real de IA — uma
passagem direta int8 de um Transformer — e a rede poder reexecutar exatamente esse trabalho para
confirmá-lo. Este repositório contém o programa que faz esse trabalho na sua GPU.

Três fatos definem o design:

- **O trabalho é real.** Uma tentativa de mineração é uma inferência genuína sobre um prompt
  determinístico, não um loop de hash com passos extras.
- **A verificação é a mesma computação.** Um bloco só é aceito depois que um verificador
  independente refaz a matemática bit a bit. Não há nada para confiar — apenas algo para
  recalcular.
- **A recompensa de bloco é dividida 70 / 30 / 0**: 70% para o minerador que encontrou o bloco,
  30% para os stakers, 0% para os desenvolvedores. Para sempre.

## Como funciona a mineração

Uma **unidade** de mineração é uma inferência honesta:

```
prev hash + miner id + nonce + height
        → PCG64 prompt (deterministic, no ML framework, no floats)
        → int8 forward pass (5 steps, 4 committed tokens)
        → token draws + digests
        → difficulty check (leading zero bits ≥ target)
```

Uma tentativa procede da seguinte forma:

1. Mistura a ponta da cadeia, o seu id de minerador, um nonce e a altura do bloco em um prompt
   determinístico (PCG64 — matemática inteira pura, sem framework de ML).
2. Executa a passagem direta int8 sobre esse prompt: 5 passos de decodificador, 4 tokens
   confirmados.
3. Extrai os tokens e calcula seus digests.
4. Compara o digest com a dificuldade: bits zero iniciais suficientes?

A maioria das unidades erra. Em um **acerto (hit)**, o minerador monta o bloco a partir do template
do nó, assina (ML-DSA-87) e envia (submit-confirm: o nó recalcula a passagem direta — pedindo a esta
GPU, quando está livre, que ajude a verificar o próprio bloco). A verificação é a mesma computação,
não uma checagem pontual: um verificador que não consiga refazer a matemática bit a bit não pode
aceitar o bloco.

O mesmo binário também serve um **verify RPC**: enquanto espera entre unidades, esta máquina
reverifica blocos remotos para a rede. Um contexto de GPU, trabalhos em série — primeiro a
mineração, a verificação nas janelas ociosas.

O minerador fala com três faces da rede:

```mermaid
flowchart LR
    M["mine_8b_net<br/>(your GPU)"]
    M -- "TN_NODE_RPC<br/>templates · hit submit" --> N["vidi-node"]
    M -- "TN_POOL_ADDR<br/>shares · hit relay · settlement" --> P["vidi-pool"]
    V["other verifiers"] -- "TN_MINER_RPC<br/>verify requests" --> M
```

## O que há neste repositório

| caminho | conteúdo |
|---|---|
| `crates/vidi-mine/src/bin/mine_8b_net.rs` | o código-fonte do binário do minerador (artefato gerado — nunca editar à mão) |
| `tools/gen_mine_8b_net.py` | o gerador — a única fonte do minerador |
| `tools/mine_8b_net_tail.rs` | o segmento do loop de rede que o gerador consome |
| `crates/vidi-mine/tests/p148_spawn_pins.rs` | pins: as faces dos argumentos são julgadas antes da inicialização de pack e GPU |
| `crates/vidi-mine/tests/gen_freshness.rs` | pins: o artefato está fresco em nível de bytes em relação ao gerador |
| `tools/miner-ctl` | operação de frota: iniciar / parar / status (apenas saída elegante, sem via de encerramento forçado) |
| `tools/gate_harness.py` | porta de parada elegante: detecção de parada <5s, saída limpa, sem panics |
| `tools/summarize_r3.py` | sumarizador A/B do estado de streaming (porta de exatidão bit a bit + veredito) |
| `tools/drive_r3.sh` | conduz os estados A/B e alimenta o sumarizador |

O binário do minerador é **gerado, não escrito** — a restrição que governa este código:

```mermaid
flowchart LR
    A["vidi-kernels:<br/>mine_8b.rs<br/>(frozen judge loop)"] --> G["tools/gen_mine_8b_net.py<br/>(mechanical generator)"]
    B["tools/mine_8b_net_tail.rs<br/>(network loop)"] --> G
    G --> C["mine_8b_net.rs<br/>(generated miner)"]
```

### A disciplina do gerador (por que você nunca edita o minerador à mão)

`crates/vidi-mine/src/bin/mine_8b_net.rs` é montado mecanicamente por
[`tools/gen_mine_8b_net.py`](tools/gen_mine_8b_net.py) a partir de duas entradas:

| entrada | o que é |
|---|---|
| `vidi-kernels/.../mine_8b.rs` | a base congelada do loop de julgamento (kernels WGSL, família de samplers, pow_seed, chacha20) — copiada literalmente, sem modificar |
| [`tools/mine_8b_net_tail.rs`](tools/mine_8b_net_tail.rs) | o fragmento do loop de rede que completa `main()`: RPC do nó, cliente de pool, envio de acertos, servidor de verificação, memória de selos, encaminhamento |

A geração impõe a invariante central: o loop de julgamento deve permanecer **bit a bit idêntico**
entre o minerador que minera e cada verificador que reconfere. O gerador
localiza cada segmento por **âncoras de conteúdo**, verifica que cada âncora ocorre exatamente uma
vez dentro de sua janela de busca, roda sondas de integridade de clones e varreduras de higiene, e
só então escreve o produto (verificar-antes-de-escrever: um assert disparado nunca deixa uma fonte
quebrada do minerador na árvore). A deriva do loop de julgamento quebra o gerador de forma ruidosa
em vez de mudar silenciosamente o que o minerador calcula.

Um teste de regressão fixa isso mecanicamente:
[`tests/gen_freshness.rs`](crates/vidi-mine/tests/gen_freshness.rs) roda o gerador em um diretório
temporário e compara byte a byte a saída com o artefato commitado — um artefato obsoleto deixa a
suíte de testes vermelha em vez de passar em git despercebida.

Regenerar e compilar:

```sh
python tools/gen_mine_8b_net.py && cargo build --release
# CUDA performance backend (optional; needs nvcc + a matching host toolchain):
cargo build --release --features cuda
```

Dependências de caminho entre workspaces (válidas dentro deste monorepo): `tnet-core`
(`vidi-node`), `pow2-pcg64` + `vidi-kernels-ref` + `kernels-cuda` opcional (`vidi-kernels`), Num clone independente, mantenha os checkouts dos repositórios irmãos ao lado deste repositório, nos caminhos que o manifesto referencia: `vidi-kernels`, `vidi-node` e `vidi-sdk` (para a suíte de testes). A face TLS do RPC do nó é uma inclusão em nível de arquivo, não um crate: o miner faz path-include de `transport_tls.rs` direto do checkout de `vidi-node`, então o mesmo irmão cobre.
`vidi-sdk` (dev-dependency: a face de conformidade de igualdade de bytes para o construtor forward-tx autocontido). A base congelada é
lida de `vidi-kernels` no momento da geração.

## Início rápido

1. Baixe e verifique o pacote de pesos e os fixtures com [`vidi-models`](https://github.com/vidichain/vidi-models/)
   (`fetch`, depois `verify`; ambos conferem os SHA256SUMS). O pacote é distribuído como artefato
   de release — nunca no git.
2. Gere e depois compile (veja acima).
3. Inicie um nó e anote o endereço `--rpc` dele. O padrão do nó é `127.0.0.1:9211`, enquanto este
   minerador usa por padrão `127.0.0.1:9111` — defina `TN_NODE_RPC` explicitamente; os dois valores padrão não coincidem.
4. Exporte `TN_PACK_DIR` e `TN_U4DIR`, e então execute `./target/release/mine_8b_net`.
5. A primeira execução lê o pacote inteiro e é limitada por I/O antes de ser limitada pela GPU —
   mantenha o pacote em um SSD, ou pré-aqueça o cache de páginas.

Pare com elegância tocando o arquivo sentinela `TN_STOP_FILE` — o minerador o confere no topo do
loop e em cada fronteira entre trabalhos na fila (os drenos de verify e spotcheck re-sondam, então
uma fila ocupada não consegue esconder um pedido de parada) — e deixe a unidade atual terminar.
Nunca mate à força um processo de GPU.

## Backends

| backend | o quê |
|---|---|
| `wgsl` | o núcleo de referência, qualquer fabricante, sem toolkit — **este é o padrão quando nada é definido** |
| `cuda` | o núcleo de desempenho NVIDIA; exigência explícita (uma porta KAT de inicialização falha de forma fechada — sem fallback silencioso para wgsl) |
| `auto` | tenta cuda e, se falhar, volta para wgsl com um WARN ruidoso (a única grafia com permissão de fazer fallback) |

Define-se com `--backend wgsl|cuda|auto` ou `TN_BACKEND` (a mesma face). Um `cuda` explícito
destrói toda a pilha de buffers WGSL na inicialização (~9 GB de buffers que o caminho CUDA nunca
toca) para que os dois nunca compartilhem a placa; `auto` mantém a pilha WGSL viva como seu
fallback, então em uma placa apertada ele roda ambos e a sonda revela o OOM como o fallback tipado
para wgsl.

Botões de runtime da VRAM (lidos pelo `kernels-cuda` linkado, todos desligados por padrão,
`=0`/`=false` desativa): `VRAM_LAYER_STREAM=1` transmite os pesos camada por camada por um staging
ancorado no host — a receita para placas de 8 GB (conjunto de trabalho medido ≈2.9 GiB; com
`VRAM_LAYER_HOST=pread` uma placa de 4 GB minera com ≈2.5 GiB por minerador). `VRAM_LOGITS_I32=1`
reduz à metade o workspace de logits. CUDA precisa de uma GPU NVIDIA de classe Turing ou mais nova.
A face WGSL não tem streaming — é o caminho de referência para 12 GB ou mais.

## Minerar solo vs minerar em um pool

Solo: sem `TN_POOL_ADDR` (não definido), cada bloco encontrado paga diretamente a carteira do
minerador — o loop é idêntico byte a byte ao comportamento anterior ao pool.

Pool: defina `TN_POOL_ADDR` (um `host:port`) e o minerador cuida de shares, retransmissão de
acertos, respostas a spot-checks e encaminhamento de liquidações. A mecânica:

- cada unidade que supera o alvo de share do pool é reportada como uma **participação (share)**
  (crédito pro-rata sobre os 70% da coinbase de minerador da rodada);
- um **acerto (hit)** de bloco é retransmitido pelo pool, o que abre uma **obrigação** de
  liquidação — o minerador então encaminha a coinbase dessa rodada para a carteira do pool com um
  pagamento de custeio por vez, e o reporta;
- a obrigação sobrevive a uma queda de conexão: ao reconectar, o minerador re-reporta os pagamentos
  em voo com seus tx ids originais, e as respostas do pool são idempotentes (já custeada / já paga /
  rodada desconhecida são todas benignas);
- cinco falhas reais de encaminhamento consecutivas colocam o encaminhador em um estado de
  intervenção manual — ele para em vez de acumular mais strikes.

Com `TN_POOL_WALLET`, a saudação inicial (hello) carrega um compromisso de encaminhamento assinado;
se o pool o recusar, o minerador tenta de novo sem ele e fica na contabilidade solo, de forma
ruidosa.

## Verificar os outros (o verify RPC)

O minerador escuta em `TN_MINER_RPC` (padrão `127.0.0.1:9121`) e responde a pedidos
`{"verify":{seed,nonce,height,miner}}` com um veredito de recálculo **assinado** (a chave ML-DSA-87
assina a resposta em três domínios independentes: o próprio veredito, uma alegação sobre o pack em
execução e um recibo de reexecução que carrega toda a entrada para que um terceiro possa reexecutar
e comparar). Pedidos malformados recebem uma recusa tipada — eles nunca matam o minerador. A fila de
trabalhos tem limite (16; além disso: uma resposta de ocupado), as conexões são limitadas e as
linhas são limitadas a 1 MiB.

## Referência de execução

| env | significado |
|---|---|
| `TN_PACK_DIR` | diretório do pacote de pesos int8 (artefato de release, não está no git) |
| `TN_U4DIR` | diretório dos fixtures de mineração (artefato de release, não está no git) |
| `TN_NODE_RPC` | endpoint RPC do nó (padrão `127.0.0.1:9111`; o `--rpc` padrão do nó é `9211`, então defina isso explicitamente) |
| `TN_MINER_RPC` | endereço de escuta local do verify-RPC (padrão `127.0.0.1:9121`) |
| `TN_MINER_ID` | rótulo do minerador (padrão: o hostname) |
| `TN_KEY` | arquivo de chave do minerador (segredo ML-DSA-87 de 4896 bytes; gerado automaticamente; nunca commitar — `*.key` está no git-ignore) |
| `TN_STOP_FILE` | arquivo sentinela de parada elegante (topo do loop + cada fronteira entre trabalhos na fila) |
| `TN_POOL_ADDR` | endpoint do pool `host:port` — não definido = solo |
| `TN_POOL_WALLET` | carteira do pool para a qual suas coinbases liquidadas são encaminhadas automaticamente (o compromisso assinado viaja no hello) |
| `TN_NODE_TLS` | `1`/`true` disca o nó pelo transporte TLS próprio do nó; não definido = texto puro; qualquer outro valor sai com código 2 |
| `TN_NODE_PIN` | impressões digitais de certificado separadas por vírgulas (SHA256, hex) exigidas por essa face TLS; vazio = a política de identidade de rede do transporte |
| `TN_VERIFY_HEARTBEAT` | transmite quadros de progresso `{"vrb"}` durante o recálculo de verificação — **ativado por padrão**; o nó rearma sua janela de silêncio a cada quadro (caso contrário, uma GPU lenta perde seu voto na janela de silêncio de 90s). Defina `0`/`false` apenas para um nó anterior ao loop de linhas que não consegue pular linhas de progresso |
| `M8NET_ALIVE_SECS` | intervalo do batimento de vivacidade (padrão `300`): `M8NET alive tip=<h> hits=<n>` é impresso no topo do loop **e dentro dos drenos de verify/spotcheck**, então o mtime do log reflete vivacidade mesmo com o nó caído ou um acerto em voo |
| `TN_BACKEND` | `wgsl` (padrão) / `cuda` / `auto` — veja Backends acima |
| `TN_SEAL_TRIGGER` | constrói um selo a cada N blocos vencidos (padrão `16`, piso `1`) |
| `TN_SEAL_REBUILD` | `0` desativa a reconstrução de fixtures autoritativa pela cadeia na inicialização |
| `TN_HIT_SUBMIT_ATTEMPTS` | orçamento de tentativas de envio por acerto, 1..=5 (padrão `3`; backoff 2/4/8s) |
| `TN_HIT_REPLY_QUIET_S` | segundos que a resposta a um acerto pode ficar em silêncio antes de a tentativa contar como morta (padrão `12`, limitado a 1..=600) |

Sinalizadores: `--print-pk` imprime a chave pública do minerador + endereço e sai;
`--backend wgsl|cuda|auto` (a mesma face que `TN_BACKEND`). As portas internas de debug `TN_B2C_TRACE` /
`TN_B2C_DUMP_L1` e os botões de trace lado kernels `VRAM_*` / `P1_*` / `P2_*` existem no binário,
mas são faces de diagnóstico, não botões de operação.

Códigos de saída: `0` limpo; `1` recusa local tipada; `2` argumento inválido ou configuração TLS
(julgado em milissegundos, antes de qualquer inicialização de GPU); `3` falha de KAT/carga do CUDA
(cuda explícito nunca faz fallback); `4` problema de chave/ACL; `5`–`7` falhas de codificação /
face-wire / construção de selo — todas ruidosas, todas antes ou entre rodadas.

## Glossário

| termo | significado |
|---|---|
| unidade | uma tentativa de mineração: uma inferência int8 completa e honesta sobre um prompt derivado do nonce |
| prompt | a entrada que a unidade processa, derivada deterministicamente de prev hash + miner id + nonce + height (PCG64) |
| acerto (hit) | uma unidade cujo digest de saída supera a dificuldade da rede (bits zero iniciais suficientes) |
| dificuldade | o número de bits zero iniciais que o digest de um acerto deve mostrar; definido pela cadeia e reajustado com o tempo |
| participação (share) | uma unidade que supera o alvo de share do pool (mais baixo) — prova de trabalho contribuída para a rodada do pool |
| template | o esqueleto de bloco que o nó entrega ao minerador; uma unidade vencedora é montada nele |
| coinbase | a saída de moedas novas do bloco: 70% minerador / 30% stakers / 0% desenvolvedores, para sempre |
| selo | a estrutura de memória que o minerador constrói a cada `TN_SEAL_TRIGGER` blocos vencidos e que o nó confere |
| escrow | moedas que um bloco selado retém até um selo posterior provar que a memória de mineração é honesta |
| submit-confirm | o nó só aceita um acerto depois de recalcular a passagem direta de forma bit-exata |
| verify RPC | o pequeno servidor do minerador (`TN_MINER_RPC`) que responde pedidos de recálculo com vereditos assinados |
| spot-check | uma sonda leve confirmando que um minerador realmente executa a computação que alega |
| encaminhador (forwarder) | o componente que liquida um acerto em pool pagando a coinbase da rodada à carteira do pool |
| loop de julgamento | o núcleo de computação congelado (em `vidi-kernels`) que define o que todo minerador e verificador calcula |
| pacote de pesos (weight pack) | os pesos int8 do modelo — um artefato de release via `vidi-models`, ancorado por hash, nunca no git |
| fixtures | as entradas de mineração por altura que a cadeia deriva (`TN_U4DIR`) |
| KAT | teste de resposta conhecida: vetores fixos que os backends devem reproduzir na inicialização ou se recusar a rodar |
| fail-closed | recusar em vez de adivinhar: entrada impossível para a operação de forma ruidosa em vez de improvisar |

## Trilha de leitura (se você quiser aprender o código)

1. Este README — a forma do sistema.
2. [`vidi-kernels/`](https://github.com/vidichain/vidi-kernels/) — o loop de julgamento (`mine_8b.rs`): a computação que todo
   minerador e verificador deve reproduzir de forma bit-exata.
3. [`tools/gen_mine_8b_net.py`](tools/gen_mine_8b_net.py) — como o artefato é montado (leia os
   comentários do cabeçalho primeiro).
4. [`tools/mine_8b_net_tail.rs`](tools/mine_8b_net_tail.rs) — o loop de rede: RPC do nó, cliente de
   pool, envio de acertos, servidor de verificação, encaminhamento.
5. [`crates/vidi-mine/tests/`](crates/vidi-mine/tests/) — os pins que mantêm o artefato honesto
   (frescor + faces de argumentos).
6. Irmãos: [`vidi-node/`](https://github.com/vidichain/vidi-node/) (regras da cadeia),
   [`vidi-models/`](https://github.com/vidichain/vidi-models/) (pesos),
   [`vidi-pool/`](https://github.com/vidichain/vidi-pool/) (mineração em pool),
   [`vidi-scan/`](https://github.com/vidichain/vidi-scan/) (acompanhe a cadeia),
   [`vidi-wallet/`](https://github.com/vidichain/vidi-wallet/) (chaves e pagamentos).

## O que o minerador recusa (faces fail-closed)

- Dificuldade de template impossível (bits fora de `[1, BITS_MAX]`) — recusa a rodada em vez de
  minear uma cadeia imininável.
- Um selo que o nó recusa: bisseção do candidato da frente (uma entrada obsoleta custa algumas
  rodadas, não o escrow do lote) — e só uma recusa de **origem do nó** dispara isso; falhas locais
  de parse pulam a rodada em vez de tocar a memória de selos.
- Hex malformado em qualquer face de rede (tip hash, prev do template, campos de
  verify/spotcheck): recusa tipada àquele peer ou um pulo de rodada ruidoso — nunca uma saída do
  processo, nunca um panic por dados remotos.
- Linhas danificadas do log minerado: puladas de forma ruidosa no carregamento (uma subcontagem
  honesta custa escrow; uma supercontagem custa tudo — a memória falha para o lado seguro).
- Um template cujos selos/vouches não se recodificam byte a byte: pulo de rodada tipado (o desvio
  do codificador é um problema de versão, não um crash).

## Pacotes de release

`tools/make_release_packages.ps1` (Windows) e `tools/make_release_packages.sh`
(Linux) produzem cada um um instalador a partir de uma build de release com CUDA:

- `vidi-mine-<version>-x64.msi` — banco de dados do Windows Installer (x64), instala em
  `Program Files\vidi-mine` por um assistente padrão.
- `vidi-mine_<version>-1_amd64.deb` — pacote Debian (amd64), instala `/usr/bin/mine_8b_net` mais
  documentação sob `/usr/share/doc/vidi-mine/`.

Cada instalador traz um `BUILD-INFO.txt` (commit do git, versões da toolchain, matriz de backends)
para que cada download possa ser rastreado até a árvore exata que o construiu. Os pesos do modelo
**não** fazem parte de nenhum instalador — eles são versionados e ancorados por hash separadamente
por meio do [`vidi-models`](https://github.com/vidichain/vidi-models/) (`fetch`, depois `verify`) antes de o minerador
iniciar. Os kernels CUDA cobrem sm_86 / sm_89 / sm_120 (séries RTX 30 / 40 / 50); qualquer outra
coisa falha de forma fechada na inicialização em vez de adivinhar, e o backend de referência WGSL
continua sendo o fallback portátil.

## Licença

Apache-2.0 — veja [`LICENSE`](LICENSE) e o [`NOTICE`](NOTICE) de terceiros.

**Se você usa este código**, a Apache-2.0 permite usar, modificar e redistribuir — inclusive em
produtos fechados e comerciais — sem publicar suas próprias mudanças. Em troca, mantenha a
atribuição visível: distribua o [`LICENSE`](LICENSE) e o [`NOTICE`](NOTICE) junto com o código,
mantenha os avisos de copyright/SPDX nos arquivos-fonte escritos à mão (as duas entradas congeladas
pelo gerador estão cobertas pelo [`LICENSE`](LICENSE) incluído) e marque os arquivos que você
mudou. Você não precisa creditar a VIDI na interface ou no marketing do seu produto; a obrigação se
apoia no código distribuído. Você não pode usar o nome ou o logo da VIDI como se o seu produto fosse
oficial.

---

> Nota de tradução: esta tradução está sincronizada com o texto em [English](README.md), datado de 2026-12-13. O texto em inglês é o canônico; as traduções o seguem.
