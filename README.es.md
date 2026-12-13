# vidi-mine — el minero GPU para VIDI

**Español** · [English](README.md) · [العربية](README.ar.md) · [Bahasa Indonesia](README.id.md) · [Deutsch](README.de.md) · [Ελληνικά](README.el.md) · [简体中文](README.zh.md) · [Hrvatski](README.hr.md) · [עברית](README.he.md) · [Français](README.fr.md) · [Italiano](README.it.md) · [日本語](README.ja.md) · [Nederlands](README.nl.md) · [한국어](README.ko.md) · [Polski](README.pl.md) · [Português](README.pt.md) · [Русский](README.ru.md) · [Română](README.ro.md) · [Türkçe](README.tr.md) · [Slovenčina](README.sk.md) · [Svenska](README.sv.md)

Mina VIDI en GPUs de consumo: el trabajo de minería es una pasada hacia adelante int8 real de un
Transformer en la GPU, y cada bloque se verifica porque otros pares lo recalculan de forma bit a bit
exacta. Esta es la aplicación de minería del proyecto de lanzamiento justo VIDI; la base de kernels
del bucle de juicio vive en [`vidi-kernels/`](https://github.com/vidichain/vidi-kernels/) y las reglas de la cadena en
[`vidi-node/`](https://github.com/vidichain/vidi-node/).

> **Mine on the level. AI work, human vidi.**

Los tokens del testnet no tienen valor.

## El panorama general

VIDI lanza de forma justa: sin preminería, sin inversores, sin monedas gratis. La única forma en que
existen monedas nuevas es que la GPU de alguien haga un trabajo real de IA — una pasada hacia
adelante int8 de un Transformer — y que la red pueda reejecutar ese trabajo exacto para confirmarlo.
Este repositorio contiene el programa que hace ese trabajo en tu GPU.

Tres hechos definen el diseño:

- **El trabajo es real.** Un intento de minería es una inferencia genuina sobre un prompt
  determinista, no un bucle de hash con pasos extra.
- **La verificación es la misma computación.** Un bloque se acepta solo después de que un
  verificador independiente rehace la matemática bit a bit. No hay nada que confiar — solo algo
  que recalcular.
- **La recompensa de bloque se reparte 70 / 30 / 0**: 70% para el minero que encontró el bloque,
  30% para los stakers, 0% para los desarrolladores. Para siempre.

## Cómo funciona la minería

Una **unidad** de minería es una inferencia honesta:

```
prev hash + miner id + nonce + height
        → PCG64 prompt (deterministic, no ML framework, no floats)
        → int8 forward pass (5 steps, 4 committed tokens)
        → token draws + digests
        → difficulty check (leading zero bits ≥ target)
```

Un intento procede de la siguiente manera:

1. Mezcla la punta de la cadena, tu id de minero, un nonce y la altura del bloque en un prompt
   determinista (PCG64 — matemática entera pura, sin framework de ML).
2. Ejecuta la pasada hacia adelante int8 sobre ese prompt: 5 pasos de decodificador, 4 tokens
   confirmados.
3. Extrae los tokens y calcula sus digests.
4. Compara el digest con la dificultad: ¿suficientes bits cero iniciales?

La mayoría de las unidades fallan. En un **acierto (hit)**, el minero arma el bloque a partir de la
plantilla del nodo, lo firma (ML-DSA-87) y lo envía (submit-confirm: el nodo recalcula la pasada
hacia adelante — pidiéndole a esta GPU, cuando está libre, que ayude a verificar su propio bloque).
La verificación es la misma computación, no una comprobación al vuelo: un verificador que no pueda
rehacer la matemática bit a bit no puede aceptar el bloque.

El mismo binario también sirve un **verify RPC**: mientras espera entre unidades, esta máquina
reverifica bloques remotos para la red. Un contexto de GPU, trabajos en serie — primero la minería,
la verificación en las ventanas libres.

El minero habla con tres caras de la red:

```mermaid
flowchart LR
    M["mine_8b_net<br/>(your GPU)"]
    M -- "TN_NODE_RPC<br/>templates · hit submit" --> N["vidi-node"]
    M -- "TN_POOL_ADDR<br/>shares · hit relay · settlement" --> P["vidi-pool"]
    V["other verifiers"] -- "TN_MINER_RPC<br/>verify requests" --> M
```

## Qué hay en este repositorio

| ruta | contenido |
|---|---|
| `crates/vidi-mine/src/bin/mine_8b_net.rs` | el código fuente del binario del minero (artefacto generado — nunca editar a mano) |
| `tools/gen_mine_8b_net.py` | el generador — la única fuente del minero |
| `tools/mine_8b_net_tail.rs` | el segmento del bucle de red que consume el generador |
| `crates/vidi-mine/tests/p148_spawn_pins.rs` | pins: las caras de los argumentos se juzgan antes de inicializar pack y GPU |
| `crates/vidi-mine/tests/gen_freshness.rs` | pins: el artefacto está fresco a nivel de bytes frente al generador |
| `tools/miner-ctl` | operación de flota: iniciar / detener / estado (solo salida elegante, sin vía de terminación forzada) |
| `tools/gate_harness.py` | compuerta de parada elegante: detección de parada <5s, salida limpia, sin panics |
| `tools/summarize_r3.py` | resumidor A/B del estado de streaming (compuerta de exactitud bit a bit + veredicto) |
| `tools/drive_r3.sh` | conduce los estados A/B y alimenta al resumidor |

El binario del minero está **generado, no escrito** — la restricción que gobierna este
código:

```mermaid
flowchart LR
    A["vidi-kernels:<br/>mine_8b.rs<br/>(frozen judge loop)"] --> G["tools/gen_mine_8b_net.py<br/>(mechanical generator)"]
    B["tools/mine_8b_net_tail.rs<br/>(network loop)"] --> G
    G --> C["mine_8b_net.rs<br/>(generated miner)"]
```

### La disciplina del generador (por qué nunca se edita el minero a mano)

`crates/vidi-mine/src/bin/mine_8b_net.rs` se ensambla mecánicamente con
[`tools/gen_mine_8b_net.py`](tools/gen_mine_8b_net.py) a partir de dos entradas:

| entrada | qué es |
|---|---|
| `vidi-kernels/.../mine_8b.rs` | la base congelada del bucle de juicio (kernels WGSL, familia de samplers, pow_seed, chacha20) — copiada literalmente, sin modificar |
| [`tools/mine_8b_net_tail.rs`](tools/mine_8b_net_tail.rs) | el fragmento del bucle de red que completa `main()`: RPC del nodo, cliente de pool, envío de aciertos, servidor de verificación, memoria de sellos, reenvío |

La generación hace cumplir la invariante central: el bucle de juicio debe permanecer **bit a bit
idéntico** entre el minero que mina y cada verificador que recalcula. El generador localiza cada
segmento por **anclas de contenido**, verifica que cada ancla aparezca exactamente una vez dentro
de su ventana de búsqueda, ejecuta sondas de integridad de clones y escaneos de higiene, y solo
entonces escribe el producto (verificar-antes-de-escribir: un assert disparado nunca deja una
fuente rota del minero en el árbol). La deriva del bucle de juicio rompe el generador de forma
ruidosa en lugar de cambiar silenciosamente lo que el minero calcula.

Una prueba de regresión fija esto mecánicamente:
[`tests/gen_freshness.rs`](crates/vidi-mine/tests/gen_freshness.rs) ejecuta el generador en un
directorio temporal y compara byte a byte la salida contra el artefacto comprometido — un artefacto
obsoleto vuelve roja la suite de pruebas en lugar de colarse en git sin que nadie lo note.

Regenerar y compilar:

```sh
python tools/gen_mine_8b_net.py && cargo build --release
# CUDA performance backend (optional; needs nvcc + a matching host toolchain):
cargo build --release --features cuda
```

Dependencias de ruta entre workspaces (válidas dentro de este monorepo): `tnet-core`
(`vidi-node`), `pow2-pcg64` + `vidi-kernels-ref` + `kernels-cuda` opcional (`vidi-kernels`), En un clon independiente, mantén los checkouts hermanos junto a este repositorio, en las rutas que referencia el manifiesto: `vidi-kernels`, `vidi-node` y `vidi-sdk` (para la suite de pruebas). La cara TLS del RPC del nodo es una inclusión a nivel de archivo, no un crate: el minero hace path-include de `transport_tls.rs` directamente desde el checkout de `vidi-node`, así que el mismo hermano lo cubre.
`vidi-sdk` (dev-dependency: la cara de conformidad de igualdad de bytes para el constructor forward-tx autocontenido). La base congelada se lee de
`vidi-kernels` en el momento de la generación.

## Inicio rápido

1. Descarga y verifica el paquete de pesos y los fixtures con [`vidi-models`](https://github.com/vidichain/vidi-models/)
   (`fetch`, luego `verify`; ambos comprueban los SHA256SUMS). El paquete se distribuye como
   artefacto de release — nunca en git.
2. Genera y luego compila (ver arriba).
3. Arranca un nodo y anota su dirección `--rpc`. El valor por defecto del nodo es `127.0.0.1:9211`,
   mientras que este minero usa por defecto `127.0.0.1:9111` — configura `TN_NODE_RPC`
   explícitamente; los dos valores por defecto no coinciden.
4. Exporta `TN_PACK_DIR` y `TN_U4DIR`, y luego ejecuta `./target/release/mine_8b_net`.
5. La primera ejecución lee el pack completo y está limitada por I/O antes de estar limitada por la
   GPU — mantén el pack en un SSD, o precalienta la caché de páginas.

Detén con elegancia tocando el archivo centinela `TN_STOP_FILE` — el minero lo comprueba al inicio
del bucle y en cada frontera entre trabajos en cola (los drenajes de verificación y spotcheck
vuelven a sondear, así que una cola ocupada no puede esconder una petición de parada) — y deja que
la unidad en curso termine. Nunca mates a la fuerza un proceso de GPU.

## Backends

| backend | qué |
|---|---|
| `wgsl` | el núcleo de referencia, cualquier fabricante, sin toolkit — **este es el valor por defecto cuando no se configura nada** |
| `cuda` | el núcleo de rendimiento NVIDIA; requiere selección explícita (una compuerta KAT de arranque falla de forma cerrada — sin fallback silencioso a wgsl) |
| `auto` | prueba cuda y, si falla, vuelve a wgsl con un WARN ruidoso (la única grafía que tiene permiso de hacer fallback) |

Se configura con `--backend wgsl|cuda|auto` o `TN_BACKEND` (la misma cara). Un `cuda` explícito
destruye toda la pila de buffers WGSL al arrancar (~9 GB de buffers que la ruta CUDA jamás toca)
para que ambos nunca compartan la tarjeta; `auto` mantiene viva la pila WGSL como su fallback, así
que en una tarjeta justa de memoria ejecuta ambos y la sonda reporta el OOM como el fallback tipado
a wgsl.

Perillas de VRAM en tiempo de ejecución (las lee el `kernels-cuda` enlazado, todas apagadas por
defecto, `=0`/`=false` desactiva): `VRAM_LAYER_STREAM=1` transmite los pesos capa por capa a través
de un staging anclado en el host — la receta para tarjetas de 8 GB (conjunto de trabajo medido
≈2.9 GiB; con `VRAM_LAYER_HOST=pread` una tarjeta de 4 GB mina con ≈2.5 GiB por minero).
`VRAM_LOGITS_I32=1` reduce a la mitad el workspace de logits. CUDA necesita una GPU NVIDIA de clase
Turing o más nueva. La cara WGSL no tiene streaming — es la ruta de referencia para 12 GB o más.

## Minar en solitario vs minar en un pool

Solitario: sin definir `TN_POOL_ADDR`, cada bloque encontrado paga directamente a la billetera del
minero — el bucle es idéntico byte a byte al comportamiento previo al pool.

Pool: define `TN_POOL_ADDR` (un `host:port`) y el minero gestiona shares, retransmisión de aciertos,
respuestas a spot-checks y reenvío de liquidaciones. La mecánica:

- cada unidad que supera el objetivo de share del pool se reporta como una **participación (share)**
  (crédito pro-rata sobre el 70% de coinbase para mineros de la ronda);
- un **acierto (hit)** de bloque se retransmite a través del pool, lo que abre una **obligación** de
  liquidación — el minero entonces reenvía la coinbase de esa ronda a la billetera del pool con un
  pago de financiamiento a la vez, y lo reporta;
- la obligación sobrevive a un corte de conexión: al reconectar, el minero vuelve a reportar los
  pagos en vuelo con sus tx ids originales, y las respuestas del pool son idempotentes (ya
  financiada / ya pagada / ronda desconocida son todas benignas);
- cinco fallos reales de reenvío consecutivos ponen al reenviador en un estado de intervención
  manual — se detiene en lugar de acumular más strikes.

Con `TN_POOL_WALLET`, el saludo inicial (hello) lleva un compromiso de reenvío firmado; si el pool
lo rechaza, el minero reintenta sin él y se queda en contabilidad en solitario, de forma ruidosa.

## Verificar a otros (el verify RPC)

El minero escucha en `TN_MINER_RPC` (por defecto `127.0.0.1:9121`) y responde a las peticiones
`{"verify":{seed,nonce,height,miner}}` con un veredicto de recálculo **firmado** (la clave
ML-DSA-87 firma la respuesta a través de tres dominios independientes: el veredicto mismo, una
afirmación sobre el pack en ejecución y un recibo de reejecución que porta toda la entrada para que
un tercero pueda reejecutar y comparar). Las peticiones malformadas reciben un rechazo tipado —
jamás matan al minero. La cola de trabajos tiene límite (16; más allá: una respuesta de ocupado),
las conexiones están topadas y las líneas se limitan a 1 MiB.

## Referencia de ejecución

| env | significado |
|---|---|
| `TN_PACK_DIR` | directorio del paquete de pesos int8 (artefacto de release, no está en git) |
| `TN_U4DIR` | directorio de los fixtures de minería (artefacto de release, no está en git) |
| `TN_NODE_RPC` | endpoint RPC del nodo (por defecto `127.0.0.1:9111`; el `--rpc` por defecto del nodo es `9211`, así que configúralo explícitamente) |
| `TN_MINER_RPC` | dirección de escucha local del verify-RPC (por defecto `127.0.0.1:9121`) |
| `TN_MINER_ID` | etiqueta del minero (por defecto, el nombre del host) |
| `TN_KEY` | archivo de clave del minero (secreto ML-DSA-87 de 4896 bytes; se genera automáticamente; nunca lo subas — `*.key` está en git-ignore) |
| `TN_STOP_FILE` | archivo centinela de parada elegante (inicio del bucle + cada frontera entre trabajos en cola) |
| `TN_POOL_ADDR` | endpoint del pool `host:port` — sin definir = solitario |
| `TN_POOL_WALLET` | billetera del pool a la que tus coinbases liquidadas se reenvían automáticamente (el compromiso firmado viaja en el hello) |
| `TN_NODE_TLS` | `1`/`true` dializa el nodo a través del transporte TLS propio del nodo; sin definir = texto plano; cualquier otro valor sale con código 2 |
| `TN_NODE_PIN` | huellas digitales de certificado separadas por comas (SHA256, hex) que exige esa cara TLS; vacío = la política de identidad de red del transporte |
| `TN_VERIFY_HEARTBEAT` | transmite marcos de progreso `{"vrb"}` durante el recálculo de verificación — **activado por defecto**; el nodo rearma su ventana de silencio con cada marco (de lo contrario, una GPU lenta pierde su voto en la ventana de silencio de 90s). Establezca `0`/`false` solo para un nodo anterior al bucle de líneas que no puede omitir líneas de progreso |
| `M8NET_ALIVE_SECS` | intervalo del latido de vivacidad (por defecto `300`): `M8NET alive tip=<h> hits=<n>` se imprime al inicio del bucle **y dentro de los drenajes de verify/spotcheck**, así que el mtime del log refleja vivacidad aunque el nodo esté caído o haya un acierto en vuelo |
| `TN_BACKEND` | `wgsl` (por defecto) / `cuda` / `auto` — ver Backends arriba |
| `TN_SEAL_TRIGGER` | construye un sello cada N bloques ganados (por defecto `16`, mínimo `1`) |
| `TN_SEAL_REBUILD` | `0` desactiva la reconstrucción de fixtures autoritativa por la cadena al arrancar |
| `TN_HIT_SUBMIT_ATTEMPTS` | presupuesto de reintentos al enviar un acierto, 1..=5 (por defecto `3`; backoff 2/4/8s) |
| `TN_HIT_REPLY_QUIET_S` | segundos que la respuesta a un acierto puede quedarse callada antes de dar el intento por muerto (por defecto `12`, acotado 1..=600) |

Banderas: `--print-pk` imprime la clave pública del minero + dirección y sale;
`--backend wgsl|cuda|auto` (la misma cara que `TN_BACKEND`). Las puertas internas de depuración `TN_B2C_TRACE` /
`TN_B2C_DUMP_L1` y las perillas de traza lado kernels `VRAM_*` / `P1_*` / `P2_*` existen en el
binario, pero son caras de diagnóstico, no perillas de operación.

Códigos de salida: `0` limpio; `1` rechazo local tipado; `2` argumento inválido o configuración TLS
(se juzga en milisegundos, antes de cualquier inicialización de GPU); `3` fallo de KAT/carga de
CUDA (un cuda explícito nunca hace fallback); `4` problema de clave/ACL; `5`–`7` fallos de
codificación / cara-wire / construcción de sello — todos ruidosos, todos antes o entre rondas.

## Glosario

| término | significado |
|---|---|
| unidad | un intento de minería: una inferencia int8 completa y honesta sobre un prompt derivado del nonce |
| prompt | la entrada que procesa la unidad, derivada de forma determinista de prev hash + miner id + nonce + height (PCG64) |
| acierto (hit) | una unidad cuyo digest de salida supera la dificultad de la red (suficientes bits cero iniciales) |
| dificultad | el número de bits cero iniciales que el digest de un acierto debe mostrar; lo fija la cadena y se reajusta con el tiempo |
| participación (share) | una unidad que supera el objetivo de share del pool (más bajo) — prueba de trabajo aportada a la ronda del pool |
| plantilla | el esqueleto de bloque que el nodo entrega al minero; una unidad ganadora se ensambla dentro |
| coinbase | la salida de monedas nuevas del bloque: 70% minero / 30% stakers / 0% desarrolladores, para siempre |
| sello | la estructura de memoria que el minero construye cada `TN_SEAL_TRIGGER` bloques ganados y que el nodo comprueba |
| escrow | monedas que un bloque sellado retiene hasta que un sello posterior prueba que la memoria de minería es honesta |
| submit-confirm | el nodo solo acepta un acierto después de recalcular la pasada hacia adelante de forma bit-exacta |
| verify RPC | el pequeño servidor del minero (`TN_MINER_RPC`) que responde peticiones de recálculo con veredictos firmados |
| spot-check | una sonda ligera que confirma que un minero realmente ejecuta la computación que dice ejecutar |
| reenviador (forwarder) | el componente que liquida un acierto en pool pagando la coinbase de la ronda a la billetera del pool |
| bucle de juicio | el núcleo de cómputo congelado (en `vidi-kernels`) que define lo que todo minero y verificador calcula |
| paquete de pesos (weight pack) | los pesos int8 del modelo — un artefacto de release vía `vidi-models`, anclado por hash, nunca en git |
| fixtures | las entradas de minería por altura que deriva la cadena (`TN_U4DIR`) |
| KAT | prueba de respuesta conocida: vectores fijos que los backends deben reproducir al arrancar o negarse a correr |
| fail-closed | rechazar antes que adivinar: una entrada imposible detiene la operación de forma ruidosa en vez de improvisar |

## Ruta de lectura (si quieres aprender el código)

1. Este README — la forma del sistema.
2. [`vidi-kernels/`](https://github.com/vidichain/vidi-kernels/) — el bucle de juicio (`mine_8b.rs`): la computación que todo
   minero y verificador debe reproducir de forma bit-exacta.
3. [`tools/gen_mine_8b_net.py`](tools/gen_mine_8b_net.py) — cómo se ensambla el artefacto (lee
   primero los comentarios de cabecera).
4. [`tools/mine_8b_net_tail.rs`](tools/mine_8b_net_tail.rs) — el bucle de red: RPC del nodo,
   cliente de pool, envío de aciertos, servidor de verificación, reenvío.
5. [`crates/vidi-mine/tests/`](crates/vidi-mine/tests/) — los pins que mantienen honesto el
   artefacto (frescura + caras de argumentos).
6. Hermanos: [`vidi-node/`](https://github.com/vidichain/vidi-node/) (reglas de la cadena),
   [`vidi-models/`](https://github.com/vidichain/vidi-models/) (pesos),
   [`vidi-pool/`](https://github.com/vidichain/vidi-pool/) (minería en pool),
   [`vidi-scan/`](https://github.com/vidichain/vidi-scan/) (observa la cadena),
   [`vidi-wallet/`](https://github.com/vidichain/vidi-wallet/) (claves y pagos).

## Lo que el minero rechaza (caras fail-closed)

- Dificultad de plantilla imposible (bits fuera de `[1, BITS_MAX]`) — rechaza la ronda en vez de
  minar una cadena inminable.
- Un sello que el nodo rechaza: bisección del candidato frontal (una entrada obsoleta cuesta unas
  rondas, no el escrow del lote) — y solo un rechazo de **origen del nodo** dispara eso; los fallos
  locales de parseo saltan la ronda sin tocar la memoria de sellos.
- Hex malformado en cualquier cara de red (tip hash, prev de plantilla, campos de
  verify/spotcheck): rechazo tipado a ese peer o un salto de ronda ruidoso — nunca una salida del
  proceso, nunca un panic por datos remotos.
- Líneas dañadas del log minado: se saltan de forma ruidosa al cargar (un subconteo honesto cuesta
  escrow; un sobreconteo lo cuesta todo — la memoria falla hacia el lado seguro).
- Una plantilla cuyos sellos/vouches no se re-codifican byte a byte: salto de ronda tipado (el
  desfase del codificador es un problema de versión, no un crash).

## Paquetes de publicación

`tools/make_release_packages.ps1` (Windows) y `tools/make_release_packages.sh`
(Linux) producen cada uno un instalador desde una build de release con CUDA:

- `vidi-mine-<version>-x64.msi` — base de datos de Windows Installer (x64), instala en
  `Program Files\vidi-mine` mediante un asistente estándar.
- `vidi-mine_<version>-1_amd64.deb` — paquete Debian (amd64), instala `/usr/bin/mine_8b_net` más
  documentación bajo `/usr/share/doc/vidi-mine/`.

Cada instalador trae un `BUILD-INFO.txt` (commit de git, versiones de la toolchain, matriz de
backends) para que cada descarga pueda rastrearse hasta el árbol exacto que la construyó. Los pesos
del modelo **no** forman parte de ningún instalador — se versionan y anclan por hash por separado a
través de [`vidi-models`](https://github.com/vidichain/vidi-models/) (`fetch`, luego `verify`) antes de arrancar el minero.
Los kernels CUDA cubren sm_86 / sm_89 / sm_120 (series RTX 30 / 40 / 50); cualquier otra cosa falla
de forma cerrada al arrancar en vez de adivinar, y el backend de referencia WGSL sigue siendo el
fallback portátil.

## Licencia

Apache-2.0 — ver [`LICENSE`](LICENSE) y el [`NOTICE`](NOTICE) de terceros.

**Si usas este código**, Apache-2.0 te permite usarlo, modificarlo y redistribuirlo — incluso en
productos cerrados y comerciales — sin publicar tus propios cambios. A cambio, mantén la atribución
visible: distribuye el [`LICENSE`](LICENSE) y el [`NOTICE`](NOTICE) junto con el código, conserva
los avisos de copyright/SPDX en los archivos fuente escritos a mano (las dos entradas congeladas por
el generador están cubiertas por el [`LICENSE`](LICENSE) incluido) y marca los archivos que
cambiaste. No tienes que acreditar a VIDI en la interfaz o el marketing de tu producto; la
obligación recae sobre el código distribuido. No puedes usar el nombre o el logo de VIDI como si tu
producto fuera oficial.

---

> Nota de traducción: esta traducción está sincronizada con el texto en [English](README.md), fechado el 2026-12-13. El texto en inglés es el canónico; las traducciones lo siguen.
