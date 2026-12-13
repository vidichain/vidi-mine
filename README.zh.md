# vidi-mine — VIDI 的 GPU 矿工

**简体中文** · [English](README.md) · [العربية](README.ar.md) · [Bahasa Indonesia](README.id.md) · [Deutsch](README.de.md) · [Ελληνικά](README.el.md) · [Español](README.es.md) · [Hrvatski](README.hr.md) · [עברית](README.he.md) · [Français](README.fr.md) · [Italiano](README.it.md) · [日本語](README.ja.md) · [Nederlands](README.nl.md) · [한국어](README.ko.md) · [Polski](README.pl.md) · [Português](README.pt.md) · [Русский](README.ru.md) · [Română](README.ro.md) · [Türkçe](README.tr.md) · [Slovenčina](README.sk.md) · [Svenska](README.sv.md)

在消费级 GPU 上挖 VIDI：挖矿工作就是 GPU 上一次真实的 int8 Transformer 前向推理，而每个区块都由对等节点逐位重算来验证。这是 VIDI 公平发射项目的矿工应用；判定环的内核基础位于 [`vidi-kernels/`](https://github.com/vidichain/vidi-kernels/)，链规则位于 [`vidi-node/`](https://github.com/vidichain/vidi-node/)。

> **Mine on the level. AI work, human vidi.**

测试网代币没有任何价值。

## 整体图景

VIDI 公平发射：无预挖、无投资人、无免费代币。新代币产生的唯一途径，是某人的 GPU 完成一份真实的 AI 工作——一次 int8 Transformer 前向推理——并且网络可以重新运行这份完全相同的工作来确认它。本仓库包含在你的 GPU 上完成这项工作的程序。

三条事实定义了这个设计：

- **工作是真实的。**一次挖矿尝试是对确定性提示词的一次真实推理，不是套了额外步骤的哈希循环。
- **验证就是同一份计算。**一个区块只有在独立验证者逐位重算之后才会被接受。没有值得信任的东西——只有值得重算的东西。
- **区块奖励按 70 / 30 / 0 分配**：70% 给发现区块的矿工，30% 给质押者，0% 给开发者。永久如此。

## 挖矿如何运作

一个挖矿**单元**就是一次诚实的推理：

```
prev hash + miner id + nonce + height
        → PCG64 prompt (deterministic, no ML framework, no floats)
        → int8 forward pass (5 steps, 4 committed tokens)
        → token draws + digests
        → difficulty check (leading zero bits ≥ target)
```

一次尝试的流程如下：

1. 把链顶、你的矿工 id、一个 nonce 和区块高度混合成一个确定性提示词（PCG64——纯整数运算，无 ML 框架）。
2. 在该提示词上运行 int8 前向推理：5 个解码器步骤，提交 4 个 token。
3. 抽取 token 并取其摘要。
4. 对照难度检查摘要：前导零位是否足够？

大多数单元都不会命中。一旦**命中**，矿工会从节点的模板组装区块，为其签名（ML-DSA-87），然后提交（提交-确认：节点重算前向推理——在空闲时请这块 GPU 帮忙验证它自己的区块）。验证是同一份计算，不是抽查：无法逐位重算的验证者无法接受该区块。

同一个二进制还提供**验证 RPC**：在单元之间的等待期，这台机器为网络重新验证远程区块。一个 GPU 上下文、串行任务——挖矿优先，验证填进空闲窗口。

矿工与三个网络面通信：

```mermaid
flowchart LR
    M["mine_8b_net<br/>(your GPU)"]
    M -- "TN_NODE_RPC<br/>templates · hit submit" --> N["vidi-node"]
    M -- "TN_POOL_ADDR<br/>shares · hit relay · settlement" --> P["vidi-pool"]
    V["other verifiers"] -- "TN_MINER_RPC<br/>verify requests" --> M
```

## 本仓库里有什么

| 路径 | 内容 |
|---|---|
| `crates/vidi-mine/src/bin/mine_8b_net.rs` | 矿工二进制的源码（生成产物——禁止手改） |
| `tools/gen_mine_8b_net.py` | 生成器——矿工的唯一来源 |
| `tools/mine_8b_net_tail.rs` | 生成器消费的网络环片段 |
| `crates/vidi-mine/tests/p148_spawn_pins.rs` | 钉子：参数面在 pack/GPU 初始化之前先行判定 |
| `crates/vidi-mine/tests/gen_freshness.rs` | 钉子：产物相对生成器逐字节新鲜 |
| `tools/miner-ctl` | 机队运维：启动 / 停止 / 状态（只许优雅退出，无强杀路径） |
| `tools/gate_harness.py` | 优雅停止门线：停止检测 <5s、干净退出、无 panic |
| `tools/summarize_r3.py` | 流式状态 A/B 汇总器（位精确门线 + 判词） |
| `tools/drive_r3.sh` | 驱动 A/B 状态并把结果喂给汇总器 |

矿工二进制是**生成的，不是手写的**——这个代码库的主导性约束：

```mermaid
flowchart LR
    A["vidi-kernels:<br/>mine_8b.rs<br/>(frozen judge loop)"] --> G["tools/gen_mine_8b_net.py<br/>(mechanical generator)"]
    B["tools/mine_8b_net_tail.rs<br/>(network loop)"] --> G
    G --> C["mine_8b_net.rs<br/>(generated miner)"]
```

### 生成器纪律（为什么你绝不手改矿工）

`crates/vidi-mine/src/bin/mine_8b_net.rs` 由 [`tools/gen_mine_8b_net.py`](tools/gen_mine_8b_net.py) 从两个输入机械组装而成：

| 输入 | 它是什么 |
|---|---|
| `vidi-kernels/.../mine_8b.rs` | 冻结的判定环基础（WGSL 内核、采样器族、pow_seed、chacha20）——逐字复制、不做修改 |
| [`tools/mine_8b_net_tail.rs`](tools/mine_8b_net_tail.rs) | 补全 `main()` 的网络环片段：节点 RPC、矿池客户端、命中提交、验证服务器、seal 记忆、转发 |

生成强制维护核心不变量：判定环必须在挖矿的矿工与每个复核的验证者之间保持**逐位一致**。生成器通过**内容锚点**定位每个片段，断言每个锚点在其搜索窗口内恰好出现一次，运行克隆完整性探针与卫生扫描，然后才写出产物（先验证后写入：断言失败绝不会在树里留下损坏的矿工源码）。判定环漂移会让生成器大声报错，而不是悄悄改变矿工计算的内容。

一个回归测试从机械上钉住这一点：[`tests/gen_freshness.rs`](crates/vidi-mine/tests/gen_freshness.rs) 把生成器运行到临时目录，并将输出与已提交的产物逐字节比较——陈旧的产物会把测试套件打红，而不是在 git 里无人察觉地蒙混过关。

重新生成并构建：

```sh
python tools/gen_mine_8b_net.py && cargo build --release
# CUDA performance backend (optional; needs nvcc + a matching host toolchain):
cargo build --release --features cuda
```

跨 workspace 的路径依赖（在本 monorepo 内有效）：`tnet-core`（`vidi-node`）、`pow2-pcg64` + `vidi-kernels-ref` + `kernels-cuda`（可选，`vidi-kernels`）、`vidi-sdk`（dev-dependency：面向自包含 forward-tx 构建器的字节等同性符合面）。冻结基础在生成时从 `vidi-kernels` 读取。 独立克隆本仓时，请将兄弟仓的检出放在本仓旁边，路径与清单所引一致：`vidi-kernels`、`vidi-node`，以及测试套件所需的 `vidi-sdk`。 节点 RPC 的 TLS 面是文件级包含而非一个 crate：矿工直接从 `vidi-node` 检出中 path-include `transport_tls.rs`，因此同一兄弟仓即已覆盖。

## 快速开始

1. 用 [`vidi-models`](https://github.com/vidichain/vidi-models/) 获取并验证权重包与 fixtures（先 `fetch`，再 `verify`；两者都校验 SHA256SUMS）。权重包以发布制品形式分发——绝不进 git。
2. 先生成，再构建（见上文）。
3. 启动一个节点并记下它的 `--rpc` 地址。节点默认是 `127.0.0.1:9211`，而这个矿工默认是 `127.0.0.1:9111`——请显式设置 `TN_NODE_RPC`；两个默认值并不一致。
4. 导出 `TN_PACK_DIR` 与 `TN_U4DIR`，然后运行 `./target/release/mine_8b_net`。
5. 首次运行会读入整个权重包，先受限于 I/O、再受限于 GPU——把权重包放在 SSD 上，或预热页缓存。

触碰 `TN_STOP_FILE` 哨兵文件即可优雅停止——矿工在循环顶部和每个排队任务边界检查它（验证与抽查的清空过程会重新探测，繁忙的队列藏不住停止请求）——然后让当前单元跑完。绝不硬杀 GPU 进程。

## 后端

| 后端 | 说明 |
|---|---|
| `wgsl` | 参考核心，任意厂商，无需工具包——**未设置任何值时的默认项** |
| `cuda` | NVIDIA 性能核心；须显式指定（启动 KAT 门线 fail-closed——绝不静默回退到 wgsl） |
| `auto` | 先试 cuda，回退到 wgsl 时大声告警（唯一允许回退的拼写） |

用 `--backend wgsl|cuda|auto` 或 `TN_BACKEND`（同一面）设置。显式 `cuda` 会在启动时销毁整个 WGSL 缓冲栈（约 ~9 GB 的 CUDA 路径从不触碰的缓冲区），两者绝不同卡共享；`auto` 保留 WGSL 栈作为回退，因此在显存紧张的卡上两者都会驻留，探测到的 OOM 会以 wgsl 回退的形式浮出。

VRAM 运行时旋钮（由链接的 `kernels-cuda` 读取，默认全关，`=0`/`=false` 为禁用）：`VRAM_LAYER_STREAM=1` 通过钉扎的主机暂存逐层流入权重——8 GB 卡的配方（实测工作集 ≈2.9 GiB；用 `VRAM_LAYER_HOST=pread` 时，4 GB 卡以 ≈2.5 GiB 的单矿工占用挖矿）。`VRAM_LOGITS_I32=1` 把 logits 工作区减半。CUDA 需要 NVIDIA Turing 级或更新的 GPU。WGSL 面没有流式——它是 12 GB+ 的参考路径。

## 单独挖矿与进矿池挖矿

独挖：不设 `TN_POOL_ADDR`，每个被发现的区块直接支付到矿工钱包——循环与矿池出现之前的行为逐字节一致。

进池：设置 `TN_POOL_ADDR`（一个 `host:port`），矿工会处理份额、命中转发、抽查应答与结算转发。机制如下：

- 每个超过矿池份额目标的单元都会作为一个**份额**上报（按比例计入该轮 70% 矿工 coinbase 的分成）；
- 区块**命中**经由矿池转发，这会开启一笔结算**义务**——矿工随后一次一笔地把该轮 coinbase 以注资支付转发到矿池钱包，并上报；
- 这笔义务能挺过连接抖动：重连后矿工会以原始 tx id 重新上报在途支付，而矿池的应答是幂等的（已注资 / 已支付 / 未知轮次都属良性）；
- 连续五次真实的转发失败会把转发器翻入人工介入状态——它选择停下，而不是继续累积失误。

设置 `TN_POOL_WALLET` 后，hello 会携带签名的转发承诺；如果矿池拒绝，矿工会在不带它的情况下重试并回到独挖记账，并大声说明。

## 验证他人（验证 RPC）

矿工监听 `TN_MINER_RPC`（默认 `127.0.0.1:9121`），并以**签名**的重算判词应答 `{"verify":{seed,nonce,height,miner}}` 请求（ML-DSA-87 密钥在三个独立域上为应答签名：判词本身、一条运行中权重包的声明，以及携带完整输入的重执行回执——第三方可以重跑并比对）。格式错误的请求会得到类型化的拒绝——它们绝不会杀死矿工。任务队列有界（16；超出则回复忙）、连接数有上限、单行上限 1 MiB。

## 运行参考

| 环境变量 | 含义 |
|---|---|
| `TN_PACK_DIR` | int8 权重包目录（发布制品，不进 git） |
| `TN_U4DIR` | 挖矿 fixtures 目录（发布制品，不进 git） |
| `TN_NODE_RPC` | 节点 RPC 端点（默认 `127.0.0.1:9111`；节点自身的 `--rpc` 默认是 `9211`，所以请显式设置） |
| `TN_MINER_RPC` | 本机验证 RPC 监听地址（默认 `127.0.0.1:9121`） |
| `TN_MINER_ID` | 矿工标签（默认取主机名） |
| `TN_KEY` | 矿工密钥文件（4896 字节 ML-DSA-87 私钥；自动生成；绝不提交——`*.key` 已被 git 忽略） |
| `TN_STOP_FILE` | 优雅停止哨兵文件（循环顶部 + 每个排队任务边界） |
| `TN_POOL_ADDR` | 矿池端点 `host:port`——不设 = 独挖 |
| `TN_POOL_WALLET` | 已结算 coinbase 自动转发到的矿池钱包（签名承诺随 hello 携带） |
| `TN_NODE_TLS` | `1`/`true` 经节点自身的 TLS 传输拨号连节点；不设 = 明文；任何其他值以退出码 2 退出 |
| `TN_NODE_PIN` | 该 TLS 面要求的逗号分隔证书指纹（SHA256、hex）；为空 = 传输层的网络身份策略 |
| `TN_VERIFY_HEARTBEAT` | 在验证重算期间流式发送 `{"vrb"}` 进度帧——**默认开启**；节点在每个帧上重新武装其静默窗口（否则，慢速 GPU 将在 90 秒静默窗口内失去其投票）。仅为行循环机制引入前、无法跳过进度行的节点设置 `0`/`false` |
| `M8NET_ALIVE_SECS` | 存活心跳间隔（默认 `300`）：`M8NET alive tip=<h> hits=<n>` 在循环顶部**以及验证/抽查清空过程内部**打印，因此即使节点宕机或有命中在途，日志 mtime 也能反映存活 |
| `TN_BACKEND` | `wgsl`（默认）/ `cuda` / `auto`——见上文的「后端」 |
| `TN_SEAL_TRIGGER` | 每赢 N 个区块构建一个 seal（默认 `16`，下限 `1`） |
| `TN_SEAL_REBUILD` | `0` 禁用启动时以链为准的 fixture 重建 |
| `TN_HIT_SUBMIT_ATTEMPTS` | 每个命中的提交重试预算，1..=5（默认 `3`；退避 2/4/8s） |
| `TN_HIT_REPLY_QUIET_S` | 命中应答可保持静默多少秒，之后该次尝试计为死亡（默认 `12`，钳制在 1..=600） |

旗标：`--print-pk` 打印矿工公钥 + 地址并退出；`--backend wgsl|cuda|auto`（与 `TN_BACKEND` 同一面）。内部调试门 `TN_B2C_TRACE` / `TN_B2C_DUMP_L1` 与 kernels 侧的 `VRAM_*` / `P1_*` / `P2_*` 追踪旋钮存在于二进制中，但属于排障面，不是操作员旋钮。

退出码：`0` 干净退出；`1` 类型化的本地拒绝；`2` 参数错误或 TLS 配置错误（毫秒级判定，先于任何 GPU 初始化）；`3` CUDA KAT/加载失败（显式 cuda 绝不回退）；`4` 密钥/ACL 问题；`5`–`7` 编码 / wire 面 / seal 构建失败——全部大声报错，全部发生在轮次之前或轮次之间。

## 术语表

| 术语 | 含义 |
|---|---|
| 单元 | 一次挖矿尝试：对 nonce 派生提示词的一次完整、诚实的 int8 推理 |
| 提示词 | 单元处理的输入，由 prev hash + miner id + nonce + height 确定性派生（PCG64） |
| 命中 | 输出摘要达到网络难度（前导零位足够）的单元 |
| 难度 | 命中的摘要必须展示的前导零位数量；由链设定并随时间重定目标 |
| 份额 | 达到矿池（更低）份额目标的单元——对该轮矿池工作量的贡献证明 |
| 模板 | 节点交给矿工的区块骨架；获胜单元被组装进其中 |
| coinbase | 区块的新币输出：70% 矿工 / 30% 质押者 / 0% 开发者，永久 |
| seal | 矿工每赢 `TN_SEAL_TRIGGER` 个区块构建、并由节点检查的记忆结构 |
| 托管 | 已封存区块扣住的币，直到后续 seal 证明挖矿记忆是诚实的才释放 |
| 提交-确认 | 节点只有在逐位重算前向推理之后才接受命中 |
| 验证 RPC | 矿工的小型服务器（`TN_MINER_RPC`），以签名判词应答重算请求 |
| 抽查 | 确认矿工确实在运行它所声称计算的轻量探针 |
| 转发器 | 通过把该轮 coinbase 支付到矿池钱包来结算进池命中的组件 |
| 判定环 | 冻结的计算核心（位于 `vidi-kernels`），定义每个矿工与验证者计算的内容 |
| 权重包 | int8 模型权重——经 `vidi-models` 分发的发布制品，哈希锚定，绝不进 git |
| fixtures | 链逐高度派生的挖矿输入（`TN_U4DIR`） |
| KAT | 已知答案测试：后端必须在启动时复现的固定向量，否则拒绝运行 |
| fail-closed | 拒绝而非猜测：不可能的输入让操作大声停止，而不是临场即兴 |

## 阅读路径（如果你想读懂代码）

1. 本 README——系统的形状。
2. [`vidi-kernels/`](https://github.com/vidichain/vidi-kernels/)——判定环（`mine_8b.rs`）：每个矿工与验证者都必须逐位复现的计算。
3. [`tools/gen_mine_8b_net.py`](tools/gen_mine_8b_net.py)——产物如何组装（先读头部注释）。
4. [`tools/mine_8b_net_tail.rs`](tools/mine_8b_net_tail.rs)——网络环：节点 RPC、矿池客户端、命中提交、验证服务器、转发。
5. [`crates/vidi-mine/tests/`](crates/vidi-mine/tests/)——让产物保持诚实的钉子（新鲜度 + 参数面）。
6. 兄弟仓：[`vidi-node/`](https://github.com/vidichain/vidi-node/)（链规则）、[`vidi-models/`](https://github.com/vidichain/vidi-models/)（权重）、[`vidi-pool/`](https://github.com/vidichain/vidi-pool/)（进池挖矿）、[`vidi-scan/`](https://github.com/vidichain/vidi-scan/)（观察链）、[`vidi-wallet/`](https://github.com/vidichain/vidi-wallet/)（密钥与支付）。

## 矿工拒绝什么（fail-closed 面）

- 不可能的模板难度（位超出 `[1, BITS_MAX]`）——拒绝该轮，而不是去挖一条根本挖不动的链。
- 被节点拒绝的 seal：二分前端候选（一个陈旧条目只损失几轮，而不是整批托管）——且只有**节点侧来源**的拒绝才触发该动作；本地解析失败会跳过该轮而不是触碰 seal 记忆。
- 任何网络面上的畸形 hex（tip 哈希、模板 prev、验证/抽查字段）：向该对端类型化拒绝或大声跳轮——绝不进程退出，绝不对远程数据 panic。
- 受损的挖矿日志行：加载时大声跳过（诚实的少计损失托管；多计损失一切——记忆向安全一侧失败）。
- seals/vouches 无法逐字节重新编码的模板：类型化跳轮（编码器偏差是版本问题，不是崩溃）。

## 发布包

`tools/make_release_packages.ps1`（Windows）与 `tools/make_release_packages.sh`（Linux）各自从启用 CUDA 的 release 构建产出一个安装器：

- `vidi-mine-<version>-x64.msi`——Windows Installer 数据库（x64），经标准向导安装到 `Program Files\vidi-mine`。
- `vidi-mine_<version>-1_amd64.deb`——Debian 包（amd64），安装 `/usr/bin/mine_8b_net` 以及 `/usr/share/doc/vidi-mine/` 下的文档。

每个安装器都附带一份 `BUILD-INFO.txt`（git commit、工具链版本、后端矩阵），因此每次下载都能追溯到构建它的那棵精确的代码树。模型权重**不是**任何安装器的一部分——它们通过 [`vidi-models`](https://github.com/vidichain/vidi-models/)（先 `fetch`，再 `verify`）单独版本化并做哈希锚定，在矿工启动之前完成。CUDA 内核覆盖 sm_86 / sm_89 / sm_120（RTX 30 / 40 / 50 系列）；其他一切在启动时 fail-closed 而不是猜测，WGSL 参考后端仍是可移植的回退。

## 许可证

Apache-2.0——见 [`LICENSE`](LICENSE) 与第三方 [`NOTICE`](NOTICE)。

**如果你使用这份代码**，Apache-2.0 允许你使用、修改并再分发它——包括闭源与商业产品——而无需公开你自己的修改。作为回报，请保持署名可见：随代码一并分发 [`LICENSE`](LICENSE) 与 [`NOTICE`](NOTICE)，在手写源文件中保留版权/SPDX 声明（两个生成器冻结输入由随附的 [`LICENSE`](LICENSE) 覆盖），并标注你修改过的文件。你不必在产品 UI 或营销中致谢 VIDI；义务附着于被分发的代码。你不得把 VIDI 名称或标志用于暗示你的产品是官方产品。

---

> 译注：本译文同步自 2026-12-13 的英文 README（[English](README.md)）。英文原文为正典，各语译文跟随英文。
