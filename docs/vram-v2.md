# VRAM 管理器 v2 研究：Draw Things 智能卸载策略（读源笔记 + 可借鉴点）

状态：**纯研究文档，不含实现**。实现另立计划。来源仓库本机路径
`~/repos/draw-things-community`（下称 DT），版本以本轮阅读时的 main 为准，行号是该文件内的锚点。

## 0. License 兼容性说明（先讲清楚边界）

- DT 是 **GPL-3.0**，draw.cpp 是 **AGPL-3.0**。GPL-3.0 与 AGPL-3.0 是"兼容方向单一"的关系：
  把 GPL-3.0 代码并入 AGPL-3.0 工程是允许的（AGPL-3.0 作为整体许可证覆盖），但反向不行。
- 本文档是**行为级研究笔记**：只记录策略、阈值与数据结构形态，不搬运任何 Swift 代码。
  v2 实现时按本笔记 clean-room 重写；若将来决定直接并入 GPL-3.0 代码文件，
  必须保留其原始版权头，并把该文件按 GPL-3.0 单独标明（AGPL-3.0 工程可容纳）。
- comfy_kitchen（Apache-2.0）与 ComfyUI（GPL-3.0）的既有引用方式不受本文影响。

## 1. DT 策略拆解

### 1.1 门禁：哪些配置才启用部分卸载（UNetProtocol.swift:657 `externalOnDemandPartially`)

输入 `(version, memoryCapacity, externalOnDemand, isPartialOffloadPreferred)`：

- `externalOnDemand == true`（全量逐权重流式）时直接 false——部分卸载是"全量流式"的**替代品**，
  不是叠加项。
- `isPartialOffloadPreferred`（用户强制开关）会把 memoryCapacity **压到 .medium** 再判。
- 容量矩阵（节选与本项目相关的行）：
  - `.veryHigh` → 一律不卸载（RAM 够大，谁都不卸）。
  - `.high` → 绝大多数模型不卸载；只有 minimaxH3 系卸载。
  - `.medium/.low` → `qwenImage2_1`、`qwenImage`、flux1、sd3Large、hunyuanVideo、wan21_14b、
    flux2 系等全部开启部分卸载；v1/sdxl/wan22_5b 这类小模型仍然不卸。
- 结论：**这是"物理内存 tier × 模型体积"的二维决策表**，不是启发式。Apple 语义下 memoryCapacity
  用的是物理 RAM（DeviceCapability.swift:449-461）：≥31GB veryHigh / ≥23GB high / ≥15GB medium /
  否则 low。dGPU 语义下应换算成"RAM + 超额 VRAM 余量"，这是移植时必须改写的一处。

### 1.2 卸载谁：层名白名单（UNetProtocol.swift:2471 `shouldOffload(name:)`)

- 硬规则：**只卸权重，不卸 bias**（名字以 `-0]` 结尾，即 Swift 里权重数组张量的命名约定）。
- MMDiT 通用白名单（`contains` 匹配）：
  - context 侧 q/k/v 投影：`c_q / c_k / c_v`
  - x 侧 q/k/v 投影：`x_q / x_k / x_v`
  - FFN up 投影：`x_linear1 / c_linear1`（Wan 2.1 / Hunyuan / FLUX.1 命名）
  - HiDream 的 context FFN（`c_w1/c_w2`）与 x FFN/MoE（`x_shared/x_moe_w1/x_moe_w2`）
  - Z Image 的 q/k/v（`-q-`）与 FFN（`_gate_proj-/_down_proj-`）
- 按版本加码：
  - `wan21_14b`：连 attention 输出投影（`c_o-/x_o-`）也卸（14B 太大）。
  - `minimaxH3`：反向白名单——只卸 FFN up/gate，**保留 attention out 与 FFN down 常驻**
    （注释原话：常驻约 5.4 GiB @8-bit；down 是被所有 token 高频读的窄矩阵，卸了最亏）。
  - `flux2` 系（32B）：全部 MLP 卸掉（`_up_proj/_w3`，flux2 还有 `_w1/_w2`）。
- **设计意图**（从白名单反推）：卸载的单位是"每层被激活读取一次的大矩阵"，优先卸
  q/k/v 与 FFN up（每层各读一次、体积大），保留 out/down 投影（读频高、卸了会显著掉速）。
  bias、调制（modulation）、norm 全部常驻——体积小、每层必读。

### 1.3 怎么卸：codec 级 on-demand 流式（UNetProtocol.swift:2665/2714/2736/2783/2806/2834/2854 调用点）

- 编解码栈 `[.ezm7, .externalOnDemand, .q6p, .q8p, .jit]`：`shouldOffload(name)` 命中的张量
  以 `.externalOnDemand` 编解码注册——不落 GPU，前向循环里第一次用到时才 loadMergedWeight 拉入、
  用完放走（"on-demand partially"，按层粒度进出）。
- 前置条件汇总（:773-778）：`isQuantizedModel || externalOnDemand || externalOnDemandPartially || isBF16`
  ——注意 **量化模型（8-bit 体系）总是满足**，即 DT 的部分卸载主要服务于量化权重。
- 与本项目 D4 的关系：D4 是**组件级**分相驻留（TE/DiT/VAE 三相，峰值=一个组件）；
  DT 这套是**层粒度**的前向内流式，是 D4 的下一级细度。两者可叠加：D4 管"哪相谁在场"，
  层粒度管"DiT 相内部哪些层常驻"。

### 1.4 权重缓存：WeightsCache（按字节 LRU，UMA/dGPU 双语义）

- 结构：`file → Item{weights, size, timestamp}` + 按 size 的最小堆（timestamp 破平）。
  `evict(for:)`（WeightsCache.swift:93）在插入前逐个弹最小项直到 `currentTotalSize + size ≤ maxTotalCacheSize`。
  注意 LRU 键是****"小者先逐出"**（min-heap by size），不是标准 LRU——小权重缓存价值低，先丢；
  timestamp 只做同大小 tiebreak。这与经典 LRU 不同，移植时要么照抄"小者先逐出"，
  要么改成真正的 timestamp-LRU，二选一要写明。
- `detach(file, to: parameters)`（:131）/ `attach(file, from:)`（:145）：GPU 参数组 ↔ 缓存的
  CPU 张量互换。UMA（统一内存）直接 consuming 移交所有权；dGPU 走 host↔device 拷贝。
  过滤 `lora_down/lora_up` 不入缓存。
- `maxTotalCacheSize == 0` 时整个缓存退化为 no-op。
- ModelPreloader.swift:946 `offloadModels()`：换模型/结束会话时 removeAllCache + 停预加载。
  这是"会话边界清零"语义，对应本项目 Pipeline::release_all。

### 1.5 容量分级（DeviceCapability.swift）

- `memoryCapacity`：物理 RAM 四档（见 1.1）。另有性能分档（GPU cores > 40 + apple10 → 8192 分辨率上限等），
  与卸载无直接关系，但说明 DT 的设备档案是"容量 × 性能"两把尺子。

## 2. 可借鉴点 → draw.cpp v2 草案（只写结论，不实现）

1. **层白名单常驻集**（对 Qwen-Image-2.1 DiT 的映射）：
   - 卸载候选（每层读一次的大矩阵）：`transformer_blocks.N.attn.to_q/to_k/to_v`、
     `img_mlp.gate_up`（即 FFN up，我们已是 packed qkv [12288,4096]）。
   - 常驻（DT 的 minimaxH3 反向白名单思想）：`attn.to_out.0`、`img_mlp.out`（down 投影）、
     所有 norm/modulation/bias。
   - 量化叠加：我们的 int8 权重是 per-row scale + convrot，卸载单位应带
     `weight + weight_scale` 成对进出（scale 16KB/层，可常驻，只卸 int8 本体）。
2. **粒度与现架构的接口**：D4 的 ComponentStore 是组件级 LRU 位；层粒度卸载应挂在
   DiT 构造后的" resident set "上——每层一个 on-demand 句柄（mmap 指针 + GPU 显存句柄），
   前向按层 prefault。我们已有 SafeFile mmap 底座，prefault 成本低（int8 权重无需转换、
   直接 cudaMemcpy 即用，无 WT 转置）。
3. **门禁移植换算**：dGPU 下 memoryCapacity 档位应改写为
   `free VRAM after DiT weights`（如 ≥4GB 不卸 / 2-4GB 卸 MLP / <2GB 加卸 qkv），
   并保留用户强制开关（`isPartialOffloadPreferred` 对应 `--offload mlp|full|never`）。
4. **LRU 选择**： DT 的"小者先逐出"对本项目不适用——我们只有"每层一份"，
   没有 file↔缓存多对多关系；v2 若做多模型/多 LoRA 常驻切换，再引入 timestamp-LRU。
5. **建议实测**（实现后做，本节只有预期）：16GB 4060 Ti，1024×1024 25 步：
   - 常驻全量 DiT：6.9 GB 峰值，1.76 s/it（本轮基线）。
   - 卸 qkv（3×32 层 × 16MB int8 ≈ 1.5 GB 移出）：峰值 -1.5 GB，速度预期 -3~8%（每层两次
     PCIe 拉取 16MB ≈ 0.5ms × 32 层 × 2 forward/步 ≈ +32ms/步 → +1.6%——量级上可承受，
     但 PCIe 带宽抖动是风险）。
   - 卸 qkv + gate_up（再 -3 GB）：峰值 -4.5 GB，速度预期 -8~15%（gate_up 48MB/层）。
   - 该数字验证"峰值 -50% 且无速度惩罚"在 dGPU + PCIe 机器上是否成立——预期**不成立到那个程度**，
     DT 的 -50% 宣传基于 UMA（统一内存无 PCIe 折价）。

## 3. 明确不借鉴的部分

- `.ezm7/.q6p/.q8p` 量化编解码体系：我们已有 int8 convrot + cuBLASLt/CUTLASS 路径，不换。
- Swift 反射式模型构建（ModelBuilder）：C++ 侧由显式 DiT 类承担。
- min-heap-by-size LRU：见第 2.4 条。
