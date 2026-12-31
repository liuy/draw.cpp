# 性能基线

**更新规约**：本文件存"当前世界"的基线表与 bench 方法论（下节），不做追加式历史。合并一次
性能优化后，由 agent 用最新一轮 `make bench` + e2e 数字**覆盖各基线节**（方法论节保留，仅在
工具或方法变化时改写）；历史演变查 git log——性能优化提交（`perf(...)`）的 body 在 ≤5 行内
带关键 before/after 数字（如二轮 "6.68 -> 2.31 s/it"）。

## 方法论（第十二轮建立，第十三轮纳入 int8 GEMM）

回答 rms_rope/adaln/swiglu 这类小融合核与 ComfyUI 的 native/triton/eager 是否同级——从推断
变实测。工具（已入库 `tools/bench/`，长输出重定向；`make bench` 一键出统一表）：
`tools/bench/bench_kernels.py`（venv214 in-process，跑 eager/triton/native 三方，可
`--ours-json` 合并 ours 行并打印每样本占比）+ `tools/bench/bench_ops.cpp`（CMake target
`bench_ops` → `build/bench_ops`，直调我们的核）。两边同款方法：CUDA event 每调用一对、
逐次同步、warmup 10 × 50 取中位。数值不比对，同一张量喂所有实现。形状取真实 fixture
（dit_ref_step）：rms_rope q/k `(1,M,32,128)` bf16 + pe `(1,M,1,64,2,2)` fp32；adaln
`(1,M,4096)` bf16；swiglu 链 `(M,24576)→(M,12288)`——swiglu 在 comfy 不是独立 op：折进
int8_linear 的 ConvRot 量化链（`input_act="swiglu"`），比的是**激活+Hadamard 旋转+逐行量化**
这一段（GEMM 两侧同为 cuBLAS 系，二轮已比过）；ours 另加 `rms_rope_qkv` 行，喂
DiT::attention 的真实布局（packed-qkv GEMM 输出的 chunk 视图，token stride 12288）——
contiguous 输入的行测不出 dispatch 失配（第二十二轮根因），该行专防复发；int8 GEMM 取 K=4096 三类投影 N=4096（to_q；
comfy 侧按 q/k/v 跑 3 次/块）/ N=12288（ours 打包 qkv，1 次/块，FLOPs 与 3×4096 等价）/
N=24576（gate_up），down proj（12288→4096）未测。M=4148（txt2img）/8250（img2img），表中
括号值为 M=4148。GEMM 各列：eager = comfy 现役链 rotate→quant→`_int_mm`→分块 rescale
（`int8_linear` 本体）；native = `_C.so` int8_linear（ConvRot 量化 + CUTLASS GEMM + rescale）；
ours 全链 = `QuantLinear::forward`（rotate+quant+GEMM+rescale）；ours 纯 GEMM = `int8_gemm_lt`。

第二十八轮新增两件整机级探针（`tools/bench/probe_fwd_wall.py`：CK 全 native 下对 comfy 的
`_apply_model` 逐次 sync 计时——per-forward 墙钟/计数/首尾开销分解；`tools/bench/
probe_scaled.cpp`：对 `scaled_mm_bf16` 全 config 逐一直测——auto Tune 决策与 per-tile 地板）。
nsys（kernel 求和按 flash kernel 32 颗分段出单 forward）是本轮差距归因的方法。

按每样本占比折算：每 25 步样本 = 50 forward × 32 blocks；rms_rope/swiglu 各 1600 次，
adaln 全行 3250 + prefix 3200 次；分母 = e2e 锚点的 DiT 每样本预算（`bench_kernels.py` 的
%DiT 列）。

耦合：native 行是直调 `_C.so`（sm89 实跑），不代表 comfy 官方支持配置（他们要求 cu130）；
ComfyUI 运行时禁用 cuda/triton 的现役状态对 eager(dispatch) 行生效（bench 进程不 import
comfy 就不受限；可达性勘误见 AGENTS.md）。换卡/换 torch 版本需重跑 `make bench`。

## 2027-01-01 基线（ew_strided 带宽轮：qwen vae 收口；覆盖 2026-12-31 布局传播轮的整机数字）
环境同 2026-12-27 节。上节把 dup_up strip add_ 换成 ew_strided 单程后，qwen vae 反而
2502ms：解码窗 1112ms/100 次（11.12ms/次，per-element int64 div/mod 是除法吞吐瓶颈，
判例与两个实现陷阱见 de-libtorch.md §二十五）。本轮修复 = host 侧维折叠 + row-vec
uint4 臂 + `__grid_constant__`/取地址 pun 归因；bench 92.5µs/次（1.29× 同尺寸 memcpy 参
71.5µs）。**权重口径勘误**：qwen 8B TE/DiT/VAE 都在本机 `/home/yliu/apps/ComfyUI/models`
（`--models-dir` 即达），前两轮"权重不在本机、qwen 未重测"的口径不成立；"1531/1509"是
ef0b1e7 之前的 gen 计时（qwen_gen_v3），引入饥饿核后 2502ms，本轮收口 1175-1198ms——
数字演变以同命令 gen 计时为准。

| 相 | 回退账目标 | 本轮稳态 | 判定 |
|---|---|---|---|
| flux3 te | ≤1750 ms | **1080-1104 ms** | ✓ |
| flux3 sample | ≤0.67 s/it | **0.58 s/it** | ✓ |
| flux3 vae | ≤1400 ms | **1132-1136 ms**（untiled 基准腿；row-vec 臂同吃 flux 条窗） | ✓ |
| qwen te | ≤2255 ms | **1730-1924 ms**（25 步 seed 42 全步 gen 计时） | ✓ |
| qwen sample | ≤1.44 s/it | **1.25-1.27 s/it** | ✓ |
| qwen vae | ≤1356 ms | **1175-1198 ms**（解码窗 ew_strided 1112 → 22.3ms；拷贝族余账归档 §二十五） | ✓ 收口 |
| o1 t2i | 1.00 s/it（Round B） | **0.83 s/it**（23.28 s / 28 步，两轮 23285/23275 ms） | ✓ 反超 |
| o1 i2i | 2.24-2.25 s/it（Round C） | **1.90 s/it**（53.2 s / 28 步，两轮 53152/53314 ms；cond 4.3-4.4 s 对 Round C 2.5-2.6 s，ViT 塔相待查） | ✓ 反超 |

位级：qwen seed 42 四轮 PNG 逐字节同（fcc65224…）、flux3 三轮逐字节同（31ae44f2…）；
六锚 e2e 闸门 + o1 全锚 CLI md5 复现见「e2e 锚点」与 Round B/C 节复测行。
nsys after（qwen vae 解码窗，同口径）：ew_strided 1112 → **22.3ms**；拷贝族 394 →
**287.6ms**（conv suggest 进出转置 86.7/570 + attention q/k/v staging 117.1/64 + 条窗
重组 copy_rows 67.5/376 + copy_perm 16.0/228——清除路线 = qwen 链全 CL 传播 + KRSC
权重，位级需锚重钉，另立轮）+ conv 本体 385.7ms（引擎地板）。
**untiled 是基准腿**：Auto/锚/bench 实测走的腿（staged VRAM 放得下；comfy 侧放不下是 comfy 的
事，其 untiled 峰值 ~5.7GB）。tiled 腿 10700 → **6450-6927ms**（strip 链重物化是乘数，随本
轮融合塌缩）；comfy 同款算法同卡实测 decode_tiled_(64,64,16) = **3770ms**（3 轮稳定，bit 确
定）——我们余量 ~1.7×，nsys 归因 = 每 tile ~600ms 的 host 停顿（8 个 >100ms gap 共 3.98s，
紧跟每 tile 像素 D2H 之后的 CPU fp32 累积/feather 路径；narrow.mul_ 的 staging 舞步已修但
gap 未缩），收口需专项轮。
## 2026-12-27 基线（第二十七轮 K=4096 核预取调优 + TE 双 prompt 调度；第二十八轮刷新 e2e 口径，op 表未动）

环境：RTX 4060 Ti 16GB / driver 580.178.04 / libtorch 2.14.0+cu126（venv214 torch 同版同核）/ zlib 1.2.11（系统与 venv 同版）。测量方法见「方法论」。第十八轮落地 rms_rope / adaln / swiglu 三个位级融合核；第二十二轮修复 rms_rope 融合核在 packed-qkv 分块视图上的 guard 失配；**第二十三轮实现 prefix-KV（1d61dcc3 语义：前缀单独前向 + 每 conditioning 一槽的跨步 K/V 缓存）并把位级锚整体迁移到新栈 ComfyUI（42fcf290）**——VAE 同步跟随 3c786618 的 t=1 conv2d 折叠与 encode 分条；**第二十四轮重写 swiglu 融合核为 B-寄存器管线（4414→1946µs，过 native 线）并给 K=4096 投影族补上融合 rotate→quant 核（全链 -13-14%）**；**第二十七轮给该核补 L2 行预取 + 32 行/块（653→517µs，N=4096 全链 2357→2298µs），TE 相改双 prompt 层锁步 + 侧流权重预取（txt2img TE 相 4.81→2.26s）**。

### 小 op（融合核，µs 中位）

| op | eager 现役(dispatch) | eager(direct) | triton | native | ours |
|---|---|---|---|---|---|
| rms_rope | 9925 (5044) | 9870 (4971) | 1484 (793) | 1166 (618) | **1123 (567)** |
| rms_rope qkv 视图 | — (—) | — (—) | — (—) | — (—) | **1122 (569)** |
| adaln 全行 | 1653 (875) | 1601 (824) | 638 (369) | 602 (337) | **547 (282)** |
| adaln prefix 行 | — (—) | 825 (117) | 369 (144) | 338 (110) | **283 (24)** |
| swiglu 量化链 | 13940 (7037) | 同左 | 6737 (3406) | 1949 (1012) | **1946 (1011)** |

括号值 M=4148。五项（rms_rope、qkv 视图、adaln 全行/prefix、swiglu）**全部低于 native**。
swiglu 的管线结构（B 寄存器化 + ldmatrix + k-loop 交织）见文末「融合核管线」节。

### 每样本占比（25 步样本折算，计数见「方法论」；分母 = 41.3 s txt2img DiT 预算）

- ours 三 op 合计 = 6.66 s/样本（16.1% DiT）：rms_rope 4.36%、adaln 4.22% + prefix 2.19%、
  swiglu 7.54%。vs native：三 op 合计 7.97 s（19.3%）——全部低于。
- vs 现役 eager（今天真实服务路径）：rms_rope 8.8×、adaln 3.1×、swiglu 7.2×。
- 每样本节省历史：第二十二轮 op 融合 txt2img 1.96→1.65 s/it（826 ms/forward）、img2img
  4.44→3.82 s/it；第二十三轮 prefix-KV img2img 3.82→**2.18 s/it**（95.3→54.6 s 采样），
  txt2img 维持 1.62–1.63；**第二十四轮 swiglu+K=4096 融合核 txt2img 1.62→1.50 s/it、
  img2img 2.18→2.07 s/it**；第二十七轮 TE 调度不影响 s/it（txt2img 1.51、img2img 2.06，
  同机同轮 before/after 均在噪声带内），收益全在 TE 相；**第二十九轮 per-shape tile pin
  txt2img 1.51→1.44 s/it、img2img 2.06→1.98–2.01 s/it**（GEMM pin 收益 + 会话级波动，
  同轮四情形见第二十九轮节）。

### int8 GEMM（K=4096 三类投影，µs 中位）

| shape | eager(int8_linear) | native(int8_linear) | ours 全链 | ours 纯 GEMM |
|---|---|---|---|---|
| N=4096 | 14526 | 2172 | 2298 (1184) | 1721 (891) |
| N=12288 | 36363 | 6935 | 6210 (3009) | 5134 (2618) |
| N=24576 | 69969 | 13268 | 11873 (5853) | 10387 (5242) |

括号值 M=4148。TOPS（有效值）：ours 纯 GEMM 160-162；native 全链折算 119-127。
N=12288/24576 全链**低于 native 9-10%**（K=4096 侧的 rotate→quant 已融合为单趟核）；
N=4096 高 6%——纯 GEMM 本体（1721µs，161 TOPS）已低于 native 全链，差距是串行
rotate→quant 尾巴（577µs vs native 融合进 GEMM prologue 的 ~440µs）。第二十七轮对该核
补 L2 行预取（0-4 行前导 + r+2/r+3 滚动）并放大到 32 行/块（653→517µs@M=8250，
1024 行 73→68µs），全链 2357→2298。**继续压到 native 以下（≤2100）已实测不可达**：
该核计算受限（去 mma 的同几何变体 398µs 即 DRAM 地板，满核 517µs——差值是
B-寄存器设计的 1 CTA/SM（117 寄存器）下的每行延迟链，2 行交织需要 +32 个 acc 寄存器
必然溢出），GEMM+epi 侧 1760-1870µs 已是 86% int8 TC 峰值（vLLM sm89 表外又试了
128×128×64 6 级、256×128×64 6 级、128×256×64 四级，全部 1756-1851 无增益），
双流 M 分块重叠实测完全加性（quant CTA 512 线程×117 寄存器与 CUTLASS CTA 无法共驻，
2/4/8 块 2433-2701µs vs 串行 2293）。串行地板 = 517+1721 ≈ 2240µs；打平 native 需要
把 rotate→quant 融进 GEMM mainloop（CUTLASS prologue 路线，工程量另立一轮）。

### e2e 锚点（位级对齐新栈 ComfyUI 42fcf290，2026-12-27 复验）

- txt2img：PNG 与新栈 ComfyUI 逐字节相同（md5 `cb513759…`），e2e 3/3 绿。
- img2img：PNG 逐字节相同（md5 `4d6b3504…`）。
- **TE 相（第二十七轮实测，8188 停机独占）**：txt2img 4809→**2255 ms**、img2img
  9828→**6897 ms**（含视觉塔与参考 VAE encode，二者不变）——`encode_pair` 双 prompt
  层锁步：每层权重物化一次（7 个 int8 张量共 ~193MB/层），上传走侧流超前一层，
  事件双缓冲与主流汇合；分 prompt 的 GEMM 序列逐位不变。
- DiT 预算参考（第二十八轮实测，graph on/off 各两轮，全部 PNG 逐字节锚不红）：
  txt2img **1.51 / 1.51**（graph）vs **1.52 / 1.50**（eager，现默认）；
  img2img **2.04 / 2.06**（graph）vs **2.04**（eager）——两模式差在 ±1% 噪声带内。
  sample_ms 含 DiT 权重 build ~1.8-1.9 s/样本（txt2img 37.8 s 中 forward 占 ~36.0 s）。

## FLUX.3 Klein Goal ② 收官基线（Round B，2026-12-28）

- **位级锚**：txt2img PNG md5 `d6a1cad8…`（comfy 服务器实渲，PHASE0 锚）逐字节复现；
  i2i PNG md5 `77deb480…`（官方 i2i 工作流语义 in-process 复现，Prompt Upsampler bypass）
  逐字节复现；i2i 的 16 步 latent 亦逐位（`tests/fixtures/flux3/i2i.safetensors`）。
- **整机基线（RTX 4060 Ti，与 qwen21 基线同机）**：`draw gen --model flux3-klein
  --seed 7 --steps 16 --cfg 1.0` → te 1.46 s / sample 10.78 s = **0.67 s/it** / vae 1.40 s，
  墙钟 13.8 s。comfy 对照（PHASE0 实测，同机）：**1.97 s/it**（含加载 40.2 s）——
  达标线 ≤1.97 s/it，实际 0.67（约 2.9 倍）。TE/VAE 单独计时见 gen 输出行
  （seed/te/sample/vae/s-it 格式）。
- i2i（104x156 latent ≈ 4.2 倍 t2i token 数；tiled 解码 ×3 pass）：te 2.38 s / sample
  59.9 s = **3.74 s/it** / vae 19.2 s，墙钟 82 s（test_flux3_i2i e2e 行）。解码走
  decode_tiled_ 兜底是锚渲染的实测行为（untiled OOM）；comfy 侧 i2i 未测对照
  （PHASE0 只给 t2i 1.97 s/it 靶）。
- 环境注记：klein 的 VAE/TE/DiT 全部 fp16-eager 组合由 registry 策略决定（quant_ops.py:23
  禁 cuda 后端），位级锚绑定 venv214 + 此卡 + zlib 1.2.11，与 qwen21 同一份声明。

## FLUX.3 Klein base 变体基线（CFG 双分支轮，2026-12-28）

- **位级锚**：base t2i PNG md5 `ceab4e320e7b514f08b98e4cf84ff773`（comfy 服务器实渲，
  官方 base workflow 语义：seed 7 / 50 步 / **cfg 4.0 真 CFG** / 1024²，同 TE qwen3vl_4b
  同 VAE flux2-vae，负词 = 空串）；latent md5 `9f8d57bb425506964ad275e60fe4eb0e`。两连渲
  逐位确定；`dump_flux3.py --base`（含 torch.inference_mode 语义）in-process 即验逐位。
- **基础架构事实（本轮实证）**：base checkpoint **没有 `ref_time_in.*`**（flow_map=false，
  model_detection.py:273 按键判别）→ comfy 走 model_base.py:1153-1164 的 extra_conds 分支：
  早期文本流**每条件一次**预处理（batch 1，vec 无每步 target；执行包在 torch.inference_mode
  里，execution.py:822）后以 txt_states 随条件走 cond_cat；image/joint 块以 **batch-2 单次
  前向**跑（calc_cond_batch 内存检查允许），且 **batch-2 ≠ 2×batch-1 位级**（三个探针实证：
  批内/拆分支与锚的 max_abs 分别 0.674 / 0.620，行序 = **uncond 在前**，samplers.py:270 的
  reverse）。蒸馏 dev（flow_map=true）不走该分支——四锚回归不受影响。
- **整机基线（RTX 4060 Ti）**：`draw gen --model flux3-klein-base --seed 7`（族缺省
  50 步 / cfg 4.0）→ te 1.1 s / sample 69.3 s = **1.39 s/it**（batch-2 前向）/ vae 1.3 s，
  墙钟 71.8 s。comfy 对照（同机服务器实渲）：**3.90 s/it**（Prompt executed 204.8 s）——
  约 2.8 倍。dev（蒸馏）对照：0.68 s/it 单前向 / 墙钟 14.1 s——蒸馏税 = 同图 5 倍墙钟。
- 闸门：test_flux3_dit 三件（preprocess_txt 逐位 / 步 0,1,49 batch-2 前向逐位 / 50 步
  batched euler 终态 latent 逐位）+ test_flux3_pipeline e2e PNG 全文件。

### base i2i（CFG batch-2 × ref 条件链，2026-12-28）

- **位级锚**：klein_base_i2i_s7 PNG md5 `3290c41a9bb9d5119f3e1e4ffe788be8` / latent
  md5 `70f2d6c3d1d4df813d327a4658b0b660`（comfy 服务器两连渲逐位定）。图 = base t2i 图
  （seed 7 / 50 步 / cfg 4.0 / 1024²）+ ISTTP("area",4MP) + ReferenceMultiLatent
  ("resize",1MP lanczos + vae.encode)，ref = klein t2i 锚 PNG；节点接 positive+negative
  两路 → uncond 行 = 空词 + 同 ref（ref_states 两行位级同）。
- **ref 路由语义（实测）**：base 的 extra_conds 对每条 cond 各跑 preprocess_conds
  （txt 流 + ref 流），cond_cat 后 batch-2 前向 = [image 4096 | ref 4096 | text 80] ×2 行
  （uncond 在前），ref_shapes 常量透传；forwards=50 实证每步一次 batch-2 前向。
  C++ preprocess_ref 一次 + `cat({rs,rs})` 复制行，与 comfy 逐 cond 重算位级等价。
- **整机基线（RTX 4060 Ti）**：e2e 实测 sample 129.1 s = **2.58 s/it**（te 1.5 s /
  vae 1.25 s untiled）；comfy 原生 in-process **7.39 s/it**（369.5 s，dump 脚本计时）
  ——约 2.9 倍。ref 流使序列翻倍：t2i 1.39 → i2i 2.58 s/it（comfy 3.90 → 7.39 同比）。
- 解码分岔：base 锚走 untiled（sd.py try/catch 的无 fallback 分支）；dev i2i 锚是 OOM
  fallback 的 tiled 字节（in-process 渲染内存态产物，C++ staged VRAM 下 untiled 能跑
  过）→ dev 显式钉死 tiled、base 走忠实 try/catch（AGENTS.md base 节）。
- 闸门：test_flux3_dit 三件（preprocess_ref 逐位 / 步 0,49 batch-2 前向逐位 / 50 步
  batched euler 终态 latent 逐位）+ test_flux3_i2i e2e PNG 全文件。fixtures
  tests/fixtures/flux3_base_i2i/（dump_flux3.py --base --i2i）。

## HiDream-O1 Goal ③ 收官基线（Round B，2026-12-28）

- **位级锚**：t2i PNG md5 `83b38ec70b601c4b2640b5e4b2f43b0e`（comfy 服务器实渲 2048²，
  seed 7 / 28 步 LCM / cfg 1.0 / int8 convrot 件）逐字节复现——CLI 两连跑与 e2e 闸门
  md5 相同；latent 锚（tensor md5 `a8716535…`）Round A 已逐位，本轮闸门 = 终态 latent →
  `o1_pixels`（bf16 绕行 + (x+1)/2）→ PNG 全文件（test_o1_dit 单元级 + test_o1_pipeline
  e2e 双闸）。
- **整机基线（RTX 4060 Ti，与前两族同机）**：`draw gen --model hidream-o1 --seed 7
  --steps 28 --cfg 1.0` → sample 28.05 / 28.04 s = **1.00 / 1.00 s/it**（两轮一致，含
  DiT 权重 build），e2e 墙钟 29.7 s，VRAM 峰值 **8604 MiB**（nvidia-smi
  200 ms 轮询，2048² 大序列）。comfy 对照（Phase 0 实测同机）：int8 convrot **3.17 s/it**
  （Prompt executed 93.13 s，VRAM staged 8090 MB）——约 **3.2 倍**；comfy fp8 原版
  1.49 s/it 亦被反超 1.5 倍。O1 无 TE/VAE 相：gen 输出只有 seed/sample/s-it 项。
- 范围记录：t2i 收官；28 步里首步是冷路径（全序列 forward + 36 层 K/V 快照落盘），
  其余 27 步走热路径（fresh Q 4097 行对 cat([prefix, fresh]) 全 attention），
  与 comfy 的两段式同构。
- **2027-01-01 复测（ew_strided 带宽轮）**：sample 23285/23275 ms = **0.83 / 0.83 s/it**
  （较 Round B 1.00 反超；收益来自其后各 ops 轮的累计）。位级：CLI 全渲（2048²/28 步）
  对锚 PNG **像素逐位同**（PIL 数组 max_abs 0）；文件 md5 不同仅因 SaveImage tEXt
  prompt chunk 内容（e2e 闸门带 workflow JSON chunk，CLI `-p` 带纯文本）——像素门即
  位级门，test_o1_pipeline 闸门照旧。

## HiDream-O1 i2i（编辑模式）收官（Round C，2026-12-28）

- **位级锚**：i2i PNG md5 `0f62ee6aabe92f4e07f112f5f6f5791d`（comfy 服务器实渲，ref =
  t2i 锚 PNG，seed 7 / 28 步 / cfg 1.0 / 官方编辑子图，两连跑逐位同）逐字节复现——
  CLI、test_o1_dit 单元级、test_o1_pipeline e2e 三路同字节；latent 锚 md5
  `89d32de0…`（`anchors_o1/o1_i2i_int8_s7.latent`）in-process dump 亦逐位。
  序列 = 8369 token（txt 177 含 144 ViT token / target 4096 / ref patch 4096），
  采样噪声与 t2i 同张量（同 seed 同形状）。t2i 锚 `83b38ec7…` 回归不变。
- **整机基线（同机）**：`draw gen --model hidream-o1 --ref-image <锚 PNG> --seed 7
  --steps 28 --cfg 1.0` → cond 2.5-2.6 s（ref 链 + ViT 塔一次前向）+
  sample 62.8-63.0 s = **2.24-2.25 s/it**，e2e 墙钟 67 s。comfy 对照（服务器实渲
  同图同参）：**6.85 s/it**（Prompt executed 196.7 s）——约 **3.0 倍**，与 t2i 的
  3.2 倍一致（i2i 序列 2.16 倍 token，两族都吃 prefix-KV 热路径收益）。
- **2027-01-01 复测（ew_strided 带宽轮）**：cond 4.3-4.4 s（慢于 Round C 的 2.5-2.6 s，
  ViT 塔相待查——采样相反超掩盖）+ sample 53152/53314 ms = **1.90 / 1.91 s/it**（较
  Round C 2.24-2.25 反超）。位级：对锚 PNG 像素逐位同（同 tEXt chunk 口径注记，见
  t2i 复测行）。

## CUDA Graph 实验 + 5% 机器级差距归因（第二十八轮，2026-12-27）

**实验裁决（用户拍板重试）**：DiT split 路径的 target forward 已按 CFG branch 捕获重放
（`PrefixKV::graph`；cond/uncond 两图共享 per-generation 图池；约束与陷阱记录在
AGENTS.md）。结论：

1. **图重放位级安全**：图 on/off 六轮 e2e 全部 PNG 逐字节 = 锚 `cb513759`/`4d6b3504`；
   test_dit 的逐位闸门（step-2 = capture 路径、step-3 = replay 路径）全绿。
2. **图不是 5% 差距的药**：kernel 时间线实测单 forward 间隙仅 **0.9 ms**（0.15%）——
   CPU 端 enqueue 早已把 GPU 队列喂满，重放只省回这 1 ms，样本级
   37772 vs 37883 ms（−0.3%，噪声带内）。图保留默认开启的理由：不慢、锚全绿、
   测试顺带覆盖捕获路径；代价是图池 0.6-0.72 GB/branch（两 branch 共享池 1.2-1.4 GB/
   任务，txt2img 捕获后余 6.4 GB、img2img 余 2.1 GB，16 GB 卡看得住）。
3. **差距真身在算子内**：probe_fwd_wall 实测 comfy 全 native 每 forward 678-681 ms（50
   forwards/样本、B=1 逐 branch，同构），ours 稳态 697.5 ms——差 ~19.5 ms/forward。
   nsys 单 forward kernel 求和（M=4096 target，两臂同构同形状）：

| 段 | ours (µs) | comfy native (µs) | 差 |
|---|---|---|---|
| int8 GEMM（qkv 打包 32 + to_out 32 + gate_up 32 + mlp_out 32 = 128 次） | 349.4 | 326.6（192 次：q/k/v 不打包） | +22.8 |
| 量化核（rotate_quant + swiglu_quant 4 次/块） | 58.4 | 64.7（quantize_convrot 6 次/块） | −6.3 |
| flash SDPA ×32 | 203.2 | 200.6 | +2.6 |
| rms_rope / rope ×32 | 16.6 | 16.7 | ±0 |
| adaln ×64 | 15.2 | 15.5 | ±0 |
| elementwise + cat | 44.0 | 40.0 | +4.0 |
| **kernel busy 合计** | **687.2** | **664.3** | **+22.9** |
| 间隙 | 0.9 | 1.7 | — |

   按 shape 拆 GEMM：qkv 打包 (4096,4096,12288) ours 79.5 vs comfy 3×N=4096 78.1；
   to_out (4096,4096,4096) 27.5 vs 26.0；mlp_out (4096,12288,4096) 75.8 vs 74.9——三者
   parity。**唯一显著落后：gate_up (4096,4096,24576) ours 163.2 vs comfy 147.5
   （5.10 vs 4.61 ms/次，161 vs 179 TOPS）= +15.7 ms/forward**，即机器级差距的大头。
   comfy 的该 shape 用非 stream-K 的 (32,96) tile；ours 三 config（stream-K 系）实测
   5.10-5.22 ms 无一接近。第二十七轮「N=24576 ours 快 9-10%」的结论只在 M=8250 成立，
   **M=4096（txt2img target）反超**——小 M 下 tile 选择是另一盘棋。probe_scaled.cpp
   可直测全 config 地板。

## gate_up tile 修正 + per-shape algo 选择（第二十九轮，2026-12-27）

**方法**：`tools/bench/probe_scaled.cpp`（第二十八轮单形状探针扩展）对给定形状做三件事——
跑我们全部后端（config -1 cuBLASLt+rescale、CUTLASS 全 fleet）、枚举 cuBLASLt 候选
（`cublasLtMatmulAlgoGetHeuristic` 64 槽 + `GetIds`×tiles×stages 全扫，splitk=1）、逐候选
与现结果做**位级比对**（int32 累加器 + bf16 输出）。冷/热钟各一轮。全部候选
（4 形状 × 2 轮 × 16-40 个）**bits 全等**——int8 GEMM 的 int32 累加器精确，任意
tile/splitK/swizzle 选择都位级安全，epilogue（acc·(xs·ws) 先乘 scale 对）相同；位级闸门
对 algo 选择不设约束，纯性能竞赛。

**候选表（gate_up M=4096，热钟；冷/热全表用探针命令复现：
`probe_scaled 4096 4096 24576 4096 4096 12288 4096 12288 4096 4096 4096 4148 4096 24576
8250 4096 24576`，构建命令见探针头注释）**：

| 候选 | tile / swizzle | ms/次 | TOPS |
|---|---|---|---|
| T4（选中） | 128x256x64 st4, identity | **4.752** | 173.5 |
| T3 | 128x256x64 st3, identity | 4.810 | 171.5 |
| T5 | 128x128x64 st4, identity | 4.841 | 170.3 |
| T1（原 race 选中） | 256x128x64 st3, stream-K | 5.007 | 164.7 |
| T0 | 128x128x64 st5, stream-K | 5.107 | 161.5 |
| cuBLASLt 最优（algo 21, 256x128 st 64x3，纯 GEMM） | — | 5.099 | 161.7 |
| cuBLASLt sweep 最优（algo 21, 128x256 st 64x3，纯 GEMM） | — | 4.952 | 166.5 |
| config -1（cuBLASLt+rescale，管线实付） | — | 7.188 | 114.7 |
| comfy native（第二十八轮 nsys） | 非 stream-K | 4.61 | 179 |

- cuBLASLt 路线判死：GEMM 本体最快 4.95ms 仍不及我们的 fused T4，而管线实付还要加
  402MiB int32 回读的 rescale（+2.4ms）——**fused epilogue 在大 N 形状是 load-bearing**。
  cuBLASLt 穷举的最终价值 = tile oracle：硬件最爱的 128x256/256x128 正是 T3/T4 的几何。
- comfy 仍快 3%（4.61 vs 4.75，179 vs 173.5 TOPS）：其 tile 不在我们的 CUTLASS 候选集
  （sm89 IMMA 64/128 系）也不在 cuBLASLt 表内，追平需要另立轮次试 128x192 等 6-warp 几何。

**按形状接线**（cutlass_gemm.cu `draw_scaled_mm_shape_override`，M=8250 与全部未测形状
零改动——autotune race 限定在 base fleet T0..T2，新 tile 仅 pin 可达）：

| 形状 | pin | tile | before（race 选中） | after | Δ/forward |
|---|---|---|---|---|---|
| (4096, 4096, 24576) gate_up | T4 | 128x256 st4 id | 5.007 ms | 4.752 ms | −8.2 ms |
| (4148, 4096, 24576) gate_up | T4 | 同上 | 5.310 ms | 4.918 ms | — |
| (4096, 4096, 12288) qkv 打包 | T3 | 128x256 st3 id | 2.456 ms | 2.313 ms（178 TOPS） | −4.6 ms |
| (4096, 4096, 4096) to_out | T5 | 128x128 st4 id | 0.847 ms | 0.819 ms | −0.9 ms |
| (4096, 12288, 4096) mlp_out | 无 pin | T0 stream-K 已最优（2.387 ms） | — | 不变 | — |
| (8250, 4096, 24576) gate_up | 无 pin | T0 stream-K 已最优（10.687 ms；identity 12.7-28 ms 全面劣） | — | 不变 | — |

**第二十八轮"未归因 ~7ms/forward"闭环**：qkv +1.4、to_out +1.5（本轮 T3/T5 pin 收掉
合计 −5.5）、mlp_out +0.9（本轮证实 T0 已是全 fleet 最优，剩余为 comfy tile 差异）、
SDPA +2.6 与 elementwise+cat +4.0（非 GEMM，未动）、量化核 −6.3（ours 领先）。

**判例（基准形状 ≠ 生产形状）**：第二十七轮"N=24576 ours 快 9-10%"在 M=8250 成立、
M=4096 反向 11%；本轮补充——identity swizzle 在 M=4096 大 N 全面胜出，在
mlp_out（K=12288）同 tile 上比 stream-K 慢 2.5 倍。tile/swizzle 选择是逐形状属性，
首调 race 没有生产形状概念：race 只测首调墙钟，且新 tile 进 race 会静默重排所有
未测形状的选择（img2img 的 M=8250 在内）。故 fleet 分层：race 只跑 vLLM 表 T0..T2，
probe 背书的形状用 pin。

e2e（PNG 双锚逐字节 cb513759/4d6b3504，每模式两轮）+ 干净 GPU 整机（2026-12-27 收口实测，
graph 默认关）：txt2img **1.44 / 1.44 s/it**（eager 默认，追平 comfy 全 native 1.44）、
`DRAW_CUDA_GRAPH=1` **1.44 / 1.44**；img2img eager **2.01 / 1.98**、`DRAW_CUDA_GRAPH=1`
**1.99 / 1.99**（反超 comfy 2.12/2.04）；TE 相 2.25/2.27 s（t2i）与 6.81/6.85 s（ref）。
第二十八轮基线 1.51 与 2.04-2.06。归因口径：GEMM pin 的 probe 热钟模型 −17.3 ms/forward
（gate_up −8.2、qkv −4.6、to_out −0.9，×32 块，折 −0.028 s/it），实测 −0.07 s/it——
其余 ~0.04 s/it 为会话间分量（同轮内部 ±0.5% 一致，未做同会话 A/B，残余不确定项）。

## ComfyUI 全景对照（第二十一轮，2026-12-27 全 native 实验）

venv214 in-process dump_sample（8188 停机独占 GPU；25 步 / cfg 2.5 / seed 42；每臂 2 轮，
run1/run2，run_to_run_max_abs=0.0 逐位确定）。工具（experimental，已入库）：
`tools/bench/full_native_patch.py`（`CK_FULL_NATIVE=1` 时把 comfy_kitchen cuda 后端全部
62 个 func 路由进 `_C.so`，并 `registry.enable("cuda")` 复现 cu130 分发态；缺省即 8188 生产
补丁语义，仅 {int8_linear, dequantize_int8_simple(+dtype)}；CPU 张量调用回落默认分发，
native 抛错单次回退 eager 并计数）+ `tools/bench/bench_comfy_native.py`（套壳 dump_sample）。

| 配置 | txt2img s/it | img2img s/it |
|---|---|---|
| ComfyUI 官方 eager（无补丁，int8 链全 eager） | 6.3 | 7.05–7.17 |
| ComfyUI patch 后（int8 native，rms_rope/adaln 仍 eager = 8188 生产现状） | 1.78 / 1.70 | 2.48 / 2.41 |
| ComfyUI 全 native（62 func 全路由 `_C.so`） | 1.44 / 1.36 | 2.12 / 2.04 |
| ours（draw.cpp，第二十四轮 swiglu 管线核后） | 1.50 | 2.07 |

- 官方 eager 行：txt2img 6.3 与 img2img 7.05/7.17 出自 fixture 冻结 meta 与第十七轮测量
  （159.3 s/176.3 s 每样本）；"patch 后 ≈2.0" 是此前轮 txt2img 口径，本轮受控复测 1.78/1.70。
- 全 native 相对 patch 后：txt2img −19%、img2img −15%，与 op 表推算一致——int8 补丁已搬走
  大头（GEMM + swiglu 量化链），剩余 eager 面 = rms_rope + adaln ≈ 0.34–0.37 s/it。
- 位级（PSNR，RGBA uint8）：全 native vs draw.cpp 锚（16e195ec/e6efcfa6）= 46.1 / 41.5 dB；
  全 native vs patch 后 = 42.8 / 42.3 dB——同数学不同归约序，全部在 ≥40 dB 验收线内。本轮
  PNG md5：84bb1a56 / c985a511（t2i base/nat），d692a47c / eeec27c8（ref base/nat）。
- 全 native 路由计数（25 步样本）：int8_linear 19968、adaln 7012、rms_rope 3328、TE 侧
  dequantize_int8_convrot_weight_dtype 504（load 期）；apply_rope_split_half 72/126 次 native
  拒收 fp32 回退 eager（与 constraint 判定一致，TE 两臂同路，不污染对照归因）。
- 注意：comfy 全 native img2img（2.04 s/it）与 ours（2.18–2.19）已基本持平——第二十三轮
  prefix-KV 落地（1d61dcc3 语义，用户裁决跟随新栈）兑现了 img2img 的主要差距；txt2img 侧
  ours（1.62–1.63）快于 patch 后 ComfyUI、仍慢全 native ~0.2 s/it（swiglu 融合核与 native
  的差距见「每样本占比」）。全 native 行的位级口径与本轮新锚不同（同数学不同归约序，
  46.1/41.5 dB 级），不构成对照锚。
- ours 行说明：1.96–1.97 / 4.44 是第二十二轮修复前的数字（rms_rope 融合核 guard 在
  packed-qkv 分块视图上失配、全 forward 回落 eager 链）；修复后 1.65–1.66 / 3.81–3.82。
  第二十三轮 prefix-KV 后 1.62–1.63 / 2.18–2.19，锚点 PNG 迁到新栈双 md5
  （cb513759 / 4d6b3504）。

## 融合核管线（2026-12-28 自 AGENTS.md 迁入）

数值契约留在 AGENTS.md「数值对齐铁律」（cuBLAS bf16 GEMM 归约序 = mma.sync m16n8k16
递增 k，k 升序、fp32 累加、无 split-K 即逐位复刻 ATen bmm）。本节是 swiglu / rotate+quant
核的实现叙事（寄存器分配 / 双缓冲 / 混洗 / cp.async 深度）：

- 管线结构（swiglu 1946µs / rotate+quant 638µs@M=8250 的形态）：16 个同构 warp
  各持 16 个固定 n 列的**全量 B 片寄存器**（64×4B，每块一次 8 KiB 读）；swiglu 后的
  A 片走双缓冲共享 [group][k]、16B 单元 XOR(g&7) 混洗 + ldmatrix.x4；rot 值停第二组
  双缓冲 [group][n]（字级 XOR 4×(g&7)）等行 absmax；**swiglu 代数与上一行的 quantize
  交织进 TC bound 的 k-loop**（mma 段 12.1k cy/行 vs issue 仅 ~4k，代数链 ~680µs 由此
  吸收），r+2 行 x 预取 L2，每行单屏障 + 各 warp 自归约 absmax（lane 跨步 LDS +
  butterfly，除数落寄存器）。纯拷贝侧（K=4096 无激活）producer 用 cp.async 两级。
  产出单元的地址数学坍缩为 g = warp+16p、c = lane——pg/pc 数组是纯浪费。
- mma 片寄存器序：A 片 {a0=(g,cc), a1=(g+8,cc), a2=(g,cc+8), a3=(g+8,cc+8)}；B 片每
  线程持同一 n 列的 (k,k+1) 与 (k+8,k+9) 两对（ht [n][k] 布局下一次 4B load 一对）。
- **cp.async 流水深度上不去**：A 暂存用 3 级 cp.async（发出 r+2 行、wait_group 1）在
  真机上出现 ~1/250 万行的单行 2 组损坏（相邻 group 全错、scale 不变——A 片陈旧）；
  逻辑上 hazard/屏障完备，疑为 sm_89 cp.async→ldmatrix 可见性边角。2 级（发出 r+1、
  wait 0）+ 前导行普通拷贝稳定全绿——深度收益只有 ~10µs，不值得追。

## 性能可行动项（2026-12-28 自 AGENTS.md 迁入）

1. ~~gate_up int8 GEMM (M=4096, K=4096, N=24576)~~ **已收**：identity swizzle
   128x256x64 st4 pin 后 5.10→4.75 ms（174 TOPS），同法收掉 qkv (4096,4096,12288)
   2.46→2.31 ms 与 to_out (4096,4096,4096) 0.85→0.82 ms；整机 txt2img 1.51→1.44、
   img2img 2.06→1.99（graph 默认关，锚逐字节；见「第二十九轮」节）。**剩余**：comfy
   该 shape 的 4.61 ms（179 TOPS）仍快 3%——其 tile 不在 CUTLASS sm89 IMMA 常规几何
   （128/256 系）也不在 cuBLASLt 表内，追平需试 128x192 等 6-warp 几何（另立一轮）。
2. int8 GEMM 的 N=4096 族（to_q/k/v 拆分侧）：当前 ours 全链 2298µs vs native
   2172µs（高 6%）。rotate→quant 核已两轮打磨：融合 + 第二十七轮 L2 行预取
   （0-4 行前导、r+2/r+3 滚动）+ 32 行/块（653→517µs@M=8250）。**≤2100 实测不可达**：
   去掉 mma 的同几何变体 398µs = DRAM 地板，满核 517µs 的差值是 B-寄存器设计
   （117 寄存器 → 1 CTA/SM）的每行延迟链，2 行交织需 +32 acc 寄存器必溢出；GEMM+epi
   1760-1870µs = 86% int8 TC 峰值（追加 3 个 vLLM 表外 tile 全无增益）；双流 M 分块
   重叠实测加性（quant CTA 与 CUTLASS CTA 无法共驻）。打平需把 rotate→quant 融进
   GEMM 的 CUTLASS mainloop（native 同款路线，工程量另立一轮）。
3. DiT 采样器其余融合核已接近访存下限。
