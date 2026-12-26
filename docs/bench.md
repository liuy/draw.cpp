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
这一段（GEMM 两侧同为 cuBLAS 系，二轮已比过）；int8 GEMM 取 K=4096 三类投影 N=4096（to_q；
comfy 侧按 q/k/v 跑 3 次/块）/ N=12288（ours 打包 qkv，1 次/块，FLOPs 与 3×4096 等价）/
N=24576（gate_up），down proj（12288→4096）未测。M=4148（txt2img）/8250（img2img），表中
括号值为 M=4148。GEMM 各列：eager = comfy 现役链 rotate→quant→`_int_mm`→分块 rescale
（`int8_linear` 本体）；native = `_C.so` int8_linear（ConvRot 量化 + CUTLASS GEMM + rescale）；
ours 全链 = `QuantLinear::forward`（rotate+quant+GEMM+rescale）；ours 纯 GEMM = `int8_gemm_lt`。

按每样本占比折算：每 25 步样本 = 50 forward × 32 blocks；rms_rope/swiglu 各 1600 次，
adaln 全行 3250 + prefix 3200 次；分母 = e2e 锚点的 DiT 每样本预算（`bench_kernels.py` 的
%DiT 列）。

耦合：native 行是直调 `_C.so`（sm89 实跑），不代表 comfy 官方支持配置（他们要求 cu130）；
ComfyUI 运行时禁用 cuda/triton 的现役状态对 eager(dispatch) 行生效（bench 进程不 import
comfy 就不受限；可达性勘误见 AGENTS.md）。换卡/换 torch 版本需重跑 `make bench`。

## 2026-12-27 基线（第十八轮，`make bench` 全量实测）

环境：RTX 4060 Ti 16GB / driver 580.178.04 / libtorch 2.14.0+cu126（venv214 torch 同版同核）/ zlib 1.2.11（系统与 venv 同版）。测量方法见「方法论」。第十八轮落地 rms_rope / adaln / swiglu 三个位级融合核（native≠eager 实证与归约序契约见 AGENTS.md「ATen 语义」）。

### 小 op（融合核，µs 中位）

| op | eager 现役(dispatch) | eager(direct) | triton | native | ours |
|---|---|---|---|---|---|
| rms_rope | 9925 (5065) | 9874 (4971) | 1482 (791) | 1165 (617) | **1119 (564)** |
| adaln 全行 | 1652 (873) | 1601 (824) | 640 (366) | 602 (336) | **543 (281)** |
| adaln prefix 行 | — (—) | 824 (115) | 366 (141) | 336 (109) | **283 (24)** |
| swiglu 量化链 | 13937 (7035) | 同左 | 6734 (3403) | 1948 (1012) | 4404 (2406) |

括号值 M=4148。rms_rope 与 adaln（全行 + prefix）已**全部低于 native**；swiglu 位级融合核
5098→4404µs（-14%）但未过 native 线（原因与剩余路线见 AGENTS.md 性能可行动项）。

### 每样本占比（25 步样本折算，计数见「方法论」；分母 = 44.3 s DiT 预算）

- ours 三 op 合计 = 11.5 s/样本（26% DiT）：rms_rope 4.04%、adaln 3.98% + prefix 2.04%、
  swiglu 15.92%。vs native：三 op 合计 8.0 s（18%）——rms_rope / adaln / prefix 已赢，
  swiglu 尚差 7.05 vs 3.12 s/样本。
- vs 现役 eager（今天真实服务路径）：rms_rope 8.9×、adaln 3.0×、swiglu 3.2×；
  eager 三 op 合计 ≈ 104% DiT，ours 26%。
- 每样本节省（op 表推算）：img2img ≈5.5 s（103→97.8 s，4.13→≈3.9 s/it）、
  txt2img ≈2.2 s（44.3→42.1 s，1.78→≈1.68 s/it）。e2e 锚逐字节不变，故节省纯来自 op 表。

### int8 GEMM（K=4096 三类投影，µs 中位）

| shape | eager(int8_linear) | native(int8_linear) | ours 全链 | ours 纯 GEMM |
|---|---|---|---|---|
| N=4096 | 14554 | 2189 | 2722 | 1738 |
| N=12288 | 36523 | 6941 | 6649 | 5243 |
| N=24576 | 70324 | 13312 | 12340 | 10491 |

TOPS（有效值）：ours 纯 GEMM 六个形状 158-159；native 全链折算 119-126——与第十三轮一致
（±2% 噪声内），GEMM 段无变化。全链对比：ours 比 native 快 7-10%（N=12288/24576），
N=4096 慢 24%（小 GEMM 时非融合 rotate/quant 占比变大）。

### e2e 锚点（位级对齐 ComfyUI，2026-12-27 复验）

- txt2img：PNG 与 ComfyUI 逐字节相同（md5 16e195ec…原样），e2e 3/3 绿。
- img2img：PNG 逐字节相同（md5 e6efcfa6…原样）。
- DiT 预算参考：txt2img 每样本 ≈44.3 s / 50 forward ≈ 884 ms/forward（第八轮测量，本季
  op 优化后推算 ≈42.1 s，见上）。
