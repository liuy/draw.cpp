# 性能基线

**更新规约**：本文件只存"当前世界"的基线表，不做追加式历史。合并一次性能优化后，
由 agent 用最新一轮 `make bench` + e2e 数字**覆盖整份文件**；历史演变查 git log——
性能优化提交（`perf(...)`）的 body 在 ≤5 行内带关键 before/after 数字。
测量方法与工具沿革见 AGENTS.md「融合核微基准」（第十二轮起）。

## 2026-12-26 基线（第十三轮，`make bench` 全量实测）

环境：RTX 4060 Ti 16GB / driver 580.178.04 / libtorch 2.14.0+cu126（venv214 torch 同版同核）/ zlib 1.2.11（系统与 venv 同版）。
方法：CUDA event 每调用一对、逐次同步、warmup 10 × 50 取中位（µs）。C++ 侧 `build/bench_ops`，
python 侧 `tools/bench/bench_kernels.py`（venv214 in-process，ComfyUI 运行时禁用 cuda/triton
的现役状态对 eager(dispatch) 行生效）。数值不比对，同一张量喂所有实现。形状取真实负载：
M=8250（img2img，M=4148 txt2img 在括号）。

### 小 op（融合核，µs 中位）

| op | eager 现役(dispatch) | eager(direct) | triton | native | ours |
|---|---|---|---|---|---|
| rms_rope | 9922 (5056) | 9875 (4969) | 1481 (790) | **1178 (630)** | 2286 (1187) |
| adaln 全行 | 1652 (875) | 1600 (823) | 640 (368) | **611 (346)** | 1068 (539) |
| adaln prefix 行 | 825 (125) | 825 (125) | 369 (145) | **348 (122)** | 538 (**38**) |
| swiglu 量化链 | 13948 (7035) | 同左 | 6742 (3404) | **1957 (1021)** | 5098 (2582) |

与第十二轮首测一致（同方法重跑，逐格 ±0-30%，tiny 形状噪声最大）。

### int8 GEMM（K=4096 三类投影，µs 中位）

形状：N=4096（to_q；comfy 侧按 q/k/v 跑 3 次/块）、N=12288（ours 打包 qkv，1 次/块，
FLOPs 与 3×4096 等价）、N=24576（gate_up）。down proj（12288→4096）未测。
eager = comfy 现役链 rotate→quant→`_int_mm`→分块 rescale（`int8_linear` 本体）；
native = `_C.so` int8_linear（ConvRot 量化 + CUTLASS GEMM + rescale）；
ours 全链 = `QuantLinear::forward`（rotate+quant+GEMM+rescale）；ours 纯 GEMM = `int8_gemm_lt`。

| shape | eager(int8_linear) | native(int8_linear) | ours 全链 | ours 纯 GEMM |
|---|---|---|---|---|
| N=4096 | 14516 (7424) | 2111 (1109) | 2680 (1421) | **1710 (847)** |
| N=12288 | 36290 (18833) | 6974 (2766) | **6484 (3184)** | 5152 (2599) |
| N=24576 | 69745 (36298) | 13463 (5260) | **12162 (5941)** | 10303 (5254) |

TOPS（有效值）：ours 纯 GEMM 六个形状全部 **161-164 TOPS**；native 全链折算 119-131
（二轮口径 124-154，一致）；eager 全链折算 19-24——`_int_mm` 默认策略 + 每调用
`weight.T.contiguous()` + 分块 rescale，这就是 ComfyUI 现役 GEMM 的真实价位。
全链对比：ours 比 native 快 7-10%（N=12288/24576），N=4096 慢 27%（小 GEMM 时
我们的非融合 rotate/quant 占比变大）——比 GEMM 本身两边同为 cuBLAS 系（ ours LT vs
CUTLASS），差距在量化链的融合度。

### e2e 锚点（位级对齐 ComfyUI，2026-12-26）

- txt2img：**46.76 dB / SSIM 0.9999962**，PNG 与 ComfyUI 逐字节相同（md5 16e195ec…），**1.78 s/it**。
- img2img：**52.95 dB / SSIM 1.0000**，PNG 逐字节相同（md5 e6efcfa6…），**4.13 s/it**。
- DiT 预算参考：txt2img 每样本 ≈44.3 s / 50 forward ≈ 884 ms/forward（`bench_kernels.py`
  的 %DiT 列以此为分母）。
