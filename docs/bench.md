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

## 2026-12-26 基线（第十三轮，`make bench` 全量实测）

环境：RTX 4060 Ti 16GB / driver 580.178.04 / libtorch 2.14.0+cu126（venv214 torch 同版同核）/ zlib 1.2.11（系统与 venv 同版）。测量方法见「方法论」。

### 小 op（融合核，µs 中位）

| op | eager 现役(dispatch) | eager(direct) | triton | native | ours |
|---|---|---|---|---|---|
| rms_rope | 9922 (5056) | 9875 (4969) | 1481 (790) | **1178 (630)** | 2286 (1187) |
| adaln 全行 | 1652 (875) | 1600 (823) | 640 (368) | **611 (346)** | 1068 (539) |
| adaln prefix 行 | 825 (125) | 825 (125) | 369 (145) | **348 (122)** | 538 (**38**) |
| swiglu 量化链 | 13948 (7035) | 同左 | 6742 (3404) | **1957 (1021)** | 5098 (2582) |

与第十二轮首测一致（同方法重跑，逐格 ±0-30%，tiny 形状噪声最大）。

### 每样本占比（25 步样本折算，计数见「方法论」）

- **vs native：不同级**——我们每 op 慢 1.5-2.6×，三 op 合计差 **8.6% 的 DiT 采样时长**
  （txt2img 3.81s/44.3s、img2img 8.94s/≥103s，两负载几乎同百分比，时间与 M 同比放大）。
  分 op：swiglu 5.7%/4.9%、rms_rope 2.0%/1.7%、adaln 0.9%/2.1%。差距来源明确：native
  每个都是**单核全融合**（rms_rope=norm+rope 一遍；adaln=LN+scale+shift 一遍；swiglu=
  激活+旋转+量化一遍、旋转行驻 shared memory），我们每处多 1-3 遍全量访存（swiglu 链
  ~1.4GB vs native ~0.5GB）。
- **vs triton：实测同级**（net ±1% 内，方向随负载反转：txt2img triton 慢 0.85%，
  img2img triton 快 0.64%）——互有胜负：我们的 swiglu 链比 triton 快 1.3×（triton 的
  量化核单独跑、旋转仍走 ATen bmm），rms_rope/adaln 比 triton 慢 1.55-1.69×（triton
  至少把 rope/norm 的元素级部分融了）。
- **vs 现役 eager（今天真实服务路径）：实测我们快 1.5-4.3×/op**（rms_rope 4.3×、
  swiglu 2.7×、adaln 1.5×），三 op 合计省样本的 32%/28%。comfy 现役路径这三个 op 的
  花销 ≈ 我们整步 DiT 的一半。
- 小形状我们反而赢：prefix=52 的 adaln 55µs vs native 118µs（launch-bound 段，核数少
  占优）——tiny 形状不值得优化。

### int8 GEMM（K=4096 三类投影，µs 中位）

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
