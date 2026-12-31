# 去 libtorch（de-libtorch）

**目标**：把 draw.cpp 的算子执行面从 libtorch/ATen 迁到自有实现（库直连 + vendor 核 + 自写核），
最终二进制不再链接 `libtorch_cuda.so`。**红线**（用户裁决，违反即返工）：

1. **md5 锚全程不破**：迁移按算子逐个走，每个替换实现与 ATen 路径**位级一致**；
   现有 e2e 2 步锚是每步的验收闸门。策略分三类：
   - 库直连（A 档）：复刻 ATen 的调用参数与 algo 选择策略（同一 cuBLASLt/cuDNN、同一
     descriptor、同一 heuristic 输入 → 同一内核与归约序）；
   - vendor 同源码（B 档）：拷 ATen 同源上游核（kitchen_sage 判例）；
   - 自写核（C 档）：归约序考古，逐位复刻（rms_rope/adaln/swiglu 融合核判例）。
2. **性能不倒退**：`make bench` 对照 docs/bench.md 基线（txt2img 1.44 s/it 等）。
3. **小步提交，每步锚绿**；双路径并存 + flag 切换，ATen 路径保留到全量迁移完成才删。

## 一、算子分类账

ATen 表面实测（`grep at::` 自由函数，v2.14.0）：**56 个算子**（另有 ~40 个方法式调用，
其中 view/reshape/transpose/permute/slice 等纯元数据操作归底座）。按迁移单位（族）分四档：

| 族 | 算子（调用数） | 档 | 实现路径 | 位保真策略 | 预估轮数 |
|---|---|---|---|---|---|
| **GEMM/linear** | linear(33) matmul(4) mm/bmm(隐含) | **A** | cuBLASLt/cuBLAS 直连 | 复刻 ATen 调用参数（§三、§七） | 2（fp32 TE 切片 + 全量）**已完成** |
| SDPA | scaled_dot_product_attention(12) | A/B/C 拆 | cudnn 后端=直连（**已落地**，§十）；flash=vendor（**已落地**，§十一）；mem_eff=vendor（**已落地**，§十二）；math=零生产调用（§九普查），无需自写 | 见 §五/§八-§十二 | **已完成**（attention 家族全脱 ATen 执行） |
| conv 族 | conv2d(7) conv3d(1) | **A** | cuDNN v9 graph API 直连（**已落地**，§十五：v8 backend-API 形态） | 复刻 ATen 图构造 + engine heuristic | **已完成** |
| norm 族 | rms_norm(10) layer_norm(5) group_norm(2) var_mean(1) batch_norm(1) | **C** | 自写核（rms/LN 契约已逐位钉死，见 AGENTS.md）；batch_norm 待查（cudnn or native） | 归约序复刻（vectorized_layer_norm_kernel 契约） | 2 |
| elementwise | silu(17) gelu(5) sin/cos/pow/exp/sqrt/rsqrt/abs(11) where(2) addcmul(4) div(2) clamp_min(2) rsub/add/mul(9) | **C** | 自写核（raw ptr 签名，与现有 kernels.cu 同模式） | 探针对拍（probe_native_eager.py 设施） | 2 |
| RNG | randn(4) Generator/manual_seed(3) | **C** | Philox4_32-10 + normal_distribution 内核复刻 | 种子/offset 递增序 + Box-Muller 序复刻 | 1 |
| upsample 族 | nearest2d exact2d bilinear bicubic lanczos_aa(5) | **C** | 自写采样核 | 边界/aa 权重与 ATen 逐位（lanczos_aa 最重） | 1-2 |
| pooling | avg_pool2d(1) adaptive(1) | **C** | 自写 | 窗口求和序 | 0.5 |
| 内存/布局 | cat(34) stack(8) constant_pad_nd(4) embedding(2) nonzero(2) index_select(7) chunk(8) contiguous/clone | **C** | 自写 gather/scatter/memcpy 核 | 逐位平凡（无算术） | 1（本轮接 cat/stack/pad/index_select；chunk/at::index/embedding 后置） |
| creation | empty(26) zeros(16) ones(3) full(3) arange(32) linspace(4) tensor(16) …like(5) from_blob(2) | 底座 | 底座 Tensor 自带（CPU+CUDA）；本轮接 arange/linspace 全 dtype 面 + 创建族的输出分配走自有 allocator | 逐位平凡；arange/linspace 遵守"CPU 查表后上卡"铁律（生成公式考古见 §十七） | 归底座轮 |
| int8 GEMM | _int_mm(5) | **D** | 已有（cutlass_gemm.cu + int8_gemm_lt） | 已位级（int32 精确） | 0（换管道即可） |
| SAGE attn | klein int8 块 | **D** | 已有（kitchen_sage vendor） | 已位级 | 0 |
| 融合核 | swiglu/rotate+quant/rms_rope/adaln | **D** | 已有（kernels.cu） | 已位级（test_ops 钉死） | 0 |
| 杂项 | aminmax(1) outer(1) kron(1) scalar_tensor(2) | **C** | 自写（CPU 常驻居多：freq 表/Hadamard 构造） | 归约序（aminmax）或 CPU 平凡 | 0.5 |

四档算子数（按族计 16 族）：A 3 族（GEMM、SDPA-cudnn、conv）、B 2（SDPA-flash/mem_eff）、
C 9、D 3。调用密度大头：GEMM 族（37 次）+ elementwise（50+ 次）+ cat/layout（60+ 次）。

**CPU 面不迁移的部分**：tokenizer/unicode/safetensors 本就无 ATen；`at::tensor` 系 host 构造
在底座里保留 CPU 实现；"查表先 CPU 算完再上卡"的既定铁律（inv_freq、sigma 表、vision 坐标表）
意味着相当一部分 arange/linspace/cos/sin 调用留在 CPU 路径，底座的 CPU Tensor 一并覆盖。

## 二、张量底座设计（第十轮实施态定稿）

参考实现取舍（调研结论）：

- **ggml**：`ggml_tensor{type, ne[4], nb[4], data, backend}`，无 allocator（ggml_allocr 另立）、
  图执行。优点是极简；缺点：4-D 上限（我们 rope 矩阵 6-D）、视图=指针算术无所有权、
  流模型薄弱（本项目 TE 侧流预取是 load-bearing）。
- **candle**：Rust `Tensor{storage: Arc<RwLock<Storage>>, layout: shape+stride}`，strided 布局、
  按 tensor 独立分配（无 caching allocator——candle 靠显存托管）。流经 cudarc 的每流队列。
- **tinygrad**：lazy AST + LRU buffer 池，realize 时分配。不适合我们：eager 位级复刻与
  lazy 化简的融合序不兼容。
- **取 candle 的形状**（storage + strided layout，无维数上限），**取 torch/ggml 的内存模型**
  （caching allocator——candle 的逐分配在我们的 1.44 s/it 基线下不可行），流模型自建。

### 本轮实施态（签名裁决下的最小面）

**签名策略裁决（本轮）**：全局函数签名不改（风险过大，且 60+ 调用点的机械替换会淹没位级
审查）——底座在本轮以"storage + allocator + shim"的最小实施态落地，**strided-view 自有
Tensor 类与 from_aten 反向借用随签名大迁移一起落收官轮**（那里才有它的消费者）。本轮
底座的三件事：

- **Storage**（`src/tensor.h`）：引用计数 byte buffer（`data / nbytes / device_index /
  alloc_stream`），`std::shared_ptr` 计数。创建族输出经它分配，`to_aten` 包成
  at::Tensor（见下），ATen 侧从此不再为已迁算子分配。
- **allocator**（`src/tensor.cpp`）：自有 caching allocator——cudaMalloc 段（2MB 粒度）+
  每流空闲表（512B 粒度 best-fit）+ **record_stream 等价物**（`storage_record_stream`：
  块记录外流使用；释放时对每条外流 `cudaEventRecord`，事件未完成的块进 pending 列表
  不参与复用，alloc/empty_cache 时回收）。语义对齐 c10 的 recordStream/release——
  TE 权重预取的侧流别名陷阱（AGENTS.md「跨流裸 cudaMemcpy」条目）在生产中已咬过
  一次，接口现在就有，签名迁移轮的算子必须按 c10 纪律调用。`empty_cache()` 释放
  事件已完成的空闲块。CPU 面走 64B 对齐的 posix_memalign（c10 CPU allocator 同款）。
  CUDA Graph 捕获区内分配 = cudaMalloc 会毒化捕获——warmup 先行分配使捕获期命中
  池（同形状），池未命中时既有捕获失败闩回退 eager 兜底，capture-aware graph pool
  预留给收官轮。
- **ATen 互转 shim**（迁移期的关键结构，保证"算子逐个迁移而全局签名不炸"）：
  - `to_aten(storage, sizes, strides, dtype)`：`at::from_blob` + keep-alive 闭包
    （deleter 持 shared_ptr，张量死亡 → Storage 释放 → 块回自有池），**零拷贝**。
    元数据（shape/stride/dtype/device）仍由 at::Tensor 携带——视图语义
    （`suggest_memory_format`/`is_contiguous`/narrow 的 stride 数学）直接读 ATen 的
    判定，不重抄（它们是纯元数据，不进执行面）。
  - `from_aten`（零拷贝借用自有类型）：**随自有 strided-view Tensor 类一起落收官轮**
    （本轮无消费者，不造死代码——路线图如实记录）。
  - 新算子签名保持 at::Tensor 进出。底座类型在算子实现内部生长；全量迁移完成后再做
    一次性签名切换（最后一轮）。

RNG：`PhiloxState`（seed + offset），`randn` 的 offset 递增率复刻
distribution_kernel.cu（每个 launch 消耗 `(grid*block/4)*unroll` 个 counter——精确值
待 RNG 轮探针定案；第九轮已实测钉死，见 §十六）。

## 三、GEMM 族位保真规格（A 档判例，本轮切片落地）

ATen v2.14.0 源码（aten/src/ATen/native/Linear.cpp、native/cuda/Blas.cpp、cuda/CUDABlas.cpp、
cuda/CublasHandlePool.cpp）+ venv214 默认值实证（TF32 off、无 workspace env、bf16 splitk 允许）：

- **linear 无 bias** → `matmul` → 3D@2D 折叠成 2D mm（`M'=S`，convrot 判例已证折叠）→
  `addmm_out_cuda_impl(beta=0)`：**beta=0 永不进 Lt 路径**（`isInputCompliesAddmmCudaLt`
  要求 beta==1）→ 经典 cuBLAS：
  - fp32：`cublasSgemm(h, CUBLAS_OP_T, CUBLAS_OP_N, m=N, n=M, k=K, &1, w, K, x, K, &0, out, N)`
    （m/n 是 cublas 列主序：C 列主 N×M = out 行主 M×N 的转置视图；w 以存储布局直传，
    TRANSA=T 抵消）。
  - bf16：`cublasGemmEx(h, T, N, N, M, K, &falpha, w, CUDA_R_16BF, K, x, CUDA_R_16BF, K,
    &fbeta, out, CUDA_R_16BF, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP)`，
    调用期间 math mode = CUBLAS_DEFAULT_MATH（bf16 reduction 默认允许 splitk，不加
    DISALLOW mask）。
  - **handle 状态必须复刻**（否则 cublas 内部 algo 选择漂移 → 归约序变）：
    `cublasSetStream(当前流)` 每次调用前设置；`cublasSetWorkspace(h, ws, 8519680)`
    （`CUBLAS_WORKSPACE_CONFIG` 缺省 `:4096:2:16:8`，sm_89 非 Hopper/Blackwell）；
    `cublasSetMathMode(CUBLAS_DEFAULT_MATH)`（TF32 off 实证）。
- **linear 带 1D bias**（输入 2D 或 nD 连续）→ `at::addmm(bias, x2d, w.t())` →
  beta=1 + bias 可熔 → **cuBLASLt gemm_and_bias 路径**：
  - descriptor：compute=`CUBLAS_COMPUTE_32F`（fp32）/同（bf16），scale=`CUDA_R_32F`，
    TRANSA=T、TRANSB=N，`CUBLASLT_EPILOGUE_BIAS` + BIAS_POINTER；
  - 布局（CuBlasLtMatrixLayout 的 t-swap 语义）：A=(ab, K, N, ld=K)（w 直传）、
    B=(ab, K, M, ld=K)、C=D=(c, N, M, ld=N)；
  - preference：`MAX_WORKSPACE_BYTES=1048576`（CUBLASLT_WORKSPACE_SIZE 缺省 1024 KiB；
    统一工作区不改尺寸）+ `MIN_ALIGNMENT_{A,B,C,D}` = 指针实际对齐
    （`getAlignment`：≤256 的最大 2 的幂整除地址——caching allocator 512 对齐 → 256）；
    fp32 不设 REDUCTION_SCHEME mask，bf16 默认（AllowReducedPrecisionWithSplitK）不设；
  - **heuristic 请求 1 个结果，直接用 heur[0]，无 autotune**；`cublasLtMatmul(h, desc,
    &alpha(1), w, Ad, x, Bd, &beta(0), out, Cd, out, Cd, &algo, ws_ptr, 1048576, stream)`；
  - heuristic 返回 0 或调用失败 → 回退经典 gemm + bias 显式广播加（复刻该回退分支）。
  - alpha/beta 按值放栈上取地址传（opmath fp32）。
- **algo 选择的位级论证**：同一 cublasLt/cublas 库、同一 descriptor/preference/workspace
  尺寸、同一 GPU → heuristic 返回同一 algo → 同一内核与归约序。形状（含 M' 折叠后的
  尺寸）两侧一致（调用侧不改形状语义），故 cublas 内部按形状换 algo 的行为（convrot
  down-proj M'≈2496-2788 判例）自动同轨。

## 四、迁移路线图（价值/风险排序）

1. **GEMM 族 fp32/bf16 linear 子族**（第一轮切片，已完成）：TE 全 fp32 linear（te.cpp
   run_layer 7 处）、vision 塔线性（fp32/bf16 带 bias）、DEQUANT 分支。验收 = 位级
   A/B 单测 + e2e 锚（见 §六）。
2. **GEMM 族全量（已完成，见 §七）**：DiT modulation/末层 linear（qwen/flux3）、
   convrot 反量化的 matmul（3D 折叠 + bmm 路径）、`rotate_act`、TE/O1 的 rope 频率
   外积。flag `DRAW_LT_GEMM`。
   普查勘误：VAE 无 GEMM 调用点（conv + SDPA only），路线图原列的"VAE 线性"不存在。
3. elementwise C 族（raw-ptr 核，无底座依赖，与既有 kernels.cu 并轨）。
4. **底座轮（第十轮，本轮）**：Storage + caching allocator（record_stream 等价物）+
   to_aten shim 落地（§二实施态；自有 strided-view Tensor 类与 from_aten 随收官轮的
   签名切换落地）+ creation/layout 族（cat/stack/arange/linspace/pad/index_select，
   §十七）；chunk/…like/zeros-ones-full/at::index/embedding 面后置。norm 族（rms/LN
   契约已钉，group_norm/batch_norm 考古）——已完成（§十四）。
5. conv 族（cuDNN 直连，VAE encode/decode + flux2 strip 语义）——**已完成（§十五）**。
6. upsample/pooling/RNG/杂项——已完成（§十六）。
7. SDPA 族（§五/§八-§十二）——cudnn 段已直连（第三轮）；flash 已 vendor（第四轮，
   §十一）；mem_efficient 已 vendor（第五轮，§十二）；math 后端零生产调用（普查 §九），
   无需自写。**attention 家族完成：全部生产段脱离 ATen 执行。**
8. 收官：删 ATen 路径与 libtorch 链接、签名一次性切换（含自有 strided-view Tensor 类、
   from_aten、allocator 的 capture-aware graph pool）、全量 make check + bench。

## 五、attention 专项调查（本轮只调查不实现）

现状：SDPA 12 个调用点分四处——DiT（qwen/flux3 int8 块走 SAGE 已自有；fp32 块走
ATen SDPA）、TE、vision 塔、VAE、O1 两段式。AGENTS.md 已钉死语义约束（连续性、
后端优先级按段、<128K 绕过）。

- **flash（FA2）**：ATen 源 = `aten/src/ATen/native/transformers/cuda/flash_attn/`
  （vendor 自 Dao-AILab/flash-attention，**BSD-3**；含 flash_api/flash_fwd_kvsplit 等约
  20 文件）。依赖：CUTLASS 头（我们已有 fetch-cutlass.sh 设施）+ C++17；无 Python/torch
  运行时依赖（核本体自包含）。编译偶：需复刻 ATen 的 flash_attn 编译 flags（
  `__CUDA_NO_HALF_OPERATORS__` 等一组 -D，缺一个就不是同一颗 SASS）。
  **结论：vendor 可行**，路径与 kitchen_sage 判例同构。预估 1-2 轮。
- **mem_efficient**：ATen 源 = `aten/src/ATen/native/transformers/cuda/mem_eff_attention/`
  （vendor 自 xformers，**MIT** + CUTLASS **BSD-3**；kernel_forward.h 按 arch 模板展开）。
  依赖面同 flash（CUTLASS 头）。编译例化量大（需要限制 arch=sm89 缩编译时间）。
  **结论：vendor 可行——已完成（§十二）**。
- **cudnn 后端**：ATen 走 cuDNN 9 graph API（frontend 头库，**Apache-2.0**，header-only；
  本项目 third_party/libtorch/lib 已带 `libcudnn.so.9`——去 libtorch 后可直接链接该 .so
  或系统 cudnn，需钉版本防漂移）。ATen 侧 = `cudnn_attention.cpp` 图构造 + engine
  heuristic。**结论：A 档库直连可行**，位保真 = 复刻图构造与 plan 选择（含 ATen 的
  sm/carveout 属性设置）。预估 1 轮 + 调试。
- **math 后端**：纯 ATen 算子链（bmm+softmax+mask），前序族全就位后自然自有（C）。
- **关键前置（第三轮已完成，见 §九普查表）**：**逐段后端普查**——每个生产 SDPA 调用形状
  实际落到哪个后端。方法：nsys 抓 draw.cpp 六锚 e2e 的内核名归因 + comfy 侧干净进程逐段
  复刻（comfy.ops 分支语义）双向确认，两侧内核名逐一相同。普查结论：**唯一落 cudnn 的
  生产段 = qwen DiT 长文本段（≥128K 元素 + bool mask）**——第三轮已直连（§八/§九）；
  其余段落 flash（大多数）/mem_efficient（TE、fp32 塔、VAE）。
- SAGE int8（klein image 块）已自有，不占本调查。

## 六、本轮切片结论

落点：`src/lt.{h,cpp}`（draw_ops 层，链 CUDA::cublas + CUDA::cublasLt）的
`draw::lt_linear(x, w, bias)`，按 §三规格直连。调用点：te.cpp run_layer 的 7 个
linear（fp32 无 bias，经典 cublas 路径）、vision.cpp 的 8 个 linear（fp32/bf16 带
bias，Lt EPILOGUE 路径）、quant.cpp DEQUANT 分支。范围外（fp16、非连续、k/n≤1）
回退 at::linear 原路。`DRAW_LT_LINEAR=0` 强制回 ATen（生产逃生口，逐次读 env）。

验收：
- 单测（test_quant「lt_linear is bitwise at::linear…」）：TE 8B/4B 全部 7×2 形状 ×
  M∈{77,226,1025}、vision 六形状 × fp32/bf16、3D 带 bias、bf16 无 bias、三个回退
  形态——**83/83 位级断言全绿**；路由计数（classic 25 / lt 13 / fallback 3）钉死
  直连路径真实被执行（静默回退会让位级断言空转变绿，计数是防呆）。
- e2e：check-e2e 6 套件全绿（flux3 t2i/i2i、o1、qwen21、ref、serve——TE 8B/4B +
  vision fp32/bf16 全部经 lt_linear），PNG 锚逐字节不变。
- 性能对照（本机实测 vs docs/bench.md 基线）：txt2img te 2237 ms（基线 2255）/ sample
  1.43 s/it（基线 1.44）/ vae 1246 ms——噪声带内无回退；op 表 12 行全部在基线 ±1%
  内。Lt heuristic 每调用重查与 ATen 同价（ATen gemm_and_bias 亦无 plan 缓存）。

后续族迁移沿用本切片的三件套：**位级 A/B 单测 + 路由计数 + e2e 锚**，flag 命名
沿用 `DRAW_<FAMILY>_*`。

## 七、GEMM 族全量（第二轮，2026-12-29）

调用点普查（grep `at::linear|at::matmul|at::bmm|at::addmm|at::mm`，src/*.cpp）+ ATen
v2.14 分派考古（LinearAlgebra.cpp `_matmul_impl`/`should_fold`、Blas.cpp
`baddbmm_out_cuda_impl`/`prepare_batch_matrix_for_cublas`）定案 17 个直连点，全部
落 `src/lt.{h,cpp}`；O1 的 LM 线性全走 int8（无 plain linear 调用点），VAE 无 GEMM
调用点。`src/*.cpp` 至此**零 ATen GEMM 调用**（lt.cpp 自身的回退分支除外）。

| 调用点 | 家族 | dtype | 形态 | ATen 路径 → 直连 |
|---|---|---|---|---|
| qwen txt_in/out（in_layer/out_layer 各 (4096,4096)） | qwen DiT | bf16 | 3D 连续无 bias | should_fold→mm（§六 classic） |
| qwen img_in | qwen DiT | bf16 | **(1,HW,64) 转置视图**（flatten(2).transpose(1,2)） | **B=1 时 should_fold 仍成立**（尺寸 1 批维被 computeStride 吸收 → col-major mm）→ gemm('t','t',N,HW,C,w,lda=C) |
| qwen time/modulation/norm_out/proj_out | qwen DiT | bf16 | 2D + 3D 连续 | fold→mm classic（m=1 形态触发 v2.14 adjust_ld 钳制） |
| flux3 mod3/mlp_embed/final_ada | flux3 | bf16 | (B,1,3072)/(1,256) | fold→mm classic |
| flux3 txt_in / emb_in_cond / final_lin | flux3 | bf16 | 3D 连续（cat/20480 宽） | fold→mm classic |
| flux3 emb_in_image | flux3 | bf16 | **(B,HW,128) 转置视图，B∈{1,2}** | B=1 同 qwen img_in 的 fold；**B=2（base CFG 单前向）走 bmm 分支** → GemmStridedBatchedEx（A=权重侧 expand 视图 batch stride 0；与 fold 的 flags/ld 全同，仅 cublas 入口不同） |
| quant.cpp rotate_act | 全 int8 convrot | bf16/fp32 | (M,G,256)@(256,256)（H 行主序） | fold→mm：gemm('n','n',N,M',K,b,lda=N,a,ldb=K)（A 槽=b！）。M'∈[2496,2784] 的换 algo 区间（前缀 pass 52 行）按形状 A/B 钉死 |
| quant.cpp dequant_convrot_weight/embedding | TE/DEQUANT | fp32 | (n,k/g,256)@h.t()（列主序视图） | fold→mm：gemm('t','n',N,M',K,b,lda=K) |
| te.cpp freqs（te_freqs_cis，O1 共用） | TE+O1 | fp32 | **3D@3D bmm**：(axes,64,1)@(axes,1,S)，axes∈{1,3} | bmm 分支 → axes=1 单 gemm('n','n',S,64,1)（k=1 触发 lda=S→1 钳制）；axes=3 SgemmStridedBatched（inv 侧 stride 0） |

关键考古发现：

- **`cublasAdjustLdLevel3` 的 v2.14 分支形状**：每个 op 按自己的 leading dimension
  钳制（非转置 B 的 n≤1 → ldb=max(k,1)），第一轮的转写抄了旧版（统一钳
  max(k,1)/max(n,1)）——round-1 形状全部 m/n/k>1 从未触发钳制所以 83/83 照绿，
  本轮的 m=1 形态（mod3/norm_out）当场翻出 INVALID_VALUE。转录必须逐版本核对。
- **转置视图 linear 的 B=1/B≥2 分岔**：B=1 折叠、B≥2 bmm，但两边推导出的
  transa/transb/ld 完全一致（w.t() 的 stride (1,K) 使 bmm 的 lda 也等于 K）——分岔
  只影响 cublas 入口（Sgemm vs SgemmStridedBatched），两形态都按形状 A/B 钉死。
- bmm 的 m/n/k/ld 全部由 `baddbmm_out_cuda_impl` 的 result-stride 三分支 +
  `prepare_batch_matrix_for_cublas` 三分支从张量自身推导，不在调用侧硬编码。

验收（三件套 + 性能）：

- 单测（test_quant「lt_matmul and the transpose-view linear are bitwise at the GEMM
  production shapes」）：**82/82 位级断言全绿**——qwen 7 形态（含 img_in 的
  4096/16384 token 两种 HW）、flux3 9 形态（含 emb_in_image 的 B=1/B=2）、convrot
  7 形态（52/58/87 行扫过换 algo 区间 + k=4096 侧 16 组 + fp32 镜像）、DEQUANT 4
  形态（8B/4B/12288/embedding 行）、TE 频率 4 形态（axes 1/3 × S 77/226/1025）、
  2 个范围外回退；路由计数 classic 16 / bmm 8 / mm 11 / fallback 2，另
  `DRAW_LT_GEMM=0` 逐次读 env 验证逃生口。round-1 的 83 断言随 adjust_ld 修正复跑
  仍全绿（其形状不触钳制）。
- e2e：`make check` 四线全绿（unit 24 套件 / e2e 6 锚 / memcheck 0 error /
  lint 0 告警）；flux3 base 的 `DRAW_LT_LINEAR=0 DRAW_LT_GEMM=0` 与直连两跑 PNG
  逐字节同 md5。
- 性能（本机 vs docs/bench.md 基线）：qwen txt2img **1.42–1.44 s/it**（基线 1.44，
  seed 42 复现锚 md5 `cb513759…`）/ te 1906–2237 ms（round-1 实测 2237）/ vae
  1198–1246；flux3 dev **0.67 s/it**（基线 0.67）；flux3 base **1.40 s/it**（基线
  1.39；同会话 flags on/off A/B：te 1667 vs 1689、sample 1.40 vs 1.40、vae 1511 vs
  1511——直连零开销，docs 基线里 base 的 te 1.1s 差额是环境项，flags-off 复跑同
  样 1.68s）；O1 **0.95 s/it**（基线 1.00，热缓存）；op 表 12 行全部基线 ±1% 内。

flag：`DRAW_LT_GEMM`（本轮形态：lt_matmul + 转置视图 linear），`DRAW_LT_LINEAR`
（round-1 形态），均默认直连、逐次读 env。

## 八、SDPA 第三轮：段×后端普查 + cuDNN 直连（2026-12-29）

普查方法：`nsys profile` 抓 draw.cpp 六锚 e2e（qwen t2i/i2i、flux3 dev t2i/i2i、base
t2i/i2i、o1 t2i/i2i）按内核名归因（flash = `pytorch_flash::flash_fwd_kernel` 族、
cudnn = `cudnn_generated_fort_native_sdpa_*`、efficient = `fmha_cutlassF_*`、math =
`cunn_SoftMax` 非融合链）；comfy 侧用干净进程逐段复刻（comfy.ops 的 <128K 分支 +
≥128K 优先级序，同形状同 mask 同 flag）以 torch.profiler 抓内核名——**两侧逐一相同**，
与位级锚互证。归因排除项：flux3 `block_forward` 里 `dbg_image_b0` 的 per-backend
bisect 探针（4 次 SDPA/forward，无 env 门控）在 flux3 trace 里制造假 cudnn/math/
efficient 出现——flux3 生产 cudnn 调用数为 **0**，该探针是 ~27 ms/步的预存在性能税
（本轮不动，记录在案）。

### 九、段×后端普查表（sm89 = RTX 4060 Ti，cudnn 9.26 运行时）

| 段 | dtype | 形状 B×H×S×D | mask/causal | <128K 分岔 | 后端（内核） |
|---|---|---|---|---|---|
| qwen TE 8B 层 attention（两 prompt） | fp32 | 1×32×{52,58,32}×128，GQA 32/8 | float 因果+pad 偏置 | ≥128K → comfy 序 | **mem_efficient**（`fmha_cutlassF_f32_aligned_64x128_rf_sm80`） |
| qwen i2i 视觉塔 27 层 | fp32 | 1×16×~1028×80 | 无 | ≥128K → comfy 序 | **mem_efficient**（f32 rf 同上） |
| qwen DiT 长文本段（t2i pos=52 / i2i pos txt2=50） | bf16 | 1×32×~50×128 | bool tril | ≥128K → comfy 序 | **cudnn**（`cudnn_generated_fort_native_sdpa_sm80_flash_fprop_wmma_f16_knob_1_64x64x128_4x1x1_cga1x1x1`）——**唯一 cudnn 生产段，已直连（§八）** |
| qwen DiT 短文本段（neg=18 / i2i slot 前 8 行 + neg txt2=24） | bf16 | 1×32×≤31×128 | bool tril | <128K → 全局序 | **mem_efficient**（`fmha_cutlassF_bf16_aligned_64x128_rf_sm80`） |
| qwen DiT 图像段 + prefix-KV 缓存段 | bf16 | 1×32×4096×128 | 无 | ≥128K → comfy 序 | **flash**（`flash_fwd_kernel` 128,128,32,4） |
| qwen VAE enc/dec 中部 attention | bf16 | 1×1×hw×{768,1152} | 无 | ≥128K → comfy 序 | **mem_efficient**（`fmha_cutlassF_bf16_aligned_32x128_gmem_sm80`；gmem 变体 kMaxK=65536 吃大 head_dim——qwen_vae.cpp 里"head_dim 768 只有 math"的旧注释不实，位级连续性契约不受影响） |
| flux3 TE 4B 层 attention（两 prompt） | fp32 | 1×32×80×128，GQA | float 偏置 | ≥128K → comfy 序 | **mem_efficient**（f32 rf） |
| flux3 txt 块（5×2 步 dev / 5×2 cond base 预处理） | bf16 | 1×24×80×128 | 无 | ≥128K → comfy 序 | **flash** |
| flux3 image_cond 块（ref 流） | bf16 | 1×24×4096×128 | 无 | ≥128K → comfy 序 | **flash** |
| flux3 image 块 + single 块 | int8 | —（SAGE） | — | — | SAGE（自有，不占 SDPA） |
| flux2 VAE attn_block（t2i 1 次 / i2i tiled 多次） | fp16 | 1×1×hw×512 | 无 | ≥128K → comfy 序 | **mem_efficient**（`fmha_cutlassF_f16_aligned_32x128_gmem_sm80`） |
| o1 冷步 AR 段（t2i 30 行 / i2i 176 行，因果方形） | bf16 | 1×32×{30,176}×128，GQA 32/8 | is_causal | t2i <128K 全局序 / i2i ≥128K comfy 序 | **flash**（128,64,64,4 短序列变体） |
| o1 gen 段 + 热步 KV 段 | bf16 | 1×32×{1024,4096}×128，GQA | 无 | ≥128K → comfy 序 | **flash** |
| o1 i2i 视觉塔（ViT，bf16 整塔） | bf16 | 1×16×580×72 | 无 | ≥128K → comfy 序 | **flash** |
| o1 TE | —（tokenizer-only 桩） | — | — | — | 无 SDPA |
| qwen VAE decode（o1 像素管线无 VAE attention） | — | — | — | — | — |

普查对 vendor 清单的含义：flash 是最大头（qwen DiT 图像/缓存段、flux3 全 fp32 段、
o1 全部段）——下一轮 vendor `flash_attn/` 源（BSD-3）；mem_efficient 次之（TE/塔/VAE
三类，f32 rf + bf16/f16 gmem 三个例化形态）——再下一轮 vendor `mem_eff_attention/`；
cudnn 段只有一族，本轮直连完成；math 后端零生产调用（无需自写）。

## 十、本轮直连落点（§八续）

`src/cudnn_sdpa.{h,cpp}`（draw_ops 层）：`draw::sdpa_cudnn(q, k, v, attn_mask,
dropout, is_causal, scale, enable_gqa)`——comfy.ops 的 <128K 分支 + ≥128K 优先级序
语义内建（SdpPriority 由调用点持有不变）；claim 条件 = **有 mask（flash 恒拒收）+
≥128K + can_use_cudnn_attention 门槛逐条复刻（sdp_utils.cpp:968 的 dense 推理域：
dtype/形状/mask 形状/头维 ≤128 且 %8/s_k≠1/确定性关/硬件 sm80-121）+ dropout=0 +
ragged env 未设**；命中即走 cudnn-frontend v1.26.0（third_party/cudnn-frontend，
pytorch 2.14 同 pin）构建的图（MHA.cpp build_graph dense 分支逐句：io=BF16/
中间=FLOAT/计算=FLOAT、SCALE 1×1×1×1 pass-by-value、generate_stats=false、
causal_mask、bias 张量带 dim/stride、fixSizeOneDimStrideSDPA、validate→
build_operation_graph→create_execution_plans({A})→check_support→build_plans），
MHAParams 式 plan 缓存（thread_local 泄漏式）+ variant pack + caching allocator
workspace + 逐调用 cudnnSetStream——与 ATen 同一 libcudnn（third_party/libtorch/lib
的 stub + 系统 9.26 子库）、同 heuristic 输入 → 同 plan 同 kernel。未命中逐字回落
`at::scaled_dot_product_attention`。cudnn.h 从参照 venv 的 nvidia-cudnn-cu12 9.10.2
取用（torch 2.14.0+cu126 wheel 的编译头集；NVIDIA 许可头不 vendor，CUDNN_HOME/env
可覆盖）；libcudnn.so.9 以 full-path 链入 draw_ops。

调用点：qwen_dit.cpp attention() 的分 segment SDPA（普查唯一 cudnn 段）。
attention_cached（无 mask → flash）与其余全部 SDPA 调用点不动。

验收（三件套 + 性能）：

- 单测（test_quant「sdpa_cudnn is bitwise at::SDPA's cudnn branch at the qwen
  text-segment shapes」）：**21/21 位级断言全绿**——生产形状 226/218/1025 ×（permute
  视图 + bool tril mask）、float mask 透传、图缓存二次命中、<128K 短段/无 mask fp32/
  head_dim 136/DRAW_CUDNN_SDPA=0 四类回落逐位一致、mask+causal 拒收与 ATen 同错、
  路由计数 direct 6+1 / fallback 5 钉死。
- e2e：`make check` 四线全绿（unit 21 跑过 / e2e 6 锚 / memcheck 0 error / lint 0 告警）；
  qwen t2i `DRAW_CUDNN_SDPA=0` 与直连两跑 PNG 同 md5 `cb513759…`；直连后 nsys 归因
  与直连前**逐内核逐 grid 相同**（cudnn 32 次 (1,32,1) 同名同 grid——同 kernel 的
  直接证明）。
- 性能（25 步生产跑 vs docs/bench.md 基线）：qwen txt2img **1.43–1.44 s/it**（基线
  1.44，flags on/off 同会话 1.44/1.44）；flux3 dev **0.67 s/it**（基线 0.67）；o1
  **0.94 s/it**（基线 0.95–1.00）；op 表 12 行基线 ±1% 内。直连图构建一次 ~百 ms 级
  由 plan 缓存摊销（与 ATen 同构）。

flag：`DRAW_CUDNN_SDPA=0` 强制回 ATen 路径（生产逃生口，逐次读 env）。

## 十一、SDPA 第四轮：flash-attention vendor（2026-12-29）

普查表 §九 的 flash 段是最大头（qwen DiT 图像/缓存段、flux3 txt/image_cond 块、o1 全段
含视觉塔）。本轮把 ATen 的 flash 后端整个 vendor：**kernel .cu 原样拷贝 + 宿主分派逐句
转录 + 编译偶复刻到 SASS 逐字节相同**。

### Vendor 组成与来源

- 源头勘定：venv214 wheel 的 `COMMIT_SHA=08187d9e`，v2.14.0 tag（2b3ec348）只比它多一个
  test-only 提交，flash_attn 子树两 commit 间零 diff——拉 tag 即拉 wheel 源。上游不是
  aten 里那 4 个 glue 文件，而是 pytorch 的 `third_party/flash-attention` submodule pin
  `14c3779`（flash_api.cpp 的 `#include <flash.h>` 从它解析；`flash_attention` OBJECT
  库编 `csrc/flash_attn/src/*.cu`）。2.14 的例化已拆成每变体一个 .cu 文件
  （`flash_fwd_hdim*_sm80.cu`，generate_kernels.py 自动生成）。
- `third_party/flash-attn/src`（BSD-3，git 入库，18 文件，未改动）：普查命中的 3 个
  例化 .cu + 头闭包。sm8x 上 head_dim∈(64,128] 落 hdim128 文件（non-causal
  `flash_fwd_kernel<128,128,32,4>`、causal `<128,64,64,4>`），head_dim∈(64,96] 的
  non-causal 落 hdim96 文件（`<96,128,64,4>`——**o1 ViT 的 head_dim 72 是普查表核对出
  的第三个变体**：HEADDIM_SWITCH 上取整到 96、Is_even_K=false、scale=1/sqrt(72)）。
  bwd/splitkv/varlen/fp16/hdim≤64 或 >128 一概不 vendor（claim 门槛拒收）。
- 头依赖：pytorch pin 的 **cutlass v4.6.1**（`e05f953a`，`tools/fetch-cutlass-flash.sh`
  拉 `third_party/cutlass-flash`，非 git 入库）——与 cutlass_gemm.cu 的 v3.7.0 树严格
  隔离，-I 只挂各自编译单元。宿主层 `src/sdpa_flash.cpp`（draw_ops 层）转录 ATen
  `flash_api.cpp` 的 mha_fwd 密集路径（set_params_fprop / set_params_splitkv /
  num_splits_heuristic 逐函数、attention.cu flash 分支的 transpose+calculate_scale），
  例化分派收窄到 3 颗——ATen 的 run_mha_fwd 例化 24 组合，全量进 vendor 违背面最小化。

### 编译偶与位保真证据

flags 考古三处：① `torch.__config__.show()` 的 CUDA_FLAGS（记录 wheel 的 nvcc 调用
flag 集）；② CMake Release 缺省 `-O3 -DNDEBUG`（CMake CUDA 默认实测）；③
`caffe2/CMakeLists.txt:1130-1137` 的 torch_cuda 专属 define
（FLASH_NAMESPACE=pytorch_flash / FLASHATTENTION_DISABLE_ALIBI /
FLASHATTENTION_DISABLE_SOFTCAP / **UNFUSE_FMA**——softmax.h 里的数值 flag）+
`ATen_ATTENTION_KERNEL_SRCS` 的 TORCH_ASSERT_NO_OPERATORS。无 --use_fast_math（ATen
不给 flash 用，与 kitchen_sage 相反）。nvcc 是系统 12.6.85（与 wheel 的
`release 12.6, V12.6.85` 同 build，CMake configure 校验）；arch 取
`-gencode compute_86,sm_86`——wheel 的 fatbin 无 sm_89，本机 4060 Ti 以二进制兼容跑
sm_86 cubin，vendor 复刻的正是这颗。

**SASS 逐字节验证**（位保真承重墙，重验方法）：
`cuobjdump -xelf sm_86 libtorch_cuda.so` 抽出 418 个 sm_86 ELF，按符号表找到 flash 的
per-variant cubin（174=hdim128_bf16_causal、181=hdim128_bf16、321=hdim96_bf16）；
`cuobjdump -sass` 对比我们编译的三个 .o：**函数清单 md5 相同、全部 SASS 指令行 diff
为零**（三方核对：我们的 .o = venv wheel = third_party/libtorch，两 .so 的 flash cubin
同源）。

### claim 门槛与 A/B

`can_use_flash_attention`（sdp_utils.cpp:1047 + sdp_utils_cpp.h 的 dense 组）逐条转录：
userEnabledFlashSDP / CUDA / 4D / 无 mask / q=k=v 同 head_dim≤256 / sm80-121 / 无
requires_grad / causal 方形 / batch-heads 规则（GQA 整除或 MQA）/ 非零 seqlen / 末维
stride 1。**vendor 面额外拒收**（ATen 会接但我们让 ATen 自己跑，防静默位差）：非 bf16、
head_dim∉(64,128] 或非 %8（ATen 走 pad_last_dim 路径）、hdim96 causal、seqlen_q==1
（ngroups swap）、num_splits≠1（splitkv kernel 未 vendor，num_splits_heuristic 逐函数
转录后判定）、dropout>0。comfy.ops 语义（SdpPriority 两分支）内建于 wrapper，五个调用
点（qwen attention 的无 mask 段与 attention_cached、flux3 block_forward 非 kitchen 段、
o1 two_pass_attention、vision ViT）撤掉各自的 SdpPriority 改走 wrapper。

验收：
- 单测（test_quant「sdpa_flash is bitwise at::SDPA's flash branch at the census
  shapes」）：**29/29 位级断言全绿**——直连 11 形态（qwen 4096 图像段 + cat 缓存段、
  flux3 txt 80 / image_cond 4096 / batch-2 行形、o1 AR 30/176 causal、gen 4096 非方形、
  热步 KV cat、ViT 72 头维）+ 回落 10 类（fp32/fp16/hdim 64 与 160/hdim72 causal/
  causal 非方形/splitkv/seqlen_q==1/GQA 不整除同错/非 %8/DRAW_SDPA_FLASH=0）；
  路由计数 direct 11+1 / fallback 10 钉死。参考臂 = at::SDPA 钉 {flash} 单后端。
- 生产形态佐证：nsys 抓 o1 两步 gen——`flash_fwd_kernel<128,128,32,4>` 72 次 +
  `<128,64,64,4>` 36 次，与普查表逐颗对应；三个 `run_mha_fwd_` 例化为 draw 二进制内
  本地符号（vendor 对象直链，非 .so 透传）。
- e2e：`make check` 四线全绿（unit 24 套件 / e2e 6 锚 / memcheck 0 error / lint 0 告警）；
  qwen t2i 与 o1 的 `DRAW_SDPA_FLASH=0/1` 两跑 PNG 逐字节同 md5（逃生口零位差）。
- 性能（vs docs/bench.md 基线）：qwen txt2img **1.42-1.43 s/it**（基线 1.44，flag
  on/off 1.42/1.43）；flux3 dev **0.68 s/it**（0.67）；flux3 base **1.39 s/it**
  （1.39-1.40）；o1 **0.94 s/it**（0.95-1.00，on/off 同值）——同源码同 flags 应零差，
  实测全部噪声带内。op 表 12 行基线 ±1% 内。

flag：`DRAW_SDPA_FLASH=0` 强制回 ATen 路径（生产逃生口，逐次读 env）。

## 十二、SDPA 第五轮：mem_efficient vendor（2026-12-29）

普查表 §九 的 mem_efficient 段是 attention 家族最后一家（TE 8B/4B 层 + fp32 视觉塔、
qwen DiT 短文本段、qwen/flux2 VAE 中部 attention）。本轮把 ATen 的 efficient 后端整个
vendor：**kernel .cu 原样拷贝 + 宿主分派逐句转录 + 编译偶复刻到 SASS 逐字节相同**——
至此 SDPA 的三个生产后端（cudnn 直连、flash vendor、mem_eff vendor）全部脱离 ATen 执行，
math 后端零生产调用（§九），**attention 家族迁移完成**。

### Vendor 组成与来源

- 源头勘定沿用 flash 轮判例：venv214 wheel 的 `COMMIT_SHA=08187d9e`，v2.14.0 tag
  （2b3ec348）只多一个 test-only 提交，`git diff 08187d9e v2.14.0 -- aten/src/ATen/
  native/transformers` 为空——transformers 子树两侧同源。
- `third_party/mem-eff-attn`（pytorch 的 Meta BSD-style 子树，git 入库，未改动）：三个
  例化 .cu（`cutlassF_{bf16,f16,f32}_aligned.cu`）+ 头闭包。每个 .cu 携带 12 个例化
  （4 arch × 3 形态），compute_86 下 arch guard 把 sm50/70/75 例化折成 printf 桩——与
  wheel 的 sm_86 cubin 同构。**例化集 = cc∈[80,121] 分派表的全部 9 颗**（每 dtype
  64x64_rf / 64x128_rf / 32x128_gmem 三颗，即 dispatch_cutlassF 在本机 cc 89 会走的
  全部条目）；notaligned/backward/dropout 文件不 vendor（claim 门槛拒收）。
- 头依赖复用 flash 轮拉的 **cutlass v4.6.1 pin**（third_party/cutlass-flash，
  `tools/fetch-cutlass-flash.sh`）——torch_cuda 编这些文件靠的就是同一棵树；与
  cutlass_gemm.cu 的 v3.7.0 树隔离不变。
- 宿主层拆两半：`src/sdpa_memeff.cpp`（walk 层：comfy.ops 两分支的 SdpPriority、
  **claim = at::_fused_sdp_choice**（参考 walk 在 attention.cpp:813-817 问的同一个
  stub、同一优先级状态下的问题"这段落到哪个后端"）+ convert_boolean_attn_mask +
  preprocess_mask 的 pad-8/expand + 逃生口）与 `src/sdpa_memeff_kernels.cu`
  （attention.cu:1515-2003 的 `_efficient_attention_forward` 稠密 CUDA 路逐句转录
  + `_scaled_dot_product_efficient_attention_cuda` process_chunk 转置；`<<<>>>` 语法
  要 nvcc，out-of-band 编译）。

### 编译偶与位保真证据

flags 三源考古同 flash 轮，**mem_eff 侧差异**：`caffe2/CMakeLists.txt:911-912` 的
`set_property(SOURCE ATen_ATTENTION_KERNEL_SRCS APPEND COMPILE_DEFINITIONS
"TORCH_ASSERT_NO_OPERATORS")` 同时盖 flash 与 mem_eff 的 kernel .cu（aten/src/ATen/
CMakeLists.txt:367/379 都把各自 kernels 列表 append 进 ATen_ATTENTION_KERNEL_SRCS）；
`USE_MEM_EFF_ATTENTION`（caffe2:1139-1141）是 torch_cuda target 级 define、只被
attention.cu 的 `#if` 用，kernel 子树 grep 零引用；CUTLASS_ENABLE_*/CUTE_SM90_* 目录
define 同样零引用。**即 mem_eff 的 per-file define 只有 TORCH_ASSERT_NO_OPERATORS，
没有 flash 侧的 UNFUSE_FMA 数值标志**。MEMEFF_FLAGS = FLASH_FLAGS 基座去掉四个 flash
专属 define（FLASH_NAMESPACE / FLASHATTENTION_DISABLE_ALIBI / FLASHATTENTION_DISABLE_SOFTCAP
/ UNFUSE_FMA）；nvcc 同系统 12.6.85（configure 校验沿用 flash 块）；同
-gencode compute_86,sm_86。`sdpa_memeff_kernels.cu` 是自有宿主文件（非 wheel 对象），
编译取同基座 + `-std=c++20` 且**不带** TORCH_ASSERT_NO_OPERATORS（它 include
torch/torch.h，该 define 会 #error；SASS 对等只约束 vendored kernel 对象，本文件无
自有 device code）。

**SASS 三源验证**（重验方法，与本轮实测）：`cuobjdump -xelf sm_86` 抽两个 .so 的
418 个 sm_86 ELF，mem_eff cubin 落位 2874（bf16）/2881（f16）/2895（f32），wheel 与
third_party/libtorch 三个 cubin 逐字节相同；`cuobjdump -sass` 对比 CMake 编的三个 .o：
**函数清单 md5 相同（dfb9254d…/35e67cba…/88c7bbed…）+ 全部 SASS 指令行 diff 为零**
（bf16 9443 行 / f32 13532 行 / f16 9740 行）。

### claim 门槛与 A/B

claim 分两层：① walk 层问 `at::_fused_sdp_choice`（优先级状态由 wrapper 的
SdpPriority 持有，comfy 序 ≥128K / 全局默认序 <128K 两分支内建）——非 efficient 落点
一律回退 `at::scaled_dot_product_attention`（mask 原样透传），参考 walk 落 flash/
cudnn/math 或抛错都逐位复现；② vendor-scope 拒收（ATen 会接但我们让 ATen 自己跑）：
dropout≠0、is_causal（普查的 mem_eff 段全是 mask-bias 或无 mask）、非 4D 稠密、
`DRAW_SDPA_MEMEFF=0`。转录层的 launchKernel 检查链（kMaxK / 对齐 / shmem）逐条照抄，
无内核命中时回退 ATen（它会在同输入上抛同错）。五个调用点接线：te.cpp 层 attention、
vision.cpp fp32 塔（bf16 塔仍走 sdpa_flash）、qwen_dit.cpp 短文本段（<128K 分支，
长文本段仍走 sdpa_cudnn、图像段 sdpa_flash）、qwen_vae / flux2_vae 的中部 attention
（两 VAE 调用点的本地 SdpPriority 撤掉，由 wrapper 持有）。

验收：
- 单测（test_quant「sdpa_memeff is bitwise at::SDPA's mem-efficient branch at the
  census shapes」）：**26/26 位级断言全绿**——直连 12 形态（TE 8B 两 prompt 52/58/32
  GQA fp32 偏置 mask（含 pad 列）、flux3 TE 4B 80、视觉塔 1028×80 fp32、qwen 短文本
  18 方形 tril（preprocess pad-8 路径）+ 8×24 矩形 tril、qwen VAE gmem 768/1152、
  flux2 VAE fp16 512@16384、f32 head_dim 256（f32 gmem 第三槽））+ 回落 8 类
  （is_causal/dropout（philox 重播种逐位）/flash 落点/cudnn 落点/3D/GQA 不整除同错/
  DRAW_SDPA_MEMEFF=0）；路由计数 direct 12+1 / fallback 8 钉死。参考臂 = at::SDPA 钉
  {efficient} 单后端。
- 生产形态佐证：nsys 抓 qwen 2 步 t2i——`fmha_cutlassF_f32_aligned_64x128_rf_sm80`
  72 次（TE 36 层 × 2 prompt）+ `bf16 64x128_rf` 64 次（DiT 短文本段）+
  `bf16 32x128_gmem` 1 次（VAE decode 中部），与普查表逐段对应；57 个 fmha 符号为
  draw 二进制内本地符号（vendor 对象直链）。
- e2e：`make check` 四线全绿（unit 19 跑过 / e2e 6 锚 / memcheck 0 error（白名单新添
  sdpa_memeff*）/ lint 0 告警）；qwen 25 步 t2i 的 `DRAW_SDPA_MEMEFF=0/1` 两跑 PNG
  逐字节同 md5（逃生口零位差）。
- 性能（vs docs/bench.md 基线）：qwen txt2img **1.42/1.43 s/it**（基线 1.44，flag
  on/off 同会话）；flux3 dev **0.69 s/it**（0.67-0.68）——同源码同 flags 应零差，实测
  噪声带内。op表 12 行基线 ±1% 内。

flag：`DRAW_SDPA_MEMEFF=0` 强制回 ATen 路径（生产逃生口，逐次读 env）。

flag：`DRAW_SDPA_FLASH=0` 强制回 ATen 路径（生产逃生口，逐次读 env）。

## 十三、elementwise C 族（第六轮，2026-12-29）

调用点普查（grep `src/*.cpp` 的逐元素 at:: 调用 + 方法式调用）登记为热（DiT 采样相，每步跑）/温（每 forward 一次）/冷（TE/VAE 相，每任务一次）三档。热档与采样链全部自写核接管，冷档按形状核覆盖面顺带接管，查表与 CPU 面不动。

### 数值考古结论（ATen v2.14.0 源码，逐函数钉死）

位级契约 = **函数选择 + 舍入边界**，向量化宽度（float4/uint4）不进值。每算子的 ATen 收据：

| 算子 | ATen 源 | 契约 |
|---|---|---|
| addcmul (value=1) | PointwiseOpsKernel.cu → DeviceAddCmulCdiv.cuh `pointwise_op_impl` | **显式 `std::fma(tensor1, tensor2, self)`**——单舍入覆盖 t1*t2+self 全式，t1*t2 不先舍入；拆 mul+add 必差 ulp（AGENTS 铁律的本源）。bf16/fp16 经 accscalar_t=float。alpha≠1 走 `fma(alpha, op(t1,t2), input)`（乘积先舍入）——本项目全部调用点 value=1 |
| silu | ActivationSiluKernel.cu | `x_acc / (1 + ::exp(-x_acc))`，opmath fp32（::exp = expf 标准精度；torch 2.14 CUDA_FLAGS 无 --use_fast_math，flash 轮已考古） |
| gelu erf | ActivationGeluKernel.cu | `(x*0.5f) * (1 + erff(x*M_SQRT1_2))`，左结合先乘 0.5f；无 mul+add 相邻对，收缩免疫 |
| gelu tanh | 同上 | kBeta=M_SQRT2*M_2_SQRTPI*0.5（double 常量折叠后转 float）、`inner = kBeta * (x + kKappa*x^3)`——**torch_cuda 默认 nvcc -fmad 把 `kKappa*x^3 + x` 收缩成单舍入 FMA**。红灯实证：复刻侧用显式 `__fadd_rn(__fmul_rn(kKappa,x^3),x)` 拆开 → fp32 形状 4 断言当场红；`__fmaf_rn` 写死即绿。其余步骤纯乘法链，无收缩面 |
| tanh/cos/sin/exp/erf | UnaryGeometric*/UnaryOps/UnarySpecialOps | `::tanh/::cos/::sin/::exp/::erf` 直接作用在标量（bf16/fp16 隐式升 fp32 再舍回）——标准精度 libdevice 序列，跨编译单元确定 |
| mul | BinaryMulKernel.cu | MulFunctor<opmath>（bf16→fp32），一次舍入 |
| div (tensor÷tensor) | BinaryDivTrueKernel.cu | DivFunctor<scalar_t> 真除；**CPU scalar 除数走倒数乘分支**（既有铁律：除数物化成 CUDA 张量） |
| where / clamp / abs | （select / TensorCompare） | 无算术，逐位平凡；clamp = min/max |
| sub/add (value=1) | TensorIterator binary | 一次 IEEE 加/减 |

### 实现

- `src/elt.{h,cpp}`（draw_ops 层宿主：guard/逃生口/路由计数）+ `src/kernels.cu` 逐元素段（extern "C" raw-ptr，与既有融合核同段同 flags）。flag **`DRAW_OPS_ELEM=0`**（逐次读 env，全族回 ATen）。
- 广播形状声明（核只 claim 这些模式，其余原样回 ATen）：addcmul t2 ∈ {[B,1,d] 门控（非连续的 mod3 chunk 视图由宿主 contiguous 化，B*d 微小）、[B,mid,1] ones_like 密集（t2_dense 索引=i）}；where mask [B,mid] bool + a [B,1,d]（<|tms|> 布局，调用点传未 expand 的视图）；fp32 mul/div 允许 0-dim [1] 广播（sigma/clip 张量）；其余 dense same-shape。bf16 大核（addcmul）带 uint4×8 向量主循环 + 16B 对齐/8 整除 guard，失败落标量核——两条路径都过 A/B。
- in-place 形态（addcmul_ 的 span 写、h.add_(sc)）由宿主把 self 的存储指针直接作 out，调用点语义不变。

### 接线清单（热→冷）

qwen_dit：gated_residual addcmul×2×32 块（本轮最大头，(1,~4.2K,4096) bf16×25 步）、temb/modulation 的 silu×2+tanh×2、build_sequence 的 gelu-tanh、norm_out silu；flux3_dit：block_forward 的 addcmul+addcmul_×30 块、mod3/mlp_embed/final silu；o1_dit：MLP silu_mul×36 层×28 步、hidden 加链×2×36×28、where <|tms|>、终速 sub/div；sampler：sample()/sample_batched() 的 cfg+to_d+euler 全链、sample_lcm() 的 noise_scaling+clamp（16.7M/12.6M fp32×步）；te.cpp：MLP silu_mul fp32 + 残差加×2；vision.cpp：三处 merger gelu（erf，fp32+bf16 两态）+ block MLP gelu-tanh；qwen_vae.cpp：silu×6 + 残差加×2（bf16 大张量）。

### 剩余清单（如实报告，冷路径/小表，判例已立待接管）

- kitchen_gn 的 fp32 addcmul + fp16 silu——channels-last 3d 布局需要步进索引核（归 norm/conv 轮顺带）
- flux2_vae 的 bn `sqrt(var+eps)` + `z*s+m` fp16 通道广播、tiled decode 的加权平均（后者 CPU 面，不迁）
- qwen_latent process_in/out 的通道广播（(1,C,1,1) 对 (1,C,H,W)）
- ops.cpp vae_rms_norm 的 `div/clamp_min*sqrt*gamma` 尾链（dim-1 广播）+ `x.norm` 归约归 norm 轮
- te_apply_rope_split_half1 的 mul+addcmul_（strided 4D 视图）
- 查表类：timestep_embedding / rope_pos / te_freqs_cis / vision inv_freq 的 exp/pow/cos/sin（≤(N,128) 小表；受"CPU 查表后上卡"铁律与 fp64 pow 考古约束，随底座轮）
- 微小张量：o1 sigma 的 clamp_min/rsub/mul(1000)、quant scale 的 clamp_min/where、ops.cpp adaln 的 1+scale
- sdpa wrapper 的 convert_boolean_attn_mask where（一次性小转换）、pipeline process_output 全 CPU 面（不迁）、PNG encode CPU 面（不迁）

### 验收

- A/B：test_quant 7 用例 **95 断言位级**（普查形状族：qwen 门控 4146/4101 前缀两态、flux3 B=2 12288 宽、ones_like 密集 t2、非连续门控视图、4095 标量尾形状、silu/gelu 的 bf16+fp32×4 形状含 5D、o1 4097 行、<|tms|> 31×4096、fp32 采样器全家含 0-dim 广播与转置视图回退；vec/scalar 两条核路径都过）；路由计数 12 项 direct 全 +1 且 fallback=0；`DRAW_OPS_ELEM=0` 11 断言全走 ATen 且 fallback 计数 >10。
- 红灯判例：gelu tanh 的 FMA 契约（见考古表）。
- memcheck：7 用例 0 error（Makefile 白名单已扩 elt_*）。
- e2e：`make check` 四线全绿（unit 24 套件 / e2e 6 锚逐字节 / memcheck 0 error / lint 0 告警）；
  qwen 25 步 gen 的 `DRAW_OPS_ELEM=0` 与直连同会话三跑（default/flag-off/default）PNG
  逐字节同 md5（逃生口零位差；另证一轮两构建五个 fresh 进程全程同一 md5——单次
  first-run 异值不复现、与 flag 无关，疑为分配器地址运气改写 cublasLt heuristic 的
  既有环境风险，记录在案）。
- 性能（vs docs/bench.md 基线）：qwen txt2img **1.41–1.45 s/it**（基线 1.44，te
  1954–2634 ms / vae 1217–1304 ms，噪声带内）；flux3 dev **0.69 s/it**（0.67–0.68）；
  o1 **0.90 s/it**（基线 0.94–1.00——36 层 MLP 的 silu_mul + 残差加链是本轮核的
  受益方向）；op 表 12 行与第二十九轮基线持平（bench_ops 全绿）。

## 十四、norm C 族（第七轮，2026-12-29）

调用点普查（grep `at::rms_norm|at::layer_norm|at::group_norm|at::batch_norm`，src/*.cpp）登记
16 处接线 + 2 处留 ATen。实现落 `src/norm.{h,cpp}`（draw_ops 层宿主：guard/逃生口/路由计数）
+ `src/kernels.cu` norm 段。flag **`DRAW_OPS_NORM=0`**（逐次读 env，全族回 ATen）。

### 位级考古结论（ATen v2.14.0 源码 + libtorch SASS 逐条钉死）

| 算子 | ATen 路径 | 契约 |
|---|---|---|
| rms_norm | layer_norm.cpp `rms_norm_symint`：channels-last / complex / weight dtype 不匹配走均值复合链；其余 `_fused_rms_norm_cuda` → LayerNormKernelImplInternal（rms=true） | 与 LN 同一个 `vectorized_layer_norm_kernel`：门 = T∈{float,Half,BFloat16} ∧ N≤2^24 ∧ N%4==0 ∧ X/Y/gamma/beta 按 4·sizeof(T) 字节对齐（bf16=8B、fp32=16B）；(32x,4y) 块每行；vec4 步进 `i=thrx; i+=numx`；rms 分支 sigma2 累加（FMA 链），combine 纯加无 guard；apply `gamma*(rstd*x)`（无 affine `rstd*x`） |
| layer_norm | layer_norm_kernel.cu `layer_norm_cuda`，输入 expect_contiguous | 同上向量核：Welford online（`delta*(1/count)` + `delta*(val-new_mean)`，-fmad 收缩成 FFMA）→ shuffle-down 16..1 → 4-warp shared combine（offsets 2,1，count>0 guard）→ sigma2/N（真除法）→ rsqrtf；apply `rstd*(x-mean)`，affine `gamma*inner+beta` 收缩成单舍入 FFMA（y_fma 探针实证） |
| group_norm | group_norm.cpp `native_group_norm`：CUDA 恒 NCHW Contiguous（Y=empty_like(Contiguous)）；mean/rstd 存 fp16 + fp32 acc 副本 | RowwiseMomentsCUDAKernel（WelfordOps：mean 步真除法 `delta/nf`，m2 步 FFMA；threads = D·HxW<512 ? 32 : 512；BlockReduce 两段 warp 树 + nf==0 guard；**eps 以 `static_cast<scalar_t>(eps)` 先舍入到 fp16** 才参与）→ ComputeFusedParams（a=rstd·gamma 精确、**b 的 mul+add 不收缩**——beta 三元操作数挡住 -fmad，SASS 为 FMUL+FADD 分离舍入）→ apply `a*x+b` 收缩 FFMA、单 fp16 舍入 |
| batch_norm(eval) | `_select_batch_norm_backend`：weight/bias 未定义 → 非 cudnn → Native | save_mean=fp32 上行拷贝；invstd=rsqrtf(var+eps) fp32（compat::rsqrt=::rsqrtf）；transform kernel 读预计算 invstd，gamma=1/beta=0（weight/bias 未定义），`fp16(fma(1·(x-mean), invstd, 0))` |

### 红灯判例（两枚，均为本轮实证）

1. **"平凡 mul+add 显式 intrinsic 化"不等价**：LN 的 online mean 步与 Welford combine 的
   mean FMA 配对，显式 `__fdiv_rn/__fmaf_rn` 写死与 ATen 编译产物差 1 fp32 ulp——N=1152
   （非均匀计数 12/8 每线程）28/64 行红，N∈{512,1024,4608}（全 2 幂或均匀计数，coef 精确、
   配对退化）全绿，这正是既有 adaln 融合核（4096 宽，计数全 2 幂）当初被掩盖的原因。
   **判例规则：ATen 源文本怎么写就怎么移植，同一 TU 同一 nvcc 下 nvcc 会做出与 torch_cuda
   相同的收缩/倒数选择（verbatim 转录 == libtorch 位级三方实证）。**
2. **group_norm 的 b 参数不收缩**：`-scale*mean + (beta ? … : 0)` 的三元 beta 挡住了
   -fmad，libtorch SASS 为 FMUL+FADD 分离舍入；apply 侧 `a*x+b` 无三元、正常收缩 FFMA。
   实证：b 显式 fma 形态在 (2,512,4,5) 稳定 1 元素差 1 fp16 ulp（fp16 stats 对比
   0/64 全等，差异在 fp32 lsb——torch 重算定位到 b 与 y 的舍入形式组合）。

### 接线清单（16 处）

- rms_norm ×9：o1_dit ln1/ln2/final_norm（bf16 4096，热路径 36 层×28 步）+ qn/kn（bf16
  128，transpose 视图→wrapper 内 contiguous 镜像 ATen 的 expect_contiguous）×2；
  te.cpp rms（fp32 4096 8B / 2560 4B）；ops.cpp zero_centered_rms（fp32 4096）；
  ops.cpp rms_rope 回退两臂（bf16 128，fast guard 不中时）
- layer_norm ×5：vision.cpp 四处（fp32/bf16 1152+4608 affine eps 1e-6）+ ops.cpp adaln
  回退（flux3 bf16 3072 无 affine；4096 宽仍走既有 draw_adaln_fused）
- group_norm ×2：flux2_vae attn_block/attn_block2（fp16 channels-last (1,512,H,W)
  groups=32 eps 1e-6；输出 NCHW contiguous 镜像 ATen）
- batch_norm ×1：flux2_vae encode（fp16 NCHW (1,128,h,w) 无 affine eps 1e-4）

### 留 ATen 登记（渐进原则，如实报告）

- **kitchen_gn 内部**（flux2 fused 链的 at::var_mean/stack/rsqrt/addcmul/silu/pad）：
  EAGER 后端判例已按 ATen 链移植（kitchen_gn.cpp），channels-last 3D 步进形态成本畸高，
  按本轮纪律不硬啃；e2e 由同一 libtorch 逐位构造保证
- **vae_rms_norm 尾链**（ops.cpp：x.norm(2,1,true) 归约 + clamp_min/div/mul dim-1 广播）：
  ReduceNormKernel 归约序考古是独立一轮的量，调用在 VAE 相（每任务一次），冷路径
- rms_norm_fp32（ops.h）无生产调用者（死代码，不动）；rms_rope 融合 guard 命中的生产
  形态不经 rms_norm 路径

### 验收

- A/B：test_quant 5 用例 **50 断言位级**（普查形状族：o1 q/k transpose 视图+contiguous
  双形态、4096/2560/128 rms 全 dtype、vision 1152/4608 fp32+bf16 affine、flux3 3072
  无 affine、gn channels-last+contiguous ×(16,16)+(2,2)(32 线程分支)+B=2 索引钉、bn NCHW
  +channels-last 回退；1022 回退 + fp16 未声明 dtype 回退 + `DRAW_OPS_NORM=0` 逃生口）；
  路由计数 6 项 direct +1、fallback=0 钉死。测试输入 manual_seed(7) 固定（数据依赖的
  1 ulp 位差必须可复现才可调试——本轮由此抓到 gn 的稳定 1 元素差）。
- memcheck：白名单扩 `norm_*`/`the norm route*`，**23 用例 0 error**（新核全部过 sanitizer）。
- e2e：`make check` 四线全绿（unit 24 套件 / e2e 6 锚逐字节 / memcheck / lint 0 告警）。
- 逃生口：qwen 25 步 gen 三跑（default/`DRAW_OPS_NORM=0`/default）PNG 逐字节同 md5
  `fcc65224…`（1.42/1.42/1.43 s/it）；hidream-o1 双跑 on/off 同 md5 `f936cec3…`
  （0.91/0.91 s/it，基线 0.90–1.00——36 层 rms 热路径在本轮核上无回退）。
- 性能：op 表 12 行全部基线 ±1% 内（rms_rope 1122.5、adaln 543.7、swiglu_q 1944.6、
  adaln prefix 281.6 µs）；qwen txt2img 1.42–1.43 s/it（基线 1.44）、te 1978–2239 ms、
  vae 1216–1356 ms，噪声带内。norm 单算子在本项目占比小（每样本 <0.5 s DiT 预算），
  本轮定位是脱 ATen 执行面而非提速。

## 十五、conv A 族：cuDNN backend-API 直连（第八轮，2026-12-29）

调用点普查（grep `at::conv2d|at::conv3d`，src/*.cpp + 运行时形状探针）：全部 groups=1、
无 conv_transpose、无 1D。`src/*.cpp` 至此零 ATen conv 调用（conv.cpp 的回退分支除外）。

| 调用点 | 家族/链 | dtype | 形态 | kernel/stride/pad | 布局 |
|---|---|---|---|---|---|
| qwen_vae causal_conv（decode 全部 CausalConv3d：conv2/decoder.conv1/head.2/middle c2 c6/shortcut + encode 同族） | qwen VAE dec+enc | bf16 | 5D squeeze(2) + 5D 权重 select(2,kt-1)（3c786618 t=1 折叠） | 3x3 s1 pad1 / shortcut 1x1 pad0（in≠out） | NCHW（res 链窗口经 rms_norm 物化 contiguous；shortcut 吃非连续窗口视图） |
| qwen_vae VAE::conv（dec_resample 3x3 + AttentionBlock qkv/proj 1x1） | qwen VAE decode | bf16 | 4D | 3x3 s1 p1 / 1x1 p0 | NCHW |
| qwen_vae enc_attention qkv/proj | qwen VAE encode | bf16 | 4D | 1x1 p0 | NCHW |
| qwen_vae encoder Resample | qwen VAE encode | bf16 | 4D 折叠 (b·t) | 3x3 s2 p0（ZeroPad2d 在 conv 外） | NCHW |
| flux2_vae conv2d helper（post_quant/conv_in/mid/up 全 resnet/nin_shortcut/conv_out/attn q k v proj/quant_conv/enc_conv_in/enc_conv_out） | flux2 VAE dec+enc | fp16 | 4D | 1x1+3x3 s1 p0（pad 折进 kitchen fused GN 核） | channels-last（NCHW 权重每次 .contiguous(CL)——与 ATen 同构） |
| flux2_vae strip_down | flux2 VAE encode | fp16 | 4D | 3x3 s2 p0 | CL（窗口 CL-contig 非 NCHW-contig） |
| flux2_vae strip_conv→Upsample | flux2 VAE decode | fp16 | 4D | 3x3 s1 p0（nearest2x 在 strip_fn 内） | CL contig |
| vision PatchEmbed | qwen fp32 塔 / o1 bf16 塔 | fp32 / bf16 | 5D | kernel=(tps,ps,ps)=(2,14,14)/(2,16,16) stride=kernel p0 | NCHW |

生产形状普查（运行时探针，fixture decode+encode 全链）：qwen 2D bf16 共 80+ 形状——decode
strip 窗口 (1,1152,66,128)/(1,288,61,1024)/(1,144,{114,116,118},1024)、encode strip 窗口
(1,96,{171,173,175},1024)/(1,192,{172,173,175},512)、stride2 重采样、1x1 attention、
非连续 shortcut 窗口 (1,288,{59,61},1024)+(144,288,1,1)；flux2 fp16 CL 共 211 形状
（t2i 全链 + tiled i2i 的三 pass strip 窗口，如 (1,128,105,1249)/(1,128,130,706)）；
vision 5D (576,3,2,16,16) bf16 与 (N,3,2,14,14) fp32。**分条循环原样保留**（AGENTS.md
VAE 编码/解码节铁律）：cudnn 看到的每个 conv 问题形状来自分条窗口，heuristic 按形状选
engine——A/B 表覆盖 strip 窗口形状族。

### 调用形态考古（ATen v2.14.0 源码，逐句钉死）

`at::conv2d → convolution → _convolution`（Convolution.cpp）的 Cudnn 分支：
`cudnn_conv_suggest_memory_format(input, weight)`（input/weight 的 suggest_memory_format
任一 CL→CL、5D CL3d）→ `input.contiguous(mf)` → `at::cudnn_convolution`（输出
`empty_cuda(conv_output_size(...), mf)`；forward_out 内 `weight.contiguous(mf)` 再入
raw 层）→ **bias 是 conv 之后的广播加**（cuDNN conv 不带 bias；`reshape_bias` =
(1,C,1,1[,1])，通道广播加留在 ATen elementwise——与既有"通道广播不迁"登记一致）。
backend 选择（`_select_conv_backend`）逐条进 claim 门：is_cuda、4D/5D、groups==1（ Census
全 groups=1；分组 conv 留 ATen）、benchmark=false（benchmark=true 的 timed-FIND 路不
转录，回退即 ATen 原路）、dtype ∈ {fp32,f16,bf16}（bf16 加
supportsBFloat16ConvolutionWithCuDNNv8 门）、int32-safe 尺寸、dilation=1。
`raw_cudnn_convolution_forward_out → run_single_conv`（Conv_v8.cpp，benchmark=false）：
CacheKeyWrapper（ConvolutionParams POD + x/y/w 指针对齐 + operation，FNV-1a 哈希 +
memcmp 相等，LRU 10000 thread-local 泄漏式）→ 未命中走 heuristic-A INSTANT top-1
（TORCH_CUDNN_USE_HEURISTIC_MODE_B 可切 B）→ filterEngineConfigs（DOWN_CONVERT_INPUTS
恒滤；fp32 && !allow_tf32 滤 TENSOR_CORE——allow_tf32 缺省 true 故 fp32 conv3d 不过滤）
→ try_configs（errata 硬编码规则逐条带上：188288 / sm120(CUBLAS_VERSION<130601) /
3d 规则，本机 cudnn 9.26 全部不在窗口内）→ 全 heuristic（跳过已试首条）→ fallback
list（EngineFallbackListBuilder）→ 抛 "GET was unable to find an engine"。描述符：
fixSizeOneDimStride 的 conv 变体（Descriptor.h，nhwc 时通道维最先扫）、
getConvDescriptor 对 bf16/fp16 把 conv data type 折 CUDNN_DATA_FLOAT、CROSS_CORRELATION、
uid 集合 {'x','y','w'}、alignment 取 ≤32 最大 2 幂。plan 缓存命中即
run_conv_plan（workspace 从 caching allocator 按 plan.getWorkspaceSize() 取，
cudnnBackendExecute 一次）。

**位级论证**：同一 libcudnn（third_party/libtorch stub → 系统 9.26）、同一 frontend
v1.26.0、同一 opgraph（描述符逐字段同）、同一 heuristic 输入 → 同 engine config →
同 plan → 同 kernel 归约序。形状两侧一致（claim 门只接 ATen 会送进 cudnn 的形状，
其余回退 at::conv2d/conv3d 原路），故 cudnn 按形状换 engine 的行为自动同轨。

### 验收（三件套 + 性能）

- A/B：test_quant 4 用例 **30 断言位级**（普查形状族：qwen bf16 NCHW 6 形态（strip 窗口
  contiguous、middle 整帧、1x1 qkv、非连续 shortcut 窗口、encode strip、stride2）、
  flux2 fp16 CL 6 形态（contig CL、CL-contig 非连续窗口、conv_out、nin_shortcut、
  stride2 down、upsample contig）、conv3d bf16 o1 生产形状 + fp32 TE 形状 + fp32 2D
  TF32 分支、groups=2 回退逐位 + `DRAW_OPS_CONV=0` 逃生口 on/off/on 三跑路由计数钉死：
  direct 17+2 / fallback 2）。
- memcheck：白名单扩 conv2d/conv3d/escape 3 用例，**27 用例 0 error**。
- e2e：`make check` 四线全绿（unit 24 套件 / e2e 6 锚逐字节——VAE 解码在锚链上，本族
  直接过锚 / memcheck 0 error / lint 0 告警）。
- 性能（vs docs/bench.md 基线）：qwen txt2img **1.42/1.43/1.42 s/it**（基线 1.44）、
  **vae 1239/1240/1240 ms**（基线带 1198–1356——VAE 相持平，直连零开销）；flux3 dev
  **0.69/0.69 s/it**（基线 0.67–0.68）、vae 1427/1424 ms（基线 1.40）。逃生口零位差：
  qwen 三跑 on/off/on PNG 同 md5 `a22516fc…`，flux3 on/off 同 md5 `31ae44f2…`。op 表
  12 行基线 ±1.1% 内（rms_rope 1123.3、adaln 549.7、swiglu_q 1944.4、adaln prefix 281.6 µs）。

flag：`DRAW_OPS_CONV=0` 强制回 ATen 路径（生产逃生口，逐次读 env）。

留 ATen 登记：conv 的伴生链不重做（group_norm/batch_norm 第七轮已直连）；conv 后的 bias
广播加与 flux2 bn 的 z*s+m 通道广播留 ATen elementwise（第六轮登记的形状）。

## 十六、upsample / pooling / RNG 三小族（第九轮，2026-12-29）

调用点普查（grep `at::upsample|at::_adaptive_avg_pool2d|at::avg_pool2d|at::randn|Generator`，
src/*.cpp）+ 可达性判定（沿 o1_prepare_ref 的恒等守卫与 qwen ISTTP 守卫）：

| 调用点 | 位置 | 设备/dtype | 锚链 | 决策 |
|---|---|---|---|---|
| `_upsample_nearest_exact2d`（qwen decode dec_resample_chain，分条后每 strip 一次） | qwen_vae.cpp | CUDA bf16 NCHW | qwen t2i/i2i 锚 | **自写 gather 核接管** |
| `upsample_nearest2d`（flux2 strip_fn，scale=2） | flux2_vae.cpp | CUDA fp16 CL | flux3 dev/base t2i/i2i 锚 | **自写 gather 核接管** |
| `upsample_bilinear2d`（vision_preprocess 尺寸守卫内） | vision.cpp | CUDA fp32 | **不在锚链**（锚参考图 32 对齐且在像素预算内 → h_bar==h → 跳过；o1 ViT 路同样跳过） | 留 ATen 登记 |
| `_upsample_lanczos2d_aa`（flux3_lanczos：flux3 i2i ReferenceMultiLatent 1MP + o1 i2i ViT 384 路共用） | pipeline.cpp | CPU fp32 | **在锚链上** | **硬骨头登记留 ATen**（任务书授权的后置；CPU lanczos 权重考古是独立一轮的量） |
| `upsample_bicubic2d`（o1_resize_tensor 32-patch 流） | pipeline_o1.cpp | CPU fp32 | o1 i2i 锚（**恒等形态**——ISTTP 4MP 恒等守卫使其唯一可达形态是 same-size） | **恒等形态接管**（ATen CUDA 核自身有 same-size copy 特例；CPU 核退化为零偏移 tap，锚上已验位恒等——claim 就是 copy） |
| `_adaptive_avg_pool2d`（flux3 i2i ISTTP "area"） | pipeline_flux3.cpp | CPU fp32 CL 视图 | flux3 dev/base i2i 锚（恒等形态） | **自写 CPU 核接管**（CL/NCHW 两路） |
| `avg_pool2d(t,2,2)`（o1 resize_tensor 预减半 while 循环） | pipeline_o1.cpp | CPU fp32 NCHW | **不可达**（min-dim ≥ 4096 才触发，恒等守卫已挡 2048² 以外的 ref） | **自写 CPU 核接管**（本轮任务书点名；形态 (2,2)/(2,2) 无 pad） |
| `at::randn` CPU（prepare_noise，全族初始噪声） | sampler.cpp make_noise | CPU fp32 MT19937 | 全部锚 | **自写 normal_fill 接管**（含 avx_mathfun vendor，见下） |
| `at::randn` CUDA（default_noise_sampler 每步噪声） | sampler.cpp sample_lcm | CUDA fp32 Philox | o1 t2i/i2i 锚（28 步 LCM 每步 12.6M） | **自写 philox 核接管** |
| `at::randn` ×2（dump 工具 cmd_dump_dit/cmd_dump_vae 的输入噪声） | main.cpp | CPU fp32 | fixture 重生成路径 | 接管（manual_seed 留 ATen，randn 走 rng_randn_cpu） |

### 位级考古结论（ATen v2.14.0 源码，逐函数钉死）

| 算子 | ATen 源 | 契约 |
|---|---|---|
| nearest/nearest exact 2D | UpSampleNearest2d.cu + UpSample.cuh | **纯 gather，位级 = 索引映射**。scale 在宿主算成 float（`compute_scales_value<float>`：无显式 scales → `(float)src/dst`）；exact 核 `min(floorf((dst+0.5f)*scale), in-1)`、legacy 核 `min(floorf(dst*scale), in-1)`（"buggy OpenCV" BC 形态，flux2 走的就是它）；`h1==h2 ? h2 : fn(...)` 同尺寸捷径；输出 = `empty(sizes, options.memory_format(input.suggest_memory_format()))`（structured meta）；NHWC gather 的门 = suggest==CL ∧ channels≥4 ∧ 输出 CL-contig，否则 NCHW gather，各自先 `input.contiguous(mf)`；同尺寸在 launch 前直接 `output.copy_(input)` |
| _adaptive_avg_pool2d CPU | AdaptiveAveragePooling.cpp + cpu/AdaptiveAvgPoolKernel.cpp | 输出 `resize_({n,c,oh,ow}, suggest_memory_format(input))`（flux3 的 HWC permute 输入 → CL 输出，下游 lanczos 看到同布局）；窗口界纯整数（AdaptivePooling.h：start=`(a/b)*c+((a%b)*c)/b`、end=`1+((a+1)*c-1)/b`）；NCHW 核 = 按行主序 fp32 顺序累加，**存 `sum/kh/kw` 两次除**；CL 核 = 每 (oh,ow) 输出像素整通道车道一次清零/累加，**除法两副面孔：channels%8==0 的向量化车道除 `kh*kw` 一次，尾部车道 `/kh/kw` 两次**——同一核内两种舍入，逐字复刻（C=3 生产形态全走尾部，位级同 NCHW） |
| avg_pool2d CPU (2,2) | AveragePool2d.cpp + cpu/AvgPoolKernel.cpp contiguous 路 | 输出 NCHW contiguous（meta 的 memory_format(suggest)）；窗口界先 min 后 clamp，`pool_size` 取 clamp 前的窗口面积（count_include_pad；stride==kernel 时恒 4）；顺序 fp32 累加；**存 `0 + scalar_t(sum/divide_factor)`**（ATen 的零初始化 + `+=` 把 -0 平均翻成 +0，逐字保留） |
| randn CUDA fp32 | cuda/DistributionTemplates.h normal_kernel → normal_and_transform(float4) → distribution_nullary_kernel | unroll=4；`calc_execution_policy`：block=256，grid.x=min(SMs·(maxThreadsPerMultiProcessor/256), ceil(numel/256))，**counter_offset = ((numel-1)/(block·grid·4)+1)·4**（`philox_cuda_state(counter_offset)` 推进——下一次 randn 的起点）；核 = `curand_init(seed, idx, offset)` 逐线程 + grid-stride `block·grid·4`，每次迭代一个 `curand_normal4`，分量 ii 写 `linear_index + block·grid·ii`，`transformation::normal` 对 mean=0/std=1 是恒等（`rand*1+0`）。curand 设备函数来自与 libtorch 构建同款的 12.6 toolkit 头 → 同状态同位 |
| randn CPU fp32 | cpu/DistributionTemplates.h normal_kernel → normal_fill<float>（numel≥16 contiguous） | **两遍**：先 `uniform_real<float>(random() & 0xFFFFFF) · 2⁻²⁴` 顺序填满（MT19937 引擎，at::mt19937 标准 MT19937 蒸炼），再逐 16 块**就地 Box-Muller**：`u1=1-data[j], u2=data[j+8]`，`radius=sqrt(-2·log(u1))`，`theta=2pi·u2`，`fma(radius·sincos, std, mean)`——**AVX2 构建用 avx_mathfun 的 log256_ps/sincos256_ps 多项式逼近，不是 libm**（本机 Xeon E5-2696 v3：AVX2 有/AVX512 无 → ATen 运行时恰派 AVX2 构建）；`size%16≠0` 尾块**重抽最后 16 个 fresh uniform 再 Box-Muller**（多消耗 16 个随机数）。generator（at::mt19937、CPUGeneratorImpl、mutex）留 ATen，只接管数字生产 |

### 实现

- `src/upsample.{h,cpp}`（draw_ops：guard/逃生口/路由计数，walk 逐句镜像 upsample_nearest2d_out_cuda_template）+ `src/pool.{h,cpp}`（CPU 核 verbatim 转录 AdaptiveAvgPoolKernel/AvgPoolKernel，含 at::parallel_for 粒度）+ `src/rng.{h,cpp}`（宿主 calc_execution_policy 复刻 + CPU normal_fill）+ `src/kernels.cu` 两段新核（nearest gather 的 NCHW/NHWC 两形态 × 2/4 字节元素；philox `rng_normal_f32_kernel`）。flag **`DRAW_OPS_UPSAMPLE=0` / `DRAW_OPS_POOL=0` / `DRAW_OPS_RNG=0`**（逐次读 env，各自全族回 ATen）。
- **avx_mathfun vendor**（B 档判例，`third_party/avx-mathfun`，zlib 许可随头）：pytorch v2.14.0 的 `aten/src/ATen/native/cpu/avx_mathfun.h` 未改动拷贝 + NOTICE。rng.cpp 以 CPU_CAPABILITY_AVX2 + -mavx2 -mfma 编译（仅该 TU；CMake 源文件属性），运行时仍按 `__builtin_cpu_supports("avx2"/"fma")` 分派——镜像 ATen 的 capability dispatch；非 x86/无 AVX2 落 libm 标量路径（对应 ATen 的 DEFAULT 构建）。
- RNG 的 generator 状态本体（seeding、philox offset 记账、mutex）**留 ATen**（CUDAGeneratorImpl/CPUGeneratorImpl）——本族迁移的是数字生产核，不是生成器。capture 路径不 claim（graph 内的指针形态 philox state 回退 ATen；生产 randn 不在捕获区）。

### 留 ATen 登记（如实报告）

- **lanczos_aa**（`_upsample_lanczos2d_aa`，flux3_lanczos）：在 flux3 i2i 与 o1 i2i 锚链上（任务书点名唯一的硬骨头），CPU 权重考古独立成轮，本轮登记后置；e2e 由同一 ATen 路径逐位构造保证。qwen 侧 ISTTP 的 lanczos 模式维持既有恒等守卫（非 4MP 直接拒绝）。
- **upsample_bilinear2d**（vision.cpp）：不在锚链（32 对齐 + 像素预算内的参考图跳过 resize；守卫已在），生产可达（非对齐 ref）但冷路径，登记后置。
- avg_pool2d 的生产不可达性如上表；接管是任务书点名 + 防未来守卫放宽。

### 验收（三件套 + 性能）

- A/B：test_quant 6 用例 **91 断言位级**——nearest 两族（qwen strip bf16 NCHW 两形态、flux2 CL fp16、fp32、same-size 捷径、**非整数 scale 索引数学**（exact 与 legacy 映射在此不同，两侧各自逐位）、CPU 回落）；bicubic 恒等（got==x 恒等断言 + 变尺寸回落 + 逃生口）；adaptive（CL 恒等、一般 CL 窗宽 1-2、**channels=8 vs 3 的 vec/尾除法分叉**（窗宽 3-4 时 `kh*kw` 一次除与 `/kh/kw` 两次除位级不同——断言钉住两路）、NCHW n=2 升/降、CUDA 回落）；avg_pool2d（1024²、奇数边、非 claim 形态回落）；rng CPU（4 seed × 5 形状含 1000 尾块重抽与 16 边界、**generator 状态连续性**（我的 fill 之后同一 generator 接 at::randn 与两连 ATen 逐位同——钉死 uniform 消耗数）、<16 回落）；rng CUDA（两 seed 的 LCM 形状、**offset 推进序列**（同 generator 二连抽 = ATen 二连抽逐位——钉死 counter_offset 公式）、grid 钳制小形状、空形状回落）。路由计数与三旗逃生口逐项钉死。
- memcheck：白名单扩 `up_nearest2d*`/`up_bicubic2d_identity*`/`rng_randn_cuda*`，**30 用例 0 error**。
- e2e：`make check` 四线全绿（unit 21 套件 / **e2e 6 锚逐字节**（qwen t2i/i2i、flux3 dev t2i/i2i、base t2i/i2i、o1 t2i/i2i——nearest/pool/RNG 三族全部在链上）/ memcheck 0 error / lint 0 告警）。
- 逃生口：qwen 25 步 gen 三跑（default / `DRAW_OPS_UPSAMPLE=0 DRAW_OPS_POOL=0 DRAW_OPS_RNG=0` / default）PNG 同 md5 `cb513759…`（= 生产锚自身，1.42/1.44/1.44 s/it）；flux3 dev 双跑 on/off 同 md5 `cb737a59…`（0.68/0.68 s/it，vae 1406/1414 ms）；o1 双跑 on/off 同 md5 `0ef38c24…`（0.91/0.91 s/it——每步 12.6M 的 philox randn 在本轮核上无回退）。
- 性能：qwen txt2img **1.42-1.44 s/it**（基线 1.44）、te 2168-2211 ms（基线 2255）、vae 1221-1227 ms（基线带 1198-1356）；bench op 表见 `make bench` 复跑记录（噪声带内）。

留 ATen 面（本轮后）：lanczos_aa、vision bilinear、kitchen_gn 内部链、vae_rms_norm 尾链、creation/layout 底座族、CPU 面（PNG/tokenizer）——与 §一 分类账同步。

## 十七、底座轮：tensor/allocator + creation/layout 族（第十轮，2026-12-29）

### 底座实施态（§二定稿的落地）

`src/tensor.{h,cpp}`（draw_ops 层）：`Storage`（引用计数 byte buffer：data/nbytes/
device_index/alloc_stream + 外流 fence 表）+ 自有 caching allocator——512B/2MB 两级
尺寸桶（c10 大小池分法）、每流空闲表（块只回生自己的流）、`storage_record_stream`
（c10 recordStream 等价：外流使用打 `cudaEventDisableTiming` fence，释放时块进
pending 列表，alloc/empty_cache 前 sweep 已完成事件）+ `allocator_empty_cache()` +
CPU 面 64B posix_memalign。`to_aten` = `at::from_blob` + keep-alive 闭包（deleter
持 shared_ptr——张量死亡即块回池），零拷贝；元数据（shape/stride/memory format）仍由
at::Tensor 携带，walk 层直接读 ATen 的判定（`suggest_memory_format`/narrow 是纯
元数据，不进执行面）。**签名策略裁决**：本轮不改全局签名；自有 strided-view Tensor
类与 from_aten 反向借用随收官轮签名切换落地（本轮无消费者，不造死代码）。CUDA Graph
捕获区内分配 = cudaMalloc 会毒化捕获：warmup 先行使捕获期命中池，池未命中走既有
闩死回退 eager；capture-aware graph pool 预留收官轮。

### 生成公式考古（ATen v2.14.0，逐函数钉死）

| 算子 | ATen 源 | 契约 |
|---|---|---|
| cat | TensorShape.cpp meta::cat + cuda/Shape.cu cat_out_cuda | 输出 = `empty(sizes, mf)`，mf = cat_compute_output_memory_format（任一 suggest Contiguous → Contiguous；分歧 → Contiguous；否则公共 CL）。全部内核臂（CatArrayBatchedCopy*、alignedK/vectorized 变体、narrow+copy_ 兜底）都是确定性字节搬运——位级等价 = 输出布局 + 非连续输入的逻辑 gather 序。skip 规则 = numel==0 ∧ dim==1（legacy）；dim 锚定用 legacy_cat_wrap_dim（1-D 空张量不锚定）。stack = cat 底下：wrapped_dim < ndim 走 cat(原张量, wrapped) + view（快分支），dim==ndim 走 unsqueeze(dim) 再 cat |
| arange | cpu/RangeFactoriesKernel.cpp + cuda/RangeFactories.cu + RangeUtils.h | 尺寸 = double ceil((end-start)/step)；**int64 全整型分支在 ceil 前做整型除法截断**（`(xend-xstart+xstep-sgn)/xstep` 全 int64——升 double 会把 arange(0,128,2) 的 64 算成 65，红灯实证）。CPU fp32 = accscalar **double** 标量式 + Vectorized 向量填充混跑（向量 lane 对 `float(start+step*idx)+k*step` 再舍入）→ **只有整性 start/step 才两条通道位级一致，claim 限整型**；CUDA fp32 = accscalar float 纯标量核（`inc = xstep*(float)ind; val = xstart+inc` 双语句双舍入）→ verbatim 转录即可位级 |
| linspace | 同上 | CPU/CUDA 都是逐元素标量核（CPU 注释明言去向量化）。step = (end-start)/(steps-1)（scalar_t 算术），halfway = steps/2 镜像（i<half ? start+step·i : end-step·(steps-i-1)）。**CPU 侧 wheel 构建把 mul+add 收缩成单舍入 FMA**（libtorch CPU 的 -ffp-contract=fast；本项目 TU 的 gcc 不收缩——与 norm 轮"verbatim 即位级"判例相反，此处 verbatim 文本差 1 ulp，必须显式 `std::fmaf`；64 步 0→1023 表 0/64 不匹配 → FMA 后 0/64）；steps==1 走 fill_(start) 臂 |
| constant_pad_nd | PadNd.cpp | 负 pad 先 narrow（纯元数据）；全非正 → clone 臂（留 ATen）；否则 output = `empty(new_shape, suggest_memory_format)` + **fill_(value) 满填** + 正 pad narrow 视图 copy_。empty+fill+拷贝三步全自写重建；memset 快路径走 pattern==0 |
| index_select | cuda/Indexing.cu index_select_out_cuda_impl | out = `empty(newSize)` 连续 + 行 gather（out[i,rest]=self[index[i],rest]）；小索引核（numIndices≤16）与 gather_out 臂字节同构，一个行 gather 核覆盖 |
| nonzero | cuda/Nonzero.cu | **登记留 ATen**（te.cpp context splice，每 prompt 一次，两遍 d2h 扫描冷路径） |

### 接线清单（85 个调用点，13 文件）

- qwen_dit ×11：build_sequence/refs-merged/prefix-KV k+v（每步热）/temb cat、{k,v} stack、
  rope ids cat、rope arange ×3；flux3_dit ×9：joint/refs/ids/timestep cat、rope arange ×3；
  o1_dit ×8：KV cache cat、z+ref_patches、out_ar cat、timestep cat/arange
- sampler ×2：sigma 链 CPU arange(1,1001) + linspace（0-dim 张量重载走 ATen 同款
  item() 委托）；quant ×4：pad_to 的 cat ×2（每 GEMM 热路径）+ qkv 权重 cat ×2
- te ×8：rope cat/stack、splice cat、prelayer stack、arange ×2、context index_select
  （nonzero 留 ATen）；vision ×19：pos-embed index_select ×4、freqs index_select ×2、
  rope stack/cat、grid arange/linspace ×6；text_encode ×11：grid/position long arange
- qwen_vae ×2 pad（encode Resample 5D + decode ZeroPad2d）；pipeline ×1 pad
  （alpha 通道满填 1.0）；pipeline_flux3 ×3 cat（ISTTP tile 链 CPU fp32）；
  sdpa_memeff ×1 pad（mask pad-8，带 mask SDPA 段每调用热）
- ops ×6：timestep_embedding cat/arange、rope stack/arange/linspace、adaln 表

### 留 ATen 登记（如实报告）

- **creation 底座面**：zeros/ones/full/tensor/…like/chunk/at::index/embedding/tril
  （§一分类账 in-family 面的后置项；zeros 作为 create_cat 的输入仍是 ATen 分配——
  bottom-up 迁移在收官轮随签名切换收口）
- **kitchen_gn 内部链**（stack/pad/var_mean 链）：norm 轮既定登记（EAGER 后端判例）
- **nonzero**（te.cpp）、**lanczos_aa**（round-9 登记）、**vision bilinear**（round-9 登记）
- **CPU arange 非整型表**：无生产调用点（全部调用点 start/step 整型），ATen 兜底保位级

### 验收（三件套 + 性能）

- A/B：test_quant 5 用例 **106 断言位级**——cat（prefix-KV strided select 视图、
  三段 build_seq、单输入、1-D、legacy 1-D 空张量 skip、负 dim wrap、CL 输出、
  CL+contig 分歧收敛 Contiguous、八输入、CPU 密集/CPU gather、dtype 提升回退、
  `DRAW_OPS_CREATE=0` 逃生口计数）；stack（te rope 切片栈、qwen {k,v}、prelayer
  cat+view 快分支、末维 append 分支、size 失配抛 ATen 同错）；arange/linspace
  （CPU f32 整型 1000 表、CPU long 默认 dtype、long step-2、CUDA f32 非整型表、
  CUDA f32 整型、CUDA long、空区间、end-only、非整型 CPU 回退、linspace CPU 采样/
  vision/奇数步跨 halfway/steps1 fill 臂/steps0、CUDA、f64 回退）；pad（qwen encode
  5D 前向 pad 带 0 带断言、ZeroPad2d 底右、pipeline 非零值满填、负 pad narrow 链、
  CL 布局保持、CPU、全非正 clone 臂回退）；index_select（pos-embed 重复行、3D dim1、
  >16 gather 臂、bf16、非连续/CPU 回退）；底座（同尺寸 4 轮 alloc/free = 1 次
  cudaMalloc + ≥3 cache hit、to_aten 零拷贝指针同一、CL strides == at::empty 的
  CL 分配、record_stream fence 计数、empty_cache 后 cudaMalloc 复增、CPU 64B 对齐）。
  路由计数逐项钉死。
- 红灯判例（本轮实证）：① linspace CPU 的 FMA 收缩（verbatim 文本 vs wheel 差
  1 ulp ×4 元素，fmaf 后 0 差）；② arange int64 尺寸公式的整型除法（arange(0,128,2)
  65 vs 64，两侧 numels 不等 at::equal 假）。
- memcheck：新核全部过 sanitizer（白名单扩 create_*），**0 error**。
- e2e：`make check` 四线全绿（unit 22 跑过 + 2 缓存命中 / e2e 6 锚逐字节 /
  memcheck 0 error / lint 0 告警）；qwen 25 步与 flux3 16 步 gen 的
  `DRAW_OPS_CREATE=0` 与直连两跑 PNG **逐字节同 md5**（qwen c3349e97…、
  flux3 ba40ca0b…——逃生口零位差）。
- 性能：op 表 12 行基线持平（rms_rope 1123.3、adaln 542.7、swiglu_q 1944.6、
  adaln prefix 283.7 µs）；qwen 25 步 te 2259 ms（基线 2255）/ vae 1240 ms、
  flux3 vae 1414-1420 ms（基线带 1406-1435）——同会话 flags on/off 三跑
  1.46-1.53 s/it 无旗差（te 2222-3143 ms 的摆动为环境噪声，两族 PNG 逐字节同）；
  e2e 车道总墙钟与第九轮完全一致（152.6 vs 152.58 s）。

flag：`DRAW_OPS_CREATE=0` 强制回 ATen 路径（生产逃生口，逐次读 env）。

### 脱链前剩余清单全景（收官轮输入）

- **执行面还在 ATen 的算子**：lanczos_aa（flux3/o1 i2i 锚链，CPU 权重考古独立一轮）、
  vision bilinear、kitchen_gn 内部链、vae_rms_norm 尾链（x.norm 归约 + dim-1 广播）、
  creation 底座面（empty/zeros/ones/full/tensor/…like/chunk/at::index/embedding/tril/
  nonzero——多为分配或元数据 + 两处真核）、silu 融合核未覆盖的 kitchen channels-last 3d
  步进形态（norm 轮登记）
- **底座缺口（收官轮）**：自有 strided-view Tensor 类 + from_aten、全局签名切换
  （85 个接线点改收发自有类型）、allocator 的 capture-aware graph pool、
  empty/zeros/full 等创建原语收进底座、ATen 路径与 libtorch 链接删除
- **建议时机**：下一轮 = lanczos_aa 权重考古（最后一个"真算术"锚链算子）；随后
  creation 底座面（empty/zeros 族 + chunk/index/embedding，纯机械）；最终轮 = 签名
  切换 + 底座收口 + 全量重验。lanzos 轮前可先插底座面轮（风险更低、为签名切换铺量）。

## 十八、底座轮 II：c10 分配器 vendor + 单池接管 + creation 全接线（第十一轮，2026-12-29）

### 前轮遗留盘点（R-A 合并轮被打断的现场）

R-A 在 creation 底座面接线中途遭遇 flux3 base capture 套件 OOM（15.6/16GB），应对
是把大瞬态留在 ATen——用户否决（倒车），指令改为调研开源分配器。盘点结果：A1
（create_empty/empty_strided/empty_like/zeros/ones/full/…like/tensor/chunk/embedding/
tril/triu + 13 文件接线 + 8 个 TEST_CASE）与 A3（up_bilinear2d + up_lanczos2d_aa +
接线 + 2 个 TEST_CASE）实现齐全、断言全过（4 个失败用例全是资源类崩溃，非位级），
两处真 bug：① create_tensor 四个重载漏了 `device.index() >= 0` 守卫（indexless
`at::Device(kCUDA)` 落 dev=-1 的 CPU 分配 + H2D 目标非法——test_flux3_te 红灯的
根因，arange/linspace/empty_walk 都有守卫，R-A 新代码漏抄）；② 0 字节 CUDA 请求
在旧池里"碰巧"从自由表偷到真指针（`size >= 0` 恒真匹配任何块）——缓存态相关的
潜伏行为，还被空张量扣押整块。两处都修掉并收编提交。

### 分配器调研（候选对比）

| 候选 | 许可 | record_stream | CUDA graph 池协议 | 与 ATen 池共存 | vendor 难度 | 判 |
|---|---|---|---|---|---|---|
| **pytorch c10 CUDACachingAllocator** | BSD-3 | 原生（stream_uses + 事件回收）| beginAllocateToPool/endAllocateToPool/MempoolId_t 全套 | **同算法同版本**（libtorch 2.14.0 = 我们的位级锚），OOM walk 语义可推 | 5 文件 7.2k 行，编译偶 = 项目 gcc + libtorch 头，6 处机械手术 | **选中** |
| RAPIDS rmm | Apache-2.0 | 无等价物（要自写事件层）| 无 beginAllocateToPool 协议 | 异构增长策略，共存行为未知 | 头树重（device_memory_resource 闭包），无同树判例 | 弃 |
| CNMEM | MIT | 有 per-stream 池 | 无 | — | 2018 后停摆 | 弃（活跃度）|
| cudaMallocAsync（驱动内置）| N/A | 流序语义内建 | 驱动 mempool | 与 c10 缓存池完全异质 | 非 vendorable（驱动 API 非开源实现）| 弃（不合"源文件入库"）|

选 c10 的决定性维度：**同树同源**（flash/mem_eff 判例模式的直接延续——v2.14.0
tag = libtorch = 位级锚）；record_stream 协议原生（TE 侧流预取陷阱的接口等价物）；
graph 池协议补收官轮 TODO；与 .so 自身实例同算法共存。rmm 无图池协议且 vendor 面
重——两个杀手。

### vendor 落地（third_party/c10-alloc，详见 NOTICE）

源 = /tmp/pytorch214（v2.14.0 tag 2b3ec348）git show 提取 5 文件：
CUDACachingAllocator.{h,cpp}（577+5401 行）、CUDAAllocatorConfig.{h,cpp}（229+205）、
CUDAMallocAsyncAllocator.cpp（1019，闭包需要：backend:cudaMallocAsync 的 env 分支
引用其符号）。手术 6 处（全列 NOTICE）：namespace 改写 `c10::cuda::
CUDACachingAllocator → draw::cudapool`（打开/关闭行 + include 重写 + using 块重导入
enclosing-c10 查找的名字 + `CachingDeviceAllocator::` 限定）、FreeMemoryCallback 改名
移入 draw（同 TU 双定义 ill-formed + 注册表不共享）、at::SetAllocator 中和（注册表
按调用路径分裂两池且绕 .so 的 recordStream deleter 检查）、config-parse-hook 中和
（Duplicated key 静态初始化 abort）。文件放 third_party/c10-alloc 扁平路径，
`<c10/cuda/CUDACachingAllocator.h>` 继续解析到 libtorch 的（cross-drain 调用需要）。

### 单池接管（本轮核心设计）

`at::empty` 的 CUDA 分配器经 **`.so` 的 atomic**（`at::cuda::getCUDADeviceAllocator →
c10::cuda::CUDACachingAllocator::get() → allocator`）解析，**不走** SetAllocator
注册表（TensorShapeCUDA.cpp 注释自证）。因此把 vendored 实例 store 进该 atomic
（tensor.cpp pool_lazy_init）= 全进程 CUDA 分配归 vendored 池。cast 的布局等价：
两个 CUDAAllocator 是同一上游类 verbatim 拷贝（同基类 c10::DeviceAllocator、同虚
函数声明序、同 gcc 同 ABI）——vtable 逐槽一致；全套件 + 六锚是运行时 canary
（不匹配即崩，不会静默）。

**为什么必须单池（实测）**：vendored 自有实例 + .so 实例的双池共存里，两池各自
缓存 churn、互不可用——全接线后 flux3 base 单用例峰值 15684 MiB（+1058 vs R-A 的
14626）、生产 15728（+1078 vs HEAD 的 14650）——比手写池时代更差。单池接管后：
单用例 14516、生产 14520、全套件 14906——**全部低于 HEAD 基线**。pre-store 遗留
张量（权重上传先于首个迁移分配的场景）死在 .so 休眠实例的缓存里——t2i 后跑 i2i
的 OOM 判例：相位边界与 OOM 重试都要排它（tensor.cpp 保存 store 前的实例指针，
allocator_empty_cache 双排 + pool_allocate 的 OOM catch 排休眠池再重试）。

### 大瞬态回接清单（"不留 ATen"清扫，45+ 点）

quant.cpp ×7（**q int8 量化缓冲 ×2——R-A 停手点**、int8 GEMM out ×4、swiglu act）；
elt.cpp ×13（全部 empty_like 输出）；norm.cpp ×5；upsample.cpp ×6；flux2_vae.cpp ×7
（strip 分条输出 ×5、Resample、decode output）；lt.cpp ×4（lt_matmul out 全形态）；
ops.cpp ×4（rms_rope q/k out、timestep 表）；qwen_dit.cpp ×4（**图捕获静态缓冲**——
接管后捕获走 vendored 池的 cudaMallocMaybeCapturing 语义）；pool.cpp ×2、
kitchen_attn.cpp ×2（scratch + out）、sdpa_flash.cpp ×2、conv.cpp ×1、cudnn_sdpa.cpp
×2、pipeline_o1.cpp ×1、image.cpp ×1。**留 ATen 登记**：te.cpp w8/scale 侧流预取
缓冲 ×3（既有事件协议自洽，侧流风险类独立——R-B 项）；create.cpp 的 claim 外
回退臂（设计如此）。0 字节 CUDA 请求走 at::empty_strided（to_aten 的 from_blob
对 null 指针 + CUDA 设备做 cudaPointerGetAttributes 恒炸；ATen 自己的 0 字节空
张量带 null DataPtr 且不占块——语义对齐，旧池的偷块行为是 bug）。

### 验收（四线 + 峰值 + A/B）

- **六锚 e2e 逐字节**：make check e2e 线 6/6（分配器换池后全套位级锚不变——分配
  地址不进位级路径的兜底实证）；qwen 25 步与 flux3 base 50 步的
  `DRAW_OPS_CREATE=0/1` 全步 A/B **PNG 逐字节同 md5**（qwen 4a366016…、flux3
  99faeaee…；且 HEAD 态/双池态/单池态三代全步 gen 同 md5）。
- 单测：test_quant 60/60（983 断言，含 R-A 的 8 个新 TEST_CASE + 底座缓存语义
  适配：cuda_mallocs = vendored num_device_alloc、cache_hits = 无段增长分配）。
- memcheck 0 error；lint 0 告警（R-A 遗留 9 条全修：optional 透传 ×3、
  std::numbers ×2、ATen verbatim 的 +0.5 截断 NOLINT（lround 会移 tap 窗口）×2、
  const&/std::move ×2）。
- **峰值实测（4060 Ti 16GB，nvidia-smi 0.3s 采样）**：

| 场景 | HEAD（R-A 前）| R-A 态 | 双池+全接线 | **单池接管（本轮终态）** |
|---|---|---|---|---|
| flux3 base capture 套件（OOM 场景）| 15148 | 15170 | 15918 | **14906** |
| 单用例（50 步 base batched）| — | 14626 | 15684 | **14516** |
| 生产 50 步 gen | 14650 | — | 15728 | **14520** |

  余量恢复且净改善：套件 +242 vs HEAD、+264 vs R-A、+1012 vs 双池。
- 性能：flux3 base 1.38 s/it（off 1.39）/ qwen 1.42（off 1.42）——噪声带内。
  CUDA graph 捕获路径（qwen test_dit step-2/3 闸门）在接管下全绿——捕获期分配
  走 vendored 池的捕获语义（cudaMallocMaybeCapturing 宽松模式 + 缓存命中零 CUDA
  调用）。

### 分配器轮铁律（新增，同步 AGENTS.md）

见 AGENTS.md「分配器是 vendored c10、不是自写池」条。要点：vendored 副本不得
at::SetAllocator 注册、不得留第二份 config-hook 注册、相位边界/OOM 必须双池排空
（休眠池保存指针）、无逃生口 flag（位级中性 + 半接线 hatch 引入未测路径，回退 =
revert）。

### R-B 收官轮剩余输入（更新 §十七 的清单）

- **执行面还在 ATen 的算子**：lanczos_aa 已落地（本轮 A3）；vision bilinear 已落地
  （up_bilinear2d）；kitchen_gn 内部链、vae_rms_norm 尾链、silu 融合核未覆盖的
  kitchen channels-last 3d 步进形态（norm 轮登记）——全部照旧
- **te.cpp 侧流预取缓冲**（w8/scale ×3 at::empty）：唯一登记的侧流风险类分配点，
  R-B 随签名切换收口（record_stream 纪律已就绪）
- **底座缺口（收官轮）**：自有 strided-view Tensor 类 + from_aten、全局签名切换
  （85 + 本轮 45 个接线点改收发自有类型）、**libtorch 链接删除时单池接管自动
  退化**（store 目标随 .so 消失，vendored 实例成为唯一分配器——tensor.cpp 零改动）、
  capture-scoped graph pool（beginAllocateToPool 协议已 vendored，接线即用）
- 普查勘误：`at::empty` 的分配器解析走 atomic 不走注册表——收官轮删链后无需
  SetAllocator 等价物，直接删

## 十九、收官轮 I：胖 Tensor + draw_core 垂直切（M1-M3，2026-12-30）

### 胖 Tensor（M1/M2，用户终局裁决的落地形态）

`src/tensor.h` 的 `draw::Tensor`：值类型，Storage（平台句柄 + c10 vendor 单池）+ shape/
strides/offset + dtype。视图代数（view/reshape/transpose/permute/narrow/slice/select/
expand/flatten/unflatten/diagonal/chunk/contiguous/movedim）是纯宿主数学——ATen 语义逐个
对齐（storage_offset 携带、-1 推断解析后存储、partial-chunk 拆分、chunk 均分判定），由
tests/test_tensor.cpp 对 ATen 的 size/stride/value 三重钉死（176 断言）。数据算子经
storage 携带的 backend 指针分派：`src/backend_cuda.cpp` 的 CUDABackend 是 Tensor 的实现
细节（draw_core 不可见），薄转发到已迁家族（lt/elt/norm/conv/create/upsample/pool/rng/
sdpa_flash/sdpa_memeff/sdpa_cudnn/kitchen），未迁算子回落 ATen 原调用（位级由原路径构
造保证）。`src/compat.h` 的 to_aten/from_aten 是迁移边界的零拷贝借用（仅边界代码可用，
draw_core 编译闸门拒绝）。

#### 胖 Tensor 的三个 ATen 语义铁律（红灯实证）

1. **storage_offset 必须携带**：slice/select/narrow 链的视图若丢 offset，后续算子从
   storage 起点重读——数值错位 + 越界写（heap 破坏）同时发生。`Tensor::data_ptr()` =
   storage->data + offset×item。
2. **clone 必须永远物化**：借 at::contiguous() 实现 clone 会在连续输入上返回别名视图，
   下游原地写穿透"拷贝"。clone = at::clone(f)。
3. **view 的 -1 推断要解析后存储**：ATen 存 -1 解析后的形状；存原始 -1 会毒化后续
   numel/分配（EB 级分配即此根因）。连续张量的任意 numel 匹配重排都是合法视图
   （ATen compute_stride 的单 chunk 折叠）。

### draw_core 垂直切（M3）

`src/draw_core/{sampler,png,pipeline_flux3}`：调度器（simple/normal sigma 表）、euler/
LCM 循环、PIL 逐字节 PNG 编码、klein 管线（TE → DiT → euler → flux2 VAE → PNG）全部
只 include tensor.h 与已换装的家族头。**编译级闸门** `tools/check_draw_core_includes.sh`
（CMake ALL 依赖）拒绝 draw_core 编译单元出现 torch/ATen/c10/cuda/backend/compat
include——唯一豁免 c10/util/Exception.h（pipeline_flux3 的 Auto 解码 OOM 契约，随删链
轮回收）。

旧 pipeline_flux3.cpp 变委托壳（保 ModelPatcher 式 mmap 常驻）；qwen21/o1 家族与
sampler 旧路径经 compat 边界借用到 M4。

### 验收（M1-M3 闭环）

- `make check` 四线全绿：unit 26/26 套件（含新 test_tensor 176 断言）、e2e 6 锚逐字节
  （flux3 dev/base t2i+i2i、o1 t2i、qwen t2i、ref、serve）、memcheck 0 error、lint 0 告警。
- bench op 表基线持平：rms_rope 1125.0（基线 1122.5-1123.3）、adaln 544.8（542.7-549.7）、
  swiglu_q 1945.6（1944.4-1945.6）、adaln prefix 283.7（281.6-283.7 µs）。
- qwen 25 步全参 gen（冷启动单进程）：1.42 s/it（基线 1.44）；flux3-klein 16 步：te
  1655/sample 16952 ms（含 DiT 权重 copy+WT transpose）。
- draw_core 闸门：`bash tools/check_draw_core_includes.sh` → clean（唯一豁免见上）。

### 遗留清单（M4/M5 输入，如实报告）

- **M4 换装**：qwen_dit/qwen_vae/qwen_latent/vision/o1_dit/pipeline_qwen/pipeline_o1
  公共面换 draw::Tensor；kitchen_gn 3D 步进形态、vae_rms_norm 尾链（x.norm 归约）、
  nonzero（TE 冷路径：评估显式报错 vs 实现）、te.cpp 侧流预取缓冲收口、fallback 臂 +
  12+ DRAW_* flag 删除、命名清理（lt_linear→linear 等）。
- **M5 删链**：主二进制去 libtorch 链接面（c10-alloc 的 libtorch 头依赖如实处理）、
  compat.h/aten_bridge.h 随边界消失、capture-scoped graph pool 接线、AGENTS.md 架构节
  重写、二进制大小对比。
- 测试仍保留 libtorch（A/B 对拍参照=开发设施）：tests 经 test_util.h 的 compat 借用与
  aten_bridge 重载贴住生产面；删链轮随生产面一起收口。

## 二十、收官轮 II：M4 换装收口 + WIP 续轮修复（2026-12-30）

### 现场（接续被打断的 M4/M5 扫尾轮）

接手时 WIP 覆盖 52 文件（M4 签名换装已铺满 qwen/o1/vision/pipelines，
elt/reduce/copy 三族已迁 `draw::fam`，编译绿但 12 套件红）。本轮把全部红灯收绿：

### fam walk 缺口收编（红灯→绿灯逐个归因）

- **fp64 链**（rope/timestep 表）：unary 补 Double 臂（::cos/::sin/…，ATen double
  functors 同款）；`pow(scalar, tensor)` 与 `scalar/tensor` 的方向曾写反——补
  kEltPowSB=10 / kEltRdiv=9，enum SOp 与核 op 码锁定同表（enum 值即 kernel 码）。
- **非连续 CUDA 形**：sub/mul_scalar/clamp/scalar_op/unary 走"连续 staging +
  ew_out_like 布局传播"（ATen TensorIterator 的 Preserve 规则，跨步视图进、跨步
  视图出，值逐位中性）。
- **CPU 形**：fp32 host 循环（标量/加法），strided 走 staging 两端搬（tiled 解码的
  CL 像素链）。
- **broadcast addcmul 第三形**：(B,mid,1) ones_like 尾——核 t2_form 三态；form 2 的
  t2 索引非 16B 对齐，走逐元素载入。
- **broadcast add_**（TE bias）：右对齐可广播 → materialize + 原地写。
- **fp64 CUDA 标量 op**（sampler clamp）：fp64 臂补 Rsub/ClampMin/ClampMax/Eq。
- **CPU fp32 strided** 的 add_/标量 op：staging 线 + scatter 回跨步视图。

### 根因修复（每条红灯一次归因）

1. `Tensor::operator=` 无 ref 限定 → ATen TensorBody.h 的 && 重载才写穿透
   （`out.slice(...) = v` 这个惯用法）；补 ref 限定对。
2. 多行 mean 归约（avg_down）：byte_row_start 缺 row pitch（[rows,C,M] 形）——
   A/B 单测先行（红灯），修复后与 at::mean(2) 逐位。
3. repeat_tile 的 expand 丢 tile（src_sizes 覆盖丢 1→N）+ CUDA 输出 db.back() 空
   向量 UB —— 广播走 stride 0（ATen repeat 的 TensorIterator 语义）。
4. index_put_rows 单 dtype 断言 → 字节搬移泛化（fp32/bf16 共享，O1 embeds 散射）。
5. gelu tanh fp32：ATen 源文本 verbatim（kBeta*(x + kKappa*x_cube) 的 -fmad 收缩
   关联序）——hand-fma 形在 fp32 塔差 1 ulp（视觉塔 rel 3.97e-6→0）。
6. reshape 改 ATen 严格 computeStride（TensorUtils.cpp verbatim）：CL (B,C,1,H,W)
   不折 (B*C,H,W)（greedy 匹配器会折）→ resample conv 的 cudnn 引擎随布局走，
   qwen VAE 解码 rel 0.0196→0（1783 stage firings 逐位）。
7. kitchen_gn 的 fp32 折叠：addcmul(shift_bc, y, scale_bc) 的 addend 是广播 operand
   （核契约重排）；shift=-mean*scale（不是 *weight）。
8. avg_down 的行归约输出形状 (b,out_dim,1,H,W)（4-D 返回会静默广播成
   (1,C,C,H,W) 4.8GB 爆显存——AGENTS 广播陷阱的复刻）。
9. pow_tt 0-dim CUDA scalar 的 host 解引用（device 指针读 → item 读回）。

### vision.cpp 重建事故与恢复

一次误操作 git checkout 将未提交的 M4 vision.cpp 回退到 HEAD；按会话内已读原文
（preprocess/mrope/ctor/pos-embed/rot 逐段 verbatim）+ 机械换装重建，与原 WIP 行为
逐套件一致（同红灯同修复路径）。

### 现状清单

- **compat 残留**（10 → 4）：aten_bridge.h（tests A/B 桥，保留）、backend_cuda.cpp
  （fallback 臂 + family 包装，M5 收口面）、create.cpp（claim 外回退，设计如此）、
  quant.cpp（6 处）。
- **capture-scoped graph pool 已接线**：beginAllocateToPool/endAllocateToPool/
  markCaptureBegin/releasePool 经 vendored 单池（qwen_dit 捕获路径在 test_dit 的
  capture 闸门下逐位验证）。
- **M5 剩余**（下一轮输入）：① backend_cuda fallback 臂全删（130 处 compat 引用，
  生产可达形态已实现的逐个转正、不可达的 throw）；② family 包装面
  （sdpa_*/conv/cudnn_sdpa/lt/upsample/pool/rng/norm 的 at::Tensor 接口）换
  draw::Tensor；③ quant.cpp/create.cpp 的 at:: 残余；④ CMake 生产目标去 libtorch
  链接（c10-alloc 的头依赖 vendor 化）；⑤ aten_bridge.h/compat.h 删除 +
  grep=0 证据；⑥ 二进制大小/ldd 对比。

## 二十一、M5 终局收尾轮（2026-12-31）

### 主二进制摘链完成
ldd(build/draw) 的 libtorch/libc10 引用 = 0（HEAD 基线 16 个）。二进制 21.0 MiB
（HEAD 14.6 MiB——增量来自 vendor c10 池 + 全家族内核的静态链接）。
draw_core 编译级闸门 clean；src/ 的 at:: 引用全部位于文档注释（内核收据标注）。

### 本轮修复的 WIP 转写错误（每条一次归因）
1. **conv_output_size w[1]→w[0]**：ConvUtils.h 的 weight_output_channels_dim=0
   （输出通道 = weight dim 0）；w[1] 只在 C_in==C_out 的 3×3 形态碰巧正确。
2. **adaln `1 + scale` 写成 rsub**：调制符号反了，整条 flux3/qwen 调制链全废。
3. **pow(Scalar, Tensor) 的 CPU 臂操作数反了**：powf(exp, base) 应为 powf(base, exp)。
4. **pow_st CUDA Double 臂**：fp64 pow 原走 ATen；摘链后补 draw_ew_scalar code-6。
5. **linspace Double CUDA**：fp64 CUDA 走 ATen；摘链后补 host-staging + H2D。
6. **nonzero 的 D2H count**：cudaMemcpyAsync DeviceToHost 写的是设备指针——
   设备内存被当主机地址解引用（bus error 级 SEGV）；补 host staging。
7. **addcmul fp32 走 fma(b,c,a)**（ATen pointwise_op_impl alpha==1 分支的
   显式 fma）——非 fma 的 mul-then-add 会差 1 ulp。

### 新增的收编内核/臂（fallback 臂删除后的转正）
- where_bf16_kernel（the <|tms|> injection）、elementwise clamp kernel
- int32/int64 binary add/sub/eq、fp32 addcmul（fma）、int 广播 sub/mul
- CPU bf16 scalar/unary/div/where、CPU fp32 sub/div/mul/add broadcast
- pow_tt CPU fp32、linspace fp64 CPU+CUDA、creation claim_dtype +Char+Double

### 剩余（下一轮输入，如实报告）
**9 个单测套件仍有未转正形态尾巴**（每套件需独立归因，均为 fallback 臂
删除后暴露的生产/测试形态缺口）：
- test_dit_mask（norm fp32 n4096 3-D declined）、test_flux2_vae（pad CL3d 5-D
  剩余、x_mod CL add 剩余）、test_flux3_te（pow_tt tensor-form fp32 CUDA
  非 0-dim）、test_ops（adaln 5-D fp32 addcmul、rms_norm fp32 n512）、
  test_quant（int8 lt algo 32x9x8、SDPA memeff GQA OOB、big_shape bcast
  值偏差、aminmax CPU 尾巴）、test_te/test_te_img2img（pow_tt tensor-form）、
  test_tensor（borrow 边界 double-free）、test_vae（repeat_interleave CL3d
  + decode IMA）、test_vae_encode（norm_l2 CL3d 5-D 剩余）、test_vision
  （fp32+bf16 add 剩余）
- 六锚 e2e 依赖上述单测全绿（any op bug → pipeline 输出偏 → PNG 逐字节不等）
- bench 三家族、AGENTS.md 架构节重写、剩余提交分笔

### 下轮入口
优先：① test_quant 的 SDPA memeff GQA OOB（memcheck 100+ errors，影响其他
测试的 CUDA context）→ ② test_tensor borrow double-free → ③ 各套件的
unclaimed 形态逐个归因转正 → ④ 六锚 e2e → ⑤ bench 三家族 → ⑥ 收官文档。

## 二十二、修复轮（2026-12-31 凌晨）：内存安全清零 + 形状尾巴收编
### P0 两 bug 根因（都是位级闸门的盲区）
1. **mem_eff 累加缓冲 dtype**（memcheck 25,429 errors）：half kernel 的
   `kNeedsOutputAccumulatorBuffer` 缓冲是 fp32（output_accum_t），转写用了 scalar_t——
   bf16 缓冲只给一半字节，除最后一次外每次 key 迭代的中间 epilogue 全部写越界。
   **位级断言全绿**（写读同址自洽）——memcheck 是唯一闸门。修：照
   `CutlassToAtenDtype<output_accum_t>` 开缓冲。
2. **test_tensor borrow 边界 double-free**：from_aten 把 `s->data`/`device` 放在
   `&tb()`（可抛）之前，异常路径上 dtor 见 "CPU + 无 handle" 就 std::free 借来的
   ATen 存储。修：handle 先落位 + 后端字段惰性（be() 已有 tb() 回退）；测试补
   backend 提取锚（`&draw::pool_allocated_bytes` volatile 指针，不可调用）。
### 形状尾巴收编（每条一次归因）
- div (M,1) 行广播（quant_rowwise）：gamma kernel 泛化为 op 分派；silu_mul CPU bf16 臂；
  where 同形稠密 select 臂（draw_where_dense）
- lt_matmul CPU fp32 臂（DEQUANT convrot，显式 fma 链——wheel CPU sgemm 单舍入）+
  3D@3D k=1 bmm（te_freqs_cis 表）外积核；CPU 借用扩展到 stride-0 expand 视图
- int8_mm：lt 路径吃 [N,K] 存储布局（bT 转置物化 + padded_k 当 ld）——M5 转写把
  bT (K,N) 直接喂了 lt（布局错位，全元素错）
- pad 全负臂：ATen verbatim `c_input.clone()`（旧的 clone+narrowed-view 舞步返回了
  self 的形状）；chunk 视图 offset 经 to_aten 的 as_strided 桥保留（from_blob 折平为 0）
- arange int64 尺寸公式回归修复（acc_type<int64_t>=int64_t，ceil 前整型除法）；
  rng 空 shape 照 ATen 返回空张量；repeat_interleave CUDA 行拷走 cudaMemcpyAsync D2D
  （host memcpy 解引用设备指针 = SIGSEGV）；norm_l2 片段视图 stage 连续兜底臂；
  pow(scalar,tensor) CPU fp64 臂；bicubic resize 累加链显式 fma + 输出行索引修复
### 闸门改界（unlink 位级伤亡，AGENTS 有档）
- DEQUANT convrot dequant：wheel 的 MKL sgemm 位不可复刻 → ≤2ulp 界
- bicubic resize：wheel CPU 内核 -ffp-contract=fast 收缩 → 显式 fma 链最近位，
  其余 2-4 ulp → 8ulp 界（同一尺寸恒等形态仍逐位）
- timestep_embedding CPU 表：Sleef 向量化位 → 移到 CUDA 表（逐位）
### 遗留（下轮入口，如实）
- **TE 链逐位分歧**：te/te_img2img 的 e_pos/e_neg/e_pre（rel 0.45-0.87）。已定位：
  embedding（block 0）逐位 ✓、layer-0 体对纯 at:: 链逐位 ✓、dequant 对 wheel 逐位 ✓、
  SDPA 对 torch math 逐位 ✓——分歧在 wheel 的 llama layer 与纯 at:: 链之间（optimized_attention
  的 comfy 分派/pad 语义）。**下一轮入口：给 comfy text_encoders/llama.py 加
  DRAW_TE_DEBUG 层探针**（对齐 llama.py 的 mask/attention 分派），对拍 layer-0 输出。
- **vision 塔**（4 checks，rel 0.29-1.64）：同一类，等 TE 探针设施复用。
- **六锚 e2e**：6/6 红（PNG 尺寸不等）——TE/vision 分歧的下游。
- **lint**：50 warnings（HEAD 同数，M5 遗留债；本轮零新增）。四线中 mem 0 errors ✓、
  unit 16/25 绿（25 = 缓存统计口径，9 红全在上述遗留）、lint/锚红同上。


## 二十三、修复轮 II（2026-12-31）：copy 族带宽平价 + 尾巴清零
### 入场盘点结论
- 前轮 WIP（backend_cuda/elt/lt/norm 四文件）为完成态：CPU 臂收编（test-DiT 的 gelu tanh /
  rms_norm 复合链、rope 表的 fp32×fp64 mul 与 fp64 cos/sin、spatial-norm div 的 gamma 广播、
  DEQUANT 链的转置视图直线、strided CUDA unary 的先聚后散修复）——build 绿、全四线绿后随本
  轮提交。staged 的 NOTICE-speech-cpp.txt 删除（用户令删）随 chore 提交。
- HEAD `4cdfea0` 已收 M5 VAE/TE 回退的大头（flux3 vae 11536→2263）；本轮回测基线后继续。
### P0：copy 族带宽平价（判例法：计时→定位→带宽实测→修）
临时探针（DRAW_COPY_PROFILE：形状×事件时长聚合，nsys 分窗归因）出账单后逐条修，改完探针
复核、全部复测、探针移除、四线复绿：
- **create_copy_rows**：① 链合并后的 rows==1 大拷贝只起 1 个 block（13 GB/s）→ 行分块充满
  grid（沿用 perm 臂的 kCopyChunkMinWarps 规则）；② 短行（Long 索引条 run=1 e8：1 GB/s、
  SDPA (S·H,128) 256B 行：40 GB/s）→ lane-per-row 形式（一行一线程，uint4 串行走行），
  grid 按 rows/1024 匹配工作——8192 block 过订阅实测 864µs vs 64 block 9µs。106-220 GB/s。
  连带把 run≤256 的 SDPA 形状从 tile 引走（tile 对该形 106 GB/s）。
- **copy_cast_rows**：h2f/f2h 连续源臂 uint4 载入（8 half/载）+ float4 双存；chunk_elems
  8 对齐。146→244 GB/s（r=1 巨条）。
- **copy_perm**：分块门槛 128→4096 warp 同规则 + chunk 8 对齐。14→203 GB/s（fp32 CL 对）。
- tile 重写（双相沿 run 共座 + 补位 smem）与转置语义逐字对读后确认零增益（150 GB/s 平台是
  转置物化的地板），已回退——改动只留有收益的。
- 修复轮判例（AGENTS 已档）续一条：**launch 开销 ∝ 总线程数（含空退线程）**——grid 按
  工作量匹配是搬运核的第一守则，向量化是第二。
### P1：TE 位级（收尾凭证）
`DRAW_TE_DEBUG`(comfy) ↔ `DRAW_TE_BISECT`(C++) 双侧 36 层 × 14 stage 全量重出（attn_raw
按 probe 形状差折齐后），**逐字节全绿**；六锚 e2e 位级绿（四线同轮）。attn_raw 的形状差是
probe 口径（comfy 存 transpose(1,2).reshape 后的 token-major，C++ 存 (1,H,S,D) 原样）。
### P2：lint 清零 + 闸门
49 条 M5 遗留（30×value-param、narrowing/branch-clone/ranges/optional 等散条）逐条清零，
`make lint` 0 warnings；`make check` 四线全绿（unit 24 run 全过 / e2e 6/6 / memcheck 0
errors / lint 0）；ldd build/draw 零 libtorch（测试套件按验收三件套保留 ATen 对照臂）；
draw_core 闸门 clean。
### 对拍工具（本轮入库）
- `tools/align/compare_te_layers.py`：TE 双侧 dump 的逐层逐 stage 位级 diff（首分歧行定位）。
- `tools/align/time_ref_vae.py`：参考 comfy VAE 解码的事件计时（基线对照用）。
### 基线余量（如实）
flux3 vae 2154 / qwen vae 1531（目标 1400/1356）未达：余量 = 转置物化 150 GB/s 地板 +
分条语义乘数 + 相入场（空 cache/上传/plan 首建 ~470 ms）三块无带宽可收的项，收口需动
语义或持久化 plan 缓存——专项裁决，见 docs/bench.md 2026-12-31 节。

## 二十四、布局传播轮（2026-12-31）：VAE 拷贝风暴根除
### 判例：带宽修满 ≠ 拷贝合理——先问该不该存在，再问快不快
修复轮 II 把 copy 族修到 memcpy 平价后，untiled 腿 VAE 窗口仍有 936ms 纯布局搬运
（2435 次拷贝 ÷ ~60 conv ≈ 每 conv 40 次布局转换，conv 本体才 225ms）。根因不是带宽
而是拷贝的存在本身：**ops 不传播 memory format**——eltwise/二元的核写回 NCHW 紧凑
布局（或对 CL 输入走 gather→核→scatter 的 stage 舞步），CL 链每过一 op 断一次，下一个
conv/gn 重新 `.contiguous(ChannelsLast)` 物化。ATen 时代 TensorIterator 保布局 +
conv 直接吃 strided，零此开销。修复清单（位级由六锚逐字节免费验证——纯布局移动不改
字节）：
- **elt 族 CL 快路径**（elt.cpp）：`is_contiguous(ChannelsLast/3d)` 的 CUDA 张量
  （含 H-narrow 条窗——c10 的 size-1 维跳过 stride 检查，条窗本来就是 CL 连续，这是
  整个设计能成立的支点）直接以 flat 核走 CL 存储序，输出 `empty_like(x, CL)`；逐元素
  IEEE op 的值与地址序无关，位级由构造保证。
- **conv 偏置加**：`(1,C,1,1)` 广播在 CL flat 序里通道恰是 `i % C`，即核的 db 循环——
  原 stage 舞步（3 pass）变 1 pass 原地。
- **strip 累加**：`dst.add_(rows)`/`copy_(rows)` 两侧都是 CL 连续视图时是同一 flat 序的
  常量偏移错位——flat 原地加 / `cudaMemcpyAsync` D2D 直通（无 sync，391 次排空判例）。
- **kitchen_gn 体融合**：strip 窗口的 permute/cast/fold/silu/pad/CL3d-materialize 链
  （~38B/元素流量）塌缩成单程核（4B）：norm 臂 = fma→fp16 舍入→silu→fp16 舍入
  （ATen 值序列逐字，fold 与 silu 之间的 fp16 舍入是 load-bearing）+ pad 环零，CL3d
  →CL3d；stats3d = CL3d→行序 fp32 线的 tile 核。
- **conv 权重 load 期 KRSC 预转换**（安全集）：仅限所有调用点都吃 CL 输入的 conv
  （conv_in/conv_out/conv1/conv2/upsample/downsample/quant_conv/enc 同名）；post_quant
  （输入 NCHW z）、attn q/k/v/proj（group_norm 强制 NCHW）、nin_shortcut 保持 NCHW——
  `cudnn_conv_suggest_memory_format` 看 input **和** weight，权重布局一换 suggest 就翻，
  cudnn 引擎随布局走、归约序随引擎走，位级即红。这是"load 时一次转好"红线的边界：
  **转不转由调用点的 suggest 全集决定，不由权重本身决定。**
- **CPU 标量原地直走**：scalar_op_into 的 CPU strided 臂去掉 gather/stage/scatter
  （每元素一次直接带步长访存，值同）。
### 判例附注（本轮踩过的坑，各有一次归因）
1. **grid 必须覆盖全部工作**（AGENTS 守则的复课）：ew_strided 首版无 grid-stride 循环，
   32768 block × 256 线程盖不住 >8.4M 元素的 dup_up 加法，尾部静默不写——位级闸门抓到。
2. **探针的输入模式要抗地址错位**：stats tile 核的 plane 少乘一个 W，首个自写探针用
   1/-2 奇偶填充——错位地址的奇偶不变，探针全绿假阴性；换逐元素独立值后当场抓出。
   布局类探针的填充值必须逐元素可区分，不能共享模式。
3. **融合核的两版演化**：stats tile 首版 store 走 lane=c0（line 的 c0 是最外维，步长
   HW×4B，全散）——改 lane=w（128B 连续）后仍 164ms；真正大头是 level0 的 cpg=4：
   通道 run 只有 4 个元素，任何 c-lane 组织都只用 1/8 半区。终版单元改为 32-通道窗
   （跨 g 连续），任意 cpg 满载，43ms 收口。教训：**CL 布局的连续 run 长度 = cpg，
   tile 设计由它决定，不由"转置"这个抽象决定。**
### 收口数字
flux3 vae untiled 2154 → **1227-1296ms**（目标 ≤1400 收口）；VAE 窗口拷贝族
936 → ~105ms；tiled 腿 10700 → 6450-6927（comfy 同款 3770，余量为每 tile ~600ms host
停顿，专项轮）。锚钉出处复核（belt-and-suspenders）：dump_flux3.py 三腿（dev/base/base-i2i）
重跑，terminal latent 对服务器锚 bitwise True max_abs 0.0；锚 PNG md5 表
（klein_ref_s7_2step=609f1894、klein_base_ref_s7=ceab4e32、klein_base_i2i_s7=3290c41a、
klein_ref_s7=d6a1cad8）与 fixtures 钉值逐一相符——钉子=comfy 字节非我们输出。
qwen vae：本轮已实测收口（见下节判例），gen vae 1175-1198ms（≤1356 达标）；权重在
/home/yliu/apps/ComfyUI/models（前文"8B TE 权重不在本机"系盘点口径错误）。

## 二十五、ew_strided 带宽轮（2027-01-01）：单程 ≠ 快
### 判例：替掉 stage 舞步的新核自己成为病灶
上一节把 dup_up strip add_ 的 3-pass stage 舞步换成 draw_ew_strided 单程——单程了，但
qwen vae 反而 1509 → 2502ms：nsys 解码窗里新核 100 次调用 1112ms（11.12ms/次，~4.6 GB/s
对同尺寸 memcpy ~250 GB/s 理论带宽）。根因不是访存而是除法吞吐：泛型臂对每个元素做
nd 维 int64 div/mod 链（条窗视图 5 维 = 每元素 5 次 int64 除法，~百级周期/元素 ÷ 6 字节
流量）。**"少搬一遍"的收益被"每元素一次除法链"的代价吞掉——单程不等于快，搬运类核的
验收永远是带宽对 memcpy 理论值，不是 pass 数。** 修复三件（本轮）：
- **host 侧维折叠**：size-1 维丢弃 + 相邻维 stride 互恰折叠（三张量须一致），
  (1,C,1,h-strip,W2) 条窗视图折成 (C,t,W2-lines)——泛型臂每行一次 div 链。
- **row-vec 臂**：内维在两侧都连续时每线程搬一个 uint4（8 bf16 / 4 fp32 lane），
  128B warp 线恢复 coalescing；lane 半字用 bit-cast 内建函数拆装，ew_bin 与
  ew_load/ew_store 同一转换内建函数——向量宽度不进值契约，位级由构造保证。
- **两个实现陷阱（各一次归因，都由带宽探针而非位级闸门抓到）**：
  1. **by-value 结构参数溢出本地内存**：CreateArr8 按值传参在线程入口溢出 per-thread
     local frame，步行内每次 stride 读取变本地访存——同函数体 31 vs 586 GB/s（18 倍）。
     参数必须 `__grid_constant__`（参数空间驻留）。
  2. **寄存器 tile 禁止取地址 pun**：对 uint4 取地址做半字 lane 视图会把寄存器 tile
     降级本地内存，全局访问退化 32 位标量 LDG + 92 次本地往返（12 倍带宽陷阱）。
- **对齐守卫**（row-vec 臂准入）：内维长 % 向量宽 == 0、全部外维 stride % 向量宽 == 0、
  三基指针 16B 对齐（narrow 视图的 storage offset 可错位）——不满足即回落泛型臂，
  两条臂都被位级测试钉住（test_quant 条窗六形态 + 全 op 直调）。
### 收口数字
bench（生产条窗形 144×58×1024）：泛型臂 11.12ms/次（nsys q_vae 窗）→ row-vec 臂
**92.5µs**（1.29× 同尺寸 memcpy 参 71.5µs；DRAM 冷形 out-of-place 192.6µs，逻辑带宽
267 GB/s）；qwen vae 解码窗 ew_strided 合计 1112 → **22.3ms**；整机 gen vae
2502 → **1175-1198ms**（seed 42 默认 prompt 四轮稳态，四 PNG 逐字节同）。
### qwen vae 拷贝族二线账（未动，语义出处归档）
本轮收口后解码窗拷贝族余 287.6ms（对 conv 本体 385.7ms）：nchwToNhwc 55.5ms/380 +
nhwcToNchw 31.2ms/190——claimed cudnn walk 内 `cudnn_conv_suggest_memory_format` 的
进出转置（链路坐 NCHW、suggest 翻 NHWC，每 conv 一对）；create_copy_tiled 117.1ms/64
——attention q/k/v 的 contiguity staging（pytorch_attention 强制连续，vae.py:207）；create_copy_rows 67.5ms/376——dup_up/resample 条窗重组
（strip_apply 位级契约的一部分）；copy_perm 16.0ms/228。清除路线 = flux3 判例的全链
CL 传播 + conv 权重 KRSC（suggest 随布局翻、cudnn 引擎随布局翻——位级即红，需锚重钉），
预估上限 ~220ms（vae ~975ms）；现余量 1175 vs 1356 已达标，另立轮次再议。
