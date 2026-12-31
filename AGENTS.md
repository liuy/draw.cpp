# draw.cpp

C++ 图像生成引擎：libtorch/ATen 复刻 ComfyUI 的 Qwen-Image-2.1 推理管线。
单一二进制 `draw`（子命令 gen / info / dump / serve，serve 即 HTTP 服务）。AGPL-3.0。Linux + NVIDIA CUDA（Windows 源码级可移植）。

## 构建与测试

```bash
tools/fetch-libtorch.sh                 # 下载 + 解压 libtorch 到 third_party/libtorch/
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc)
```

- `make check` — 日常总闸门，一条命令四道线：单测（`tests/fixtures/` 的 2 步锚 + qwen 共享
  单测 fixture 同树；ctest 并行 + GPU 资源组 `tools/ctest_resources.json`，GPU 套件标
  `RESOURCE_GROUPS gpu:1` 自动串行、CPU 套件并行）→ e2e 锚 → memcheck ∥ lint 重叠
  （memcheck 占 GPU，lint 纯 CPU，重叠免费吃掉整条 lint 线）。各线输出重定向 /tmp。
  每线先查每套件结论缓存（见「分层库与结论缓存」）：key 未变的套件直接跳过，全命中时秒回。
  `make check-e2e` / `check-mem` / `lint` 是可单独强制重跑的线（缓存命中的强跑姿势是
  `DRAW_FORCE=1`）。
- `make check-e2e` — e2e 闸门（`DRAW_E2E=1` + `ctest -L e2e`）：7 个 2 步锚（每族 t2i/i2i）
  与 comfy 同输入逐字节，生产分辨率不减（klein dev 1024² t2i / 4MP i2i、klein base 1024²×2、
  O1 t2i 1024² + i2i 2048²（ISTTP 4MP 恒等约束）、qwen 1024²×2）。
- 官方全参 e2e 无专用目标：2 步锚证明的是同一份代码，生产 sigma 序列由单测逐位钉死。
  需要全参深检时，用 dump 工具的默认锚重 dump 到独立目录，再
  `DRAW_FIXTURE_DIR=<dir> DRAW_E2E=1 ctest -L e2e`。
- `make check-mem` — 内存安全门（~80s）：`PYTORCH_NO_CUDA_MEMORY_CACHING=1
  compute-sanitizer --tool memcheck build/test_quant --test-case=<内核白名单>`，exit 0 + 0
  error 才过（跑法收窄：sanitizer 只过 test_quant 里触 CUDA 内核的断言——doctest `--test-case`
  白名单；CPU-only 用例在 sanitizer 下无价值，OOB 覆盖不减）。**必须带该环境
  变量**：caching allocator 从大 cudaMalloc 块里子分配，越界写落进块内 slack 时位级测试照样全绿
  （比较只覆盖界内字节，"值对但写错地址"正是位级闸门的盲区），sanitizer 也只在每张量独立
  cudaMalloc 时才看见（实证：17/17 全绿与 498 invalid write 并存）。动过 fused 核的
  提交在 `make check` 之后补跑此门。
- `make lint` — clang-tidy（curated 集，`.clang-tidy` 入库），src/*.cpp 全量，0 告警为绿。
  二进制不在 apt（无 root）：`pip install clang-tools && clang-tools install clang-tidy`。
  .cu 不进 lint（compile_commands 里是 nvcc flags clang 吃不下；核由位级闸门管）。
- `make fixtures` — 冷启动重生成 `tests/fixtures/` 全树：共享 qwen dump（`tools/align/dump_*.py`
  默认参数，真实权重）→ `tools/align/render_anchors.sh`（起 ComfyUI-ref 服务器，渲染 anchors/、
  anchors_o1/ 的 `*_2step.*`；API 图 commit 在 tools/align/anchor_api/）→
  `tools/align/dump_anchor_fixtures.sh`（逐个 dump，进程内先验终态 latent 与锚位级一致才落盘；
  dump 工具缺省直写 tests/fixtures）。
### 分层库与结论缓存（改哪跑哪）

CMake 把源码拆成 7 个静态库，依赖只向下、无环；源文件在 CMakeLists.txt 里显式列名
（无 glob），新文件必须人为落层：

```
L0 draw_base    image / tokenizer(+unicode+utf8) / safetensors / version
L1 draw_ops     ops / quant / kitchen_attn / kitchen_gn / kernels.cu / cutlass_gemm.cu
                （kitchen_sage 归它链：archive + CUDA arch 规则原样）
L2 draw_models  te / vision / text_encode（qwen 与 flux3 共用 TE、o1 ref 路共用 vision）
L3 draw_qwen    dit / vae / latent
   draw_flux3   flux3_dit / flux2_vae
   draw_o1      o1_dit
L4 draw_pipe    sampler / pipeline（共享骨架）/ pipeline_qwen / pipeline_flux3 /
                pipeline_o1 / cli / serve
```

- pipeline.cpp 只留共享骨架（Pipeline 类、generate 分派、encode_png 等家族无关
  helpers）；家族实现各归 pipeline_*.cpp。qwen 的生成主体是 Pipeline::generate 本体
  （分派的直落路径），留在骨架里——拆出 generate_qwen 成员会增符号；qwen 专属自由
  函数 ref_target_size 在 pipeline_qwen.cpp。
- 每测试只链自己的闭包（CMakeLists 的 TEST_LINKS_<suite>）：静态库按引用抽取对象，
  测试二进制内容 = 链接器算好的源码闭包。改某层源码后，未抽取该层对象的测试重链
  字节不变、结论照常命中。
- pipeline.h 是全家族伞头，且 Pipeline::enter 构造三族组件：凡引用 Pipeline（或
  encode_png / parse_vae_decode 这类骨架符号）的测试，二进制内嵌全部家族对象——
  家族文件的语义改动会让这些套件失配重跑。这是零符号拆分的既定代价；收窄它需要
  enter 按族拆分（符号增删，需另行裁决）。
- draw 主二进制与 test_serve 链 draw_pipe 全链；bench_ops 只链 draw_ops。

每套件结论缓存（tools/verdict.py，Bazel 式）：

- key = md5(测试二进制内容)（test_serve 额外并入 build/draw——它 exec 的是真二进制）
  + fixtures 树 stat 清单（路径/size/mtime_ns，不读内容——内容哈希 5.7GB 会被 key
  计算支配；套件写回树里的输出文件（large/draw_baseline*.png）不在清单里——输出
  非输入，新写回文件要在 verdict.py 的 FIXTURE_OUTPUTS 登记）+ 环境指纹
  （libtorch .so 的 size+mtime、系统与 kitchen 两个 nvcc 版本、
  GPU 名+驱动、CMakeCache 关键行；mem 线并入 sanitizer 版本）。
- 绿灯才存 `.verdicts/<lane>/<suite>`（gitignore）；key 失配或该套件上轮红灯即重跑，
  跑绿重存。lane 即命名空间：unit（全套，e2e 标签套件以廉价跳过形态计入）/
  e2e（DRAW_E2E=1）/ mem（test_quant + sanitizer）/ lint。
- check / check-e2e / check-mem / lint 内部跳过失配套件（ctest -R 只跑 run 集），
  无新增 make 目标。强制全跑 `DRAW_FORCE=1`；单套件手动跑：
  `tools/verdict.py run --lane unit --only test_quant`。
- lint 线无二进制：key = src/*.cpp+*.h 与 tests/*.h 内容 + build/compile_commands.json
  内容 + .clang-tidy + clang-tidy 版本。
- 权重文件不在任何 key 里：换权重树后用 DRAW_FORCE=1 或 touch fixtures 重建结论。


### 2 步锚

锚的输入（步数）是可选参数：2 步锚 = 同 seed/分辨率/图、只改步数，从 comfy 重渲的位级锚，
验证效力与全参锚同级。步数取 2 的依据：定性覆盖 = σ=1.0 全噪声态 + 一个中间 σ 部分去噪态
各一次前向 + 一次非终态 euler 步。速度是参数（steps=2）不是身份——无第二棵 fixture 树、
无 fast 命名。官方全参锚文件（无后缀）保留：它是 i2i 锚图的 LoadImage 输入与 dump 工具的
默认 --anchor。
生产形状覆盖：每族至少一个生产分辨率锚（清单见 `make check-e2e`；ISTTP 4MP 恒等是
C++ 唯一支持的 ref 形态）。
命名约定：ComfyUI-ref 锚文件带 `_2step` 后缀（无后缀 = 官方全参）；API 图
`tools/align/anchor_api/*_api.json`；各族锚 PNG/latent 的 md5 不在本文罗列——见对应
测试断言与 anchors/、tests/fixtures/ 的文件名。**API 图 json 内容与锚 PNG 逐字节绑定**（SaveImage
filename_prefix 冻结在 tEXt chunk 里，改 prefix = 换全部锚字节）；render_anchors.sh 的
mv_out 搜索前缀跟图内容走、落盘名带 `_2step`。
锚 PNG 的 tEXt chunk = 渲染图 json.dumps 的字节，png_prompt.txt 一律从锚 PNG 本身提取
（dump 工具 `--anchor-png`），不能用 /tmp 的 api json 代（曾因此差 8 字节）。
- `make align` — 逐层对拍 `draw dump` 与 python 参照。
- `make bench` — 融合核 / int8 GEMM / e2e 统一基准表（方法与基线见 docs/bench.md）。

**长命令纪律**：`make check` / 长跑测试输出一律 `> /tmp/x.log 2>&1` 再查文件，禁止接管道
（`| head` 会让 make 死于 SIGPIPE，真实退出码丢失）。

**doctest 必须在 torch 之后 include**：c10 的 `logging_is_not_google_glog.h:109` 把 `CHECK(cond)`
定义成会 abort 的 `FATAL_IF`，覆盖 doctest 的 `CHECK`——失败时只打一行 glog 格式然后 SIGABRT，
断言差异全丢。约定：测试文件先 include `test_util.h`（它 include torch 后 `#undef CHECK`），
最后才 `#include <doctest/doctest.h>`。doctest 无法 stringify `at::ScalarType`（enum 的
`operator<<` 让 binary stringify 歧义），dtype 比较走 `drawtest::dtype_str()`。

### Vendored 单头库（无网络构建依赖）

| 库 | 版本 | 上游 | sha256（前 16） |
|---|---|---|---|
| cpp-httplib | 0.59.0 | yhirose/cpp-httplib (MIT) | 取自 speech.cpp vendor |
| nlohmann/json | v3.11.3 | nlohmann/json (MIT) | 9bea4c8066ef4a1c |
| doctest | 2.4.11 | doctest/doctest (MIT) | 44faa038e9c3f972 |
| stb_image_write | master | nothings/stb (MIT/PD) | 5d89edc8bffd848f |
| stb_image | v2.28 | nothings/stb (MIT/PD) | 38e08c1c5ab8869a |
| comfy-kitchen SAGE attention | v0.2.45 | Comfy-Org/comfy-kitchen (Apache-2.0) | tag v0.2.45（tag 校验，勿混 main）|
| cudnn-frontend | v1.26.0 | NVIDIA/cudnn-frontend (Apache-2.0) | 35fd7b0（= pytorch 2.14 submodule pin；头库，cudnn_sdpa.cpp 与 conv.cpp 专用） |
| flash-attention（ATen flash SDPA vendor）| 14c3779 | Dao-AILab/flash-attention (BSD-3) | = pytorch v2.14.0 third_party pin；third_party/flash-attn（见 NOTICE）|
| mem-eff-attention（ATen mem_eff SDPA vendor）| v2.14.0 | pytorch aten 子树（Meta BSD-style）| = pytorch v2.14.0 tag 2b3ec348（= venv214 wheel 08187d9e 的 transformers 子树，git diff 为空）；third_party/mem-eff-attn（见 NOTICE）|
| c10 CUDA caching allocator | v2.14.0 | pytorch c10/cuda（BSD-3）| = pytorch v2.14.0 tag 2b3ec348 同树提取（/tmp/pytorch214 的 git show）；third_party/c10-alloc（见 NOTICE：6 处共存手术——namespace 改写 draw::cudapool、FreeMemoryCallback 改名、at::SetAllocator 与 config-hook 注册中和；CUDAMallocAsyncAllocator.cpp 随闭包 vendor，backend:cudaMallocAsync 的 env 分支可链）|
| avx_mathfun（CPU normal_fill 的 AVX2 sincos/log 多项式）| v2.14.0 | Giovanni Garberoglio 的 sse_mathfun AVX 移植（zlib，头内带许可文本）| = pytorch v2.14.0 的同文件未改动拷贝；third_party/avx-mathfun（见 NOTICE）——ATen 的 AVX2 构建在 CPU randn 的 Box-Muller 段用它而非 libm，位级复刻必须同源 |
| cutlass（flash + mem_eff 共用）| v4.6.1 | NVIDIA/cutlass (BSD-3/Apache-2.0) | e05f953a（= pytorch v2.14.0 pin；tools/fetch-cutlass-flash.sh，非 git 入库）|

comfy-kitchen vendor 说明：只拷了 SAGE attention 的 `.cu/.cuh`（`sage_attention/` 全量 +
`dtype_dispatch.cuh`/`float_utils.cuh`/`turing_mma.cuh`/`utils.cuh`/`cublaslt_runtime.h` +
`ops/cublas_gemm_int8.cu`），未拷 pybind 绑定层；`kitchen_attn.cpp` 按
`dlpack_bindings.cpp` 的 launch_sage_sdpa 复刻参数打包。**编译器是 ~/apps/cuda-12.8 的
nvcc（out-of-band 自定义命令），不是项目的 12.6**——上游 flag（--use_fast_math 等）一个
都不能改，改了就不是同一颗 kernel。

flash-attention vendor 说明（de-libtorch flash SDPA 轮）：`third_party/flash-attn/src`
是 Dao-AILab @ 14c3779（= pytorch v2.14.0 的 third_party pin；venv214 wheel 出自
08187d9e，仅比 v2.14.0 tag 少一个 test-only 提交，flash_attn 子树逐字节相同）的
**未改动**文件：3 个例化 .cu（hdim128 bf16 causal/non-causal、hdim96 bf16
non-causal——普查表命中的三颗 kernel）+ 15 个头文件闭包。宿主侧（ATen
flash_api.cpp 的 mha_fwd 密集路径）转录进 `src/sdpa_flash.cpp`，例化分派收窄到这三颗
（ATen 自身的 run_mha_fwd 例化全部 24 个 head-dim×causal×dtype 组合，全量 vendor
违背 vendor 面最小化）。**编译偶（CMakeLists.txt 的 FLASH_NVCC/FLASH_FLAGS）：系统
12.6.85 nvcc（= wheel 的编译器 build，CMake configure 时校验版本）+ 从 torch
2.14.0+cu126 构建复刻的 flags（torch.__config__.show() 的 CUDA_FLAGS + Release 的
-O3 -DNDEBUG + caffe2/CMakeLists.txt 的 FLASH_NAMESPACE=pytorch_flash /
FLASHATTENTION_DISABLE_ALIBI / FLASHATTENTION_DISABLE_SOFTCAP / UNFUSE_FMA）+
-gencode compute_86/sm_86（sm_89 跑 sm_86 cubin，与参考一致）**。位保真证据：
`cuobjdump -sass` 对比我们编译的三个 .o 与 libtorch_cuda.so 的 sm_86 flash cubin，
**指令流逐字节相同**（函数清单 md5 + 全部 SASS 行 diff 为零）。头依赖是 pytorch pin 的
cutlass v4.6.1（`third_party/cutlass-flash`，fetch 脚本获取），**与 cutlass_gemm.cu 用的
v3.7.0 树隔离**——两棵 cutlass 严禁混用（-I 只挂在各自的编译单元上）。

mem-eff-attention vendor 说明（de-libtorch mem_eff SDPA 轮，attention 家族收官）：
`third_party/mem-eff-attn` 是 pytorch v2.14.0 aten 子树的**未改动**文件（v2.14.0 tag
2b3ec348 = venv214 wheel 08187d9e 的 transformers 子树，git diff 为空）：三个例化 .cu
（cutlassF_{bf16,f16,f32}_aligned——cc∈[80,121] 分派表的全部 9 颗，普查形状命中的
f32/bf16 64x128_rf + bf16/f16 32x128_gmem 都在内）+ 头闭包。宿主侧拆 `src/sdpa_memeff.cpp`
（walk 层：SdpPriority 内建、claim=at::_fused_sdp_choice 同优先级同问、convert_boolean_
attn_mask + preprocess_mask pad-8/expand）与 `src/sdpa_memeff_kernels.cu`（attention.cu
的 _efficient_attention_forward 稠密路径逐句转录，`<<<>>>` 要 nvcc 故 out-of-band 编译）。
**编译偶（MEMEFF_NVCC/MEMEFF_FLAGS）：同 flash 的 12.6.85 nvcc + 同 flags 基座，去掉四个
flash 专属 define——mem_eff 的 per-file define 只有 TORCH_ASSERT_NO_OPERATORS
（caffe2/CMakeLists.txt:911-912，同时盖 flash/mem_eff 的 kernel 列表；USE_MEM_EFF_
ATTENTION 是 target 级且 kernel 子树零引用）**。sdpa_memeff_kernels.cu（自有宿主文件）
取同基座 + -std=c++20 且不带 TORCH_ASSERT_NO_OPERATORS（它 include torch/torch.h，
该 define #error；SASS 对等只约束 kernel 对象）。位保真证据同 flash 轮姿势：SASS 三源
（我们的 .o = venv wheel = third_party/libtorch 的 cubin 2874/2881/2895）指令流逐字节
相同（9443/13532/9740 行）。头依赖复用 cutlass-flash 的 v4.6.1 pin，隔离规则同上。

## 数值对齐铁律

现行闸门以逐位/逐字节相等为准（tokenizer 逐 id、sigmas/noise 逐位、TE / DiT 单步 / sampler
forward / VAE encode+decode / PNG 逐字节），不是容差。分岔根源只有几类：SDPA 连续性与后端序、
dtype 提升、查表计算设备、标量语义、张量布局。位级锚定声明见「环境与耦合」。

### ATen 语义

- **SDPA 输入必须与 python 同连续性**：transpose 后的 `view`/`flatten` 语义等价但 stride 不同，
  math kernel 的归约序跟着 stride 走（head_dim 大到 flash/cudnn/efficient 全不可用时两边都落
  math，位差被 proj 与下游逐级放大）。ComfyUI 的 pytorch_attention 对 q/k/v 强制
  `.contiguous()`（model.py:306-310），C++ 同样加。
- **SDPA 后端优先级按 comfy.ops**：ATen 默认序 {flash, efficient, math, cudnn}；comfy.ops 用
  `sdpa_kernel([flash, cudnn, efficient, math], set_priority=True)`——带 bool mask 的段 flash
  拒收，优先级不同会落不同内核。`nelement < 128K` 的调用绕过优先级包装走全局默认序（ops.py:74），
  短文本段必须走该分支。C++ 侧 `SdpPriority` 已内建进三个 SDPA wrapper（sdpa_cudnn /
  sdpa_flash / sdpa_memeff 各自持有），VAE 调用点不再自持。
- **ATen 张量 ÷ CPU 标量折叠成"取倒数再乘"**，与 python 的广播真除从某步起差 1 fp32 ulp
  （除数 1.0 时被掩盖）。位级对齐必须把除数物化成 CUDA 张量。
- **修复轮判例（2026-12-31，M5 摘链后的内存安全 + 形状尾巴清零）**：
  - **mem_eff 累加缓冲 dtype = output_accum_t**（attention.cu:1884-1888）：半精度 kernel 的
    累加缓冲是 fp32（`kNeedsOutputAccumulatorBuffer`），照 `scalar_t` 开 bf16 缓冲只给一半
    字节——除最后一次外每次 key 迭代的中间 epilogue 都写越界（25k memcheck errors，
    位级断言却全绿：写读同址自洽，毒化只落在缓冲外的邻居）。**位级断言对缓冲越界是盲的，
    memcheck 是唯一能抓的闸门。**
  - **from_aten 借用把 handle 放在任何可抛调用之前**：dtor 对 "CPU + 无 handle" 的 data
    走 std::free——构造中途抛异常（tb() 未注册等）会把借来的 ATen 存储当成自有内存释放
    （double-free，test_tensor 的 SIGSEGV）。后端字段留给 be() 惰性解析，借用不再强求注册。
  - **链接闭包需要 backend 提取锚**：只引用 draw_base 符号的测试（test_tensor 的视图代数）
    不会抽出 backend_cuda.o——静态注册不跑，全部数据 op 撞 "no backend registered"。取
    `&draw::pool_allocated_bytes` 的 volatile 函数指针即可；不能调用（stats 表面在池惰性
    初始化前是空指针解引用）。
  - **跨设备张量桥 to_aten 用整存储 flat blob + as_strided(offset)**：from_blob 会把视图
    offset 折进基指针，ATen 侧 storage_offset 恒 0（chunk 视图的 offset 元数据被抹平）。
  - **CPU fp32 逐元素走 ATen 的"标量路径"位级**：TensorIterator 对非连续 fp32 输入退化到
    std:: 逐元素循环（cos/sin/exp），连续输入才是 Sleef 向量化——strided CPU 臂照 std::
    写即位级；连续 CPU 臂碰 Sleef 的位无法复刻（timestep_embedding 表的判例）。
  - **wheel CPU 构建的 -ffp-contract=fast 判例反向适用**：linspace 判例说"本项目 TU 不收缩，
    verbatim 转录反而等价"；CPU bicubic 降采样则相反——wheel 的编译内核两条累加链都收缩成
    FMA，显式 fma 链最近 wheel 位（其余 1/3 元素 2-4 ulp，闸门改 ulp 界并记录）。
  - **repeat_interleave/byte-move 循环在 CUDA 张量上必须 cudaMemcpyAsync D2D**：host memcpy
    解引用设备指针（SIGSEGV）。
  - **int8_mm 的 lt 路径吃 [N,K] 存储布局**：契约侧给 bT (K,N) 时先 transpose 物化；K 补垫
    后 ld 用 padded_k。lt 的 fp32 CPU 臂（DEQUANT convrot）用显式 fma 链（wheel sgemm 单舍
    入）；MKL 位级不可能复刻，fixture 闸改 ≤2ulp 界。
  - **arange 的 int64 尺寸公式必须整型除法**（RangeUtils.h acc_type<int64_t>=int64_t，
    ceil 前截断）——double 除法把 arange(0,128,2) 的 64 算成 65。M5 walk 曾回归此判例。
  - **zero-size CUDA draw 照 ATen 返回空张量**（numel==0 提前返回，不抛 unsupported）。

- **`at::addcmul` 是单舍入 FMA**：拆成 mul + add 是两次舍入，必差 ulp——位级对齐必须复刻 FMA。
  同理 nvcc 默认 `-fmad` 把 mul+add 合成单舍入 FMA：复刻 Welford/归约链时每一步都要用显式
  `__fmaf_rn`/`__fdiv_rn` 写死。bf16 平方积在 fp32 精确，平方和路径对此不敏感；LN 的
  delta*(1/c) 等任意 fp32 乘加敏感——layer_norm_kernel.cu 的模拟序已由探针逐位验证
  （tools/bench/probe_native_eager.py）。
- **rms_norm / layer_norm (CUDA bf16) 的位级契约 = vectorized_layer_norm_kernel**
  （v2.14.0 两种 norm 合用 layer_norm_kernel.cu）：块 = (32x, 4y) 128 线程、每行一块、vec4 =
  4 个 bf16。rms(128 宽) 只有 warp 0 载入（lane l 一个 vec4）：逐 lane 顺序平方和 + shuffle-down
  树，其余 warp 贡献精确零；LN(4096 宽) 每线程 8 个 vec4 = 32 元素全 Welford（FMA 链）+ warp 树
  + 4 warp 共享组合；rstd = `rsqrtf(sum/N + eps)`；rms 的 apply 是 `gamma * (rstd * x)`，无
  affine 的 LN 是 `rstd * (x - mean)`——乘法顺序与舍入边界在 tests/test_ops.cpp 逐位钉死。
  任意宽度泛化（norm 族第七轮）的三条新契约：① 向量门 = N%4==0 ∧ 全操作数按 4·sizeof(T)
  字节对齐（bf16 8B / fp32 16B）∧ N≤2^24，不满足走 ATen 自身的 RowwiseMoments 分岔（数值
  不同，guard 必须复刻同一门）；② **ATen 源文本怎么写就怎么移植**——online mean 的
  `delta*(1.0f/count)` 与 Welford combine mean 步的左乘 FFMA 配对，显式 intrinsic 换写法在
  非均匀计数宽度（1152，每线程 8/12 元素）差 1 fp32 ulp；全 2 幂计数（4096）coef 精确、
  配对退化，既有 adaln 融合核正是被这点掩盖的（verbatim 转录 == libtorch 位级三方实证）；
  ③ group_norm 的 eps 以 `static_cast<scalar_t>` 先舍到 fp16、其 b 参数
  `-scale*mean+beta` 因三元操作数**不被 -fmad 收缩**（SASS: FMUL+FADD 分离舍入），而
  apply `a*x+b` 正常收缩 FFMA；batch_norm(eval) 无 weight/bias 时走 Native 后端，
  invstd = rsqrtf(var+eps) fp32。norm 族接线与红灯判例见 docs/de-libtorch.md §十四。
- **native `_C.so` ≠ eager 位级（探针实证）**：rms_rope 差 0.002%、adaln 差 34%、
  swiglu 量化链差 8.6% 且 scale 全行不同——comfy_kitchen 的 cuda 后端不是 eager 的逐位复刻，
  不能当 fixture，也不能证明"融合必位级安全"。位级唯一参照是 ATen 链本身。
- **融合核 guard 必须覆盖 e2e 真实布局**：DiT 的 q/k 是 packed-qkv GEMM 输出的 chunk 视图
  （token stride 12288，非 contiguous）；contiguous-only guard 会静默回落全 eager 链，数值
  逐位不变（PNG 锚不红，只有 s/it 红——回归根因，基线见 docs/bench.md）。
  bench_ops 的 `rms_rope_qkv` 行按该布局计时防复发；新融合核验收必须同时喂 contiguous 与
  e2e 视图两种输入。
- **cuBLAS bf16 GEMM 的归约序 = mma.sync m16n8k16 递增 k**（sm_89，0/101M 差异）：自写
  kernel 用相同 HMMA 指令序列（k 升序、fp32 累加、无 split-K）即逐位复刻 ATen bmm——swiglu
  融合核走的就是这条路线（核内寄存器分配/双缓冲/XOR 混洗/cp.async 管线结构见
  docs/bench.md「融合核管线」节）。
- **ATen 把 3D@2D matmul 折叠成 2D GEMM，且小 M' 会换 kernel**：convrot
  激活旋转 `torch.matmul((M, n_groups, 256), h)` 实际跑 `(M*n_groups, 256)@(256,256)`；
  down-proj 旋转（48 组）在 M'≈2496-2784 区间切到不同归约序的 algo（数据依赖地差 1 ulp），
  M≥64 逐位一致。融合 swiglu 核的 mma 旋转只钉死大 M 行为——guard 要求 `M*(K/group) >= 4096`，
  更小的 M 走 ATen 镜像链（prefix-KV 的前缀 pass 52 行是真实命中者；K=4096 侧 mma 序
  与 fixture 逐位一致，test_dit 前缀拆分 fixture 验证）。
- **process_in 类查表先升 fp32**：comfy 的 mu 在 sd.py:1418 先升 fp32 才进 process_latent_in；
  C++ 若按 VAE 输出的 bf16 scalar_type 建 mean/std 表，减/除每步 bf16 舍入。
- **TE embedding 保留 checkpoint 的 bf16 颗粒**：weight 为 bf16 时禁用 fp32 out_dtype（ops.py:771），
  文本行 embedding 是 bf16 算术的结果——dequant 后 `.to(kBFloat16).to(kFloat)`，全程 fp32 会差。
- **gelu 默认 erf 不是 tanh**：`at::gelu(x, "tanh")` 的签名缺省 approximate="none"（erf）。
  vision 两个 merger 用默认 erf，只有 block MLP 显式传 "tanh"。
- **inv_freq / sin-cos 类查表必须在 CPU 上算完再 `.to(device)`**：CUDA pow 内核最后一位 ulp
  不同（~6e-8），经 freq 表放大成 rope 矩阵、逐 block 放大到输出。
- **SDPA 输出 (B, heads, T, D) 先 transpose(1,2) 再 reshape**：直接 reshape (T, hid) 会把
  token 打乱（merged rel err 3.5 这种量级基本都是这个病）。
- **elementwise 位级 = 函数选择 + 舍入边界，不是向量化宽度**：ATen 的逐元素语义由
  functor 决定，向量化宽度不进值。判例（ATen 2.14 源码，第六轮）：addcmul value=1 是
  **显式 std::fma(tensor1, tensor2, self) 单舍入**（DeviceAddCmulCdiv.cuh，拆 mul+add
  必差 ulp——本条铁律的本源收据）；gelu tanh 的 inner `x + kKappa*x^3` 被 torch_cuda
  默认 nvcc -fmad **收缩成单舍入 FMA**（复刻侧显式拆成 mul+add 即位级红，红灯实证）；
  silu = `x/(1+expf(-x))` opmath fp32；exp/cos/sin/tanh/erf 全标准精度（无
  --use_fast_math）。自写核落 `src/elt.{h,cpp}` + kernels.cu（flag `DRAW_OPS_ELEM`，
  路由计数 `elt_route_stats()`），规则与普查表见 docs/de-libtorch.md §十三。
- **creation/layout 位级 = 输出布局 + 生成公式，搬运本身逐位平凡**（ATen 2.14 源码，
  第十轮判例）：cat 的所有 CUDA 内核臂（CatArrayBatchedCopy* 与 narrow+copy_ 兜底）
  都是确定性字节搬运——位级等价只落在 `cat_compute_output_memory_format`（任一输入
  suggest Contiguous → Contiguous；分歧 → Contiguous；否则公共 CL）与非连续输入的
  逻辑 gather 序上。**CPU linspace 的 mul+add 在 wheel 构建里被收缩成单舍入 FMA**
  （libtorch CPU 构建的 -ffp-contract=fast；本项目 TU 的 gcc 不收缩——与 norm 轮
  "verbatim 转录"判例相反，这里 verbatim 文本反而不等价，必须显式 `std::fmaf`）；
  CPU arange 的向量化填充对非整数值逐 lane 再舍入（只有整性 start/step 才与 double
  通道位级一致，非整型 CPU 表留 ATen）；**arange 的 int64 尺寸公式在 ceil 前做整型
  除法截断**（`(xend-xstart+xstep-sgn)/xstep` 全 int64——改成 double 除法会把
  arange(0,128,2) 的 64 算成 65）。CUDA arange/linspace 是逐元素标量核，源文本
  verbatim 即位级。实现落 `src/create.{h,cpp}` + `src/tensor.{h,cpp}`（底座：
  caching allocator + from_blob shim + record_stream 等价物，`allocator_stats()`），
  flag `DRAW_OPS_CREATE`，路由计数 `create_route_stats()`。

### 视觉塔（qwen35.py / qwen_vl.py）

- `image_grid_thw` 是 (n_images, 3)，行 = (t, h, w)，不是 (1, gh, gw)；下游全走 `grid[0][1]`
  取 gh。vision_meta.json 的 "grid" 存的是值列表 [1,64,64]。
- interpolated pos_embed 走 bf16：weight_tensor 用模块权重自身 dtype 造（qwen35.py:652），
  lookup 与四角求和都在 bf16，最后加进 fp32 hidden 才提升——全 fp32 会差。
- rot_pos_emb 的坐标展开必须逐维对齐 python：row_idx (mh,1,ms,1)、col_idx (1,mw,1,ms)——
  expand 从左侧补维，写成 3 维 (mh,ms,1) 会静默错位（嵌段/行内互换）。
- `freq_table[pos_ids]` 是索引，得到 (tokens, 2, 18)；stack 必须 dim=1，dim=-1 变
  (tokens,18,2) 行内交错，rope 全错。
- 主 merger 的 LayerNorm 在 2x2 reshape **之前**（over 1152）；deepstack merger 在 reshape
  **之后**（over 4608, postshuffle）。两者不一样。
- **塔有两种计算 dtype，按输入走**（vision.cpp VisionLoad）：TE 家族喂 fp32 patches，权重
  fp32 上抛（CastWeightBiasOp 跟输入 dtype）；HiDream-O1 的 ref 路径在 conds cast 后以
  **bf16** 进塔——整塔 bf16、merger fc1/fc2 走 int8 convrot（checkpoint 原生如此：K=4608
  整除 256 被量化，108 个块线性 K 不整除留 BF16 plain）。两种模式共用同一条 forward，
  dtype 由权重张量决定。
- **塔内 rope 是混合精度契约**：qwen35 的 rope 表恒 fp32（CPU inv_freq + CUDA cos/sin），
  q/k 是流 dtype；eager `apply_rope_split_half1` 的语义 = 升到表 dtype 计算（ATen 提升即等价，
  bf16→fp32 精确）+ 末尾 `type_as(x)` 舍回。TE 全 fp32 时 cast 是 no-op；O1 bf16 q/k 必须
  落回 bf16，漏掉末尾 cast 全塔漂移。

### TE 图像路径（qwen_vl.py / qwen3vl.py / qwen_image21.py）

- deepstack 注入在 LLM 第 0/1/2 层之后（llama.py:1006-1008 `i < len(deepstack_embeds)`）；
  8/16/24 只选哪些视觉块产出特征，不是注入位置。
- vision span 的大小是 merged 数（1024），不是 patch 数（4096）；`end = e["size"] + start`，
  size 来自 embeds_info。
- `<|image_pad|>` 的 embedding 行不进序列：splice 是 `cat([:ind], merged, [ind+1:])`——
  保留 pad 行会多一行。
- 交错 MRoPE（llama.py:532-541）：T 铺满 64 维，H 覆盖 1::3、W 覆盖 2::3（前 60），60..63
  保持 T；期望值必须含 inv_freq[d] = theta^(-d/64)，只有 dim 0 是纯位置。
- 图像模板 `<image1><|vision_start|><|image_pad|><|vision_end|>`（无空格）；pad 的 raw index
  == 展开后的 span start；slot = start - 14（prefix）= 8。
- **conditioning 重建必须带 `image_slots`**（TE 的 encode_token_weights 写进 extra dict，
  qwen_image21.py:76）：丢了它 build_sequence 的分段布局静默改变——前几行逐位相同、其余全错，
  伪装成"逐行数值噪声"。

### FLUX.3 Klein（flux3_dit.cpp / kitchen_attn.cpp）

- **注意力分派是逐块的，不是逐模型的**：checkpoint 每块带 `comfy_attention.config`
  U8 blob。klein 里 `content_mode_blocks.image.*` 与 `single_blocks.*` 带
  `{"attention":"comfy_kitchen_int8"}` → comfy 走 **SAGE INT8 attention**（quant_ops 的
  cu126 禁用只管 rms_rope/adaln 后端，attention 注册表不受影响）；`txt_mode_blocks.*` 与
  `content_mode_blocks.image_cond.*` **没有** blob → 全局 optimized_attention =
  attention_pytorch。C++ 必须同样逐块分派：int8 量化的注意力与任何 fp32 SDPA 位级不同
  （PHASE0「实跑 pytorch SDPA」的结论只对 rms_rope 成立）。
- SAGE INT8 attention 以 v0.2.45 源码整体 vendor（`third_party/comfy-kitchen`，Apache-2.0，
  `launch_sage_attn_kernel`/`launch_quant_qk_per_thread_int8`/`launch_quant_v_int8_kernel`
  extern "C" 直接调用，`kitchen_attn.cpp` 复刻 dlpack_bindings.cpp 的 stride 打包与
  sage_attention.py 的 workspace 布局）。**必须用上游 nvcc flags（含 --use_fast_math）**，
  且 `float_utils.cuh` 的向量化加载被 `#if CUDA_VERSION >= 12080` 门控——需要
  **CUDA 12.8+ toolkit**（`/usr/local/cuda-12.8`，系统默认 cuda 仍是 12.6；该 toolkit 仅
  编译用，SASS 在旧驱动上可运行）。CMake 里独立 `kitchen_sage` 库，flags 不许漏进
  kernels.cu。
- int8 attention 的调用布局：comfy 传入的是 rms_rope 后 (B,N,H,Dh) 密集张量 flatten(2) →
  view → transpose(1,2) 的**跨步视图**（V 的 token 步长 9216，不是 contiguous）——quant
  kernel 校验 stride %4/%16 对齐，复刻时保持同布局。
- flow_map（klein 蒸馏步）：每步 `vec += ref_time_in(te(target_sigma))`，target =
  sample_sigmas[argmin|sigma-t| + 1]（**含尾部 0**）。早期三流块因此每步重跑
  （model_base.py:1153 对 flow_map 不缓存）。
- 早期块调制 vec = time_in(te(zeros bf16)) + vec_target；主 vec 用 `cat([t,0]).to(bf16)`
  后进 timestep_embedding（bf16 进 bf16 出）。Modulation lin 的 chunk 顺序是
  shift|scale|gate；LastLayer 的 adaLN chunk 顺序是 shift|scale（先 shift）。
- TE（Qwen3-VL-4B 纯文本）：模板 `<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n`，
  151643 补到 80 倍数；position_ids = cumsum-1 且 pad 落在 1（transformers 4.57）；
  tap [4,8,12,16,20,24,28,32] 取**层输入**（= prelayers 已有语义），context =
  movedim(1,2).flatten(2) → (1,S,20480)，无 system 切片。encode_pair 的 o_proj 缓冲
  形状曾是 (hidden,hidden)——8B 的 hidden==4096 掩盖了它，4B 会当场爆。
- 对拍工具：`tools/align/dump_flux3.py`（生成 flux3 侧 fixtures 并在 ComfyUI-ref 里
  in-process 跑 comfy.sample.sample，脚本内即验锚点位级一致）。DiT 逐阶段 bisect 双侧
  常驻探针（对拍设施，非调试残留）：comfy-ref `DRAW_FLUX3_DEBUG=<dir>`（钩子在
  comfy/ldm/flux3/model.py）↔ C++ `DRAW_FLUX3_BISECT=<dir>`（flux3_dit.cpp dbg()），
  均首次 forward 落盘、文件名逐一对齐。

- 采样：ModelSamplingFlux 节点 max=base=ln16 → shift 恰等于 base；euler/simple 16 步
  cfg=1.0 复用既有 sample()/simple_sigmas()。锚点 seed=7，fixtures 由 dump_flux3.py 生成
  （latent 与 anchors/klein_ref_s7 位级同）。
- 闸门（tests/test_flux3_dit.cpp）：单步 forward（fixture 第 0/15 步）与 16 步
  euler 终态 latent 全部与 comfy dump 位级一致（dump 脚本内已验 = PHASE0 锚）。测试的
  denoise 闭包必须自己折算 CONST calculate_denoised（`x - out.float()*sigma`），直接把
  模型输出喂给 sample() 会让循环从第 1 步起跑飞——sampler 契约是"denoised 预测"。

### FLUX.2 VAE（flux2_vae.cpp / kitchen_gn.cpp）

- **家族判别**：checkpoint 带 `bn.running_mean`（sd.py:731-737）→ SD 系 AutoencoderKL +
  `batch_norm_latent` + `fused_norm`，latent 32ch、patchify 2x2（条件里的 128ch = 32x4），
  /16 比例、fp16 全程。权重名保持 SD 原名（`decoder.post_quant_conv.*`、
  `encoder.quant_conv.*`——sd.py 只在内存里 prefix replace，文件里没有裸名字）。
- **解码走 forward_fused（model.py:941-967），不是 eager Decoder**：`fused_norm_served`
  （ck 已装 + cuda + fp16）为真；strip_conv/strip_rows/halve_in_place 的分条是 load-bearing
  ——每条把更小的 conv 问题喂给 cudnn，位随分条走。STRIP_ELEMS=2^24 的 strips 数用
  `max(输入 numel, 输出 numel)` 算；halve 只在 in==2*out 且 B=1 CL contiguous 时走；
  in!=out 且非 halve 的第三分支（encoder 128→256/256→512）是 `out = nin_shortcut(x)` 上
  累积 conv2 链。参考实现把 hidden/interleave 别名进 x 自身存储（省显存的写序 dance），
  C++ 用独立 CL 张量放同样的值——每个 conv 看到的输入逐位相同。
- **kitchen 的 group_norm 走 EAGER 后端（kitchen_gn.cpp），不是 fused kernel**：comfy 在
  torch cu126 上 `ck.registry.disable("cuda")`（quant_ops.py:23，与 rms_rope 同一策略），
  group_norm_stats3d / group_norm_silu_pad3d 全部 dispatch 到 eager
  （comfy_kitchen/backends/eager/group_norm_pad3d.py，纯 ATen）。fused CUDA kernel 的 fp32
  统计与 eager 差 1 ulp（PTX 相同、ptxas 13.0 vs 12.8 不同），**位级闸门必须按 eager 链
  移植**：stats = var_mean(fp32)+rsqrt；normalize = fp32 scale/shift 折进一次 addcmul 再
  舍入回 fp16。EAGER 路径两边同一 libtorch，逐位由构造保证。
- **编码（ReferenceMultiLatent 的 vae.encode 入口）**：`crop_input` 保持类默认 True
  （sd.py:549，flux2 分支不清）→ vae_encode_crop_pixels 把 H/W 以中心裁到 /16 倍数
  （offset = 余数/2：836→832 / 1254→1248），movedim(-1,1)，process_input = *2-1（SD 系
  默认，**没有** alpha 补垫），fused Encoder，quant_conv 1x1，DiagonalGaussian 取 mean
  （sample=False，确定性），2x2 patchify，fp16 running-stats batch_norm（eps 1e-4）。
- **i2i 解码是 TILED**：klein i2i 锚渲染时 untiled decode OOM → sd.py:1459 的
  decode_tiled_ 兜底（(32,128)/(128,32)/(64,64) 三个 tile pass、overlap 16、feather
  16*16 行线性 ramp、fp32 CPU 加权平均后 /3，process_output 在平均之后）。i2i 路径固定走
  tiled 以复现锚；tile 内的 decode 与 untiled 同代码。
- **flux3 PNG 与 qwen21 不同**：当前 nodes.py 是 `255.*image → clip → astype(uint8)`
  （**截断不是 round**）、`compress_level=4`（SaveImage 显式传）、RGB 三通道（color type 2）、
  带 tEXt "prompt" chunk（内容 = API graph 的 json.dumps）。encode_png 的扩展参数
  （level/truncate/text）两族各用各的；md5 闸门依赖全部四处。

### FLUX.3 Klein 管线（pipeline_flux3.cpp generate_flux3）

- `--model flux3-klein` 显式选择（不用 header 自动识别：选型是意图而非探测，显式 flag 让
  gen 命令可预期，也省一次大文件的 header 探测）。模型目录沿用 --models-dir：
  text_encoders/qwen3vl_4b_int8_convrot、diffusion_models/flux3-image-klein-int8-convrot、
  vae/flux2-vae。
- ModelSamplingFlux：官方工作流 max_shift = base_shift = ln16，分辨率插值退化 → shift 恒
  ln16（与分辨率无关）；euler/simple，Flux2 latent process_in/out = 恒等（latent_formats.py:243）。
- i2i 链 = 官方 i2i 子图语义（Prompt Upsampler 非确定性，锚渲染 bypass 用原 prompt）：
  ImageScaleToTotalPixels("area", 4MP)（其尺寸即目标 latent 尺寸，`//16`——base 家族
  例外：目标尺寸来自请求，见 base 变体节）→
  ReferenceMultiLatent("resize", 1MP)：lanczos（torch 2.12+ 的 `interpolate(mode="lanczos")`
  = aten `_upsample_lanczos2d_aa`，CPU fp32，clamp [0,1]）→ flux2 encode → reference_latents
  （bf16 随 forward cast）。i2i 锚 = tests/fixtures/flux3/i2i_anchor.png
  （工具 tools/align/dump_flux3_i2i.py，md5 见测试）。
- CLI：`--png-prompt-file` 把文件字节作为 tEXt "prompt" 嵌入（锚的 metadata chunk）；
  不传则无 metadata——像素仍逐位，文件 md5 自然不同。复现锚 md5 时该文件必须是锚里
  那段 `json.dumps(API graph)` 的字节（1616 B），不是原始 API json 文件本身。

### FLUX.3 Klein base 变体（CFG 双分支）

- **flow_map 判别按 checkpoint 键**（model_detection.py:273）：`ref_time_in.in_layer.weight`
  在 = 蒸馏 dev（每步 vec += ref_time_in(te(next_sigma))）；**不在 = base**（50 步 cfg 4.0，
  官方 base workflow）——ctor 按此装填，base 不读 ref_time_in（键根本不存在）。
- **base 的早期文本流走 extra_conds 预处理，不进每步 forward**：`Flux3.extra_conds`
  （model_base.py:1153-1164）在 `torch.is_inference_mode_enabled() && !flow_map` 时对
  **每个条件各跑一次** preprocess_conds（batch 1，vec = time0，无每步 target），产物
  txt_states 塞进 cond dict 并删掉 c_crossattn；`_forward` 收到 txt_states 就跳过文本流。
  服务器把整个 prompt 执行包在 torch.inference_mode 里（execution.py:822）——**脱离
  inference_mode 的脚本/探针不走这条分支**（base 0.674 位差的根源之一）。C++ 侧
  `Flux3DiT::preprocess_txt` 在 DIT 相跑两次（pos/neg 各一次，与条件同生命周期）。
- **image/joint 块跑 batch-2 单次前向，且 batch-2 ≠ 2×batch-1 位级**：calc_cond_batch
  在内存检查允许时把 cond+uncond 拼成一个前向（本机 16GB 允许；Flux3 未覆写
  memory_required）。三探针实证：批内/拆分支对锚 max_abs 0.674 / 0.620——内核归约序
  随形状变。C++ `sample_batched`（sampler.cpp）复刻该形态：`cat({x,x})`、
  `t={σ,σ}`、euler/CFG 组合在拆块后的 denoised 预测上（apply_model 的
  calculate_denoised 是拆块前整批算的，model_base.py:271,335）。
- **批内行序 = uncond 在前**：hooked_to_run 按 [cond, uncond] 收集，但 concat 候选
  `to_batch_temp.reverse()` 后再 pop（samplers.py:270-304）——行 0 是负词。C++ 闭包
  `cat({ts_neg, ts_pos})`、返回 (cond=row1, uncond=row0)。判定时首探针文件是
  **负词**（conds 字典序 negative 在前）的 preprocess 产物，别被它骗成正词。
- cfg≈1.0 的 base 请求走 sample() 单分支 batch-1（sampling_function 的 cfg1 优化
  samplers.py:621）——不是 batch-2 路径。CLI 族缺省：parse_gen 尾部 flux3-klein-base
  → steps=50/cfg=4.0（显式 flag 恒胜）。
- **base i2i 的 ref 路由（batch-2 CFG 下实测）**：官方 base i2i 子图把
  ReferenceMultiLatent 接在 positive + **negative** 两路 conditioning 上（输出也是两路
  各自带着 reference_latents 进 KSampler）——uncond 行 = 空词 + 同一 ref。base 的
  extra_conds（inference_mode 且无 flow_map）对每条 cond 各跑一次 preprocess_conds：
  txt 流 + ref 流（image_cond 早期块）各算一次；ref 流与词无关 → 两行位级相同。
  cond_cat 把 txt_states/ref_states 各自 cat 成 batch-2（行序 uncond 在前），
  ref_shapes 走 CONDConstant 原样透传（不参与 concat）。C++ `preprocess_ref` 只跑
  一次（= ref_stream，与 dev 路径 forward 内的 ref 流同代码），denoise_pair 里
  `cat({rs, rs})` 复制行——comfy 逐 cond 重算同值，位级等价（fixture 的
  ref_states0 两行逐位相同实证）。
- base i2i 图 = base t2i 图 + ref 节点：目标尺寸来自请求（EmptyFlux2LatentImage 恒
  1024²），不随 ref 推导——Output-size 随 ref 的接线只在 dev 家族（ISTTP 输出喂
  GetImageSize）。ref 链与 dev i2i 相同：ISTTP("area", 4MP) → ReferenceMultiLatent
  ("resize", 1MP lanczos) → vae.encode；ref = klein t2i 锚 PNG（1024²）时 ISTTP 上采
  2048² 再 lanczos 回 1024²。
- i2i 解码的 untiled/tiled 分岔按 sd.py:1424-1466 的 try-untiled/catch-OOM 语义，两条
  锚各冻住一个分支：dev i2i 锚渲染时（in-process，TE+DiT 常驻）untiled OOM → tiled
  字节，C++ staged VRAM 下 untiled 能跑过（会得到不同字节）→ dev 显式钉死 tiled；
  base i2i 锚在服务器 staged VRAM 下无 fallback 日志 → untiled → base 走忠实
  try/catch（c10::OutOfMemoryError → emptyCache → decode_tiled）。
- base 位级锚：klein_base_ref_s7.png（t2i）与 klein_base_i2i_s7.png（i2i）+ 两侧
  latent 锚（comfy 服务器两连渲逐位定，md5 见测试/anchors 文件名）；fixtures =
  `dump_flux3.py --base [--i2i]`（脚本内含 inference_mode 语义，in-process 即验锚
  逐位）。性能对照与蒸馏税见 docs/bench.md base 节。


### HiDream-O1-Image DiT（o1_dit.cpp）

- **LM-as-DiT**：checkpoint 只有 `model.*`（Qwen3-VL-8B 本体 36 层 hidden4096 GQA 32/8 +
  x_embedder/t_embedder1/final_layer2；visual.* ViT 权重在文件里但 T2I 不跑）。TE 是
  tokenizer-only 桩：`o1_tokenize` 出裸 prompt id（滤 151643）后拼 chat 模板常数
  [151644,872,198] + ids + [151645,198,151644,77091,198,151669,151673]；负向 prompt ""
  → 恰好 10 个 id。position_ids 由 `o1_position_ids` 按 conditioning.py 的
  get_rope_index_fix_point T2I 支出：文本段 0..txt_len-1 三轴同值（ed = 首个
  image_pad = txt_len+1，skip 减 1），图像段 [txt_len, T) = (4096+t, 4096+row, 4096+col)
  （fix_point=4096，行主序与 patchify 一致；**vision_start 槽位属于图像段**，skip 只缩短
  文本段）。模型只收 input_ids（**不含** vision token）；带 vision token 的
  input_ids_pad 只进 position_ids 计算。
- **像素管线**：latent = RGB[-1,1] 原像素（(B,3,2048,2048) fp32 采样态），32×32 patch 化
  → x_embedder(proj1 3072→1024 无 bias → proj2 1024→4096 bias) → cat([文本段, 图像段]) →
  36 层 → final norm → 按 txt_len 切目标行 → final_layer2(4096→3072 bias) → unpatchify →
  **fp32 终减** `(x.float() - x_pred.float()) / sigma.clamp_min(1e-3)`（除数是 CUDA 张量）。
- **`<|tms|>` 时间注入**：t_embedder1 是 mmdit TimestepEmbedder（`timestep_embedding`
  **无** time_factor——mmdit 版，flux 版的 ×1000 由调用方先乘）→ tms 行 torch.where 覆盖。
- **两段式 attention**（attention.py make_two_pass_attention）：ar_len=txt_len-1 前缀行
  causal SDPA（<128K 元素绕过 comfy ops 优先级），生成段全 attention（≥128K 走 SdpPriority
  {flash,cudnn,efficient,math}）；冷路径 out = cat([ar, gen])。首步冷跑全序列并按层快照
  K/V 的 [0, ar_len) 行；2..28 步热路径只算 fresh Q（4097 行）对 cat([prefix, fresh]) 全
  attention（无 causal mask）——快照 K/V fixture 36 层全钉（kv.safetensors）。
  **i2i 下 ar_len=176**（ViT token 计入前缀），AR pass 720K 元素 ≥128K → 走 comfy 优先级
  序（t2i 的 30 行走全局默认序）——C++ 侧按 numel 分派的两分支自动覆盖。
- **i2i 双路 ref（编辑模式）**：`--ref-image` 走官方 Full 模板编辑
  子图——ImageScaleToTotalPixels(lanczos, 4.0MP, steps 1) 只定目标尺寸（GetImageSize →
  floor(a/32)*32；**只做 scale 数学，不产像素**），HiDreamO1ReferenceImages 吃**原始**
  解码图（模板 link 362/318 实测接线）。ref 双路 = prepare_ref_images：
  1. **32-patch 像素流**：clamp/permute → resize_tensor(max(target 最长边), 32)
     （2048²@4MP 恒等：bicubic same-size 逐位恒等已验）→ (t-0.5)/0.5 → patchify
     (1, N, 3072)，尾接 target 之后进 x_embedder（vinputs = cat([z, ref_patches])）。
  2. **ViT 路**：calculate_dimensions(384, w/h) 32 对齐 → common_upscale lanczos →
     process_qwen2vl_images(min 0/max 1e12) → 视觉塔 → merged (144, 4096)
     → scatter 进 input_ids 的 image_pad 行。
  - conds 先 cast 到推理 dtype：ref_patches/pixel_values 落 bf16（fp32 链单次舍入），
    ViT 整塔 bf16（见视觉塔节）。
  - tokens = ids[:3] + [vstart, pad×N, vend] + ids[3:]（N=144）；ar_len = txt_len-1
    不变式保持（tms 仍是首 fresh 行）。position_ids（o1_position_ids_ref）：
    [0,4) 文本 0..3 → [4,4+N) ViT 网格 +4（skip=0，vstart 留在文本段）→ 剩余文本
    从 max(ViT 网格)+4 重启 → target 网格 +4096（fix_point 不变式）→ ref patch 网格
    +4096+max(target 网格)（共享图像平面，不同序列索引）。
  - KV 快照 = [0, ar_len) 含 ViT 行；`ref_id` 缓存键使 embeds 不重算（C++ 侧
    vision_embeds 只算一次、常量传入 forward）。
- **quantized linear 的 bias**：O1 的 t_embedder/x_embedder.proj2/final_layer2 带 bf16
  bias——int8_linear 尾部 `result + bias.reshape(1,-1)` 在 bf16 rescale **之后**加
  （eager/quantization.py:1085-1087）；QuantLinear.bias 即此语义。LM 七线性无 bias。
  MLP 是 llama 分体形态：gate/up 各自 int8 GEMM（CombinedLinear 因 O1 不走 prefetch 队列
  永不 prepare）→ silu(gate)*up → down **普通** int8 GEMM（不是 forward_swiglu——那是
  合体 [gate|up] 宽 2K 输入的形态）。
- **采样链**：ModelSamplingDiscreteFlow(shift3.0, multiplier1000) + ModelNoiseScale(7.6 进
  CONST.noise_scaling `sigma*(7.6*noise)+(1-sigma)*x`) + normal 28 步 + LCM(s_noise 1/1,
  clip 2.5) + cfg=1 单分支。**调度全程 CPU**：BasicScheduler 的 model_sampling 对象是新造
  的、从未上卡 → sigma buffer/linspace/逐元素 sigma 全 CPU（CUDA 的 div-by-scalar 折叠成
  倒数乘，最后一位 ulp 不同——fixture 钉的就是 CPU 值）。步间噪声 = **CUDA generator**
  （default_noise_sampler: `torch.Generator(device=x.device)` seed 一次，每步
  `randn(x.shape)` 接力），再 `clamp(±2.5*noise.std())`；末步 sigma=0 不抽噪。
  噪声注入后 x=denoised 直接做下一轮（LCM 语义，与 euler 的 x + d*Δσ 不同）。
- **denoise 闭包的 timestep 约定**：forward 收的是 **timestep = sigma*1000**（apply_model
  的 `model_sampling.timestep(t)`，CUDA mul.Scalar），不是 euler 家族的裸 sigma；
  calculate_denoised 仍按 sigma 缩放（`x - velocity * sigma_view`）。闭包里两笔分开：
  `ts = tensor({sigma}); t = ts.mul(1000.0)`——写 `tensor({sigma*1000})` 会差 1 ulp
  （double 先乘再 round ≠ fp32 乘）。接管线时这是第一个坑。
- 对拍工具：`tools/align/dump_o1.py`（在 ComfyUI-ref 里 in-process 走 SamplerCustom
  同链，脚本内即验锚位级一致）+ `tools/align/probe_o1_fwd.py`（单 forward 显微镜；
  DROP_O1_PROBE_MANUAL=1 开手动复算，**默认关**——前置 SDPA 调用会扰动 forward 内的
  attention 后端选择，clean 模式才等于参考语义）。双侧常驻探针：comfy-ref
  `DRAW_O1_DEBUG=<dir>`（hidream_o1/model.py）↔ C++ `DRAW_O1_BISECT=<dir>`
  （o1_dit.cpp dbg()），文件名一一对应。
- 闸门（tests/test_o1_dit.cpp）：tokenizer ids / position_ids / normal 调度逐位、
  冷步 forward + 36 层 KV 快照 + 热步 forward 逐位、28 步 LCM 终态 latent 逐位
  （= anchors_o1 位级锚）。

### HiDream-O1 管线（pipeline_o1.cpp generate_o1）

- `--model hidream-o1` 显式选择；模型目录只有
  diffusion_models/hidream_o1_image_dev_int8_convrot.safetensors（LM-as-DiT 无 TE/VAE
  权重）。conditioning = `o1_tokenize` + `o1_position_ids`；采样 = `normal_sigmas(3.0,
  steps)` + `sample_lcm(7.6, 2.5)`，cfg 恒 1.0（dev 模板 SamplerCustom 单分支，非 1.0
  直接拒绝不静默忽略）；宽高 32 对齐（patch）。CLI 打印无 te/vae 项（tokenizer-only +
  像素重映射，无相级耗时）。
- **gen 的缺省 flag 按模型族解析**（cli.cpp parse_gen 尾部）：qwen21 用计划值
  1024/25/2.5，hidream-o1 换官方 dev 图常数 2048/2048/28/1.0（usage 文案写的就是这些
  值）；显式 flag 恒胜——--cfg 2.5 照样到管线被拒，不静默改写。选实现而非把 usage 改成
  "requires"：cfg≠1.0 本就被硬拒，裸 `draw gen --model hidream-o1` 撞默认 2.5 是脚枪，
  且 "requires" 措辞同样失真（宽高只需 32 对齐、步数任意正数）。dump 目标钉死 qwen21
  权重路径，不吃族缺省。
- **像素解码链的 bf16 绕行是 load-bearing**（VAEDecode 在 pixel-space checkpoint 上）：
  sd.py 的 pixel_space_vae 分支不改 working_dtypes（留在默认 [bf16, fp32]），Ada 上
  vae_dtype 选 bf16（model_management.py:1301-1316 + 2072-2117）→ [-1,1] 像素先过 bf16
  一圈 → identity decode（PixelspaceConversionVAE）→ fp32 → sd.py:540 默认
  process_output `(x+1)/2 clamp[0,1]`。省掉 bf16 绕行会在大量像素的 uint8 截断上偏。
  PNG = klein 家族：`encode_png(img, 4, truncate=true, tEXt prompt)`；tEXt 字节源是锚
  PNG 本身（/tmp 的 api json 渲染后被改过：node 17 SaveLatent vs 锚内 VAESave），
  dump_o1.py 负责从锚提取成 png_prompt.txt。初始噪声 = `make_noise(seed, {1,3,H,W})`
  （prepare_noise CPU generator，与 fixture 逐位同）；x0 = 7.6*noise（CONST.noise_scaling
  在 sigma0=1 上）。
- 闸门：test_o1_dit 的 28 步 LCM 终态 → `o1_pixels` → PNG 全文件 = 锚（单元级，
  闸住采样态之后的全部字节，md5 见测试）；test_o1_pipeline
  （e2e 标签）走完整 Pipeline 同字节。
- 编辑链：load_png_rgb → o1_prepare_ref（ISTTP 数学 +
  resize_tensor + 32-patch 流 + 384² lanczos ViT 路，CPU fp32 链 + bf16 落点）→
  o1_tokenize_ref/o1_position_ids_ref → DiT forward 带 ref_patches/image_embeds →
  同一 sample_lcm/PNG 尾链。锚在 tests/fixtures/hidream_o1_i2i/（tools/align/
  dump_o1_i2i.py，md5 见测试）；CLI/单元/e2e 三路全字节。
  drawgen 的 `--ref-image` 对该族即编辑模式；宽高从 ref 推导（4MP floor32），请求宽高
  不再校验 32 对齐（目标构造保证）。i2i CLI 打印加 cond 相（ref 链 + ViT，te_ms>0 时）。

### VAE 编码

- 编码链位级可对齐，分岔源是 SDPA 输入连续性（见 ATen 语义首条）与**因果卷积的执行形态**：
  3c786618 起 `ops.py` 的 causal_zero 分支在 t=1 时折叠成 `F.conv2d(x.squeeze(2), w[:,:,‑1])`
  ——cudnn 换 algo，bf16 归约序变，encode 与 decode 都受影响（C++ `causal_conv` 同构）。
  输入 memory format 本身不是分岔源（channels_last 视图与 contiguous 重跑逐 stage 位级相同）。
- **encode 侧 ResidualBlock 走 strip_apply 分条**（vae2_2.py:174-176，halo=2）：conv3d 形态下
  分条恰好逐位中性（旧 C++ 不分条也过闸），conv2d 形态下不再中性——encode 的分条是
  load-bearing，`enc_res_block` 必须照抄；Resample/AvgDown3D 不分条。
- 编码器跑 5D（AvgDown3D 需要时间轴做零填充）；权重保持 5D（load_conv drop_t=false）。
- encoder.conv1 in_channels=4：RGB 输入由 sd.py pad_channel_value=1.0 补不透明 alpha
  （在 process_input 的 *2-1 之前）。
- Down 组结构：组 0-3 有 Resample（pad(0,1,0,1)+conv stride2），组 4 无；downsample3d 的
  time_conv 在 feat_cache=None 时整段跳过，downsample2d/3d 数学等价。
- ref_latents 进 DiT 前必须 process_latent_in（model_base.py:2633-2637）；"空 target 跳
  process_in"的规则只管 target。

### VAE 解码

- **strip_apply 分条必须照抄**（vae2_2.py:121-143）：feat_cache=None 的单图 decode 里，每个
  ResidualBlock（halo=2）、upsample 的 Resample（scale=2, halo=1）、DupUp shortcut（scale=2,
  halo=0, out=x_main 就地 add）在 `ceil(numel*scale²/2^24)` > 1 时按行分条跑 conv——conv 看到
  带 halo 的小窗口，cudnn 算法与整图不同；照抄分条循环后逐位。
- 形态：backbone 保持 5D（t=1，causal_zero 快路径 ops.py:613-622 只留空间 padding 的
  F.conv3d）；AttentionBlock/Resample 用 4D conv2d（python 同构）；分条窗口逐条对齐。

### PNG 逐字节（PIL 复刻，不是 stb）

- SaveImage（nodes.py:1698-1699）是 `(255*v).round().clip(0,255).astype(uint8)` 的 RGBA
  四通道直接存，不做 alpha 合成。
- 压缩侧完全复刻 PngImagePlugin/ZipEncode.c：zlib level 6 / Z_FILTERED / windowBits 15 /
  memLevel 9；每行 deflate(Z_NO_FLUSH)；自适应 filter 顺序 None→Up→Sub→Paeth、严格 `<`；
  Average 仅 optimize=True（SaveImage 不开）；IDAT 64KiB 分块。
- round 两侧都是 half-to-even（numpy/torch.round 一致）；禁用 std::lround（half away from zero）。
- `crc32(NULL, 0)` 是重置不是续算：IEND 空 body 的 chunk CRC 必须跳过第二次 crc32 调用，
  否则末 4 字节为 0。

### 对拍纪律

- **双参照**：ComfyUI（Python/ATen）与 Draw Things（Swift/NNC，`~/repos/draw-things-community`）。
  本机无 Swift 工具链 → 不执行其代码，只转写其断言与计算图（`tests/test_dit_mask.cpp`）；两侧
  断言必须同时通过，冲突时先判参照间是否互斥，再回 ComfyUI 源码定案。
- 分岔定位方法：逐 stage dump → 找第一个分岔 op → bitwise 对比其输入 → 归类（连续性 /
  后端序 / dtype / 查表设备 / 标量 / 布局）。
- python 捕获脚本必须走与被测管线完全相同的输入处理：reference_latents 只喂 raw vae.encode mu，
  让 comfy 自己 process_latent_in——手写 process_in 会被 extra_conds 二次处理。
- llama 系 block 把输出原地写进输入缓冲（qwen35.py:428 `torch.add(x, h, out=output)`）：hook
  在 forward 返回后再读"层输入"拿到的是输出——捕获前必须 `.clone()`。
- **python 参照进程里前置 SDPA 调用会扰动后续 attention 的后端选择**（O1 实证）：
  同一进程里对相同 q/k/v 先跑任意 SDPA（即使输入逐位相同），再进参考 forward，其
  attention 输出与干净进程差到 bf16 高位（probe 的"手动复算"一度把 velocity 从逐位
  True 打到 False）。对拍探针必须在 **clean 进程**里跑参考 forward；事后离线比较张量。- 比较必须显式对齐 dtype：fp32-vs-bf16 的 torch.equal 恒 False；`.to(bf16)` 单向 cast 会制造
  假差异。
- fixture 的 latent_raw 是 process_out + 再归一化的往返值（dump_sample.py:173）：C++ 侧做同样
  往返再比，直接比 sampler 裸 x 会差 7e-7。
- 锚点与对拍工具：`dump_dit_ref.py`（真采样器首步逐阶段张量；显式 gate can_cache_prefix
  关掉 prefix cache，钉住无缓存全序列语义；python 侧跨进程逐位稳定——ComfyUI 默认不开
  cudnn.benchmark）、`dump_dit_prefix.py`（**新栈拆分语义**的 fixture：步 1 拆分 +
  步 2 命中 + 各层缓存 K/V，txt2img 与 img2img 两份）、`probe_prefix_split.py`（同进程
  cache-on/off 分岔定位）、`dump_vae_decode_stages.py`（decode 链逐模块采集，
  `DRAW_VAE_STAGE_REF` 流式对拍 + `DRAW_VAE_TRACE` 打点；encode 侧同款在
  test_vae_encode）、`DRAW_DUMP_STEPS`（forward 级逐比对账）。

## 关键架构决策

### int8 convrot

safetensors 里每量化层三件套：`weight` I8 `[N,K]`、`weight_scale` F32 `[N,1]`（**每输出通道**）、
`comfy_quant` U8[72] = `{"format":"int8_tensorwise","convrot":true,"convrot_groupsize":256}`。

- H = 256 阶 regular Hadamard：`H4⊗H4⊗H4⊗H4 / 16`，对称正交（`H@H=I`）。**H^T = H**，
  权重侧写 `@H^T`、激活侧写 `@H` 是同一件事，不要"修正"成转置。
- 权重离线已旋转存储；运行时 `(x@H)@(W@H^T)^T = x@W^T`，旋转只为把每 256 元素行的分布均匀化以压低
  int8 量化误差，不需要逆变换。
- DiT 快路径：swiglu（仅下投影）→ `view(-1,K/256,256) @ H`（bf16）→ 按行量化
  （`s=(absmax/127).clamp(min=1e-30)`，round-half-to-even，clamp ±127）→ `at::_int_mm` →
  `y.float() * (s ⊗ w_scale)` → bf16。
- padding：M→32（CUDA）、K→8、N→8（sm89 非 Turing），补零后裁回。
- 分块重标度 `chunk_rows = max(1, min(M, 256*1024*1024/(N*4)))` —— **单位是字节**（fp32 中间张量 ≤256MiB）。
- **int8 GEMM 的 tile/swizzle 选择是逐形状属性，不是全局最优**（判例：基准形状
  不等于生产形状）：int32 累加器精确 ⇒ 任意 tile/splitK/swizzle 位级全等，选择是纯
  性能竞赛。因此 cutlass_gemm.cu 分两层：**首调 autotune race 只跑 vLLM 表 base
  fleet（T0..T2）**——新 tile 进 race 会按首调噪声静默重排所有未测形状的选择；
  **probe 背书的生产形状用 `draw_scaled_mm_shape_override` pin**（判例证据与完整
  候选表见 docs/bench.md 第二十九轮节，探针 tools/bench/probe_scaled.cpp 可复测
  任意形状）。cuBLASLt 路线（config -1）在大 N 形状判死：GEMM 本体再快也要背
  int32 落盘回读的 rescale（402MiB 级），fused epilogue 是 load-bearing。

### WT 预转置（与 Python 的唯一有意偏离）

Python 每次前向做 `weight.T.contiguous()`（quantization.py:1052）。C++ 在**加载时**每层转置一次：
`wT = w_int8.t().contiguous()`（CPU 上从 mmap 视图生成）→ `.to(cuda)`；GPU 上只留 `wT [K,N]`。
理由：192 层 × 6.8GB 级转置流量/任务 ≈ 白烧 1.5-2s。`QuantLinear::forward` 因此直接接收 `bT`。
DEQUANT 降级模式不用 `wT`，保留 mmap CPU 视图逐层反量化。

### TE 用 fp32 全精度（不是 int8 GEMM）

`sd1_clip.py:109-117` 给 TE 的 ops 带 `full_precision_mm=True` → QuantizedTensor 在
`cast_bias_weight` 时反量化（`W = rotate(W_int.float() * scale)`），与 fp32 输入做普通 `at::linear`。
embedding 走 gather → `·scale` → 每行 un-rotate → fp32。与 ComfyUI 同构，不是降级。

### 组件分相显存

不移植 vbar 页级 gather（`comfy_aimdo` 是闭源 .so），移植其**语义**：峰值 = 单组件。
`ComponentStore::enter(Stage)` 释放前序组件 GPU tensor + `empty_cache()`，再把当前组件从 mmap 拷上 GPU。
相位边界的 `allocator_empty_cache()` 排空**两个池**（vendored 单池接管后，pre-store
遗留张量死在 .so 休眠实例的缓存里——t2i 后跑 i2i 的判例：不排它就 OOM；tensor.cpp
保存 store 前的实例指针专门排它）；OOM 重试同理。TE 相 `encode_pair` 双 prompt 层锁步（每层 7 个 int8 权重物化一次，两条 hidden 流共用；
上传在侧流超前一层、事件双缓冲汇合，PCIe ~5.7GB/s 是长杆故与 GPU 计算重叠；分 prompt
GEMM 序列不变故位级安全），峰值 <3GB；DiT 相 int8 6.9GB 常驻；VAE 相 ~3GB。

## ATen/libtorch 陷阱清单

- `at::_upsample_nearest_exact2d`（**带下划线前缀**，无 `at::upsample_nearest_exact2d`）。
  尺寸参数不能用 braced list——`IntArrayRef` 与 `SymIntArrayRef` 两个重载都吃 braced list，
  编译不过；必须显式 `at::OptionalIntArrayRef out{at::IntArrayRef(v.data(), v.size())}`，
  scale 用 `std::optional<at::ArrayRef<double>>` 传空。
- SDPA GQA：`enable_gqa=true` 要求 **kv 头数整除 query 头数**（32 q / 8 kv），反过来直接 throw。
- **`at::embedding` 的参数顺序与 Python 相反**：C++ 是 `embedding(weight, indices)`，
  Python 是 `F.embedding(indices, weight)`。照抄 Python 的调用会得到
  "Expected tensor for argument #1 'indices' ... but got CPUCharType"。
- `at::l2_normalize` 不存在 → VAE `RMS_norm` 用 `div(x, clamp_min(norm(x,2,1,true), 1e-12)) * sqrt(dim) * gamma`。
- **跨流裸 cudaMemcpy 与缓存分配器互不知情**：TE 权重预取把 int8
  权重 H2D 到 GPU 缓冲时用裸 `cudaMemcpyAsync(s2)`，分配器看不到这次写。若每层
  `at::empty` 重建缓冲，旧块释放后立刻被同尺寸的激活分配领走，s1 上仍在飞的激活核
  会覆写"已预取"的字节——表现为两个 prompt 同层成批行 NaN；且一切逐层 sync 的调试
  手段都会掩盖它（bisect 必须用不引入同步的对照臂）。修法：缓冲整个调用一次分配、
  永不中途释放，次序全走事件（s2 写前等 s1 的 consumed 事件，s1 读前等 s2 的
  uploaded 事件）。
- **广播不报错**：4D gamma (1,C,1,1) 喂 5D 张量右对齐成 (1,1,C,1,1)，结果 (1,C,C,H,W) 静默
  爆显存——RMS_norm 的 gamma 必须 reshape 成与输入同维数。
- conv3d 只吃 5D 权重：4D 权重喂 conv3d 报 padding 维度错误。
- `c10::numeric_limits` 不在 libtorch 公开头里 → `torch.finfo(dtype).tiny` 手写：
  bf16 与 fp32 同指数宽度（FLT_MIN），fp16 是 `0x1p-14`。

## Tokenizer 语义

= transformers 慢速 `Qwen2Tokenizer`，不是 `Qwen2TokenizerFast`。语义差别：

- `prepare_for_tokenization` 做 `unicodedata.normalize("NFC", …)` → Python 3.10 = **Unicode 13.0 表**
  （speech.cpp 的 `UnicodeVersion::V13`），不是 tokenizers 库的 V9 表。
- added tokens（26 个，151643-151668）先按**最长字面量**切分，全部 `lstrip/rstrip/single_word=false`，
  所以不需要空白吞并逻辑；`<think>`/`</think>` 也是 added token，会被整词命中。
- `vocab.json` 只有 151643 条、**不含特殊 token**；`tokenizer_config.json` 的 `unk_token` 是 `null`
  → transformers 回落到类默认 `<|endoftext|>`，而它不在 encoder 里 → unk 路径实际不可达
  （256 个字节级符号全在 vocab 里），C++ 侧遇到不可表示的 piece 直接 throw。
- **`escape_important`/`unescape_important` 不是恒等变换**（sd1_clip.py:368-376）：
  `\)` → NUL+0x01 → **`)`**（反斜杠被吃掉）。所以 prompt 里的 `\(` / `\)` 进 tokenizer 前少一个
  反斜杠，跳过这步 id 就不一样。

## 去 libtorch（de-libtorch）

迁移计划、算子分类账（A 库直连/B vendor/C 自写/D 已有）、张量底座设计与路线图见
**docs/de-libtorch.md**——按算子族逐个迁移，全量完成前 ATen 路径不删。规则：
- **M4 换装已收口（2026-12-30，docs/de-libtorch.md §二十）**：25 套件 + 六锚位级绿；
  fam walk 的 enum SOp 值 = draw_ew_scalar 核 op 码（kEltAdd..kEltPowSB），两张表
  必须锁步；`Tensor::operator=` 是 ATen 的 ref 限定对（右值赋值 = 写穿透 copy_，
  模型文件的 `out.slice(...) = v` 行拼接惯用法依赖它）；`reshape` 用 ATen 严格
  computeStride（view 的 greedy 匹配器只配 view() 用——CL (B,C,1,H,W) 不折
  (B*C,H,W)，conv 的 cudnn 引擎随布局走）。M5 剩余：fallback 臂 + DRAW_* flag
  删除、backend_cuda/quant/create 的 compat 收口、family 包装面换装、CMake 摘链、
  aten_bridge 删除。

- **替换算子的验收三件套**：① 位级 A/B 单测（生产形状，got vs 同输入的 ATen 路径，
  `at::equal`）；② **路由计数**（如 `lt_route_stats()`）——静默回退会让位级断言空转
  变绿，计数是唯一防呆；③ 受影响 e2e 锚逐字节不变。三者缺一 = 未完成。
- **直连 cuBLAS 必须复刻 handle 状态**（判例 lt.cpp）：每次调用前
  `cublasSetStream` + `cublasSetWorkspace`（默认 8519680 B，sm_89 非 Hopper）+
  `cublasSetMathMode(CUBLAS_DEFAULT_MATH)`（TF32 关）。workspace **尺寸**（非指针）
  进 cublas 内部 algo 选择，尺寸不同 = 归约序漂移 = 位级红。
- **直连 cuBLASLt 必须复刻 heuristic 输入**：descriptor（compute/scale/TRANSA/B/
  EPILOGUE）、preference（MAX_WORKSPACE=1048576、MIN_ALIGNMENT=指针实际对齐）、
  请求 1 个结果直接用（ATen 无 autotune）。Lt handle = cublas handle 的 cast。
- flag 约定：`DRAW_<家族>_<OP>=0` 强制回 ATen 路径（生产逃生口；env 逐次读）。
  当前在役：`DRAW_LT_LINEAR`（round-1 linear 形态）与 `DRAW_LT_GEMM`（转置视图
  linear + lt_matmul 的 mm/bmm 形态），均默认直连；`DRAW_CUDNN_SDPA`（SDPA 第三轮
  的 cudnn-attention 直连，qwen DiT 长文本段，规格与普查表见 docs/de-libtorch.md
  §八-§十），默认直连；`DRAW_SDPA_FLASH`（第四轮的 flash-attention vendor，普查表
  flash 段：qwen DiT 图像/缓存段、flux3 txt/image_cond 块、o1 全段、o1 ViT 塔，
  见 docs/de-libtorch.md §十一），默认 vendor；`DRAW_SDPA_MEMEFF`（第五轮的
  mem-efficient vendor，普查表 mem_eff 段：TE 8B/4B 层、fp32 视觉塔、qwen DiT 短
  文本段、qwen/flux2 VAE 中部，见 docs/de-libtorch.md §十二），默认 vendor——
  **attention 家族自此全脱 ATen 执行（cudnn 直连 + flash/mem_eff vendor，math 零生产调用）**；
  `DRAW_OPS_ELEM`（第六轮的 elementwise C 族自写核：addcmul/silu/silu_mul/gelu/
  tanh/add/sub/mul/div/clamp/where，调用点接线清单见 docs/de-libtorch.md §十三），
  默认直连；`DRAW_OPS_NORM`（第七轮的 norm C 族自写核：rms_norm/layer_norm/group_norm/
  batch_norm eval，调用点接线与留 ATen 清单见 docs/de-libtorch.md §十四），默认直连；
  `DRAW_OPS_CONV`（第八轮的 conv 族 cuDNN backend-API 直连：qwen/flux2 两 VAE 全部
  conv2d + vision PatchEmbed conv3d，调用形态复刻规则与普查表见 docs/de-libtorch.md
  §十五），默认直连；`DRAW_OPS_UPSAMPLE`（第九轮的 upsample gather 族：nearest_exact2d
  + nearest2d 的 CUDA gather 核 + bicubic2d 恒等形态，见 docs/de-libtorch.md §十六），
  默认直连；`DRAW_OPS_POOL`（第九轮的 CPU 平均池化族：_adaptive_avg_pool2d 的
  CL/NCHW 两路 + avg_pool2d (2,2) 形态，见 §十六），默认直连；`DRAW_OPS_RNG`（第九轮
  的 RNG 族：CUDA philox randn + CPU MT19937 normal_fill，generator 本体留 ATen，
  见 §十六），默认直连；`DRAW_OPS_CREATE`（第十轮的 creation/layout 族：
  cat/stack/arange/linspace/constant_pad_nd/index_select——输出走自有 caching
  allocator 经 from_blob 零拷贝 shim，接线清单与生成公式考古见
  docs/de-libtorch.md §十七），默认直连。
- **直连 cuDNN conv 必须复刻 ATen 的 v8 walk**（判例 conv.cpp）：`_convolution` 的
  Cudnn 分支逐句（suggest_memory_format → input.contiguous(mf) → cudnn_convolution 的
  mf 布局输出 + weight.contiguous(mf) → **bias 是 conv 后的广播加**，cuDNN conv 不带
  bias）+ `run_single_conv` benchmark=false 三段（heuristic-A INSTANT top-1 → 全
  heuristic 跳首条 → fallback list，filterEngineConfigs 的 DOWN_CONVERT_INPUTS 恒滤、
  fp32&&!allow_tf32 滤 TENSOR_CORE）+ CacheKeyWrapper（ConvolutionParams POD + x/y/w
  对齐，FNV-1a + memcmp，LRU 10000 thread-local）+ errata 硬编码规则。claim 门镜像
  `_select_conv_backend` 的 Cudnn 结论（groups==1、benchmark=false、bf16 加
  supportsBFloat16ConvolutionWithCuDNNv8 门、int32-safe、dilation=1），其余回退
  at::conv2d/conv3d 原路。**VAE 的分条循环是 load-bearing**（cudnn 的 engine 按
  strip 窗口形状选——AGENTS「VAE 编码/解码」节铁律在本轮的直接执行面上仍然成立）。
- **直连 cuDNN SDPA 必须复刻图构造与 plan 缓存**（判例 cudnn_sdpa.cpp）：同一
  cudnn-frontend 版本（third_party vendored v1.26.0 = pytorch 2.14 pin）+ 同 libcudnn
  （libtorch 捆绑 stub + 系统 9.26 子库）+ MHA.cpp build_graph 逐句（io/中间/计算
  dtype、SCALE pass-by-value、fixSizeOneDimStrideSDPA、HeurMode A）+ MHAParams 式
  缓存键（含 q/k/v/bias/o 的 dim/stride）；claim 门槛 = can_use_cudnn_attention
  逐条复刻（不得吃进 ATen 会拒收的形状）。cudnn.h 是 NVIDIA 许可头，从参照 venv
  （nvidia-cudnn-cu12 9.10.2 = torch 2.14.0+cu126 编译头集）取用、不 vendor，
  `CUDNN_HOME` env 可覆盖（CMake find_path）。
- **分配器是 vendored c10、不是自写池**（第十一轮判例，src/tensor.cpp +
  third_party/c10-alloc）：手写池（整块 first-fit、无分裂）与 ATen 池共存时
  15.6/16GB OOM——两池各自缓存 churn、互不可用。修法两步：① vendor c10 的
  CUDACachingAllocator（v2.14.0 同树，6 处共存手术见 NOTICE）；② **单池接管**——
  at::empty 经 `.so` 的 atomic（at::cuda::getCUDADeviceAllocator）解析分配器而非
  SetAllocator 注册表，把 vendored 实例 store 进该 atomic，全进程 CUDA 分配归
  vendored 池；cast 的布局等价论证 = 两个 CUDAAllocator 接口是同一上游类的
  verbatim 拷贝（同基类、同虚函数声明序、同 gcc 同 ABI），全套件 + 六锚是运行时
  canary。**不许做的事**：给 vendored 副本恢复 at::SetAllocator 注册（按调用路径
  分裂两池且绕过 .so 的 recordStream 围栏——NOTICE 手术 5）、留第二份
  REGISTER_ALLOCATOR_CONFIG_PARSE_HOOK（Duplicated key 静态初始化 abort——手术 6）、
  相位边界只排一个池（pre-store 遗留死在休眠池里——t2i→i2i OOM 判例）。分配器
  无逃生口 flag：位级中性（分配地址不进任何位级路径，六锚跨策略逐字节 md5 实证），
  半接线的 hatch（record_stream 路由分叉）反而引入未测生产路径；回退 = revert 提交。

## 环境与耦合

- **C++20 强制**（g++ 11.4）：libtorch 2.14.0 的头文件在 C++17 下
  `#error C++20 or later compatible compiler is required`（`torch/all.h:5`、`ATen/ATen.h:5`），
  且用了 `std::strong_ordering` / `string_view::starts_with` / `requires`。
- **libtorch 2.14.0+cu126 shared**，与 venv214 的 torch 同版同 kernel。
  - Linux：`https://download.pytorch.org/libtorch/cu126/libtorch-shared-with-deps-2.14.0%2Bcu126.zip`
    （2,437,789,760 B）——≥2.10 的 Linux shared 包**没有** `cxx11-abi-` 前缀（旧名 404）。
  - Windows：`https://download.pytorch.org/libtorch/cu126/libtorch-win-shared-with-deps-2.14.0%2Bcu126.zip`
    （5,158,591,794 B）——命名是 `libtorch-win-shared-with-deps-*`，`…%2Bcu126-win.zip` 写法 404。
  - 预编译含 sm_50..sm_90，sm_89 由 sm_80/86 cubin 二进制兼容覆盖。**不要设 TORCH_CUDA_ARCH_LIST**
    （不编 CUDA 源码）。
- **位级锚声明**：逐位一致锚定 libtorch 2.14.0+cu126（C++ 与 venv214 同版同核）+ 此 venv +
  此 GPU（eager rms_rope / ATen SDPA / cuBLAS、cudnn kernel 选择）+ zlib 1.2.11（python 与
  系统同版）+ kitchen_sage 的编译偶（~/apps/cuda-12.8 的 nvcc + 上游 flags 含
  --use_fast_math，一个都不能动，见 CMakeLists.txt KITCHEN_NVCC）+ flash_attn 的编译偶
 （系统 12.6.85 nvcc + ATen flags 复刻 + cutlass v4.6.1 pin + sm_86 gencode，SASS 与
  libtorch_cuda.so 逐字节同证，见 CMakeLists.txt FLASH_NVCC）+ mem_eff_attn 的编译偶
 （同 nvcc 同 flags 基座（无 flash 专属 define）+ TORCH_ASSERT_NO_OPERATORS + 同
  cutlass-flash pin，SASS 三源逐字节同证，见 CMakeLists.txt MEMEFF_NVCC）。换卡、换
  torch/libtorch 版本、换 zlib、换该 nvcc 或 flags、换任一 flash-attn/cutlass-flash/
  mem-eff-attn 源文件、ComfyUI 更新（comfy_kitchen 版本变化可能启用 native/triton
  路径）都会破坏逐位性——重跑 dump + 锚点测试 + `make bench` 重验。
- **锚现状（现状）**：位级锚已随 ComfyUI 升级（42fcf290，ck 0.2.45 / aimdo
  0.6.2）整体迁移——**语义 = 新栈**：DiT 走 1d61dcc3 的 prefix-KV 拆分（首步前缀单独前向 + 跨步
  K/V 缓存），VAE 的 causal_zero 卷积走 3c786618 的 t=1 conv2d 折叠（encode + decode 都变）。
  新 PNG 锚 = 新栈 in-process 产出（txt2img/img2img 两连跑逐位确定，md5 见测试）；
  全部 fixture 已按新栈重 dump。venv214 的 python 参照对环境残留仍敏感（老栈曾现 59 dB 漂移），
  锚测试一律以 C++ 输出对照冻结 fixture 字节为准；`make fixtures` 重生成必须整集重跑并重验锚点。
  详见 docs/backport-eval.md「1d61dcc3 语义拆解」。
- **comfy_kitchen 后端可达性**：DiT 路径的 rms_rope 实际走 **eager 实现**（F.rms_norm +
  apply_rope1，即 C++ 复刻的链，M 无关逐位稳定）——cuda 后端被 registry 策略禁用
  （quant_ops.py: cu126 < cu130），triton 需 `--enable-triton-backend` opt-in。这只是 ComfyUI
  的运行时策略：native `_C.so` 本体在 cu126 加载成功（`_EXT_AVAILABLE=True`），不 import comfy
  的进程（如 bench）不受限。
- **CUDA Graph（默认关闭，`--cuda-graph`（gen/serve）或 `DRAW_CUDA_GRAPH=1` 开启）**：split 路径的
  target forward 按 CFG branch 捕获重放（`PrefixKV::graph`）。重放收益在噪声带内
  （实验与归因见 docs/bench.md 第二十八轮节）；保留是因为不慢、锚全绿、测试顺带覆盖
  捕获路径，而**不是**把它当 5% 差距的药（差距真身在 gate_up N=24576 GEMM，见
  docs/bench.md「性能可行动项」节）。默认关的原因：零收益不值得背 1.2-1.4 GB 图池。
  捕获约束/陷阱（缺一即翻车）：
  - **捕获必须在非默认流**：ATen `capture_begin` 拒绝默认流（抛错），用
    `getStreamFromPool` + `CUDAStreamGuard`，replay 回默认流是明确支持的。
  - **从未 begin 的 graph 禁止 capture_end**：在没捕获的流上 EndCapture 会把流毒化，
    后续所有 launch 报 `cudaErrorIllegalState`——失败回退必须先判 began 再收尾。
  - **图池按 DiT 生成期**：`graph_pool_handle()` 每次 generate() 一次（DiT 存活期即池
    生存期），cond/uncond 两图共用；释放过的 pool id 再 capture 会撞 allocator 的
    `use_count > 0` 内部断言。
  - **warmup 先于捕获**：每 branch 第一次 cached forward（prefix 填充那次）就是 warmup
    ——cuBLASLt plan/CUTLASS autotune/cudnn SDPA plan 全在该次 eager 运行物化；捕获
    记录而不执行，同调用直接返回 eager 结果，下次起 replay。capture 内禁一切
    device_synchronize（DRAW_PROFILE 的相级计时要绕开）。
  - 捕获失败进程级闩死回退 eager（`DRAW_PROFILE` 可见告警行）；位级：重放与 eager 逐位
    相同（e2e 锚全模式逐字节，md5 见测试），test_dit 的 step-2/step-3
    闸门覆盖 capture/replay 两路径。
  - 图池增量 0.6-0.72 GB/branch（共享池 1.2-1.4 GB/任务；img2img 捕获后仍余 2.1 GB）。
- 已知限制：非 1024 参考图需要 lanczos，未实现——pipeline 显式报错拒绝。

## License

AGPL-3.0。参考代码 ComfyUI（GPL-3.0）与 Draw Things（GPL-3.0）可合法并入 AGPL 工程；
每个移植文件头部保留来源路径 + 许可注释。speech.cpp 是 MIT，同样兼容。
本项目以 HTTP 服务形态分发，AGPL §13 远程网络交互条款适用且已接受。

## 代码风格

- **注释只写"为什么"，不写"是什么"**：函数名和代码已经说了是什么。注释应补充代码看不出的信息
  （设计原因、边界解释、非显而易见的约束、上游源码行号引用）。
  - 反例：`// isStreamError returns true for …`、`// D4: Sub-agents bypass retry`、`// Fix: …`
  - 正例：`// pos advances by max(h,w), not h*w: image ids are laid out on a spatial grid (model.py:288)`
- 移植文件头注释：上游路径 + 行号范围 + 许可。
- 测试断言必须能抓 bug：禁止 `_ = err`、只查 `err != nil`、能用 `==` 时用 `Contains`、只查 `len > 0`。

## 验收口径

- e2e 回归底线（同 seed 出图 vs ComfyUI）：SSIM ≥0.95、VAE PSNR ≥40dB。当前基线数字与 PNG
  md5 见 docs/bench.md；现行分层闸门远严于底线（逐位/逐字节，见「数值对齐铁律」开头）。
- 速度：txt2img ≤2.2 s/it（验收线）；当前基线见 docs/bench.md。

## 指针

- docs/bench.md — bench 方法论（`tools/bench/`、`make bench`）与当前基线 / e2e 锚点。
  性能历史查 git log：perf 提交 body ≤5 行带关键 before/after 数字。
- docs/vram-v2.md — 显存 v2 研究（Draw Things 层粒度卸载策略读源笔记），未实现。
- README.md — 安装、权重、用法、HTTP API。
- 性能可行动项（gate_up/形状 tile pin 已收，N=4096 族与融合核剩余）：见
  docs/bench.md「性能可行动项」节。

## 锚对齐方法论

锚对齐对象 = comfy 的**确定性代码语义**；凡对齐对象是环境偶然（OOM 触发的兜底、当时的
widget 值、缓存状态），必须显式 pin 语义或拒绝支持该形态。例：VAE 解码模式用
`--vae-decode untiled|tiled|auto` 显式 pin（Auto 的兜底触发时字节声明为环境相关）；ISTTP
非 4MP 恒等形态显式报错（lanczos 正语义未实现）。ViT 整塔 BF16 是 comfy 官方政策，非偶然，
合法对齐。

## 性能验收规则

迁移/优化轮的 bench 验收必须含**同命令全步口径的 on/off A/B**（完整 25/50 步 gen 各跑一次对比），e2e 车道（2 步锚）与 op 表探不到逐步热路径的回退——判例：creation 轮的 cat 非连续臂标量核慢 6.1 倍（41 vs 250 GB/s），op 表全平、e2e 车道墙钟一致，全步 A/B 才暴露 +4%。搬运类核的健全性检查 = 实测带宽对 memcpy 理论值（连续臂 ~250 GB/s @4060 Ti）。带宽收满后拷贝仍热 = 拷贝不该存在：先查 ops 是否传播 memory format（ eltwise 走 `is_contiguous(ChannelsLast)` flat 快路径、H-narrow 条窗天然 CL 连续），纯布局移动不改字节，六锚逐字节即免费验证器；但 conv 权重的 load 期预转换只对"全部调用点都吃 CL 输入"的安全集做——suggest 看 input 和 weight，权重布局一换 cudnn 引擎就换（判例见 docs/de-libtorch.md §二十四）。
