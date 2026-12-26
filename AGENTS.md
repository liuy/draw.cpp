# draw.cpp

C++ 图像生成引擎：libtorch/ATen 复刻 ComfyUI 的 Qwen-Image-2.1 推理管线。
单一二进制 `draw`（子命令 gen / info / dump / serve，serve 即 HTTP 服务）。AGPL-3.0。Linux + NVIDIA CUDA（Windows 源码级可移植）。

## 构建

```bash
tools/fetch-libtorch.sh                 # 下载 + 解压 libtorch 到 third_party/libtorch/
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc)
```

- `make check` — 单测 + 集成测试（CPU+GPU，ctest）。输出重定向到 `/tmp/draw_check.log`。
- `make check-e2e` — e2e（`DRAW_E2E=1`，`ctest -L e2e`）。
- `make fixtures` — 从真实权重重新生成全部数值 fixture（`tools/align/dump_*.py`）。
- `make align` — 逐层对拍 `draw dump` 与 python 参照。

**长命令纪律**：`make check` / 长跑测试输出一律 `> /tmp/x.log 2>&1` 再查文件，禁止接管道
（`| head` 会让 make 死于 SIGPIPE，真实退出码丢失）。

## Vendored 单头库（无网络构建依赖）

| 库 | 版本 | 上游 | sha256（前 16） |
|---|---|---|---|
| cpp-httplib | 0.59.0 | yhirose/cpp-httplib (MIT) | 取自 speech.cpp vendor |
| nlohmann/json | v3.11.3 | nlohmann/json (MIT) | 9bea4c8066ef4a1c |
| doctest | 2.4.11 | doctest/doctest (MIT) | 44faa038e9c3f972 |
| stb_image_write | master | nothings/stb (MIT/PD) | 5d89edc8bffd848f |
| stb_image | v2.28 | nothings/stb (MIT/PD) | 38e08c1c5ab8869a |

## 关键决策

### int8 convrot（D2）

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

### WT 预转置（与 Python 的唯一有意偏离）

Python 每次前向做 `weight.T.contiguous()`（quantization.py:1052）。C++ 在**加载时**每层转置一次：
`wT = w_int8.t().contiguous()`（CPU 上从 mmap 视图生成）→ `.to(cuda)`；GPU 上只留 `wT [K,N]`。
理由：192 层 × 6.8GB 级转置流量/任务 ≈ 白烧 1.5-2s。`QuantLinear::forward` 因此直接接收 `bT`。
DEQUANT 降级模式不用 `wT`，保留 mmap CPU 视图逐层反量化。

### TE 用 fp32 全精度（不是 int8 GEMM）

`sd1_clip.py:109-117` 给 TE 的 ops 带 `full_precision_mm=True` → QuantizedTensor 在
`cast_bias_weight` 时反量化（`W = rotate(W_int.float() * scale)`），与 fp32 输入做普通 `at::linear`。
embedding 走 gather → `·scale` → 每行 un-rotate → fp32。与 ComfyUI 同构，不是降级。

### 组件分相显存（D4）

不移植 vbar 页级 gather（`comfy_aimdo` 是闭源 .so），移植其**语义**：峰值 = 单组件。
`ComponentStore::enter(Stage)` 释放前序组件 GPU tensor + `empty_cache()`，再把当前组件从 mmap 拷上 GPU。
TE 相逐层流式（int8 权重 CPU→GPU→fp32 反量化→算→释放，峰值 <3GB）；DiT 相 int8 6.9GB 常驻；VAE 相 ~3GB。

### libtorch

2.14.0+cu126 shared，与 venv214 的 torch 同版同 kernel。
- Linux：`https://download.pytorch.org/libtorch/cu126/libtorch-shared-with-deps-2.14.0%2Bcu126.zip`（2,437,789,760 B）
  —— ≥2.10 的 Linux shared 包**没有** `cxx11-abi-` 前缀（旧名 404）。
- Windows：`https://download.pytorch.org/libtorch/cu126/libtorch-win-shared-with-deps-2.14.0%2Bcu126.zip`（5,158,591,794 B）
  —— 命名是 `libtorch-win-shared-with-deps-*`，`…%2Bcu126-win.zip` 写法 404。

预编译含 sm_50..sm_90，sm_89 由 sm_80/86 cubin 二进制兼容覆盖。**不要设 TORCH_CUDA_ARCH_LIST**（不编 CUDA 源码）。

### ATen 里两个易错 op 名

- `at::_upsample_nearest_exact2d`（**带下划线前缀**，无 `at::upsample_nearest_exact2d`），第三参
  `std::optional<at::ArrayRef<double>>` 传空。**计划写的 `at::_upsample_nearest_exact2d(x, {H*2,W*2}, {})`
  编译不过**：`IntArrayRef` 与 `SymIntArrayRef` 两个重载都吃 braced list → 歧义。必须显式
  `at::OptionalIntArrayRef out{at::IntArrayRef(v.data(), v.size())}` + `std::optional<at::ArrayRef<double>>`。
- `at::gelu(x, "tanh")`（签名 `gelu(const Tensor&, c10::string_view approximate="none")`）。
- **`at::l2_normalize` 不存在** → VAE `RMS_norm` 用 `div(x, clamp_min(norm(x,2,1,true), 1e-12)) * sqrt(dim) * gamma`。
- SDPA GQA：`enable_gqa=true` 要求 **kv 头数整除 query 头数**（32 q / 8 kv），反过来直接 throw。
- **`at::embedding` 的参数顺序与 Python 相反**：C++ 是 `embedding(weight, indices)`，
  Python 是 `F.embedding(indices, weight)`。照抄 Python 的调用会得到
  "Expected tensor for argument #1 'indices' ... but got CPUCharType"。
- `c10::numeric_limits` 不在 libtorch 公开头里 → `torch.finfo(dtype).tiny` 手写：
  bf16 与 fp32 同指数宽度（FLT_MIN），fp16 是 `0x1p-14`。

### C++ 标准：C++20（计划写的是 C++17）

libtorch 2.14.0 的头文件在 C++17 下 `#error C++20 or later compatible compiler is required`
（`torch/all.h:5`、`ATen/ATen.h:5`），且用了 `std::strong_ordering` / `string_view::starts_with` / `requires`。
计划 D7 的 "C++17" 对本版本 libtorch 不成立 → 实测改 C++20（g++ 11.4 支持）。

### License

AGPL-3.0。参考代码 ComfyUI（GPL-3.0）与 Draw Things（GPL-3.0）可合法并入 AGPL 工程；
每个移植文件头部保留来源路径 + 许可注释。speech.cpp 是 MIT，同样兼容。
本项目以 HTTP 服务形态分发，AGPL §13 远程网络交互条款适用且已接受。

### 交叉对拍（D5）

Qwen-Image-2.1 前向有两份独立参照：ComfyUI（Python/ATen）与 Draw Things（Swift/NNC，
`~/repos/draw-things-community`）。本机无 Swift 工具链 → **不执行其代码，只转写其断言与计算图**
（`tests/test_dit_mask.cpp`）。两侧断言必须同时通过；结论冲突时先判参照间是否互斥，再回 ComfyUI 源码定案。

### Tokenizer = transformers 慢速 Qwen2Tokenizer 的语义

ComfyUI 用 `transformers.Qwen2Tokenizer`（慢速 Python 版），不是 `Qwen2TokenizerFast`。差别实测到：

- `prepare_for_tokenization` 做 `unicodedata.normalize("NFC", …)` → Python 3.10 = **Unicode 13.0 表**
  （speech.cpp 的 `UnicodeVersion::V13`），不是 tokenizers 库的 V9 表。
- added tokens（26 个，151643-151668）先按**最长字面量**切分，全部 `lstrip/rstrip/single_word=false`，
  所以不需要空白吞并逻辑；`<think>`/`</think>` 也是 added token，会被整词命中。
- `vocab.json` 只有 151643 条、**不含特殊 token**；`tokenizer_config.json` 的 `unk_token` 是 `null`
  → transformers 回落到类默认 `<|endoftext|>`，而它不在 encoder 里 → unk 路径实际不可达
  （256 个字节级符号全在 vocab 里），C++ 侧遇到不可表示的 piece 直接 throw。
- **`escape_important`/`unescape_important` 不是恒等变换**（sd1_clip.py:368-376）：
  `\)` → NUL+0x01 → **`)`**（反斜杠被吃掉）。所以 prompt 里的 `\(` / `\)` 进 tokenizer 前少一个
  反斜杠，跳过这步 id 就不一样（fixture `backslash_paren` 抓到过）。

## 测试

**doctest 必须在 torch 之后 include。** c10 的 `logging_is_not_google_glog.h:109` 把 `CHECK(cond)`
定义成会 abort 的 `FATAL_IF`，会覆盖 doctest 的 `CHECK` —— 失败时只打一行 glog 格式然后 SIGABRT，
断言差异全丢。约定：测试文件先 include `test_util.h`（它 include torch 后 `#undef CHECK`），
最后才 `#include <doctest/doctest.h>`。

doctest 也无法 stringify `at::ScalarType`（enum 的 `operator<<` 让 binary stringify 歧义 →
编译错误），dtype 比较走 `drawtest::dtype_str()`。

## 代码风格

- **注释只写"为什么"，不写"是什么"**：函数名和代码已经说了是什么。注释应补充代码看不出的信息
  （设计原因、边界解释、非显而易见的约束、上游源码行号引用）。
  - 反例：`// isStreamError returns true for …`、`// D4: Sub-agents bypass retry`、`// Fix: …`
  - 正例：`// pos advances by max(h,w), not h*w: image ids are laid out on a spatial grid (model.py:288)`
- 移植文件头注释：上游路径 + 行号范围 + 许可。
- 测试断言必须能抓 bug：禁止 `_ = err`、只查 `err != nil`、能用 `==` 时用 `Contains`、只查 `len > 0`。

## 验收口径

- 纯文生图（`tests/fixtures/workflow_txt2img.json`，**不带参考图**）同 seed 出图 vs ComfyUI：SSIM ≥0.95。
- 分层容差：tokenizer 逐 id、TE context ≤1e-3、DiT 单步 ≤5e-2、VAE PSNR ≥40dB、sigmas/noise 逐位。
- 速度 ≤2.2s/it（ComfyUI eager 基线 ~2s/it，带参考图工作流 69-75s 是保守上界）。

## img2img（第五轮实测笔记，2026-12-26）

### 视觉塔（qwen35.py + qwen_vl.py 移植的坑）
- **image_grid_thw 是 (n_images, 3)**，行 = (t, h, w)；不是 (1, gh, gw)。下游全部走
  `grid[0][1]` 取 gh。vision_meta.json 的 "grid" 存的是值列表 [1,64,64]。
- **interpolated pos_embed 走 bf16**（qwen35.py:652 用模块权重自身 dtype 造 weight_tensor），
  lookup 与四角求和都在 bf16，最后加进 fp32 hidden 才提升——全 fp32 会差 0.087。
- **rot_pos_emb 的坐标展开必须逐维对齐 python**：row_idx 是 (mh,1,ms,1)、col_idx 是
  (1,mw,1,ms)——expand 从左侧补维，C++ 里写成 3 维 (mh,ms,1) 会静默错位（嵌段/行内互换）。
- **freq_table[pos_ids] 是索引**，得到 (tokens, 2, 18)；C++ 的 stack 必须用 dim=1，
  用 dim=-1 会变成 (tokens,18,2) 行内交错，rope 全错（误差量级 ~60）。
- **SDPA 输出 (B, heads, T, D) 要先 transpose(1,2) 再 reshape**——直接 reshape (T, hid)
  会把 token 打乱，merged rel err 3.5 这种量级基本都是这个病。
- 主 merger 的 LayerNorm 在 2x2 reshape **之前**（over 1152）；deepstack merger 在 reshape
  **之后**（over 4608, postshuffle）。两者不一样。

### TE 图像路径（qwen_vl.py:91-114 / qwen3vl.py / qwen_image21.py）
- **deepstack 注入在 LLM 第 0/1/2 层之后**（llama.py:1006-1008 `i < len(deepstack_embeds)`），
  不是视觉塔的 8/16/24——那三个数字只选哪些视觉块产出特征。
- **vision span 的大小是 merged 数（1024）**，不是 patch 数（4096）。
  qwen_vl 的 `end = e["size"] + start`，size 来自 embeds_info。
- **<|image_pad|> 的 embedding 行不进序列**：python 的 tokens_temp 不含 dict 项，
  splice 是 cat([:ind], merged, [ind+1:])。保留 pad 行会多一行（1097 vs 1096）。
- 交错 MRoPE（llama.py:532-541）：T 铺满 64 维，H 覆盖 1::3、W 覆盖 2::3（前 60），
  60..63 保持 T。测试的期望值必须含 inv_freq[d] = theta^(-d/64)，只有 dim 0 是纯位置。
- 图像模板：`<image1><|vision_start|><|image_pad|><|vision_end|>`（无空格），pad 的
  raw index == 展开后的 span start；slot = start - 14（prefix）= 8。
- position_ids 构造可逐位对拍（fixture diff = 0）；context rel ≤ 1e-3。

### VAE 编码器（vae2_2.py Encoder3d）
- **编码链是位级可对齐的（第八轮实验，任务 #1347）**：python 参照位级可复现——三次独立实测
  全部差 0.0（fixture vs fullref ref_latent、新鲜 python 编码 vs fixture、采样器
  run-to-run；ComfyUI 默认不开 cudnn.benchmark，model_management.py:563-565，kernel 选择
  是稳定启发式）。逐 stage 对拍（tools/align/dump_vae_encode_stages.py）证明 input →
  conv1 → 5 组 down → middle.0 全部位级相同；第一个分岔点是 **middle.1（AttentionBlock）
  里的 SDPA**：C++ 把 transpose 后的 q/k/v view 直接喂 SDPA，而 ComfyUI 的
  pytorch_attention（model.py:306-310）强制 `.contiguous()`。head_dim=768 让
  flash/cudnn/efficient 全部不可用，两边都落到 math kernel——math 的归约顺序跟着输入
  stride 走，view 与 contiguous 位不同（attention 输出 0.04% 位差），proj conv 和下游
  每一级把它放大成 mu 的 ~0.4% rel。修复 = head lambda 加 `.contiguous()`（enc_attention
  与解码侧 attention 同改）；修后 **ref_latent 与 fixture 位级相同（rel err 0）**，测试
  闸门从 rel ≤ 1e-2 收紧到逐位相等。早前 "bf16 卷积链归约顺序 ~0.4%" 的解释已证伪：
  卷积链本身每一位都对得上。
- **输入 memory format 不是分岔源**：ComfyUI 的 encode 输入是 movedim(-1,1) 的
  channels_last 视图，但 python 对 input.contiguous() 重跑（--contig）逐 stage 位级相同
  ——conv3d/conv2d 的 kernel 选择对该布局不敏感。修 attention 时不需要模仿 CL 布局。
- 编码器跑 5D（AvgDown3D 需要时间轴做零填充）；权重要保持 5D（load_conv drop_t=false），
  4D 权重喂 conv3d 会报 padding 维度错误。
- encoder.conv1 in_channels=4：RGB 输入由 sd.py pad_channel_value=1.0 补不透明 alpha
  （在 process_input 的 *2-1 之前）。
- Down 组结构：组 0-3 有 Resample（pad(0,1,0,1)+conv stride2），组 4 无；
  downsample3d 的 time_conv 在 feat_cache=None 时整段跳过，downsample2d/3d 数学等价。
- ref_latents 进 DiT 前**必须 process_latent_in**（model_base.py:2633-2637）；
  空目标 latent 跳 process_in 的规则只管 target。
- 解码侧残留 56.7dB 未动（第八轮实测：attention 修复后 PSNR 56.72 不变）——解码的
  分岔在 middle.0 **之前**且与 attention 无关（该 stage 修前就差 0.65% rel），是另一条
  独立线索，不影响 img2img 主路径。

### e2e 数字（4060Ti）
- img2img（grey1024, seed42, 25 步）：**attention 修复后** SSIM 0.999963 / PSNR 43.8 dB
  （修复前 0.9993 / 33.9 dB），4.09 s/it；ComfyUI 同工作流 7.06 s/it（176.4s/25，
  prefix cache 关闭的 dump 路径）。txt2img 同批实测 SSIM 0.999967 / PSNR 41.5 dB——两条
  路径落在同一地板上，残余 4e-5 是 DiT/TE 链的公共噪声，不再有 VAE 编码项。
- txt2img：1.76 s/it（QKV 打包 + CUTLASS 之后），比 1.99 基线 -11.6%。
- **CUDA Graph 放弃**：44.3s/50 次 forward ≈ 884ms/forward，纯大 GEMM 计算；
  ~500 kernel × 5µs ≈ 2.5ms/forward ≈ 0.3%——到不了 10% 门槛，带数据放弃。
- 非 1024 参考图需要 lanczos：pipeline 里显式报错拒绝，未实现。

### 逐位隔离（第九轮实验，任务 #1352，2026-12-26）
继 #1347 的 VAE 之后，本轮把 TE / vision tower / DiT 也推到位级。方法同 #1347：
逐 stage 找第一个分岔 op → bitwise 对比输入 → 归类。**全部四处 SDPA 调用形式差已消除**：

- **TE embedding 的 bf16 颗粒**（te.cpp）：ComfyUI 的 embedding 模块保持 checkpoint 的
  bf16 dtype（ops.py:771：weight 为 bf16 时禁用 fp32 out_dtype），文本行的 embedding 是
  **bf16 算术的结果**（先 bf16 后升 fp32）；C++ 之前全程 fp32。修复 = dequant_embedding
  后 `.to(kBFloat16).to(kFloat)`。TE 上下文从此逐位（test_te / test_te_img2img = 0.0，
  fixture 需用当前 python 重新生成——dump_te 的旧 fixture 与当前 python 差 9e-3）。
- **vision 两个 merger 的 gelu 是 erf**（vision.cpp）：qwen35.py 的
  Qwen35VisionPatchMerger / Qwen3VLDeepstackMerger 都用 F.gelu 默认（erf），只有
  block MLP 显式传 approximate="tanh"。C++ 之前两处都写成了 tanh（deepstack 误差
  1.5e-3、随深度放大）。
- **vision 的 inv_freq 在 CPU 上计算**（vision.cpp）：qwen35.py:486-492 的 arange 无
  device，模块初始化在 CPU 上跑 pow——CUDA pow 内核在最后一位 ulp 上不同（5.96e-8），
  经 freq 表放大成 rope 矩阵 3.8e-6、逐 block 放大到 merged 1.2e-4。修复 = CPU 计算
  后 `.to(device)`。此后 tower 全逐位（merged/deepstack = 0.0）。
- **DiT 的 SDPA 按 comfy.ops 的后端顺序**（dit.cpp）：ATen 默认优先级是
  {flash, efficient, math, cudnn}，comfy.ops 用 sdpa_kernel([flash, cudnn, efficient,
  math], set_priority=True)——带 bool mask 的段（flash 拒收 mask）两边会落到不同内核
  （python=cudnn，C++=efficient，段级差 2e-3，32 块放大）。同时 comfy.ops 对
  nelement < 128K 的调用完全绕过优先级包装（ops.py:74，走全局默认序）——img2img 的
  短文本段（8/24 行）必须走这个分支。SdpPriority 按段构造，析构恢复默认序。

**结果**：txt2img **46.76 dB / SSIM 0.9999962**（原 41.5 / 0.999967）；DiT side-8 单步
、txt2img 实形状单步（M=4148）、img2img 实形状单步（M=8250, raw-ref 探针喂入）全部
**逐位 = 0**。1.76 s/it 未回退。

**img2img 残余（第十轮已解，33.65 → 52.95 dB / SSIM 1.0000）**：e2e img2img 的 DiT 首步输入
（x/t/ctx/process_in 后的 ref）已全部逐位对齐 fixture。第十轮（任务 #1352 收尾）先证伪了
"triton rms_rope autotune" 假说，再定位到两个真 bug：

- **假说证伪（数据链）**：DiT 路径的 rms_rope 根本不走 triton。`ck.rms_rope` 是
  `torch.ops.comfy_kitchen.rms_rope` → registry 分派：cuda 后端在 cu126 被
  comfy/quant_ops.py:26 关闭（"native CUDA op 需要 cu130"只影响后端注册，不影响其它）、
  triton 后端默认 opt-in 未开 → **eager 实现**（F.rms_norm + apply_rope1，即 C++ 复刻的链）
  在服务所有调用（探针实测 backend = comfy_kitchen.backends.eager.rope）。安装包里确有
  native 融合核（backends/cuda/_C.*.so，源码在 GitHub comfy-kitchen 仓库
  ops/rms_rope.cu，`--use_fast_math` 构建），但本机不被选中；triton/rms_rope.py 无
  autotune。三者逐行探针均 **M 无关**（4148 行嵌入 8250 张量逐位相等）。"triton 与
  eager 差 8.34" 是上轮合成实验的布局错位 artifact（真实差 ≤1 bf16 ulp、~0.25% 行）。
- **真 bug 1（pipeline.cpp）**：C++ VAE encode 返回 bf16 mu，process_in 的 mean/std 表
  按 `latent.scalar_type()` 跟着转 bf16 → 减/除每步 bf16 舍入，处理后的 ref 每元素差
  1 ulp（262144 中 112918 个）。comfy 的 mu 在 sd.py:1418 被 `.to(vae_output_dtype())`
  升到 fp32 才进 process_latent_in。修复 = encode 后 `.to(at::kFloat)`。
- **真 bug 2（sampler.cpp）**：to_d 的除数。python 是 append_dims(sigma) 广播 CUDA 张量
  （逐元素真除法）；C++ 传 double 标量会走 ATen 的 div-by-CPU-scalar 折叠成
  "先取倒数再乘"，从 step 4 起差 1 fp32 ulp（step 1 的 sigma=1.0 掩盖了它——1/x 精确）。
  修复 = 除数物化为 (1,1,1,1) CUDA 张量。
- **image_slots 教训（本轮探针踩过）**：重建 conditioning 必须带上 `image_slots`
  （TE 的 encode_token_weights 写进 extra dict，qwen_image21.py:76）。丢了它
  build_sequence 的分段布局从 [text0(8), ref(4096), text1(50), target(4096)] 变成
  [text(58), ref, target]——前 8 行逐位相同、其余全错，完美伪装成"逐行数值噪声"。
  上轮"ref/text2/target 行差 0.125-6.8、text 行逐位"的段级 probe 现象即此。
- **新锚点**：tools/align/dump_dit_ref.py 从真采样器首步抓 M=8250 逐阶段张量
  （hidden/pe/rms in-out/block0），python 侧跨进程逐位稳定（两次独立运行全部相等；
  prefix K/V cache 在 dump 路径关闭，prefix_cache_enabled=False）。test_dit 新增
  "img2img 实形状单步逐位"用例（含 rms_rope 算子级逐位钉死）；test_ref_pipeline 新增
  **采样器最终 latent 逐位门**——注意 python fixture 的 latent_raw 是
  process_out + 再归一化的往返值（dump_sample.py:173），C++ 侧要做同样的往返再比，
  直接比 sampler 裸 x 会差 7e-7（往返的两次舍入）。
- **结果**：img2img e2e 52.95 dB / SSIM 1.0000（原 33.65 / 0.9993），**采样器 50 个
  forward 与 python 逐位相等**（fwd 级逐比对账，DRAW_DUMP_STEPS 环境变量可复现），
  最终 latent 往返逐位相等；txt2img 46.76 未动，1.77 s/it 未回退（+0.01 属噪声；
  修复本身只是一次 fp32 升格和一个除数物化）。
- **耦合声明**：本机逐位一致锚定 libtorch 2.14.0+cu126（C++ 与 venv214 同版同核）+
  此 venv + 此 GPU 上的 eager rms_rope / ATen SDPA / cuBLAS 内核选择。换卡、换
  torch/libtorch 版本、ComfyUI 更新（comfy_kitchen 版本变化可能启用 native/triton 路径）
  都会破坏逐位性，需重跑 dump + 锚点测试重验。
**教训**：(1) 对拍用的 python 捕获脚本必须走与被测管线完全相同的输入处理
（reference_latents 只能喂 raw vae.encode mu，让 comfy 自己 process_latent_in——
手写 process_in 会被 extra_conds 二次处理）；(2) llama 系 block 会把输出原地写进
输入缓冲（qwen35.py:428 `torch.add(x, h, out=output)`），hook 捕获"层输入"时
forward 返回后再读 x 拿到的是输出——捕获必须用 `.clone()` 在调用前拷贝或换
register_forward_pre_hook 之外的时机；(3) 比较 dtype 必须显式对齐（fp32-vs-bf16 的
torch.equal 恒 False，`.to(bf16)` 单向 cast 会制造假差异）。

### VAE 解码 + PNG 逐字节（第十一轮实验，2026-12-26）

采样 50 forward 已逐位（第十轮），本轮把最后两段推到逐字节，PNG md5 与 ComfyUI 相同。

- **decode 的第一个分岔不在 conv 形式，在 strip_apply**（vae2_2.py:121-143）。
  feat_cache=None 的单图 decode 里每个 ResidualBlock（`strip_apply(…, halo=2)`）、
  upsample 的 Resample（`scale=2, halo=1`）、DupUp shortcut（`scale=2, halo=0,
  out=x_main` 就地 add）都在 `ceil(numel*scale²/2^24)`>1 时按行分条跑 conv——
  64x64 latent（1024² 图）从 group 0 的 resample（n=2）开始一路分条到 1024²，
  conv 看到的是带 halo 的小窗口，cudnn 算法与整图不同。C++ 照抄分条循环后逐位。
  旧 4D conv2d 链在 16x16 random fixture 上 conv1 曾位级相等（该形状 4D/5D 选了
  同一 kernel），掩盖了真线索——"第一个分岔在 middle.0 之前"其实是 strip 从
  middle 之后才生效。正确形态：backbone 保持 5D（t=1，causal_zero 快路径
  ops.py:613-622 只留空间 padding 的 F.conv3d），AttentionBlock/Resample 用 4D
  conv2d（python 同构），分条窗口逐条对齐。
- **head RMS_norm 的 4D gamma 喂 5D 张量会静默广播爆内存**：gamma (1,C,1,1) 右对齐
  成 (1,1,C,1,1)，结果变成 (1,C,C,H,W)——decode OOM 40.5GiB 的真相不是 cudnn 算法
  而是 torch 的广播不报错。必须 reshape (1,C,1,1,1)。
- **验证工具**：tools/align/dump_vae_decode_stages.py 从冻结的采样终 latent
  （fullref_latent.safetensors "latent"）逐模块采集 decode 链（in:/out 共 1785 firing，
  重复 firing 加 #k 后缀，53GB）；C++ 侧 VAE::decode(z, sink) 在同样的模块边界埋点，
  `DRAW_VAE_STAGE_REF=<py.safetensors> ctest -R test_vae` 流式对拍（mmap 逐 key，
  DRAW_VAE_TRACE 打点定位 OOM）。修后 1783 个 C++ firing 全部位级相等（"out"/"final"
  是 python 包装层自己的采集，C++ 的返回值即 out）。
- **PNG 逐字节 = PIL 复刻，不是 stb**：SaveImage（nodes.py:1698-1699）是
  `(255*v).round().clip(0,255).astype(uint8)` 的 **RGBA 四通道直接存**（不做 alpha
  合成——旧 encode_png 的 rgb*a+(1-a) 是臆造，已删）；压缩侧完全复刻
  PngImagePlugin/ZipEncode.c：zlib level 6 / Z_FILTERED / windowBits 15 / memLevel 9，
  每行 deflate(Z_NO_FLUSH)，自适应 filter 顺序 None→Up→Sub→Paeth、严格 `<`、
  Average 仅 optimize=True（SaveImage 不开），IDAT 64KiB 分块。本机逐字节一致
  依赖 python 与系统同版 zlib（都是 1.2.11）。round 两侧都是 half-to-even
  （numpy/torch.round 一致；不能用 std::lround——half away from zero）。
- **crc32(NULL, 0) 是重置不是续算**：IEND 空 body 的 chunk CRC 必须跳过第二次
  crc32 调用，否则末 4 字节为 0——PNG 只有最后 4 字节不同的坑。
- **结果**：test_vae 5/5——decode 输出逐位（rel err = 0）；draw 出的 PNG 与
  baseline.png（txt2img）和 baseline_ref.png（img2img）**逐字节相同**（md5
  16e195ec… / e6efcfa6…）。e2e 两条（test_pipeline / test_ref_pipeline）新增 PNG
  逐字节闸门：PSNR 100.00 / SSIM 1.0000（compare.py 对 0 误差的封顶值）。旧
  dump_vae.py 的 0.15-rel stage fixture 被 vae_decode.safetensors 位级 fixture 取代；
  dump_vae_decode_stages.py 进 make fixtures。
- **decode 性能**：txt2img vae 相 1235 ms、img2img 1101 ms（python 自身 1166-1185 ms，
  旧 C++ ~1.2 s）——分条没有构成回退；采样 1.78 s/it 未动（img2img 4.13 s/it）。
- **耦合声明**：decode 逐位锚定 libtorch 2.14.0+cu126 + zlib 1.2.11 + 此 GPU 的
  cudnn kernel 选择；换卡/换版本需重跑 dump 重验。

### 融合核微基准（第十二轮实验，2026-12-26）

回答"rms_rope/adaln/swiglu 这类小融合核与 ComfyUI 的 native/triton 是否同级"——从推断变
实测。工具（已入库，长输出重定向；第十三轮起在 `tools/bench/`，align 只留对拍语义）：
`tools/bench/bench_kernels.py`（venv214 in-process，跑 eager/triton/native 三方，可
`--ours-json` 合并 ours 行并打印每样本占比）+ `tools/bench/bench_ops.cpp`（CMake target
`bench_ops`，直调我们的核）。两边同款方法：CUDA event 每调用一对、逐次同步、warmup 10 ×
50 取中位。形状取真实 fixture（dit_ref_step）：rms_rope q/k `(1,M,32,128)` bf16 + pe
`(1,M,1,64,2,2)` fp32；adaln `(1,M,4096)` bf16；swiglu 链 `(M,24576)→(M,12288)`；
M=4148（txt2img）/8250（img2img）。数值不比对，同一张量喂所有实现。

**可达性**：全新进程里三个后端全部注册可用——native `_C.so` 在 cu126 **加载成功**
（`_EXT_AVAILABLE=True`，`rms_rope`/`adaln`/`quantize_int8_rowwise_convrot64` 可经
`registry.get_implementation(func, backend="cuda")` 直调）；triton 3.8.0 注册未禁。
ComfyUI 的禁用只是运行时策略（quant_ops.py: cu126<cu130 禁 cuda；triton 靠
`--enable-triton-backend` opt-in），bench 进程不 import comfy 就不受限。十轮笔记的
"cuda 后端被 cu126 关闭"应精确为：关的是 registry 策略，扩展本体在 cu126 完全可跑。
swiglu 在 comfy 不是独立 op：它折进 int8_linear 的 ConvRot 量化链
（`input_act="swiglu"`），所以比的是**激活+Hadamard 旋转+逐行量化**这一段（GEMM 两侧
同为 cuBLAS 系，二轮已比过）。

中位数 µs（M=8250，M=4148 在括号）：

| op | eager 现役(dispatch) | eager(direct) | triton | native | ours |
|---|---|---|---|---|---|
| rms_rope | 9924 (5050) | 9873 (4969) | 1478 (788) | **1178 (630)** | 2291 (1189) |
| adaln 全行 | 1652 (874) | 1600 (823) | 635 (365) | **610 (350)** | 1072 (539) |
| adaln prefix 行 | 824 (115) | 824 (115) | 366 (140) | **345 (118)** | 541 (**55**) |
| swiglu 量化链 | 13945 (7034) | 同左 | 6742 (3405) | **1956 (1020)** | 5105 (2589) |

每 25 步样本（50 forward × 32 blocks；rms_rope/swiglu 各 1600 次，adaln 全行 3250 +
prefix 3200 次）：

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

**可行动项（位级锚不动的前提下，按可行性排序）**：
1. **rms_rope 最可行**：把 rms_norm 内联进 draw_rope_pairs（直接读 q/k，核内复制 ATen
   rms_norm 的块归约顺序）。归约宽仅 128（单 head 内），且十轮已证 comfy native 做到了
   与 eager 逐位相等——可行性有先例。省 2 遍全量访存。bitwise 闸门现成（test_dit 的
   rms_rope 算子级逐位钉死）。动手前须读 ATen RmsNormKernel 源码逐行复制（T-1..T-4）。
2. **swiglu 差距最大但位级风险最高**：单核化必须复制 cuBLAS bf16 bmm 的 K=256 归约顺序
   （test_quant 钉死），或放弃锚让旋转换序——放弃锚是用户决策，不单方面动。
3. **adaln 缓**：LN 归约宽 4096，复制 ATen 行归约成本高，收益 ~1-2%。
4. 兑现后的理论上限：追平 native = 每样本省 ~8.6% DiT 时长（txt2img ~1.5s/25 步，
   1.76→~1.61 s/it）。

**耦合声明**：数字锚定 4060 Ti + torch/libtorch 2.14.0+cu126 + 此 venv214；native 行是
直调 `_C.so`（sm89 实跑），不代表 comfy 官方支持配置（他们要求 cu130）。换卡/换 torch
版本需重跑两个 bench。

**第十三轮（bench 归位，2026-12-26）**：int8 GEMM 已纳入 bench——K=4096 三类投影
（to_q 4096 / 打包 qkv 12288 / gate_up 24576）× M=4148/8250 三方对比：eager `_int_mm`
链折算 19-24 TOPS、native `_C.so` int8_linear 119-131、ours cuBLASLt 纯 GEMM 161-164
（全链含量化比 native 快 7-10%，小 N 慢 27%）。两个工具移到 `tools/bench/`，`make bench`
一键出统一表；当前基线存 `docs/bench.md`（性能优化合并后由 agent 覆盖为最新表）。
性能提交的 body 惯例：`perf(...)` 提交 ≤5 行内带关键 before/after 数字（如二轮
"6.68 -> 2.31 s/it"），历史演变查 git log。
