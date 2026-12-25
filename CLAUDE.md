# draw.cpp

C++ 图像生成引擎：libtorch/ATen 复刻 ComfyUI 的 Qwen-Image-2.1 推理管线。
CLI（`draw`）+ HTTP 服务（`draw-server`）。AGPL-3.0。Linux + NVIDIA CUDA（Windows 源码级可移植）。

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
- `make dist` — 单目录分发 tar。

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
