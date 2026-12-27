# draw.cpp

C++ 图像生成引擎：用 libtorch/ATen 逐行复刻 ComfyUI 对 **Qwen-Image-2.1** 的完整推理管线（文生图 + 参考图编辑）。单一二进制，零 Python 运行时，AGPL-3.0。

**特性**

- 文生图（txt2img）与参考图编辑（img2img，`--ref-image`），1024×1024，euler + simple scheduler，25 步
- 与 ComfyUI 同 seed 同参数出图**逐字节相同**（PNG md5 一致——对 ComfyUI 的独特成就）：txt2img `cb513759…` / img2img `4d6b3504…`（锚 = 新栈 ComfyUI 42fcf290 in-process 产出，连跑逐位确定）
- Qwen3-VL-8B 文本编码器（int8 convrot 权重，逐层上 GPU 反量化 fp32）+ 视觉塔（参考图条件）
- QwenImage21 DiT：int8 convrot GEMM（Hadamard 旋转 + 逐行量化 + `_int_mm`/cuBLASLt/CUTLASS 融合 epilogue），QKV 打包单 GEMM
- Wan 2.2 VAE 解码 + 编码（bf16）
- 组件分相显存驻留：TE → DiT → VAE 依次换入换出，峰值 ≈ 单组件（16GB 卡实测 ~9GB 峰值）
- HTTP 服务（`draw serve`，OpenAI 风格错误对象，显存水位 `/health`）与 CLI 同一管线

**为什么**

ComfyUI 的内核质量足够好，但没有 Python 就跑不起来。draw.cpp 直接 mmap ComfyUI 的三个 safetensors 权重文件（不转换、不复制），把它在该模型上的前向数学移植成 C++/ATen——同一份权重、同一套算子语义、可逐张量对拍的数字，换来单目录零依赖分发：拷一个目录就能跑，不装 Python、不装 pip、不装 ComfyUI。

## 安装

1. libtorch 2.14.0+cu126（共享库版，~3GB 含 CUDA 运行时）：

   ```bash
   tools/fetch-libtorch.sh        # 下载解压到 third_party/libtorch/
   cmake -B build -DCMAKE_BUILD_TYPE=Release
   cmake --build build -j$(nproc) # 产物 build/draw
   ```

   Linux + NVIDIA CUDA（sm_61/sm_89）；Windows 源码级可移植（同一套 CMake，本仓库未在 Windows 上构建过）。

2. 权重三件套（默认从 `~/apps/ComfyUI` 读，`--models-dir` 可指定；分发目录内 `./models/` 存在则优先）：

   | 文件 | 路径（相对权重根） | 大小 |
   |---|---|---|
   | DiT | `diffusion_models/qwen_image_2.1_int8_convrot.safetensors` | 6.8 GB |
   | 文本编码器 | `text_encoders/qwen3vl_8b_int8_convrot.safetensors` | 8.8 GB |
   | VAE | `vae/qwen_image_2.1_vae_bf16.safetensors` | 645 MB |

   tokenizer 内置于 `share/draw/qwen25_tokenizer/`（分发形态），源码树直接读 ComfyUI 的 `comfy/text_encoders/qwen25_tokenizer/`。

## 用法

```bash
# 文生图（提示词缺省取自验收 workflow；seed 缺省随机，响应里回显）
./build/draw gen -p "a cat wearing sunglasses, photo" --seed 42 -o /tmp/cat.png

# 参考图编辑（参考图需已处于 32 倍数分辨率；1024x1024 为验收路径）
./build/draw gen --ref-image ref.png -p "same portrait, blue hair" -n "low quality" -o /tmp/edit.png

# 三文件探测 + 架构/显存预算
./build/draw info

# 中间张量导出（与 tools/align/dump_*.py 的 python 参照逐 key 对拍）
./build/draw dump {tokens,te,dit,vae,sample} --out-dir /tmp/dump

# HTTP 服务
./build/draw serve --port 8190
```

`gen` 通用参数：`--width/--height`（16 的倍数）、`--steps`、`--cfg`、`--seed`、`--models-dir`、`--device`。

## HTTP API

`POST /v1/images/generations`，JSON 请求/响应：

| 请求字段 | 类型 | 说明 |
|---|---|---|
| `prompt` | string | 必填 |
| `negative_prompt` | string | 缺省为验收负提示词 |
| `width` / `height` | int | 256-2048，16 的倍数 |
| `steps` | int | 1-100 |
| `cfg` | float | 1-20 |
| `seed` | int | 缺省每请求随机（响应回显实际 seed） |
| `images` | string[] | base64 PNG 参考图，取第一个；输出尺寸跟随参考图（ComfyUI 空 latent 从 resize 后参考图推导），显式 `width`/`height` 与之冲突或参考图不在 resize 目标尺寸时返回 400 |

响应：`{"seed", "png_base64", "timings":{...}}`。错误为 OpenAI 风格 `{"error":{"message",...}}`（400 参数 / 503 忙）。`GET /health` 报告进程与显存水位。

## 性能（RTX 4060 Ti 16GB，1024×1024 / 25 步 / cfg 2.5 / seed 42；2026-12-27 整机实测）

| 路径 | draw.cpp | ComfyUI（同机） | 说明 |
|---|---|---|---|
| txt2img | **1.50 s/it**（37.5 s 采样，~44 s 总） | ~2.0 s/it | 快于现役 patch 后 ComfyUI（1.78/1.70）；QKV 打包 + 四融合核（rms_rope/adaln/swiglu/K=4096 旋转量化，位级融合；小 op 表五项全低于 native） |
| img2img（grey1024 参考） | **2.07 s/it**（51.9 s 采样，~62 s 总） | 7.06 s/it（176.4s/25） | prefix-KV（1d61dcc3 语义：文本+参考前缀单独前向 + 跨步 K/V 缓存，每 conditioning 一槽）砍掉 49/50 次前缀重算；快于 patch 后 ComfyUI（2.48/2.41），与全 native（2.12/2.04）基本持平 |

两轮 PNG md5 与新栈锚一致（txt2img `cb513759…` / img2img `4d6b3504…`，确定性；锚 = ComfyUI 42fcf290 in-process 产出）；CUDA Graph 评估后放弃（第八轮）：单次 DiT 前向纯大 GEMM，kernel 启动开销 ~0.3%，到不了 10% 收益门槛。

数值对拍（vs ComfyUI 同权重同输入）：现行闸门全部逐位/逐字节（AGENTS.md「数值对齐铁律」）——tokenizer 逐 id、sigmas/noise 逐位、TE / DiT 单步 / sampler forward / VAE encode+decode / PNG 逐字节；`tools/align/dump_*.py` + `make align` 可复现全部中间张量比较。

## License

AGPL-3.0（仓库根 `LICENSE`）。ComfyUI（GPL-3.0）与 Draw Things（GPL-3.0）作为移植/研究蓝本，各移植文件头部保留上游路径与许可注释；speech.cpp（MIT）vendored 兼容。以 HTTP 服务形态分发，AGPL §13 适用。

开发/移植笔记（给 agent 与维护者）在 [AGENTS.md](AGENTS.md)；显存管理 v2（Draw Things 卸载策略研究）在 [docs/vram-v2.md](docs/vram-v2.md)。
