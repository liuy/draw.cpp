# 上游反向移植评估（ComfyUI 0.36.0 → 2026-12-26 master，643 commits）

**升级记录**：`3dd559d8` → `42fcf290`（v0.36.0 之后 643 commits，含 v0.37–v0.50 tag）。venv214 同步：
comfy-kitchen 0.2.35→0.2.45、comfy-aimdo 0.5.5→0.6.2、frontend 1.53.6→1.62.3、workflow-templates
0.11.66→0.11.145（其子包 media-assets-02/03/04 清华镜像缺货，从 pypi.org 手工补装三只 wheel）、
embedded-docs 0.5.12→0.5.21。**torch 2.14.0+cu126 / torchvision 0.29.0+cu126 保持不动**（上游已
不再 pin，requirements 里保留我们的 cu126 pin；torchaudio 上游已删除且运行时无 import，pin 一并去掉）。
requirements.txt 里其余浮 pin（tokenizers/Pillow/av 等）现装版本全部满足，pip 零动作。

## 位级回归结论（第十七轮实测）

同 seed/同参数 in-process 重跑 dump_sample（txt2img 25 步 + img2img 25 步 + 1 步 fixture），
与冻结 baseline 逐字节对比：

| 负载 | 冻结 md5 | 升级后 md5 | PSNR / SSIM | 速度 |
|---|---|---|---|---|
| txt2img baseline.png | 16e195ec… | cb513759… | 43.43 dB / 1.0000 | 6.29 vs 7.05(s/it, img2img 口径) 持平 |
| img2img baseline_ref.png | e6efcfa6… | 4d6b3504… | 41.47 dB / 1.0000 | 7.17 vs 7.05 s/it 持平 |

**归因（git bisect 三次独立复现 + 定点探针确认）**：首个数值变更 commit =
`1d61dcc3` "Compile Qwen Image 2.1 transformer blocks (#16430)"。它给 `_forward` 加了
`elif cache is not None:` 前缀拆分分支：只要 prefix cache 选中槽位（普通 patcher 下每次推理都选），
52 token 文本前缀改为**单独走一遍 block + 写 KV 缓存**（uncond 复用），不再与 target 拼全序列一次算。
数学语义等价，但 attention kernel 的分段形状变了 → bf16 舍入不同 → 1 步 out_bf16 相对误差 1.76e-02，
25 步累积到 43/41 dB。**这是优化（省一次前缀计算），不是 bug fix；新数值是"上游语义"。**

**draw.cpp 无需任何动作**：C++ 位级锚仍指向 0.36.0 语义，冻结 fixtures 全部原样有效（本机已在
老栈=3dd559d8+ck0.2.35 复现冻结位级输出）。`make check`/`check-e2e` 不受影响。

### 残留未解项：老栈 25 步重跑 59 dB 漂移（1 步位级相同）

升级当日用老栈（tree=3dd559d8 + ck 0.2.35 + aimdo 0.5.5/0.6.2、服务停、`--runs 2` 规范配方）
重跑 dump_sample 全量：step-1 捕获与冻结 s1 fixture **位级相同**，但 25 步 PNG = `00d0c7c4`，
与冻结 `16e195ec` 差 59.27 dB（file size 也不同）。已逐项排查并排除：ComfyUI tree（reflog 证实
9-20 起 HEAD 未动）、packages（ck/aimdo 双版本、transformers/numpy/PIL/torch 全部同版）、模型
文件 mtime（9-20）、脚本（dump_sample.py txt2img 路径 03:15 后语义未变，03:40/12:20 两次提交
分别只加 main 守卫与 --ref）、双 GPU（comfy 恒取 cuda:0）、cudnn autotune（默认关）、服务显存
（停服复测不变）。**根因未定位**；漂移幅度（59 dB）远小于 1d61dcc3 的语义变更（43/41 dB），
且 step-1 位级相同，疑点集中在 step≥2 的某处环境敏感舍入。draw.cpp C++ 侧今天仍逐字节复现
冻结基线（`draw dump sample` 输出 == 16e195ec），锚不受影响。

**fixtures 重建记录**：升级回归期间 baseline.png/full_latent.safetensors 被新栈输出覆盖，原
python 字节的 full_latent 无法再生成（见上）。已用 C++ 管线重建：`draw dump sample`（25 步
验收参数）的 latent_raw/latent + 冻结 s1_latent 的 context/capture 张量拼装——每个张量与原始
python 值逐位等价（C++==python 位级锚为既有验收结论，当日 `draw dump sample` PNG 复现
16e195ec 即为凭证）。test_vae/test_pipeline/check-e2e 全绿。

### 排查过程记录（供未来参考）

- 三次 git bisect（两次被 worktree git index/pycache 污染干扰，第三次 `git reset --hard` +
  `git clean -fd` + `PYTHONDONTWRITEBYTECODE=1` 干净环境）一致指向 1d61dcc3，与定点探针
  （prefix cache 命中时 block-0 收到 52-token pe）互相印证。
- `git checkout <commit> -- <path>` 会把文件 stage 进 index，后续 `checkout -- .` 恢复出的是
  index 版而非 HEAD 版，混代文件能造出"同 commit 两种输出"的假象——bisect 脚本必须硬重置。
- comfy-kitchen 曾被疑"非确定"：实为污染。老栈在 ck 0.2.35/0.2.45 下均位级稳定（s1 两连跑 0 diff）。
- 本机双 GPU（4060 Ti + P40）：comfy `get_torch_device` 恒取 cuda:0，P40 与本次升级无关。

## 三档清单（移植面 60 commits，逐个过 diff）

### 修正（bug fix）——draw.cpp 同病检查

| commit | 内容 | draw.cpp 判定 |
|---|---|---|
| 39cb5a8b | Qwen-VL 图像预处理 4 通道 (RGBA) 崩溃：patch grid 用 H/W 算、flatten 保留全通道 | **不同病（已查证）**：我们 `load_png_rgb` 用 `stbi_load(..., req_comp=3)`，stb 在解码层就转 RGB，通道数恒 3，ComfyUI 的崩溃形态在我们这不存在 |
| fb2315f1 | qwen21 int8/int4 KV cache 崩溃：block 退出时 `del attn_fn/prefix_k/prefix_v` | 不同病：我们无 KV cache 功能 |
| 3345662d | lora 训练下 `_gated_residual` 原地改写 + prefix cache 训练期禁用 | 不同病：训练期才触发，我们纯推理 |
| b6a958c6 | Wan2.2 VAE strip_apply 在 MPS 上补 synchronize | 不同病（macOS 专属）；**佐证我们 strip_apply 移植语义未变** |
| 8b0f1071 | module cast 半途失败时释放 VBAR pin | 不同病：VBAR 是 aimdo 加载器概念，我们自管内存 |
| 7ef1f42a | TextGenerate top-p 阈值 | 不同病：文本生成功能我们未移植 |
| ce1e922d / b3522383 | TextGenerate think 模板 / 清理 | 同上 N/A |

### 优化（性能/内存，语义不变）

| commit | 内容 | draw.cpp 判定 |
|---|---|---|
| **1d61dcc3** | **qwen21 prefix KV 缓存拆分计算（cfg 对共享文本前缀）** | **用户裁决点**：这是本次唯一改数值的 commit。跟随=取新语义（与升级后 ComfyUI 位级一致，prefix 计算省一半）；不跟随=维持 0.36.0 锚（现状，零动作）。性能收益有限（本机 7.05→7.17 s/it 持平） |
| 48b090cb | llama q/k/v 合并 GEMM（quant 权重回退逐个） | 不同病：我们 TE 权重是 int8 convrot，走不到合并路径 |
| a8c86af0 | samplers cond 权重/累加器懒分配 | 语义验证无数值差；我们 C++ 单 cond 路径无此问题 |
| 62c49c4d + 0752bcb2 | Linear 调用 API 收敛（net-zero 往返） | 无影响 |
| 2f7c6d47 / 8b0f1071 / 30764800 / 503d785f | KV cache/加载器内存布局 | 同病不成立（无 KV cache/动态加载） |
| 47e63a20 | fp16 激活 clamp 改原地 | fp16-only 分支，我们 bf16，N/A |
| 6a8dcf51 / 4d7b5945 / f7c66437 / 67f11ccb | llama 文本生成性能 | N/A（未移植生成） |
| latent_formats `_stats` 重构 | QwenImage21 process_in/out 广播形状重构 | 数值恒等（逐元素同式），无需动 |

### 新特性（新模型/新功能，与 qwen21 推理锚无关）

frontend 模板、CUDA graphs（--fast）、seamless tiling（torus attention）、union fun controlnet、
SDForcer、Muse-Glimmer/WeVisOne/Ideogram/Kandinsky/MingImage 等 20+ 新模型、视频输入（qwen_vl）、
TextGenerate v2、w4a8/w6a8/w3/w5 量化格式、comfy-kitchen 0.2.45 的 ascend/tilelang/flash 后端、
`int8_linear_modulated`、taesd 预览（taeqi2_1_decoder）。**均不建议移植**：离我们"qwen21 txt2img/
img2img 位级对齐"的目标面太远，且会拉入对应权重加载面。

## 反向移植动作（第二十三轮：prefix-KV 直接实现）

用户裁决（2026-12-27）：**跟随新栈语义，直接实现 prefix-KV，不做开关**；位级锚迁移到新栈
（语义拆解见下节）。本轮交付：DiT `PrefixKV` + 拆分前向、VAE conv2d 折叠、全部 fixture 重锚、
`dump_dit_prefix.py`（拆分路径 fixture）与 `probe_prefix_split.py`（分岔定位工具）。

## 1d61dcc3 语义拆解（第二十三轮实测，供 prefix-KV 实现与后续维护）

**缓存范围**：prefix = 整个非 target 序列（文本 + 全部参考图），不是只有共享模板前缀。
`prefix_len = hidden.shape[1] - H*W`（model.py:465）；txt2img 验收参数 = 52（pos）/26（neg）
token，img2img = 52+4096（ref）= 4148+ 文本。**每个 conditioning 一个槽**（`prefix_cache_key`
= 长度头 + 完整 context + ref latents，cond/uncond 各自一槽，互不复用），**跨步**有效：前缀的
调制走 t=0 行（`_split_rows` 的 `p[-1:]`），与采样步无关，所以一次填充服务整个 run（25 步 ×
CFG 两分支各一槽）。cache dtype 默认 = 原样 bf16（put/take 都是纯拷贝，存储位置 GPU/CPU 不影响
数值）。

**拆分的执行形状**（`_forward`，非命中首步）：序列切两半，每块跑两遍——
1. prefix pass：`block(prefix_states, mod, prefix_pe, block_causal_attention(segments[:-1], …,
   cache, i, L), prefix_len=L)`。`segments[:-1]` 丢掉 target 自己的段；文本段照常 causal mask，
   参考图段 full attention——**与全序列前向里这些段的 SDPA 形状完全一致**。
   `cache.put(i, stack([k[:, :L], v[:, :L]], 1))`，k 是 rms_rope 之后的。
2. target pass：`prefix_cached_attention(prefix_k, prefix_v)`——q 只算 target 行（M=H*W），
   K/V = `cat([prefix_k, k], 1)` 后一次**无 mask 的全 SDPA**（kv 长度 = 全序列长度）。
命中步（步 2+）：只有 target pass，前缀行完全不再进 hidden 流。

**数值影响来源（txt2img 实测首分歧 = block5 的 MLP 侧，恰好 1 个 bf16 ulp）**：不在 attention
也不在 GEMM——DiT 块内全部 int8 GEMM 整数累加精确、M 无关；rms_rope/adaln 逐行。唯一 M 敏感 op
= convrot 激活旋转 `torch.matmul((M, n_groups, 256), h)`：ATen 把 3D@2D 折叠成 2D GEMM
`(M*n_groups, 256)@(256,256)`，cuBLAS 在小 M' 换 kernel（实测 down-proj 旋转 n_groups=48：
M=52→M'=2496 与大 M 的归约序不同，M≥64 逐位一致；qkv 旋转 n_groups=16 任意 M 逐位一致）。
数据依赖的 ulp 舍入在 block0-4 恰好同值、block5 起分岔，32 块放大后 = 43 dB。**img2img 的拆分
在本机逐位中性**（M=4154 的两组旋转都落在大 kernel 族）——img2img 41 dB 的主体其实是 VAE 侧
（见下），与 1dcc 无关。

**VAE 侧变更（3c786618，#18594）**：`ops.py` 的 `_conv_forward` 给 causal_zero 分支加了
t=1 折叠——`F.conv2d(input.squeeze(2), weight[:, :, -1], …)` 取代 F.conv3d。数学等价，cudnn
换 algo → bf16 归约序变。**encode + decode 都受影响**（encoder 全部 CausalConv3d、decoder
backbone 的 causal conv 都是 t=1）：ref_latent 相对老锚差 0.0625（max abs），同一 latent 上
decode 的 PNG 有 ~6% 像素 ±1-6 级差异。老树 + 新 ck 逐位复现冻结值 → 变更在 comfy 树不在
comfy_kitchen。

**对 draw.cpp 的实现映射**：DiT `PrefixKV`（每层 [B,2,L,H,D]，pipeline 每 generate 持 cond/uncond
两槽）；prefix pass 复用既有 attention（segments 去掉最后一段）+ `at::stack({k,v},1)` 落缓存；
target pass `attention_cached` = cat 后单次 SDPA。down-proj 融合 swiglu 核的 guard 增加
`M*(K/group) >= 4096`（小于则走 ATen 镜像链，保证小 M 旋转走 python 同款 cuBLAS kernel）。
VAE `causal_conv`：squeeze(2) + `w.select(2, kt-1)` + conv2d。无缓存路径（`dump_dit.py` 直接
调用 / `dump_dit_ref.py` 显式 gate off）保持 0.36.0 全序列语义，fixture 不变——两种语义都被
测试钉死。

## 反向移植动作（第十七轮，当时未实施）

1. 修正档逐项查证同病：**无一成立**（RGBA 崩溃形态被 stb req_comp=3 消解；其余依赖未移植功能）。
   **当轮零反向移植提交。**
2. **1d61dcc3 前缀拆分**：停下报告，等待裁决（跟随 vs 保持 0.36.0 锚），不擅断。
3. 其余：不动。

## 裁定记录

- 2026-12-27 用户裁决（第二十三轮）：跟随新栈语义，prefix-KV 直接实现，不做开关。
