# 图片

## 在请求里带图

服务端在下面列出的模型上收图。图片放在一条消息的内容列表里：

- `/v1/chat/completions`：`{"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}}`。也可以写成 `{"type": "image", "image": "<数据 URL 或 base64>"}`。
- `/v1/messages`：来源是 base64 的图片块，`{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "..."}}`。
- `/v1/responses`：带 `image_url` 的 `input_image` 部件。

图片要内联，写成数据 URL 或 base64。服务端不下载任何链接，所以 `http://` 或 `https://` 链接返回 400。

设 `$M` 为模型目录，`photo.png` 为一张图片：

```bash
stblarge serve "$M"
```

```bash
python3 -c 'import base64, json; print(json.dumps({"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(open("photo.png", "rb").read()).decode()}}, {"type": "text", "text": "What is in this picture?"}]}], "max_tokens": 64}))' > request.json
curl -s http://127.0.0.1:8008/v1/chat/completions -H 'Content-Type: application/json' -d @request.json
```

**限制。**

- 一次只处理一个带图的请求，即 `--parallel 1`（默认）。`--parallel` 大于 1 只能用在有序列槽的模型上：Qwen3.8-Flash-Next（`Qwen/Qwen3.8-Flash-Next` 与 `local-inference-lab/Qwen3.8-Flash-Next-NVFP4`）与 Qwen4-35B-A3B；在那里，带图的请求返回 400，报错里点名 `--parallel`。
- `--max-images N` 限制一个请求里最多几张图，前面各轮带的也算：超过返回 400。默认不限。
- 视频与音频部件返回 400。
- 一张图的 base64 最多 33,554,432 个字符，动图 GIF 或 WebP 返回 400。
- 比模型图片处理器给模型的尺寸更大的图，照官方处理器的做法先缩小。收图时看当时空闲的内存放不放得下它的解码与缩放；放不下就返回 400，报错写明这张图要多少、现在空着多少。`--reserve` 调大能多留内存。
- 启动服务时设 `STBL_VISION=0`，每个模型收到图片都返回 400；设 `STBL_VISION=1`，载入时就把视觉塔的内存留出来。DeepSeek-V4.1 除外：它启动时直接把视觉塔载进来，专家缓存不会因此变小，塔占的是剩下的空闲内存，`--reserve` 调大能多留一些；第一张图到来时仍要有下面它那一节写的空闲内存。
- 用 `STBL_IMAGE_BACKEND=pil` 时，超过 178,956,970 像素的图返回 400，与官方 Pillow 加载器一样拒收。

**图片库。** 每个模型的图片库是一组可选依赖，组名写在该模型那一节。`stblarge run` 与 `stblarge serve` 第一次启动一个收图的模型时自动装上这些库，并说明装了什么、多大。设了 `HF_HUB_OFFLINE=1` 或 `STBL_IMAGE_INSTALL=0`，或装不上时，打一行说明缺什么、给出安装命令。没装这些库时服务端照样回答文字，带图的请求返回 400，报错里点名缺什么、给出安装命令。

`STBL_IMAGE_BACKEND` 选图片的解码与缩放方式，与官方处理器的两种后端相同：

- `torchvision`（默认）给出官方处理器 torchvision 后端的像素值，用 Pillow、NumPy 与引擎自己的库算，不用 torch。
- `pil` 给出官方 Pillow 后端的像素值。

两种后端得到的像素值彼此略有不同，官方处理器的两种后端也是这样，所以同一张图换一种后端，回答可能不同。

```bash
STBL_IMAGE_BACKEND=pil stblarge serve "$M"
```

## Qwen3.8-Flash-Next 与 Qwen4-35B-A3B

这几个检查点收图：`Qwen/Qwen3.8-Flash-Next`、`local-inference-lab/Qwen3.8-Flash-Next-NVFP4`、`huginnfork/Qwen3.8-Flash-Next-NVFP4-Abliterated`、`Qwen/Qwen4-35B-A3B`。

它们的图片库是依赖组 `qwen-images`（Pillow）。

## Hy4-flash

检查点 `tencent/Hy4-flash` 收图。它的图片库是依赖组 `hy4-images`（Pillow）。

- 视觉塔在第一张图到来时才打开，所以第一个带图的请求多花约 1.2 秒。
- 视觉塔要约 2.2 GiB 内存。第一张图到来时空闲的内存不够，这个请求返回 400。可以用更大的 `--reserve` 启动服务，或者在启动时设 `STBL_VISION=1`，在载入时就把视觉塔的内存留出来。
- 它不能开 `--parallel`：大于 1 时载入就拒。
- 不思考模式下，用 `POST /slots/{conversation id}?action=save` 存下、再恢复的对话，从存下的状态接着往下走。

## GLM-5.3-Flash

检查点 `zai-org/GLM-5.3-Flash` 收图。它的图片库是依赖组 `glm-images`（Pillow）。

- 视觉塔在第一张图到来时才打开，所以第一个带图的请求多花约 3 秒。
- 视觉塔要约 4.5 GiB 内存。第一张图到来时空闲的内存不够，这个请求返回 400。可以用更大的 `--reserve` 启动服务，或者在启动时设 `STBL_VISION=1`，在载入时就把视觉塔的内存留出来。
- 它不能开 `--parallel`：大于 1 时载入就拒。

## DeepSeek-V4.1-Flash

检查点 `deepseek-ai/DeepSeek-V4.1-Flash-1214` 与 `deepseek-ai/DeepSeek-V4.1-Flash-1017` 收图。它们的图片库是依赖组 `ds-images`（Pillow）。

- 视觉塔在第一张图到来时才打开，所以第一个带图的请求多花约 3.5 到 4 秒（在 DGX Spark 上用 `DeepSeek-V4.1-Flash-1214` 实测 3.46 至 3.84 秒）。
- 视觉塔要约 2.5 GiB 内存（在 DGX Spark 上用 `DeepSeek-V4.1-Flash-1214` 实测首图到来时可用内存下降 2.45 GiB）。第一张图到来时空闲内存不够，这个请求返回 400；可调大 `--reserve` 留出更多空闲内存。终端 `stblarge run` 带图时、以及 `stbl/run.py --image`，载入时会给视觉塔留 2.5 GiB；你自己设了 `STBL_ENGINE_RESERVE_GIB`（给引擎载入以后要用的内存留多少 GiB）就照你的。设 `STBL_VISION=0` 可关闭视觉。
- 它不能开 `--parallel`：大于 1 时载入就拒。

## NemoChonk-Nano

<!-- NemoChonk-Nano (mistral_large5) hook; Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com> -->
检查点 `mistralai/NemoChonk-Nano-95B-A7B-Preview` 收图。它的图片库是依赖组 `mistral-images`（Pillow 与 OpenCV，`opencv-python-headless`）。

- 图片放在 user 或 tool 消息里。放在 system 或 assistant 消息里返回 400，与官方编码器（mistral_common）的拒绝一致。一条消息是文字后跟一张图时，图放到文字前面，与官方编码器的位置一致。
- 像素值与官方处理器一致：vLLM 的 Pillow 载入（应用 EXIF 方向，透明部分叠在白底上），再用 mistral_common 的做法以 OpenCV 的 `INTER_AREA` 缩放到 28 像素的整格，每边最多 1540 像素。在 665 张生成的图上（`stbl/test_mistral_images.py` 的夹具 65 张，`--official` 用两个种子另加 600 张），从 1 x 1 到 3000 x 1 和 3080 x 3080，PNG、JPEG、GIF、WebP，与官方分支的 BF16 像素值逐位相同。`STBL_IMAGE_BACKEND` 不改变它们：这里官方处理器只有一条路径。
- 预处理耗时：900 x 560 的 PNG 16 毫秒，1540 x 1540 的 PNG 77 毫秒，4032 x 3024 的 JPEG 128 毫秒（在 DGX Spark 上实测）。
- 限制：PNG、JPEG、GIF 或 WebP；只有一帧（官方载入会取动画的第一帧，这里返回 400）；每张图最多 178,956,970 像素，一个请求的所有图合计也最多这么多，与官方服务的解码预算一致。
- 视觉塔在第一张图到来时才打开，所以第一个带图的请求多花约 7 秒（在 DGX Spark 上经 `stblarge serve` 实测多 6.9 秒：从检查点读出并上传视觉塔权重用 6.7 秒，再加编码）。
- 视觉塔要约 3.2 GiB 内存：3.11 GiB 权重，加上随图变大的工作区（900 x 560 的图 68 MiB，1540 x 1540 的图 311 MiB；在 DGX Spark 上经 `stblarge serve`，第一张图时空闲内存下降 3.3 GiB）。第一张图到来时空闲内存不够，专家缓存会借出差额，直到这个请求的图编码完；借不出时请求返回 400，并说明需要多少。
- `--parallel` 大于 1 时，带图的请求返回 400（引擎只为一个序列记图的位置）。

