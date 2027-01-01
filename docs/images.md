# Images

## Sending an image

The server takes images on the models listed below. An image goes in a message's content list:

- `/v1/chat/completions`: `{"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}}`. `{"type": "image", "image": "<data URL or base64>"}` works too.
- `/v1/messages`: an image block with a base64 source, `{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "..."}}`.
- `/v1/responses`: an `input_image` part with an `image_url`.

The image must be inline, as a data URL or base64. The server fetches no URL, so an `http://` or `https://` URL is a 400.

With `$M` the model's directory and `photo.png` a picture:

```bash
stblarge serve "$M"
```

```bash
python3 -c 'import base64, json; print(json.dumps({"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(open("photo.png", "rb").read()).decode()}}, {"type": "text", "text": "What is in this picture?"}]}], "max_tokens": 64}))' > request.json
curl -s http://127.0.0.1:8008/v1/chat/completions -H 'Content-Type: application/json' -d @request.json
```

**Limits.**

- Images are taken one request at a time, with `--parallel 1` (the default). `--parallel` above 1 runs only on the models with sequence slots, Qwen3.8-Flash-Next (`Qwen/Qwen3.8-Flash-Next` and `local-inference-lab/Qwen3.8-Flash-Next-NVFP4`) and Qwen4-35B-A3B; there, a request with an image is a 400 that names `--parallel`.
- `--max-images N` bounds the images of one request, those in its earlier turns included: more is a 400. There is no bound by default.
- Video and audio parts are a 400.
- An image's base64 is at most 33,554,432 characters, and an animated GIF or WebP is a 400.
- An image larger than what the model's image processor gives the model is resized down, as the official processor does. The server takes it when the memory free at that moment holds its decoding and resizing; otherwise it is a 400 that says how much the image needs and how much is free. A larger `--reserve` leaves more memory free.
- With `STBL_VISION=0` set when the server starts, an image is a 400 on every model. With `STBL_VISION=1`, the load keeps the vision tower's memory aside, except on DeepSeek-V4.1: there it loads the tower at startup without making the expert cache smaller, so the tower takes part of the memory left free, and a larger `--reserve` leaves more. The first image on DeepSeek-V4.1 still needs the free memory given in its section below.
- With `STBL_IMAGE_BACKEND=pil`, an image over 178,956,970 pixels is a 400, as the official Pillow loader refuses it.

**Image libraries.** Each model's image libraries are an optional dependency group, named in the model's section. `stblarge run` and `stblarge serve` install them the first time they start a model that takes images, and say what they installed and how large. With `HF_HUB_OFFLINE=1` or `STBL_IMAGE_INSTALL=0`, or when they cannot be installed, a line says what is missing and the command that installs it. Without them the server still answers text, and an image request is a 400 that names what is missing and the command.

`STBL_IMAGE_BACKEND` chooses how images are decoded and resized, as the official processors' two backends do:

- `torchvision` (the default) gives the pixel values of the official processor's torchvision backend. It computes them with Pillow, NumPy and the engine library, without torch.
- `pil` gives those of its Pillow backend.

The two backends' pixel values differ slightly from each other, as the official processor's two backends do, so the same image can get a different answer on the other backend.

```bash
STBL_IMAGE_BACKEND=pil stblarge serve "$M"
```

## Qwen3.8-Flash-Next and Qwen4-35B-A3B

These checkpoints take images: `Qwen/Qwen3.8-Flash-Next`, `local-inference-lab/Qwen3.8-Flash-Next-NVFP4`, `huginnfork/Qwen3.8-Flash-Next-NVFP4-Abliterated`, and `Qwen/Qwen4-35B-A3B`.

Their image libraries are the dependency group `qwen-images` (Pillow).

## Hy4-flash

The checkpoint `tencent/Hy4-flash` takes images. Its image libraries are the dependency group `hy4-images` (Pillow).

- The vision tower opens on the first image, so the first request with an image takes about 1.2 seconds more.
- The tower needs about 2.2 GiB of memory. If that much is not free when the first image arrives, the request is a 400. Start the server with a larger `--reserve`, or set `STBL_VISION=1` when the server starts to keep the tower's memory aside at the load.
- It cannot run with `--parallel` above 1: the load refuses it.
- In chat mode (no thinking), a conversation saved with `POST /slots/{conversation id}?action=save` and restored goes on from its saved state.

## GLM-5.3-Flash

The checkpoint `zai-org/GLM-5.3-Flash` takes images. Its image libraries are the dependency group `glm-images` (Pillow).

- The vision tower opens on the first image, so the first request with an image takes about 3 seconds more.
- The tower needs about 4.5 GiB of memory. If that much is not free when the first image arrives, the request is a 400. Start the server with a larger `--reserve`, or set `STBL_VISION=1` when the server starts to keep the tower's memory aside at the load.
- It cannot run with `--parallel` above 1: the load refuses it.

## DeepSeek-V4.1-Flash

The checkpoints `deepseek-ai/DeepSeek-V4.1-Flash-1214` and `deepseek-ai/DeepSeek-V4.1-Flash-1017` take images. Their image libraries are the dependency group `ds-images` (Pillow).

- The vision tower opens on the first image, so the first request with an image takes about 3.5 to 4 seconds more (measured 3.46 to 3.84 s on a DGX Spark with `DeepSeek-V4.1-Flash-1214`).
- The tower needs about 2.5 GiB of memory (2.45 GiB measured free-memory drop on a DGX Spark with `DeepSeek-V4.1-Flash-1214`). If that much is not free when the first image arrives, the request is a 400; pass a larger `--reserve` to leave more memory free. `stblarge run` with an image, and `stbl/run.py --image`, keep 2.5 GiB for the tower at the load unless you set `STBL_ENGINE_RESERVE_GIB` (GiB reserved for what the engine allocates after the load). Set `STBL_VISION=0` to disable vision.
- It cannot run with `--parallel` above 1: the load refuses it.

## NemoChonk-Nano

<!-- NemoChonk-Nano (mistral_large5) hook; Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com> -->
The checkpoint `mistralai/NemoChonk-Nano-95B-A7B-Preview` takes images. Its image libraries are the dependency group
`mistral-images` (Pillow and OpenCV, `opencv-python-headless`).

- An image goes in a user's or a tool's message. One in a system or an assistant message is a 400, as the official encoder
  (mistral_common) refuses it. When a message is text followed by one image, the image goes before the text, as the official
  encoder puts it.
- The pixels are the official processor's: vLLM's Pillow loader (the EXIF orientation applied, transparency over white), then
  mistral_common's resize with OpenCV's `INTER_AREA` to whole cells of 28 pixels, at most 1540 pixels a side. They matched the
  official fork's BF16 pixel values bit for bit on 665 generated images (65 in `stbl/test_mistral_images.py`'s fixture, 600 more
  with `--official` and two seeds), from 1 x 1 to 3000 x 1 and 3080 x 3080, in PNG, JPEG, GIF and WebP.
  `STBL_IMAGE_BACKEND` does not change them: the official processor has one path here.
- Preprocessing takes 16 ms for a 900 x 560 PNG, 77 ms for a 1540 x 1540 PNG and 128 ms for a 4032 x 3024 JPEG (measured on a DGX
  Spark).
- Limits: a PNG, JPEG, GIF or WebP; one frame (the official loader would take an animation's first frame; here it is a 400); at
  most 178,956,970 pixels an image, and the images of one request together at most that many, as the official server's decode
  budget.
- The vision tower opens on the first image, so the first request with an image takes about 7 seconds more (6.9 s measured
  through `stblarge serve` on a DGX Spark: the tower's weights read from the checkpoint and uploaded in 6.7 s, then the encode).
- The tower needs about 3.2 GiB of memory: 3.11 GiB of weights and a workspace that grows with the image (68 MiB for a 900 x
  560 image, 311 MiB for 1540 x 1540; free memory dropped 3.3 GiB at the first image through `stblarge serve` on a DGX Spark). If that much is not free when the first image arrives, the expert
  cache lends the rest until the request's images are encoded; if it cannot, the request is a 400 that says what it needs.
- With `--parallel` above 1 a request with an image is a 400 (the engine keeps the image positions of one sequence).

