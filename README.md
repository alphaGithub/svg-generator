# svg-generator: image → SVG with Unlimited-SVG

Turns a raster image (PNG/JPG) into editable SVG code using
[baidu/Unlimited-SVG](https://huggingface.co/baidu/Unlimited-SVG) (MIT license), running
locally on a small NVIDIA GPU.

`infer_hf.py` is the official Transformers inference script from
[github.com/baidu/Unlimited-SVG](https://github.com/baidu/Unlimited-SVG), adapted to fit a
**6 GB GPU** (tested on an RTX 3050 6 GB Laptop GPU).

> The model only converts images to SVG. It does not generate SVG from a text prompt.

## How it works

```mermaid
flowchart TD
    A["Input image<br/>PNG / JPG"] --> B["Preprocess<br/>fix EXIF rotation · flatten transparency onto white<br/>pad to 2048×2048 on grey"]
    B --> C["Vision encoder (BF16)<br/>SAM ViT-B → CLIP-L → projector<br/>2048×2048 image → 1024 vision tokens"]
    C --> D["Language model (8-bit or 4-bit)<br/>DeepSeek MoE decoder<br/>prompt: &lt;image&gt; SVG:"]
    D -->|"token by token, up to 30,000 tokens<br/>(progress line, or live text with --show)"| E["Raw output text"]
    E --> F["NAME.txt<br/>(raw output, for debugging)"]
    E --> G{"Contains a complete<br/>&lt;svg&gt;…&lt;/svg&gt;?"}
    G -->|yes| H["Validate as XML"] --> I["NAME.svg"]
    G -->|no| J["Error: Incomplete SVG<br/>see NAME.txt"]
```

### Steps

1. **Preprocessing.** The image is rotated according to its EXIF data. Transparent pixels
   are placed on white, then the image is padded, without cropping, to 2048×2048 on a grey
   background. This is the input size the model was trained on.
2. **Vision encoder.** A SAM ViT-B and a CLIP-L encoder compress the image into 1024 vision
   tokens. These layers stay in BF16 for quality.
3. **Language model.** A DeepSeek mixture-of-experts decoder (about 3B parameters, about
   0.5B active per token) writes the SVG code one token at a time, after the prompt
   `<image> SVG:`.
4. **Post-processing.** The first `<svg>…</svg>` block is extracted and checked for valid
   XML. The full raw output is also kept.

### Changes from the official script (to fit 6 GB)

| Problem on a 6 GB GPU | Fix in `infer_hf.py` |
|---|---|
| BF16 weights are 6.7 GB and do not fit | The language model loads in **8-bit** (default) or 4-bit with bitsandbytes. The vision encoder, projector and `lm_head` stay in BF16. |
| The weight file has no safetensors metadata, which the quantized loading path rejects | `safe_open` is wrapped to report `{"format": "pt"}` when metadata is missing. |
| SAM global attention at 2048×2048 builds a 6 GiB position-bias tensor at once, which runs out of memory | The attention is computed **one head and one block of 4096 queries at a time**. The result is mathematically identical, at about 128 MB per block. |
| No output until generation finishes | A streamer prints a live progress line, or the SVG text with `--show`. |
| Sampling impossible, because the wrapper forced greedy decoding | `--temperature` turns sampling on. |

Measured on the RTX 3050 6 GB with `data/test.png` (a simple 512×512 logo): the model uses
3.8 GiB after loading and peaks at 4.96 GiB, and generation took 36 s.

## Requirements

- Linux x86-64 and an NVIDIA GPU with BF16 support and **at least 6 GB of VRAM**
- [uv](https://docs.astral.sh/uv/), with Python 3.12 installed by uv
- About 7 GB of disk for the model (Hugging Face cache) and a few GB for the venv

## Setup

```bash
uv venv .venv-svg-hf --python 3.12
uv pip install --python .venv-svg-hf/bin/python \
  torch==2.6.0 torchvision==0.21.0 transformers==4.46.3 tokenizers==0.20.3 \
  safetensors==0.8.0 pillow==13.0.0 einops==0.8.2 addict==2.4.0 \
  easydict==1.14 accelerate==1.16.0 requests==2.34.2 huggingface_hub==0.36.0 \
  bitsandbytes
```

The first run downloads the model weights (about 6.7 GB) to `~/.cache/huggingface`.

## Usage

```bash
source .venv-svg-hf/bin/activate          # or prefix commands with .venv-svg-hf/bin/
python infer_hf.py IMAGE --out data/NAME [options]
```

Keep inputs and outputs in `data/`. `--out` is a path without an extension, so
`--out data/NAME` writes `data/NAME.svg` and `data/NAME.txt`.

| Option | Default | Description |
|---|---|---|
| `--out PATH` | `output` | Output path without extension. Writes `PATH.svg` and `PATH.txt`. The folder must already exist. |
| `--quant {8bit,4bit,none}` | `8bit` | Weight precision. Use `4bit` if you run out of memory. `none` (BF16) needs more than 7 GB of VRAM. |
| `--temperature T` | `0` (greedy) | `0`–`0.3` for logos, icons, diagrams and charts. `0.5`–`0.8` for photos, which avoids repetition loops. |
| `--max-new-tokens N` | `30000` | Upper limit on output length. |
| `--show` | off | Print the SVG code live while it is generated, instead of the progress line. |

### Examples

```bash
# Sample logo (greedy decoding) → data/test.svg
python infer_hf.py data/test.png --out data/test

# Photo (sampling avoids loops), watching the SVG as it is written → data/photo.svg
python infer_hf.py ~/Downloads/photo.jpeg --out data/photo --temperature 0.6 --show

# Out of memory on a complex image: use 4-bit
python infer_hf.py data/diagram.png --out data/diagram --quant 4bit
```

Typical console output:

```
Model loaded (8bit); GPU memory in use: 3.80 GiB
Encoding image (2048x2048)...
Image encoded, generating SVG...
  1840 tokens | 52.3 tok/s | 35s elapsed (max 30000 tokens)
Done: 2210 tokens in 42s
Generated 18784 chars in 44s; peak GPU memory 4.96 GiB
Wrote data/photo.svg
```

View the result:

```bash
xdg-open data/photo.svg   # browser or image viewer; edit it in Inkscape or Figma
```

## Troubleshooting

| Symptom | What to do |
|---|---|
| Nothing seems to happen | Run `watch -n 2 nvidia-smi` in another terminal. GPU use above 0% means it is generating. Or rerun with `--show`. |
| `Incomplete SVG. See NAME.txt` | The model hit `--max-new-tokens` or started repeating. Check the `.txt`, then retry with `--temperature 0.6`. |
| `CUDA out of memory` | Close other GPU programs, use `--quant 4bit`, and run only one job at a time. |
| `FileNotFoundError` when writing the output | The `--out` folder does not exist. Create it, for example `mkdir -p data`. |
| Shapes slightly off | Quantization can reduce accuracy. Try `--quant none` on a GPU with more than 7 GB, or the vLLM setup from the official README. |

## Cost

Everything runs locally: there are no API fees, and the model is MIT-licensed. The only
cost is electricity, roughly 1–17 Wh per image at about 100 W, which is well under $0.01
per image.

## Files

| Path | What it is |
|---|---|
| `infer_hf.py` | Inference script |
| `data/test.png` | Sample input (logo with shapes and text) |
| `data/*.svg`, `data/*.txt` | Generated SVGs and raw model output |
| `.venv-svg-hf/` | Python environment (not committed) |
