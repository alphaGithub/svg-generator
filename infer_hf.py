"""Unlimited-SVG image -> SVG inference (Transformers).

Based on the official infer_hf.py from github.com/baidu/Unlimited-SVG, adapted
for small GPUs: the BF16 weights (6.7 GB) do not fit on a 6 GB card, so by
default the language model is loaded in 8-bit with bitsandbytes.

Usage:
  .venv-svg-hf/bin/python infer_hf.py IMAGE [--out NAME] [--quant 8bit|4bit|none]
                                            [--temperature T] [--max-new-tokens N]
Writes NAME.svg (validated SVG) and NAME.txt (raw model output).
"""
import argparse
import re
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree

import torch
from PIL import Image, ImageOps
from huggingface_hub import snapshot_download
from safetensors import safe_open
from safetensors.torch import load_file
from transformers import AutoModel, AutoTokenizer, BitsAndBytesConfig

MODEL_NAME = "baidu/Unlimited-SVG"
# Vision encoder / projector stay in BF16: quantizing them hurts the image
# features most and saves little memory.
SKIP_MODULES = ["sam_model", "vision_model", "projector", "lm_head"]

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("image")
parser.add_argument("--out", default="output", help="output basename (default: output)")
parser.add_argument("--quant", choices=["8bit", "4bit", "none"], default="8bit")
parser.add_argument("--temperature", type=float, default=0.0,
                    help="0 = greedy (diagrams/logos); 0.5-0.8 for photos")
parser.add_argument("--max-new-tokens", type=int, default=30000)
parser.add_argument("--show", action="store_true",
                    help="print the SVG text live as it is generated (instead of a progress line)")
args = parser.parse_args()


def flatten_alpha(image):
    """Composite transparent pixels onto white so they do not turn black."""
    if image.mode not in ("RGBA", "LA", "PA") and "transparency" not in image.info:
        return image.convert("RGB")
    rgba = image.convert("RGBA")
    white = Image.new("RGB", rgba.size, (255, 255, 255))
    white.paste(rgba, mask=rgba.getchannel("A"))
    return white


model_path = snapshot_download(MODEL_NAME)
tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

options = {"low_cpu_mem_usage": True}
weights = list(Path(model_path).glob("model*.safetensors"))
if len(weights) == 1:
    with safe_open(weights[0], framework="pt", device="cpu") as shard:
        metadata = shard.metadata()
    if metadata is None:
        options = {"low_cpu_mem_usage": False, "state_dict": load_file(weights[0])}

if args.quant == "none":
    model = AutoModel.from_pretrained(
        model_path, trust_remote_code=True, use_safetensors=True,
        torch_dtype=torch.bfloat16, attn_implementation="eager", **options,
    ).eval().cuda()
else:
    # The released safetensors file has no metadata header. The quantized
    # (device_map) loading path reads the file itself and rejects that, so
    # report the standard {"format": "pt"} metadata when none is present.
    import transformers.modeling_utils as modeling_utils

    class _SafeOpenWithFormat:
        def __init__(self, *a, **kw):
            self._inner = safe_open(*a, **kw)

        def __enter__(self):
            self._file = self._inner.__enter__()
            return self

        def __exit__(self, *exc):
            return self._inner.__exit__(*exc)

        def metadata(self):
            return self._file.metadata() or {"format": "pt"}

        def __getattr__(self, name):
            return getattr(self._file, name)

    modeling_utils.safe_open = _SafeOpenWithFormat
    options.pop("state_dict", None)

    if args.quant == "8bit":
        qconfig = BitsAndBytesConfig(load_in_8bit=True, llm_int8_skip_modules=SKIP_MODULES)
    else:
        qconfig = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16, llm_int8_skip_modules=SKIP_MODULES,
        )
    options["low_cpu_mem_usage"] = True
    model = AutoModel.from_pretrained(
        model_path, trust_remote_code=True, use_safetensors=True,
        torch_dtype=torch.bfloat16, attn_implementation="eager",
        quantization_config=qconfig, device_map={"": 0}, **options,
    ).eval()



def patch_sam_attention(model, query_chunk=4096):
    """Make the SAM image encoder's global attention fit on small GPUs.

    At 2048x2048 input the stock code builds a relative-position bias of
    shape (heads, 16384, 16384) at once (~6 GiB in BF16). This computes the
    same attention one head and one block of query rows at a time; each row
    is independent, so the result is mathematically identical.
    """
    import sys
    import torch.nn.functional as F

    attn_cls = type(model.model.sam_model.blocks[0].attn)
    add_decomposed_rel_pos = sys.modules[attn_cls.__module__].add_decomposed_rel_pos

    def forward(self, x):
        B, H, W, _ = x.shape
        qkv = self.qkv(x).reshape(B, H * W, 3, self.num_heads, -1).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.reshape(3, B * self.num_heads, H * W, -1).unbind(0)
        if not self.use_rel_pos:
            out = F.scaled_dot_product_attention(q.unsqueeze(1), k.unsqueeze(1), v.unsqueeze(1)).squeeze(1)
        else:
            rel_h, rel_w = add_decomposed_rel_pos(q, self.rel_pos_h, self.rel_pos_w, (H, W), (H, W))
            # rel_h: (B*nH, HW, H, 1), rel_w: (B*nH, HW, 1, W)
            out = torch.empty_like(q)
            for head in range(q.shape[0]):
                for s in range(0, H * W, query_chunk):
                    e = min(s + query_chunk, H * W)
                    bias = (rel_h[head, s:e] + rel_w[head, s:e]).reshape(1, e - s, H * W)
                    out[head, s:e] = F.scaled_dot_product_attention(
                        q[head:head + 1, s:e], k[head:head + 1], v[head:head + 1], attn_mask=bias,
                    )[0]
                    del bias
            del rel_h, rel_w
        out = out.view(B, self.num_heads, H, W, -1).permute(0, 2, 3, 1, 4).reshape(B, H, W, -1)
        return self.proj(out)

    attn_cls.forward = forward


patch_sam_attention(model)
print(f"Model loaded ({args.quant}); GPU memory in use: "
      f"{torch.cuda.memory_allocated() / 2**30:.2f} GiB", flush=True)

original_generate = model.generate


class ProgressStreamer:
    """Live feedback during generation: a progress line, or the SVG text itself."""

    def __init__(self, show_text):
        self.show_text = show_text
        self.prompt_seen = False
        self.tokens = 0
        self.ids = []
        self.printed = 0
        self.start = self.last = time.time()

    def put(self, value):
        if not self.prompt_seen:  # first call carries the prompt
            self.prompt_seen = True
            print("Image encoded, generating SVG...", file=sys.stderr, flush=True)
            return
        self.tokens += value.numel()
        now = time.time()
        if self.show_text:
            self.ids.extend(value.flatten().tolist())
            text = tokenizer.decode(self.ids)
            # hold back a possibly incomplete multi-byte character
            safe = len(text) - 1 if text.endswith("\ufffd") else len(text)
            print(text[self.printed:safe], end="", flush=True)
            self.printed = safe
        elif now - self.last >= 1:
            self.last = now
            elapsed = now - self.start
            print(f"\r  {self.tokens} tokens | {self.tokens / elapsed:.1f} tok/s | "
                  f"{elapsed:.0f}s elapsed (max {args.max_new_tokens} tokens)",
                  end="", file=sys.stderr, flush=True)

    def end(self):
        print(f"\nDone: {self.tokens} tokens in {time.time() - self.start:.0f}s",
              file=sys.stderr, flush=True)


def generate(*gen_args, **kwargs):
    kwargs["streamer"] = ProgressStreamer(args.show)
    kwargs.pop("temperature", None)
    kwargs.update(max_new_tokens=args.max_new_tokens, no_repeat_ngram_size=0, repetition_penalty=1)
    if args.temperature > 0:
        kwargs.update(do_sample=True, temperature=args.temperature)
    else:
        kwargs.update(do_sample=False)
    return original_generate(*gen_args, **kwargs)


model.generate = generate
start = time.time()
print("Encoding image (2048x2048)...", file=sys.stderr, flush=True)
with TemporaryDirectory() as directory:
    prepared = Path(directory) / "input.png"
    with Image.open(args.image) as image:
        ImageOps.pad(
            flatten_alpha(ImageOps.exif_transpose(image)), (2048, 2048),
            method=Image.Resampling.BICUBIC, color=(127, 127, 127),
        ).save(prepared)
    with torch.inference_mode():
        raw = model.infer(
            tokenizer, prompt="<image> SVG:", image_file=str(prepared),
            output_path=directory, base_size=2048, image_size=2048,
            crop_mode=False, eval_mode=True,
        )

out_txt, out_svg = Path(f"{args.out}.txt"), Path(f"{args.out}.svg")
out_txt.write_text(raw, encoding="utf-8")
print(f"Generated {len(raw)} chars in {time.time() - start:.0f}s; "
      f"peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")
match = re.search(r"<svg\b.*?</svg>", raw, re.DOTALL)
if match is None:
    raise SystemExit(f"Incomplete SVG. See {out_txt}.")
svg = match.group()
ElementTree.fromstring(svg)
out_svg.write_text(svg, encoding="utf-8")
print(f"Wrote {out_svg}")
