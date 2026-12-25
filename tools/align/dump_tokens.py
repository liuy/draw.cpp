#!/usr/bin/env python3
"""Token ids for the acceptance prompts plus edge-case samples, from ComfyUI's own tokenizer.

Run with the ComfyUI venv from the ComfyUI directory:
    cd ~/apps/ComfyUI && ./venv214/bin/python <repo>/tools/align/dump_tokens.py

The samples go through the same QwenImage21Tokenizer.tokenize_with_weights the
TextEncodeQwenImage21 node calls, so the fixture is the real reference path and not a
hand-rolled reimplementation.
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "tests", "fixtures", "tokens.json")
WORKFLOW = os.path.join(ROOT, "tests", "fixtures", "workflow_txt2img.json")

SAMPLES = [
    ("empty", ""),
    ("space", " "),
    ("spaces_only", "   "),
    ("english", "a cat wearing sunglasses, photo"),
    ("contractions", "don't you see I'm late -- it's fine"),
    ("numbers", "3.14159 and 1,000,000 items #7"),
    ("tabs_crlf", "a\tb\r\nc\n\nd"),
    ("trailing_spaces", "hello   world   "),
    ("emoji", "a red apple \U0001f34e\U0001f600 ok"),
    ("cjk", "动漫风格猫女头像特写，纯白色背景"),
    ("decomposed_nfc", "cafe\u0301 na\u00efve re\u0301sume\u0301"),
    ("precomposed", "caf\u00e9 na\u00efve r\u00e9sum\u00e9"),
    ("special_literal", "text with <|im_start|> and <|endoftext|> inside"),
    ("think_tags", "text with <think> and </think> inside"),
    ("backslash_paren", "escaped \\(paren\\) here"),
    ("control_chars", "a\x01b\x0bc"),
    ("long", "a quick brown fox jumps over the lazy dog. " * 20),
    ("zero_width", "a\u200bb\u200bc"),
    ("hangul_arabic", "안녕하세요 مرحبا بالعالم"),
    ("single_char", "x"),
]


def main():
    sys.path.insert(0, os.getcwd())
    import comfy.text_encoders.qwen_image21 as qi

    tk = qi.QwenImage21Tokenizer()

    def ids_of(text):
        out = tk.tokenize_with_weights(text, images=[], prevent_empty_text=True, thinking=True)
        key = next(iter(out))
        return [t[0] for t in out[key][0]]

    with open(WORKFLOW) as f:
        wf = json.load(f)
    te = next(v for v in wf.values() if v["class_type"] == "TextEncodeQwenImage21")

    result = {
        "positive": ids_of(te["inputs"]["prompt"]),
        "negative": ids_of(te["inputs"]["negative_prompt"]),
        "samples": {name: ids_of(text) for name, text in SAMPLES},
        "template": qi.T2I_TEMPLATE,
    }

    # The captured ground truth must still hold; it is the acceptance anchor.
    gt_path = os.path.join(ROOT, "tests", "fixtures", "ground_truth.json")
    if os.path.exists(gt_path):
        with open(gt_path) as f:
            gt = json.load(f)
        assert result["positive"] == gt["positive"]["ids"], "positive ids drifted"
        assert result["negative"] == gt["negative"]["ids"], "negative ids drifted"
        print("ground truth ids reproduced")

    with open(OUT, "w") as f:
        json.dump(result, f, indent=1, ensure_ascii=False)
    print(f"wrote {OUT}: positive={len(result['positive'])} negative={len(result['negative'])} "
          f"samples={len(result['samples'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
