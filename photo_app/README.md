---
title: Photo check (demo)
emoji: 🌾
colorFrom: yellow
colorTo: gray
sdk: gradio
sdk_version: 6.31.0
python_version: "3.11"
app_file: app.py
pinned: false
short_description: Zero-shot CLIP guess whether a field photo looks burnt
---

# Photo check (demo)

Upload a phone or drone photo of a field (JPG/PNG, max 10 MB). Zero-shot CLIP
(`openai/clip-vit-base-patch32`, CPU) runs in two stages.

**Stage 1: is it an outdoor farm field?** Softmax over 12 prompts, summed per group.
Field group: "a photo of an agricultural field", "farmland seen from above", "a crop field
outdoors". Non-field group: "a chart or graph", "a screenshot of a computer screen", "a
document or text", "an indoor room", "a person or selfie", "a road or street", "a building",
"a satellite radar image", "a map". If the non-field group wins or the field group is below
0.6: *Can't assess: please upload a photo of a field.* Stage 2 does not run.

**Stage 2 (only after a pass):** softmax over the four field classes

| key | prompt |
|---|---|
| burnt | burnt field with black ash |
| stubble | harvested field with straw stubble |
| ploughed | freshly ploughed brown soil |
| green | green crop field |

and a likelihood band from the burnt share: **Low** < 25 % (below the no-preference level of
1/4) ≤ **Medium** < 50 % ≤ **High**. The bar chart shows the two stage-1 group sums and the
four stage-2 scores.

**Disclaimer.** Zero-shot demo: not trained or validated on Punjab fields, not evidence about
any person or field. Uploads are not stored: the app processes the photo in memory and never
saves or logs it; Gradio's temporary upload copy is deleted within a few minutes
(`delete_cache`). Analytics and flagging are off.

**Known weaknesses** (local check on 13 Wikimedia Commons images (10 photos, 3 paintings) and project figures,
not a validation): charts, maps and SAR / satellite images are now rejected by stage 1, but
paintings of fields pass it, and a plain ploughed brown field under a grey sky scored
**High** burnt. Treat the band as a curiosity, not a measurement.

Part of the stubble-audit project; this folder is self-contained (`app.py`, `scoring.py`,
`clip_model.py`, `requirements.txt`). Evaluation on your own labelled photos:
`python scripts/eval_photo_app.py` from the project root (photos in `photo_app/eval/<key>/`,
git-ignored).
