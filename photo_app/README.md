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
(`openai/clip-vit-base-patch32`, CPU) scores five descriptions:

| key | prompt |
|---|---|
| burnt | burnt field with black ash |
| stubble | harvested field with straw stubble |
| ploughed | freshly ploughed brown soil |
| green | green crop field |
| not_field | not a farm field |

**Output.** If "not a farm field" scores highest: *Can't assess: please upload a photo of a
field.* Otherwise a likelihood band from the burnt share among the four field classes,
`burnt / (burnt + stubble + ploughed + green)`: **Low** < 25 % (below the no-preference
level of 1/4) ≤ **Medium** < 50 % ≤ **High**. A bar chart shows all five scores.

**Disclaimer.** Zero-shot demo: not trained or validated on Punjab fields, not evidence about
any person or field. Uploads are not stored: the app processes the photo in memory and never
saves or logs it; Gradio's temporary upload copy is deleted within a few minutes
(`delete_cache`). Analytics and flagging are off.

**Known weakness.** CLIP handles the negative prompt "not a farm field" poorly: dark images
that are not fields (e.g. a plotted confusion matrix) can still score as burnt. Treat the
band as a curiosity, not a measurement.

Part of the stubble-audit project; this folder is self-contained (`app.py`, `scoring.py`,
`clip_model.py`, `requirements.txt`). Evaluation on your own labelled photos:
`python scripts/eval_photo_app.py` from the project root (photos in `photo_app/eval/<key>/`,
git-ignored).
