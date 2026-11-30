# Third-Party Notices & Model Attribution

`wish-manga-translation-skill` (including `BubbleFit-CJK`, `reading_order.py`, `qa_engine.py`, `manga_loc_cli.py`, `setup_manager.py`, and `SKILL.md`) is licensed under the **MIT License** (see [LICENSE](LICENSE)).

This repository **does not redistribute** any third-party GPL source code, AI model weights, or copyrighted manga artwork. External vision backends, model weights, and fonts are obtained separately by the user (either manually or via `manga-loc setup`) from their respective upstream repositories and remain governed by their original licenses.

---

## 1. External Vision Backend (Invoked via Subprocess Only)

| Project | Upstream Repository | License | Notes |
| :--- | :--- | :--- | :--- |
| **Manga Translator UI** | https://github.com/hgmzhn/manga-translator-ui | **GPL-3.0** | Invoked strictly as an external subprocess backend (`backend_mtu.py`). Not vendored in this repository. |
| **manga-image-translator** | https://github.com/zyddnys/manga-image-translator | **GPL-3.0** | Upstream core of Manga Translator UI. |

---

## 2. AI Model Weights (Downloaded Separately by User)

The MTU + CTD vision backend downloads the following checkpoints from upstream hosts or mirrors listed in [`models.json`](models.json). **Users are responsible for reviewing and complying with each model's license and usage restrictions** (especially non-commercial / academic restrictions).

| Model | Target File | Upstream Source | License / Restrictions |
| :--- | :--- | :--- | :--- |
| **MangaLens Bubble Segmentation** | `models/detection/mangalens.pt` | https://huggingface.co/huyvux3005/manga109-segmentation-bubble | Trained on Manga109; check upstream HuggingFace model card & Manga109 license (academic / non-commercial restrictions may apply). |
| **Default Text Detector (`detect-20241225`)** | `models/detection/detect-20241225.ckpt` | https://github.com/zyddnys/manga-image-translator/releases/tag/beta-0.3 | Distributed under `manga-image-translator` (GPL-3.0). |
| **Comic Text Detector (CTD ONNX)** | `models/detection/comictextdetector.pt.onnx` | https://github.com/dmMaze/comic-text-detector | Model distributed via `manga-image-translator` (GPL-3.0). |
| **YSG YOLO OBB Text Detector** | `models/detection/ysgyolo_yolo26_2.0.pt` | https://github.com/lhj5426/YSG | See upstream YSG repository and Ultralytics AGPL-3.0 / enterprise terms for YOLO weights/runtime. |
| **MangaOCR (`manga-ocr-base`)** | `models/ocr/manga_ocr/*` | https://huggingface.co/kha-white/manga-ocr-base (code: https://github.com/kha-white/manga-ocr) | Code is **Apache-2.0**; see HuggingFace model card for weight terms. |
| **LaMa Large Inpainting (`lama_large_512px` / ONNX)** | `models/inpainting/lamalarge.onnx` & `lama_large_512px.ckpt` | https://huggingface.co/dreMaz/AnimeMangaInpainting & https://github.com/frederik-uni/manga-image-translator-rust/releases (original LaMa: https://github.com/advimman/lama) | Original LaMa codebase is **Apache-2.0**; check upstream fine-tuned checkpoint cards. |

Public CN mirror (used only when `--mirror cn` or fallback is selected):
- https://www.modelscope.cn/models/hgmzhn/manga-translator-ui
- https://hf-mirror.com

---

## 3. Recommended CJK Typesetting Fonts (Downloaded Separately by User)

| Font Family | Files | Upstream Source | License |
| :--- | :--- | :--- | :--- |
| **Source Han Sans (思源黑体)** | `SourceHanSansSC-Medium.otf`, `SourceHanSansSC-Heavy.otf` | https://github.com/adobe-fonts/source-han-sans | **SIL Open Font License 1.1 (OFL-1.1)** |
| **Source Han Serif (思源宋体)** | `SourceHanSerifCN-Regular.otf` | https://github.com/adobe-fonts/source-han-serif | **SIL Open Font License 1.1 (OFL-1.1)** |

---

## 4. Python Dependencies

Core CLI dependencies declared in `pyproject.toml`:
- **OpenCV (`opencv-python`)** — Apache-2.0
- **NumPy (`numpy`)** — BSD-3-Clause
- **Pillow (`Pillow`)** — MIT-CMU
- **jieba (`jieba`)** — MIT (https://github.com/fxsjy/jieba)

---

## 5. README Demonstration Images

The side-by-side comparison figures in `docs/assets/` (`compare_dialogue.jpg`, `compare_action_dark.jpg`) contain adapted (translated and typeset) pages from the **OpenMantra Dataset**:
- **Authors**: Ryota Hinami, Shonosuke Ishiwatari, Kazuhiko Yasuda, Yusuke Matsui (*"Towards Fully Automated Manga Translation"*, AAAI 2021, https://arxiv.org/abs/2012.14271)
- **Repository**: https://github.com/mantra-inc/open-mantra-dataset
- **License**: **Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0)** — https://creativecommons.org/licenses/by-nc/4.0/
- **Usage**: Used solely for non-commercial visual demonstration in documentation. Any downstream reuse of these demo images remains subject to CC BY-NC 4.0.

