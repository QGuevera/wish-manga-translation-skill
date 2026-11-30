# wish-manga-translation-skill

> **许愿式全自动漫画汉化 Skill + CLI** — 把生肉丢给你的多模态 Agent，一键产出接近汉化组水准的熟肉成品、Photoshop 透明文字层与质检报告。

---

## 介绍

目前的 AI 漫画汉化 Skill 或工具效果大多不尽如人意。在被反复嵌字折磨后，我让 AI 开发了这个 Skill，目标是**许愿式地一键完成所有汉化工作**。

在DSH上用DeepSeek-V4.1-Flash-1017能顺利工作。

本仓库包含完整自研的核心工具链：

- **`SKILL.md`**：面向多模态 Agent 的全自动汉化作业规范（自动体检、看图建术语表、带断句翻译、视觉验收与增量返工）。
- **`scripts/bubblefit_cjk.py`（BubbleFit-CJK v3.1）**：轮廓感知中文漫画自动嵌字引擎——贴合气泡内部轮廓自动居中排布、动态规划断行防劈词、支持 `|` 软断句、竖排标点/纵中横、黑底反白描边、连体双气泡 Voronoi 分瓣，并同步导出可进 PS 二次微调的透明 RGBA 文字层。
- **`scripts/reading_order.py`**：基于分镜网格的日漫阅读顺序排序器（从上到下、从右到左）。
- **`scripts/qa_engine.py`**：6 维量化质检引擎（溢出、偏心、禁则、字号一致性、语义割裂、对比度）+ 自动生成「原图 vs 成品」缺陷对比图。
- **`scripts/manga_loc_cli.py` & `scripts/setup_manager.py`**：JSON-first 跨平台 CLI，自带零依赖环境体检（`doctor`）与一键配置/权重校验（`setup`）。

---

## 使用方法

把这个仓库链接发给你的多模态 Agent（如 DeepSeek Harness / Claude Code / Antigravity / Codex），让它帮你安装本 Skill 和必要依赖。

装好之后：

1. 把漫画生肉目录丢给它
2. 对它说「帮我完成汉化」
3. 没了。

对，就是这么简单。

<details>
<summary>给 Agent 或手动安装的快速命令参考（点击展开）</summary>

1. **挂载 Skill**：将本仓库克隆或软链到你的 Agent 的 `skills/wish-manga-translation-skill` 目录（例如 `~/.dsh/skills/wish-manga-translation-skill` 或 `~/.claude/skills/wish-manga-translation-skill`）：
   ```bash
   git clone https://github.com/QGuevera/wish-manga-translation-skill.git ~/.dsh/skills/wish-manga-translation-skill
   ```
2. **环境体检**：
   ```bash
   ./manga-loc.cmd doctor        # Windows
   ./bin/manga-loc doctor        # Linux / macOS
   ```
3. **一键配置依赖（三选一）**：
   - **已装过 `manga-translator-ui`**（推荐，零重复下载）：
     ```bash
     ./manga-loc.cmd setup --mtu-dir "<你的 MTU 目录>" --download-fonts
     ```
   - **从零自动安装**（需显式同意 `THIRD_PARTY_NOTICES.md` 中的上游协议；国内用户可加 `--mirror cn` 走 ModelScope / hf-mirror）：
     ```bash
     ./manga-loc.cmd setup --install-mtu --download-models --download-fonts --accept-licenses --mirror cn
     ```
   - **离线 / 人工审核下载**（不执行任何下载，仅打印全部上游仓库 URL、协议、目标路径与 SHA256）：
     ```bash
     ./manga-loc.cmd setup --manual --mirror cn
     ```
4. **最终校验**：运行 `./manga-loc.cmd doctor --verify-hash`，确认输出 `"status": "ready"` 即可开始许愿汉化。

</details>

---

## 嵌字效果对比

以下展示在**完全相同的译文与修图底图**条件下，各主流开源自动嵌字算法与本仓库 **BubbleFit-CJK** 的直接效果对比：

### 场景一：多气泡日常对话（大小泡混排、窄泡、情绪台词）
![日常多气泡嵌字对比](docs/assets/compare_dialogue.jpg)

### 场景二：战斗 / 喊叫 / 黑底反白 / 无气泡混合场景
![战斗与黑底反白嵌字对比](docs/assets/compare_action_dark.jpg)

> **99 页 / 756 气泡跨题材受控盲测汇总**
>
> | 嵌字引擎 | 综合分 | 气泡一次通过率 | 整页免修率 | 硬伤数 | 平均溢出 | 禁则违规 | 页内字号波动 (CV) |
> | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
> | **BubbleFit-CJK v3（本仓库）** | **95.2** | **91.8%** | **73.7%** | **6** | **0.19%** | **0** | **0.098** |
> | MTU Tuned (BalloonFill) | 87.5 | 65.6% | 25.3% | 18 | 0.57% | 0 | 0.313 |
> | MTU 默认配置 | 81.1 | 58.7% | 15.2% | 18 | 0.59% | 2 | 0.311 |
> | BallonsTranslator v1.5 | 80.6 | 64.6% | 18.2% | 33 | 1.04% | 11 | 0.251 |
> | ComiTrans v2.6 | 77.3 | 59.9% | 20.2% | 173 | 3.01% | 47 | 0.215 |
> | Comic-Translate v3.0 | 72.1 | 64.8% | 17.2% | 82 | 0.56% | 62 | 0.198 |
>
>
> <sub>*示例漫画原图取自开源学术评测数据集 [OpenMantra Dataset](https://github.com/mantra-inc/open-mantra-dataset)（Hinami et al., AAAI 2021, [arXiv:2012.14271](https://arxiv.org/abs/2012.14271)），依据 [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) 协议进行非商用翻译与嵌字改编展示。*</sub>

---

## 原理与工作流

```text
生肉目录 ─▶ extract(检测/OCR/消字/分格排序) ─▶ Agent 看拼图 + 建术语表 + 带 `|` 翻译 ─▶ BubbleFit-CJK 嵌字 ─▶ 6维QA + 视觉复核 ─▶ 缺陷页秒级增量返工
```

- **本地视觉处理**。`extract` 负责气泡分割、文本检测与 MangaOCR。`render` 对泡外字合并 MTU 和 CTD 的笔画蒙版，再进行局部消字。只改排版时会复用消字底图。
- **看图驱动翻译**：CLI 自动把多页编号拼成总览图，Agent 看清画面人物与情绪后再建术语表翻译，并在台词中标注 `|` 软断句与 `skip`（自动无痕还原拟声词/页码原画稿）。
- **轮廓贴合 + 闭环质检**：`BubbleFit-CJK` 沿气泡内轮廓动态规划排布文字，随后由 `qa` 生成量化报告与原图/成品缺陷对比图，只对有问题页面秒级重渲，绝不重跑 OCR 与修图。

---

## 必要依赖

### 硬件要求

| 组件 | 最低要求 | 推荐配置 | 说明 |
| :--- | :--- | :--- | :--- |
| **GPU** | 支持 CUDA 的 NVIDIA 显卡（≥ 6 GB 显存） | **≥ 8–12 GB 显存** | 仅 `extract` 阶段使用 GPU；无独显可退回 CPU，但提图较慢 |
| **内存** | 16 GB | 16–32 GB | 2048px 修图与批量缓存 |
| **磁盘空间** | ~5 GB | ~10–15 GB | 含 Python/PyTorch 环境及 ~0.94 GB 模型权重 |

### 软件与外部依赖

- **宿主 Agent**：需支持**多模态看图**、**命令行执行**与**文件读写**（如 DeepSeek Harness、Claude Code、Antigravity 等）。
- **核心 Python 库**（Python 3.10–3.12，见 [`pyproject.toml`](pyproject.toml)）：`opencv-python`、`numpy`、`Pillow`、`jieba`（中文分词防劈词）。
- **外部视觉后端（纯子进程调用，未内置源码）**：[`manga-translator-ui`](https://github.com/hgmzhn/manga-translator-ui)（GPL-3.0）及其 Python/PyTorch 环境。
- **5 组 AI 模型权重（约 0.94 GB，不随仓库分发）**：
  - `mangalens.pt`（气泡分割）、`detect-20241225.ckpt`（主文本检测）、`comictextdetector.pt.onnx`（泡外笔画检测）、`ysgyolo_yolo26_2.0.pt`（倾斜框补充）、`manga-ocr-base`（日漫 OCR）、`lamalarge.onnx` / `lama_large_512px.ckpt`（涂白修图）。
  - 详细上游出处、许可协议与校验和见 [`models.json`](models.json) 与 [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)，可通过 `manga-loc setup` 自动校验下载或 `--manual` 手动获取。
- **推荐嵌字字体（约 43 MB，SIL OFL 1.1）**：Adobe 思源黑体（Medium / Heavy）与思源宋体（Regular），由 `manga-loc setup --download-fonts` 自动拉取（缺失时自动兜底到系统字体）。

---

## 致谢

感谢以下优秀的开源项目、模型、数据集与字体作者（完整协议与链接见 [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)）：

- **视觉框架与检测/修图/OCR 模型**：[manga-translator-ui](https://github.com/hgmzhn/manga-translator-ui)、[manga-image-translator](https://github.com/zyddnys/manga-image-translator)、[MangaLens (manga109-segmentation-bubble)](https://huggingface.co/huyvux3005/manga109-segmentation-bubble)、[YSG](https://github.com/lhj5426/YSG)、[MangaOCR](https://github.com/kha-white/manga-ocr)、[LaMa](https://github.com/advimman/lama) & [AnimeMangaInpainting](https://huggingface.co/dreMaz/AnimeMangaInpainting) & [manga-image-translator-rust](https://github.com/frederik-uni/manga-image-translator-rust)
- **字体与基础库**：[Adobe Source Han Sans / Serif（思源黑体 / 思源宋体）](https://github.com/adobe-fonts)、[jieba](https://github.com/fxsjy/jieba)
- **开源对比工具与评测数据集**：[BallonsTranslator](https://github.com/dmMaze/BallonsTranslator)、[ComiTrans](https://github.com/liseami/ComiTrans)、[comic-translate](https://github.com/ogkalu2/comic-translate)、[OpenMantra Dataset](https://github.com/mantra-inc/open-mantra-dataset)
- **AI 协作致谢**：特别致谢 **Gemini**与 **DeepSeek**。

---

## 许可协议

本仓库自研代码采用 [MIT License](LICENSE) 开源；外部后端、第三方模型权重、字体及演示样张均归各自原作者所有，并受其原始许可协议约束，详情请务必阅读 [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)。
