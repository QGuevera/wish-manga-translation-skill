---
name: wish-manga-translation-skill
description: Localize Japanese manga into Chinese with local OCR, panel-aware reading order, selective text removal, BubbleFit-CJK typesetting, and visual QA. Use when translating or typesetting manga pages or a raw manga folder, including cleanup and targeted rework.
---

# wish-manga-translation-skill — 许愿式全自动漫画汉化工作流

本 skill 将本地视觉引擎（气泡分割 + 文本检测 + MangaOCR + LaMa Large 消字 + BubbleFit-CJK v3.1 轮廓嵌字）与你的多模态理解、高质量翻译及视觉质检能力结合，实现“给一个生肉目录 → 自动交付高质量熟肉成品 + Photoshop 透明文字层 + QA 报告”的闭环。

## 工具入口（零硬编码，跨平台通用）

优先调用 PATH 中的 `manga-loc`；若未全局安装，直接调用本 `SKILL.md` 同目录下的启动器：
- **Windows (PowerShell / cmd)**：`<skill_dir>\manga-loc.cmd <subcommand> [options]`
- **Linux / macOS (bash)**：`<skill_dir>/bin/manga-loc <subcommand> [options]`

（其中 `<skill_dir>` 为本 `SKILL.md` 所在目录；支持中文路径、自动 UTF-8、JSON 标准输出。）

---

## 第 0 步：环境体检（首次运行或报错时执行）

在开始汉化前，如不确定本机环境是否就绪，先运行一次体检：

```powershell
& "<skill_dir>\manga-loc.cmd" doctor
```

- 返回 `"status": "ready"` 或 `"ready_with_warnings"`：直接进入下面 5 步标准工作流。
- 返回 `"status": "needs_setup"`：**不要猜测或绕过**，直接把 `next_steps` 里缺失的组件与引导命令清晰反馈给用户，等待用户授权或手动配置：
  - 绑定已有 `manga-translator-ui`：`manga-loc setup --mtu-dir "<path>"`
  - 一键拉取后端/模型/字体（需用户明确同意第三方协议）：`manga-loc setup --install-mtu --download-models --download-fonts --accept-licenses`（国内可加 `--mirror cn`）
  - 查看人工下载清单与上游出处：`manga-loc setup --manual`

---

## 安全边界（必须遵守）

1. **绝不修改原始生肉图片**。`extract` 只扫描输入目录顶层的图片文件，自动忽略子目录。
2. **严禁偷看或复用输入目录中已有的输出子目录**（例如历史测试留下的译文 JSON 或成品图），除非用户明确要求基于已有译文返工。
3. 所有中间文件放进独立工作目录 `<work_dir>`（例如 `<output_dir>\_work`），最终成品输出到用户指定目录（或 `<raw_dir>\localized_output`）。

---

## 5 步标准作业闭环

### 第 1 步：视觉提取、消字、分格排序与视觉侦察（`extract`）

```powershell
& "<skill_dir>\manga-loc.cmd" extract -i "<raw_dir>" -w "<work_dir>"
```

- 完成后会输出 JSON 摘要，并生成：
  - `<work_dir>\ocr_work.json`：按**日漫分格阅读顺序（从上到下、从右到左）**排好序号的 OCR 文本与几何元数据（`id`, `panel`, `jp`, `in_bubble`, `bg_type`, `direction`, `style`, `char_budget`, `bbox_norm`, `ocr_flags`）。
  - `<work_dir>\preview_sheets\preview_sheet_01.jpg` 等：每张拼 6 页带编号的侦察总览图（**绿框 = 气泡内，橙框 = 无气泡**）。
  - `<work_dir>\text_masks`：原分辨率文字检测蒙版，供 `render` 按翻译选择生成消字底图。
- **务必看图建立语境**：直接读取 `preview_sheets\preview_sheet_*.jpg`，快速掌握人物关系、表情情绪、说话人性别/身份、以及哪些橙框其实是背景招牌/拟声词/页码（`page_number_candidate` 必须 `skip: true` 以保留原页码）。
- **标题/数字/可疑 OCR 用 `crop` 放大核对**：总览图有缩略压缩，凡涉及**章节标题、具体年龄/数字、人名、或带 `ocr_flags` 的框**，优先用一次 `crop` 合并切出原分辨率特写核对原日文，避免把 `二十三歳` 看成 `二十二歳` 或漏看细长气泡底部的残留假名。

### 第 2 步：建术语表与分批高质量翻译（`merge-trans`）

1. **先通读本批次 OCR + 总览图**，在 `<work_dir>\glossary.json` 记录人名、称谓、口癖与关系（如超过 12 页，建议每 10–15 页分一批翻译并持久化术语表，确保全卷人名与语气一致）。
2. **翻译与排版规范**：
   - **地道自然**：贴合角色性格、年龄与画面情绪，避免机翻腔；中文漫画台词句尾通常不加句号 `。`（问号/感叹号/省略号保留）。
   - **字数预算 (`char_budget`)**：尽量贴近或略低于 `char_budget`，宁精炼勿啰嗦，避免撑爆小气泡。
   - **主动加 `|` 软断句符（高价值！）**：对 ≥6 字的竖排台词，在自然语义/词组边界插入 `|`（例如 `"我早就|跟你说过了吧"`, `"等等|你先别急"`）。嵌字引擎会优先在 `|` 处换列，显著减少跨列拆词，且**绝不会把 `|` 画在图上**。
   - **保留拟声词与背景字 (`skip: true`)**：画面手绘拟声词（如 ドキ、ガタッ）、无关背景小字、水印或误检框设 `"zh": "", "skip": true`，选择性消字会保护这些区域的原像素。
   - **选择合适的 `style`**：
     - `dialogue`：常规黑体对话（气泡内默认）
     - `shout`：粗黑体（喊叫、愤怒、尖刺气泡、情绪爆发）
     - `narration`：宋体（方框旁白、内心独白、时间地点注释）
     - `title`：章节大标题
     - `dark_panel`：黑底/暗底反白字
3. **译文 JSON 格式**（每批写入临时文件如 `<work_dir>\batch_01.json` 后合并）：

```json
{
  "pages": {
    "064": [
      { "id": 1, "zh": "早上好！|今天起得真早呢", "style": "dialogue" },
      { "id": 2, "zh": "别开玩笑了！", "style": "shout" },
      { "id": 3, "zh": "", "skip": true }
    ]
  }
}
```

用 `merge-trans` 安全合并到主译文文件（绝不覆盖其他页/其他气泡）：

```powershell
& "<skill_dir>\manga-loc.cmd" merge-trans -t "<work_dir>\translations.json" -p "<work_dir>\batch_01.json"
```

### 第 3 步：预校验与全量嵌字渲染（`validate` → `render`）

```powershell
& "<skill_dir>\manga-loc.cmd" validate -w "<work_dir>" -t "<work_dir>\translations.json"
& "<skill_dir>\manga-loc.cmd" render -w "<work_dir>" -t "<work_dir>\translations.json" -o "<output_dir>"
```

- `validate` 若报错（缺页、缺 ID、残留日文假名、非法标记等），先修复再渲染。
- `render` 会产出：
  - `<output_dir>\final\*.png`：成品熟肉图
  - `<output_dir>\text_layers\*_text.png`：透明 RGBA 文字层（方便后续 PS 微调）
  - `<output_dir>\rendered_sheets\rendered_sheet_*.jpg`：成品 6 页总览拼图
- 消字底图按翻译选择从原图合成。泡外字使用 MTU ＋ CTD 的笔画蒙版，纯色区域直接填色，其余用局部 LaMa。消字蒙版不足或碰到保留项时，`cleanup_review` 会列出页码和区域 ID，预览保留原字供复核。
- CTD 权重固定放在 MTU 的 `models/detection/comictextdetector.pt.onnx`。`doctor` 检查权重，`cleanup_ctd_pages` 记录实际运行 CTD 的页数。缺少文字蒙版的旧项目需在新工作目录运行 `extract`。

### 第 4 步：确定性 QA + 多模态视觉审查 + 定向增量返工（最多 2 轮）

```powershell
& "<skill_dir>\manga-loc.cmd" qa -w "<work_dir>" -o "<output_dir>"
```

1. **同时检查量化与画面**：
   - 阅读 CLI 返回的 `qa_summary.json`（关注 `verdict`, `total_score`, `bubble_pass_rate_pct`, `hard_fail_count`, `semantic_split_pct`, `issues_to_fix`）。
   - `cleanup_review_count > 0` 时，优先查看对应局部。用 `crop` 核查泡外标题的小注音、粗描边，以及横跨人脸或线稿的台词。
   - 若生成了 `<output_dir>\qa_defects_sheet.png`，**直接看图**核对每个问题气泡的「原图 vs 成品」对比！
   - 顺手浏览 `<output_dir>\rendered_sheets\rendered_sheet_*.jpg`，重点检查量化指标抓不到的视觉瑕疵：
     - **气泡内是否残留未被消干净的原日文笔画/假名**（如细长气泡底部漏消的 `っ`/`ー`，若发现需优先检查该框是否被 OCR 截断，并在最终汇报里提醒用户或做补救）；
     - 标题数字/人名是否有误、人物语气称呼是否连贯、页码是否完好、无关背景杂字是否漏标 `skip`。
2. **何时返工与收敛节奏（控制效率，避免过度折腾）**：
   - 只要满足以下任一条件，执行一轮定向返工：`hard_fail_count > 0`、`bubble_pass_rate_pct < 92.0`、`semantic_split_pct > 8.0`、或视觉复核发现明显错译/排版瑕疵。
   - **禁止修改 `_work\bubble_masks` 等底层文件**（连体双气泡已由渲染器和 QA 引擎内置 Voronoi 自动分瓣）。
   - 一旦达到 `hard_fail_count == 0`、`cleanup_review_count == 0`、`bubble_pass_rate_pct >= 92.0%`、`semantic_split_pct <= 6.0%` 且总览图无明显视觉问题，即视为验收达标并直接收敛交付，**最多执行 2 轮返工**，无需为把拆词率从 4% 压到 0% 而反复多轮试错。
3. **可用的单气泡微调字段**（只需写进极小的 `<work_dir>\rework_r1.json` 补丁）：
   - `zh`：精简译文 / 补充或调整 `|` 断句 / 修正误译或标点
   - `skip`: `true`（把误检背景字/拟声词还原为原图）
   - `style`: `"dialogue" | "shout" | "narration" | "title" | "dark_panel"`
   - `direction`: `"v" | "h"`
   - `font_scale`: `0.65`–`1.45`（例如溢出或偏挤设 `0.85–0.90`，强调字设 `1.15`）
   - `offset_xy`: `[dx, dy]`（像素级微调位置）
   - `stroke`: `"auto" | "white" | "black" | "none"` / `ink_color`: `"auto" | "black" | "white"`
4. **增量秒级重渲与复检**（绝不重跑 `extract`！）：

```powershell
& "<skill_dir>\manga-loc.cmd" merge-trans -t "<work_dir>\translations.json" -p "<work_dir>\rework_r1.json"
& "<skill_dir>\manga-loc.cmd" render -w "<work_dir>" -t "<work_dir>\translations.json" -o "<output_dir>" --pages 066,072
& "<skill_dir>\manga-loc.cmd" qa -w "<work_dir>" -o "<output_dir>"
```

- 最多执行 **2 轮**返工即收敛收尾，避免死循环。若极个别奇形怪状的极小槽位仍无法自动完美解决，记录进最终汇报即可。

### 第 5 步：简洁交付汇报

完成后向用户输出清晰结果摘要：
- 成品目录 `<output_dir>\final`、透明文字层 `<output_dir>\text_layers`、译文 `<work_dir>\translations.json`、术语表 `<work_dir>\glossary.json`、QA 报告 `<output_dir>\qa_summary.json`；
- 关键指标：总页数、已嵌气泡数 / 跳过还原数、QA 总分、气泡一次通过率（`BubblePass%`）、整页零人工率（`PageZeroTouch%`）、`HardFails`、语义拆词率；
- 返工修复摘要（若有）及建议人工可选微调的极少数气泡（若有）。

---

## 常用辅助命令：`crop` 局部高清核查

对看不清日文小字或想放大确认排版细节的个别气泡，可导出「原图 | 消字图 | 成品图」高清三联特写：

```powershell
& "<skill_dir>\manga-loc.cmd" crop -w "<work_dir>" -o "<output_dir>" --items 065:4,071:2 --out "<work_dir>\inspect_crop.png"
```
