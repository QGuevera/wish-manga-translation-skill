---
name: wish-manga-translation-skill
description: Localize Japanese manga into Chinese with local OCR, panel-aware reading order, selective text removal, BubbleFit-CJK typesetting, and visual QA. Use when translating or typesetting manga pages or a raw manga folder, including cleanup and targeted rework.
---

# wish-manga-translation-skill — 许愿式全自动漫画汉化工作流

本 skill 将本地视觉引擎（气泡分割 + 文本检测 + MangaOCR + LaMa Large 消字 + BubbleFit-CJK v3.2 轮廓嵌字与叠字保护 + `overlays.json` 人工修改自动重放）与你的多模态理解、高质量翻译、扩散重绘及视觉质检能力结合，实现“给一个生肉目录 → 自动交付干净的 `熟肉` 成品 + 全卷 QA 报告（中间产物全放 `work`，验收后自动清理中间图片节省空间）”的闭环。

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

## 安全边界与目录交付规范（必须遵守）

1. **绝不修改原始生肉图片**。`extract` 只扫描输入目录顶层的图片文件，自动忽略子目录。
2. **严禁偷看或复用输入目录中已有的输出子目录**（例如历史测试留下的译文 JSON 或成品图），除非用户明确要求基于已有译文返工。
3. **目录隔离，保持公共目录干净**：
   - **最终熟肉目录（默认 `<卷目录>/熟肉`）**：汉化结果默认保存在同级 `熟肉` 目录（除非用户另行指定）；**`熟肉` 目录内应当只平铺放置最终成品图片（即 `final` 的内容）**，绝不混入 `text_layers`、消字图、蒙版、预览拼图或 JSON 报告。
   - **独立工作目录（默认 `<卷目录>/work`）**：所有中间产物（OCR 缓存、消字图、蒙版、渲染暂存 `<work_dir>\render_out`、译文 JSON、术语表、QA 报告）专门放入 `work` 中，保持公共目录干净。
4. **验收后清理中间图片节约空间**：汉化完成并发布成品到 `熟肉` 后，除原始生肉与最终熟肉外，所有中间图片文件（消字图、蒙版、透明文字层、预览拼图、核查截图等）都应当通过 `manga-loc finalize` 清理以节约内存与磁盘空间，仅在 `work` 中保留轻量译文/术语表/QA/`render_state.json`/`overlays.json` 元数据及已登记的局部补丁目录 `work/overlays/`（仅当用户明确要求保留透明文字层时才加 `--keep-text-layers`）。
5. **人工返工回复规范**：凡人工要求对指定页面返工，修改并发布到 `熟肉` 后，**回复必须为每一张修改后的成品图带上完整路径的可点击超链接**（如 `[067.png](file:///.../熟肉/067.png)`，Windows 路径使用正斜杠 `/`），方便人工直接从侧边栏预览。

---

## 5 步标准作业闭环

### 第 1 步：视觉提取、消字、分格排序与视觉侦察（`extract`）

```powershell
& "<skill_dir>\manga-loc.cmd" extract -i "<raw_dir>" -w "<work_dir>"
```

- 完成后会输出 JSON 摘要（含自动发现的上游系列术语表 `discovered_glossaries`），并生成：
  - `<work_dir>\ocr_work.json`：按**日漫分格阅读顺序（从上到下、从右到左）**排好序号的 OCR 文本与几何元数据（`id`, `panel`, `jp`, `in_bubble`, `bg_type`, `direction`, `style`, `char_budget`, `orig_font_px`, `orig_font_ratio`, `angle_hint`, `bbox_norm`, `ocr_flags`）。
  - `<work_dir>\preview_sheets\preview_sheet_01.jpg` 等：每张拼 6 页带编号的侦察总览图（**绿框 = 气泡内，橙框 = 无气泡**）。
  - `<work_dir>\text_masks`：原分辨率文字检测蒙版，供 `render` 按翻译选择生成消字底图。
- **务必看图建立语境并扫查漏框**：
  - 直接读取 `preview_sheets\preview_sheet_*.jpg`，掌握人物关系、表情情绪、气泡风格（手写/强调/常规），以及哪些橙框是背景招牌/拟声词/页码（`page_number_candidate` 必须 `skip: true`）。
  - **重点防漏译/防幻觉/特殊排版扫查**：
  - 确认画面中是否有 OCR 漏检或破碎识别的**手机屏幕/搜索栏、倾斜斜气泡、泡外小字台词、横折竖标题、以及与台词同泡共存的原印刷大字/数字**（如 `150万`）。**特别注意：凡 `in_bubble: true` 且带 `tilted_bubble_candidate`、`garbled_ocr_candidate` 或 `shared_tilted_bubble_ids` 的气泡（常见 OCR 乱码如 `#q44}`），几乎一定是斜排台词而非拟声词，绝不可当作拟声词直接跳过！** 必须看原图/`crop` 读出完整台词，并按第 2 步沿气泡主轴用 `angle` 补排。
  - **警惕 MangaOCR 幻觉**：凡带 `furigana_strip_candidate`（气泡内紧贴正文旁边的窄振假名条）、`visual_dots_only_candidate`（画面仅含 `……` 省略点却被 OCR 编出假名）或 `very_small_box` 标记的框，务必结合原图/`crop` 核实——纯振假名条应设 `skip: true, restore_raw: false` 消掉（或合并进主框），纯省略号按 `……` 翻译，切勿把幻觉词硬叠在画面上。
- **标题/数字/可疑 OCR 用 `crop` 放大核对**：凡涉及**章节标题、目录页、具体年龄/数字、人名、或带 `ocr_flags`（尤其 `tilted_bubble_candidate` / `garbled_ocr_candidate` / `furigana_strip_candidate` / `visual_dots_only_candidate`）的框**，优先用一次 `crop` 合并切出原分辨率特写核对原日文（对斜气泡 `crop` 会自动附加**扶正视角图**，避免斜着看图误读假名）。

### 第 2 步：建术语表与分批高质量翻译（`merge-trans`）

1. **跨卷术语统一与指定台词精确落版**：
   - 先检查 `extract` 返回的 `discovered_glossaries`（或同系列前卷的 `glossary.json` / 系列根目录 `series_glossary.json`），继承既有人名、昵称与专有名词，避免跨卷译名漂移。
   - 在 `<work_dir>\glossary.json`（及多卷连载时的系列级 `series_glossary.json`）维护：
     - `canonical_terms`：`{"原文关键名": "标准译名"}`（**对白、目录页、章节题栏三处必须一致**）
     - `forbidden_variants`：`{"原文关键名": ["禁用旧译"]}`
     - `pinned_lines`：`[{"page": "105", "id": 3, "zh": "用户指定的原句"}]`（凡用户定点指定的台词，**必须原字落版，严禁私自改写**）
2. **翻译、风格与排版规范**：
   - **地道自然 & 保留情绪符号**：贴合角色性格与情绪，句尾通常不加句号 `。`；**原稿中的 `♡`、`♥`、`♪`、`！？` 等情绪符号必须保留**（渲染器自带全字体缺字回退，不会出现方块 `□`）。
   - **外语原样保留 & 双层大小字层级**：
     - 凡带 `foreign_english_candidate` 标记或画面为外国角色说英文的对白（如 `"Smells great!"`、`"Jealous, bro!"`），**默认设 `"skip": true` 保留原图英文**，切勿擅自汉化破坏语言隔阂剧情。
     - 若原稿为“大字外语/片假名 + 旁侧小字日文释义”（如 `MY WIFE` 配小字 `我太太`），可将原框设 `skip: true, restore_raw: false` 消字后，用两个自定义子框（`use_bbox_only: true, erase: false`）分别排大字（竖排正立英文可设 `"latin_mode": "upright"`）与小字中文。
   - **字号与风格贴合原稿 (`style` & `orig_font_ratio`)**：
     - `dialogue`：常规黑体对话（同页常规对话自动强一致字号）
     - `shout`：粗黑体（喊叫、愤怒、情绪爆发、尖刺泡）
     - `narration`：宋体（方框旁白、内心独白、时间地点注释）
     - `title`：章节大标题 / 醒目大字
     - `dark_panel`：黑底/暗底反白字
     - `cute`：圆体/可爱手写感（撒娇、俏皮、带 `♡` 昵称台词，如「叫我黑子♡」）
     - 带 `large_emphasis_candidate`（`orig_font_ratio >= 1.60`）以及 `orig_font_ratio >= 1.55` 的大字/强调泡会自动按原字大小放大且不被常规对话拉平；如原稿为整页冲击大字或特殊强调，配合 `shout`/`title`/`cute` 及 `font_scale`（`0.45`–`2.60`）或 `font_size` 精确还原压迫感。
   - **特殊场景文字（手机屏幕、黑板、招牌、笔记本、海报等）优先采用扩散大模型局部重绘**：
     - 对常规气泡以外的特殊画内/场景文字（如**手机屏幕/聊天界面、黑板/白板、店面招牌/雨棚、手写笔记本、海报/屏幕、强透视或手刷美术字**等），**如果当前使用本 skill 的 Agent 是 Gemini、GPT 或其他能够调用图像扩散大模型（如 Nano Banana、GPT Image 或内置图像编辑工具）的 Agent，应优先采用扩散大模型进行局部重绘**，统一通过 `manga-loc redraw` 执行（见下文「辅助命令：`redraw`」）：
       - 有 `GEMINI_API_KEY` / `OPENAI_API_KEY` 或 `gemini-api` CLI 时，直接一条 `manga-loc redraw -w "<work_dir>" --page <pid> --bbox x1,y1,x2,y2 --prompt "..."` 自动裁图、调用扩散模型、按遮罩羽化贴回并登记进 `<work_dir>\overlays.json`。
       - 若 Agent 使用自身内置的扩散图像工具（例如 Antigravity 的 `image-generator` / GPT 内置绘图工具），先执行 `manga-loc redraw --export-crop` 导出带上下文留白的裁切图与 `.meta.json`，调用 Agent 自带扩散工具重绘后，再用 `manga-loc redraw --crop-meta ... --apply-image <成图>` 自动精准对齐裁回、羽化混合并登记进 `<work_dir>\overlays.json`。
       - 登记后，将 `redraw` 返回的 `overlapping_region_ids` 对应原 OCR 框在 `translations.json` 中设为 `"skip": true`（防止 BubbleFit 重复嵌字）；后续每次 `render` 都会自动重放这些局部重绘补丁，不会丢活。
     - **常规对白与旁白仍统一由 BubbleFit-CJK 渲染**；仅当当前 Agent 不具备任何扩散图像重绘能力时，才对倾斜手机屏/特殊场景文字退回使用下方的 `bbox` + `angle` + `use_bbox_only` 常规嵌字方案。
   - **无底框同段成组排版 (`layout_group`)**：
     - 同一画格内顶部对齐的多列无底框旁白/暗底独白会自动成组统一字号、字距与列首基线；若同段独白存在错层或跨列间距略大，显式标相同 `"layout_group": "g1"`（可选 `"group_align": "top" | "keep_y"`）即可整组同步。
   - **字数预算 (`char_budget`) 与 `|` 软断句符**：
     - 尽量贴近或略低于 `char_budget`；对 ≥6 字的竖排台词主动在自然词界插入 `|`（如 `"我早就|跟你说过了吧"`），引擎优先在此换列且绝不渲染 `|`。
   - **倾斜排版 (`angle`)、斜气泡整泡重排、折行标题与漏框补嵌**：
     - 倾斜手机屏、斜气泡参考 `angle_hint` 设置 `"angle"`（顺时针角度，`-90` 至 `+90`，正值顺时针如斜泡 `54`，负值逆时针如微斜手机屏 `-3`）。
     - **斜气泡碎框合并（`tilted_bubble_candidate` / `shared_tilted_bubble_ids`）**：若 OCR 把一条斜气泡拆成多个乱码碎框（如 `id: 4` 与 `id: 6`），将碎框全部设 `"skip": true, "restore_raw": false`，再新增**一个**自定义区域（`"id": 101, "bbox": <bubble_bbox>, "in_bubble": true, "use_bbox_only": false, "erase": true, "angle": <angle_hint>, "direction": "v", "style": "shout"`）；消字器会自动仅在斜气泡连通域内用 CTD 完整清字（不伤泡外背景），嵌字器会沿气泡主轴精准斜排。
     - OCR 漏检的手机搜索栏、泡外台词，直接新增 `id >= 101` 的条目并附 `"bbox": [x1,y1,x2,y2], "erase": true`（需严控在该框内时加 `"use_bbox_only": true`）；横折竖等异形标题可将原框设 `skip: true, restore_raw: false`，再拆 2 个 `erase: false, use_bbox_only: true` 子框分别落版。
   - **保留拟声词与背景字 (`skip: true`)**：手绘拟声词、页码、无关招牌设 `"zh": "", "skip": true`。
3. **译文 JSON 格式**（每批写入临时文件如 `<work_dir>\batch_01.json` 后合并）：

```json
{
  "pages": {
    "064": [
      { "id": 1, "zh": "早上好！|今天起得真早呢", "style": "dialogue" },
      { "id": 2, "zh": "叫我|黑子♡", "style": "cute" },
      { "id": 3, "zh": "", "skip": true },
      { "id": 101, "zh": "去她家 同意做爱", "bbox": [260, 480, 460, 515], "direction": "h", "angle": -4, "use_bbox_only": true, "erase": true }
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
& "<skill_dir>\manga-loc.cmd" render -w "<work_dir>" -t "<work_dir>\translations.json" -o "<work_dir>\render_out"
```

- **注意**：`render` 的 `-o` 应指向 `<work_dir>\render_out`（暂存于 `work` 内），切勿直接 `-o` 写进 `熟肉` 目录，以免把 `text_layers`、`effective_clean`、`rendered_sheets` 和 JSON 混进最终交付目录。
- `validate` 会自动加载 `<work_dir>\glossary.json` 与系列级 `series_glossary.json`，检查缺页、缺 ID、残留日文假名、非法标记、禁用旧译（`forbidden_variants`）、指定台词核对（`pinned_lines`）与规范术语一致性（可加 `--strict-glossary` 强制报错）。有错误先修复再渲染。
- `render` 会在 `<work_dir>\render_out` 下暂存：
  - `final\*.png`：待发布的成品熟肉图
  - `text_layers\*_text.png`：透明 RGBA 文字层（供 QA 遮挡检测与可选 PS 导出）
  - `rendered_sheets\rendered_sheet_*.jpg`：成品 6 页总览拼图
- **渲染期叠字自动检测与保护（`--on-overlap`）**：`render` 在页面合成前即实时检测同页相邻译文框是否发生叠字（与 QA `text_overlap` 同源判定）。默认 `--on-overlap shrink` 会自动收缩越界框并重排消除叠字，在输出 JSON 的 `overlap_resolved` 中汇报；若自动收缩仍无法消除（或指定 `--on-overlap error`），会先保存成图与报告便于核查，并立即以非零状态码报错拦截（返回 `overlap_unresolved`），无需等到 `finalize` 才发现。
- **人工修改自动重放与页面锁定（`overlays.json`）**：`render` 会自动读取 `<work_dir>\overlays.json`：
  - 凡被 `overlay lock` 锁定的手工整页（如目录页、手工尾页），`render` 自动跳过消字与重渲，直接保留原成品并同步到 `render_out\final`（除非显式加 `--ignore-locks`）。
  - 凡登记的 `patch`（扩散重绘招牌/手机屏/局部修补）和 `text_box`（页边注、章节完结框），`render` 完成后会自动按 `z_order` 重放叠回，彻底杜绝返工丢活。
- **按页引擎版本记录（`render_state.json`）**：每次 `render` / `finalize` 都会在 `<work_dir>\render_state.json`（及 `layout_meta.json`）按页写入当前引擎版本号 `engine_version`、连体气泡瓣数与已应用 overlay，方便日后算法升级时通过 `manga-loc scan --outdated` 精准定位受影响的旧版页面。
- 消字底图沿用 MTU ＋ CTD 笔画蒙版选择性合成（纯色直填自动清扫气泡内振假名与外延省略号/标点、复杂背景局部 LaMa）；扩大 `bbox_override` 或设置 `angle` 时会自动同步扩大消字范围与斜泡消字路由；同泡内如有保留印刷字/图案（如 `150万`）或贴边小画（汗滴/Q版头），消字与嵌字引擎会自动避让保护。消字蒙版不足或碰到保留项时，`cleanup_review` 会列出页码和区域 ID 供复核。
- CTD 权重固定放在 MTU 的 `models/detection/comictextdetector.pt.onnx`。`doctor` 检查权重，`cleanup_ctd_pages` 记录实际运行 CTD 的页数。缺少文字蒙版的旧项目需在新工作目录运行 `extract`。

### 第 4 步：确定性 QA + 多模态视觉审查 + 定向增量返工（最多 2 轮）

```powershell
& "<skill_dir>\manga-loc.cmd" qa -w "<work_dir>" -o "<work_dir>\render_out"
```

1. **同时检查量化与画面**：
   - 阅读 `qa_summary.json`（关注 `verdict`, `total_score`, `bubble_pass_rate_pct`, `hard_fail_count`, `semantic_split_pct`, `issues_to_fix`）。
   - QA 已内置**相邻画格隔离**（防止相邻格旁白触发误报溢出）、**原图元素遮挡检测**（`text_occludes_artwork` / `mild_occlusion`）、**相邻译文叠字检测**（`text_overlap`），以及非阻塞 `STYLE_HINT` 提示（`residual_bubble_ink` 白泡残留暗色元素、`underfilled_bubble` 气泡过空、`size_mismatch_with_raw` 渲染字号远小于原稿），方便结合 `qa_defects_sheet.png` 快速复核。
   - `cleanup_review_count > 0` 时，优先用 `crop` 核查对应局部。
   - 若生成了 `<work_dir>\render_out\qa_defects_sheet.png`，**直接看图**核对每个问题气泡的「原图 vs 成品」对比。
   - 顺手浏览 `<work_dir>\render_out\rendered_sheets\rendered_sheet_*.jpg`，重点检查：原日文残笔、同泡保留元素遮挡、手机屏/画内文字是否漏译或叠字、英文对白是否误翻、同段无框独白是否字号列首统一、跨卷译名与目录/题栏是否一致。
2. **何时返工与收敛节奏（控制效率，避免过度折腾）**：
   - 只要满足以下任一条件，执行一轮定向返工：`hard_fail_count > 0`、`cleanup_review_count > 0`、`bubble_pass_rate_pct < 92.0`、`semantic_split_pct > 8.0`、或视觉复核发现明显错译/排版瑕疵。
   - **禁止修改 `_work\bubble_masks` 等底层文件**（连体多气泡已由渲染器和 QA 引擎共享矩形距离 Voronoi 自动分瓣 + 拼接缝感知重心居中）。
   - 一旦达到 `hard_fail_count == 0`、`cleanup_review_count == 0`、`bubble_pass_rate_pct >= 92.0%`、`semantic_split_pct <= 6.0%` 且总览图无明显视觉问题，即验收达标并直接收敛交付，**最多执行 2 轮返工**。
3. **可用的单气泡微调与自定义补框字段**（写入极小的 `<work_dir>\rework_r1.json` 补丁）：
   - `zh`：精简译文 / 补充或调整 `|` 断句 / 修正误译或补回 `♡`/`♥`
   - `skip`: `true`（把误检背景字、拟声词或原图英文还原为原图；配合 `restore_raw: false` 可仅消字不回贴，供拆分自定义子框落版）
   - `style`: `"dialogue" | "shout" | "narration" | "title" | "dark_panel" | "cute"`
   - `direction`: `"v" | "h"` / `latin_mode`: `"auto" | "upright"`
   - `font_scale`: `0.45`–`2.60` / `font_size`: 指定像素字号（整数）
   - `angle`: `-90`–`+90`（顺时针旋转角度，用于斜气泡/斜手机屏）
   - `layout_group`: 同组标签字符串（如 `"g1"`，设 `"none"` 可取消自动成组） / `group_align`: `"auto" | "top" | "keep_y"`
   - `bbox_override`（超出原框时同步扩大消字覆盖范围，缩小则仅约束嵌字框不扩消字） / `bbox`（新增 `id >= 101` 补框必填） / `use_bbox_only`: `true`（严控在框内不扩泡） / `erase`: `true`（仅新增补框需要消原字时设 `true`）
   - `offset_xy`: `[dx, dy]` / `stroke`: `"auto" | "white" | "black" | "none"` / `ink_color`: `"auto" | "black" | "white"`
4. **增量秒级重渲与复检**（中间图尚未清理时绝不重跑 `extract`；若已清理过历史中间图且人工后续指定返工某几页，直接跑 `extract --pages 066,072 --refresh-masks-only` 即可无损重建蒙版且**100% 保持既有区域 ID 不漂移**，若需对目标页重新 OCR 则普通 `extract --pages 066,072` 亦会自动合并保留其他页）：

```powershell
& "<skill_dir>\manga-loc.cmd" merge-trans -t "<work_dir>\translations.json" -p "<work_dir>\rework_r1.json"
& "<skill_dir>\manga-loc.cmd" render -w "<work_dir>" -t "<work_dir>\translations.json" -o "<work_dir>\render_out" --pages 066,072
& "<skill_dir>\manga-loc.cmd" qa -w "<work_dir>" -o "<work_dir>\render_out"
```

- 最多执行 **2 轮**返工即收敛收尾，避免死循环。若极个别奇形怪状的极小槽位仍无法自动完美解决，记录进最终汇报即可。

### 第 5 步：发布纯成品、清理中间图片与交付汇报（`finalize`）

验收通过后，调用 `finalize` 将**仅限最终成品图（`final` 内容）**发布到 `<final_dir>`（默认同级 `熟肉` 目录），并自动清理 `work` 内全部中间图片（消字图、蒙版、透明文字层、预览拼图等），只保留轻量 JSON 元数据：

```powershell
& "<skill_dir>\manga-loc.cmd" finalize -w "<work_dir>" -o "<work_dir>\render_out" --final-dir "<final_dir>"
```

- **局部返工自动合并整卷 QA 与元数据**：若为人工指定局部返工，加 `--pages 066,072` 仅更新目标页成品并清理临时中间图；`finalize` 会**自动把这几页的 `qa_report.json`、`qa_summary.json`、`active_gt.json`、`layout_meta.json`、`render_state.json` 按页合并回整卷记录并重算全卷总分与通过率**，绝不覆盖其余页面的历史 QA 数据，同时保护 `<work_dir>\overlays\` 内的已登记补丁不被误删。若用户明确要求保留透明文字层，加 `--keep-text-layers`。
- 完成后向用户输出清晰结果摘要：
  - 成品目录 `<final_dir>`（仅含最终成品图片）、保留的轻量元数据 `<work_dir>\translations.json` / `<work_dir>\glossary.json` / `<work_dir>\qa_summary.json` 及本次清理释放的空间；
  - 关键指标：总页数、已嵌气泡数 / 跳过还原数、QA 总分、气泡一次通过率（`BubblePass%`）、整页零人工率（`PageZeroTouch%`）、`HardFails`、语义拆词率；
  - 返工修复摘要（若有）及建议人工可选微调的极少数气泡（若有）；
  - **人工要求返工时，必须直接附上 `finalize` 返回的 `published_files[*].markdown_link`（即每一张修改后成品图的完整绝对路径 `file:///` 超链接），方便人工直接从侧边栏预览**。

---

## 常用辅助命令：`crop` / `scan` / `overlay` / `redraw`

### 1. `crop`：局部高清核查
对看不清日文小字或想放大确认排版细节的个别气泡，可导出「原图 | 消字图 | 成品图」高清三联特写（斜气泡自动附加扶正图；清理中间图后亦可自动回退读取生肉原图）：

```powershell
& "<skill_dir>\manga-loc.cmd" crop -w "<work_dir>" -o "<work_dir>\render_out" --items 065:4,071:2 --out "<work_dir>\inspect_crop.png"
```

### 2. `scan`：快速预扫描（连体气泡 / 旧版本页面 / 已登记覆盖层）
无需重跑完整 `extract`，直接定位需要定向返工或升级重渲的页码（输出 `actionable_pages_csv`，自动排除锁定页且不残留临时蒙版图）：

```powershell
# 约 14 秒快速扫描全卷连体气泡页（可加 --outdated 仅筛选旧引擎版本渲染的页）
& "<skill_dir>\manga-loc.cmd" scan -w "<work_dir>" --conjoined --outdated
# 仅查看全卷引擎版本分布与已登记的锁定页/补丁
& "<skill_dir>\manga-loc.cmd" scan -w "<work_dir>" --overlays
```

### 3. `overlay`：持久化管理手工整页锁定、局部补丁与参数化页边注（`overlays.json`）
将所有人工修改（手工目录页、局部修补、页边注、章节完结框）登记到 `<work_dir>\overlays.json`，后续每次 `render` 自动跳过锁定页并自动重放所有补丁与文字框：

```powershell
# 锁定手工整页（如目录页 004、手工尾页 145-148）
& "<skill_dir>\manga-loc.cmd" overlay lock -w "<work_dir>" --pages 004,145,146,147,148 --note "手工精修页"
# 从已有熟肉中截取局部区域存档为持久化补丁（或用 --image 指定外部图片）
& "<skill_dir>\manga-loc.cmd" overlay add -w "<work_dir>" --page 144 --kind patch --bbox 540,1355,995,1420 --from-final --id colophon_144
# 登记参数化页边注 / 章节完结框（纯 JSON 零图片体积，重渲后自动矢量重绘）
& "<skill_dir>\manga-loc.cmd" overlay add -w "<work_dir>" --page 076 --kind text_box --bbox 40,1310,220,1380 --text "第2话／完" --bg-color "#FFFFFF" --border-color "#1E1E1E" --border-width 2 --id ch2_end
# 查看 / 删除 / 独立重放
& "<skill_dir>\manga-loc.cmd" overlay list -w "<work_dir>"
& "<skill_dir>\manga-loc.cmd" overlay remove -w "<work_dir>" --id colophon_144 --delete-files
```

### 4. `redraw`：特殊场景文字扩散大模型局部重绘（自动登记 `overlays.json`）
用于**手机屏幕、黑板、店面招牌、笔记本、海报**等特殊画内文字。支持两种模式：

```powershell
# 模式 A：直连扩散模型 API（默认 Gemini Nano Banana 3；亦支持 --provider openai / gemini-cli）
& "<skill_dir>\manga-loc.cmd" redraw -w "<work_dir>" --page 124 --bbox 410,120,780,310 `
  --prompt "将咖啡馆招牌上的日文替换为简体中文「绿洲咖啡馆」，严格保持原黑白漫画线条、透视角度、网点与手写笔触，不改动周边区域" `
  --id cafe_sign_top --apply-to "<work_dir>\render_out"

# 模式 B：两段式配合 Agent 自带扩散工具（如 Antigravity image-generator / GPT 内置绘图）
& "<skill_dir>\manga-loc.cmd" redraw -w "<work_dir>" --page 136 --bbox 166,844,890,1100 --pad 48 --export-crop "<work_dir>\redraw_136_crop.png"
# （此处由 Agent 调用自身扩散重绘工具对 redraw_136_crop.png 生成 redraw_136_gen.png）
& "<skill_dir>\manga-loc.cmd" redraw -w "<work_dir>" --crop-meta "<work_dir>\redraw_136_crop.png.meta.json" `
  --apply-image "<work_dir>\redraw_136_gen.png" --feather 4 --id notebook_136 --apply-to "<work_dir>\render_out"
```
