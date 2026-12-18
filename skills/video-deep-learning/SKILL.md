---
name: video-deep-learning
description: >-
  独立使用 YouTube 与 Bilibili 检索优质视频，从头到尾 100% 完整研读全片（融合完整逐字稿与 PPT/代码/图表视觉关键帧），
  并运用深度复盘框架完成知识提炼、跨视频知识体系整合、费曼自测与长期知识库归档。当用户给出视频链接/BV号、要求搜视频自学某个主题、
  完整看懂长视频/多P课程或复盘整合视频知识时必须启用此技能。
---

# 视频全片深度精读与知识复盘工作流 (Video Deep Learning Workflow)

本技能指导你像顶尖学者与知识工程师一样，独立在 YouTube 与 Bilibili 上检索并**完整吃透一整部（或多部）视频**，将碎片化的音视频流转化为结构化、可溯源、可内化的硬核知识体系。

---

## 阶段一：独立检索与课程勘探 (Discovery & Overview)

1. **主题自主搜课（用户未指定具体视频链接时）**：
   - 调用 `search_videos(query="...", platform="both", max_results=6)` 同时检索 Bilibili 与 YouTube。
   - 根据**体系完整度、时长、播放/收藏反馈、作者专业度**筛选出 1~3 个最具学习价值的视频（若用户想系统掌握某主题，可组合挑选“概念通识视频 + 实战推导视频”做跨视频联读）。
   - 若遇到需要网页端交互、查看置顶评论区勘误/补充资料链接或用户在浏览器内扫码登录的场景，可协同调用内置 `browser` 子智能体访问对应网页。

2. **全景元数据与分P检查**：
   - 对目标视频调用 `get_video_overview(url_or_id, part=1)`。
   - **多P合集识别**：Bilibili 教程常包含多个分P（`pages`）。若 `total_parts > 1`，先向用户展示分P目录，并根据用户需求研读指定分P或按序逐P攻克。

---

## 阶段二：全片多模态采集 (Full-Video Multimodal Ingestion)

调用 `prepare_full_video(url_or_id, part=..., include_visuals=True, enable_asr_fallback=True)`：

- **四级文稿保障**：自动按 `YouTube 原生字幕 API` -> `Bilibili CC/AI 字幕` -> `yt-dlp 多轨字幕解析与去重` -> `本地 faster-whisper 离线语音转写兜底` 的顺序获取 **00:00 至片尾** 的全量逐字稿。即便视频没有任何外挂字幕，也能通过音频转写完整读懂。
- **登录态增强（可选）**：若 Bilibili 视频存在需登录才能下发的 AI 字幕或高清流，可提示用户支持传入 `cookie_file`（Netscape `cookies.txt`）或 `cookies_from_browser`（如 `"edge"` / `"firefox"`）。
- **智能场景变化抽帧**：工具会自动捕捉 PPT 翻页、代码切屏、图表切换等视觉突变点，生成带 `[MM:SS]` 水印的高清关键帧及 `3x3` 故事板拼图（`storyboard_*.jpg`）。

---

## 阶段三：100% 零遗漏全片精读与视觉放大 (Complete Reading & Visual Zoom)

**铁律：绝不漏读任何一个分段，绝不忽略画面信息。**

1. **第一步：全局视觉扫描**：
   - 对 `prepare_full_video` 返回的所有 `storyboard_*.jpg` 路径调用 `read_file`。
   - 快速标记哪些时间点出现了核心架构图、数学公式、对比表格或关键代码。

2. **第二步：从头到尾读完全部文本分段 (`1..N`)**：
   - 若 `prepare_full_video` 已内联全部逐字稿（短片），直接精读；
   - 若分段数较多，按序调用 `read_video_segment(video_key, start_segment=1, end_segment=3)`、`(4, 6)`……直至读完第 `N` 段。
   - **超长公开课（如 > 60 分钟或多P连读）加速技巧**：在读完目录与故事板后，也可使用 `invoke_subagent` 并行派发多个分析子智能体分别精读不同分段区间并汇报详细知识点与时间戳，再由你统一交叉核对与整合。

3. **第三步：视觉放大镜精读关键帧**：
   - 当故事板中某张幻灯片字号较小，或逐字稿讲到“看这里的代码/公式/曲线”时，调用 `extract_video_frames(url_or_id, timestamps="MM:SS, MM:SS")` 或 `read_video_segment(video_key, start_segment=..., zoom_timestamps="MM:SS, MM:SS")`（也支持区间 `"120-140:5"`），随后用 `read_file` 查看 1080p 原画帧，把屏幕上的公式、代码与图表细节一字不差地提取出来。

---

## 阶段四：深度复盘与知识内化输出 (Knowledge Synthesis Framework)

不要输出干瘪的“首先讲了 A，其次讲了 B”式流水账！请按以下 **五维深度学习框架** 复盘整合：

### 1. 核心认知与逻辑骨架图
- 用 2~3 句话提炼视频解决的**本质问题（Core Thesis）**与**核心结论**。
- 使用 `mermaid`（`flowchart TD` 或 `flowchart LR`）绘制全片概念拓扑图或因果推导链路（注意包含括号的节点标签需加双引号，如 `A["自注意力 (Self-Attention)"]`）。

### 2. 模块化深度知识重构（音画融合 + 时间戳直达）
- 打破口语讲述中的重复、寒暄与插叙，按**知识内在逻辑模块**重新组织。
- 深入解释每个核心概念的 **Why（为什么需要） -> What（本质定义） -> How（推导/实现机制） -> Boundary（适用边界与常见误区）**。
- **还原画面干货**：将你在关键帧中看到的 PPT 架构图要点、板书公式（使用 LaTeX `$$...$$` 规范排版）或演示代码整理进对应模块。
- 每个关键论点与画面出处均附上可点击的时间戳跳转链接：`[MM:SS](直达URL)`。

### 3. 跨视频与既有知识体系缝合
- 调用 `query_study_vault(query="相关主题")` 检查知识库中是否已有相关视频笔记。
- 若存在同领域历史笔记（或本次同时研读了多个视频），构建 **跨视频对比与互补矩阵**：明确不同作者的视角差异、术语映射、共识主干与增量细节。

### 4. 费曼自测与主动回忆清单 (Active Recall & Actionable Takeaways)
- 设计 **3~5 道费曼检验题**（涵盖概念辨析、原理追问、场景迁移），并在每题下方给出简明参考要点及原视频回看时间戳，帮助用户检验是否真正学懂。
- 提炼可立即执行的 **实践行动项（Action Items）**。

---

## 阶段五：沉淀归档与持续伴学 (Vault Archiving)

1. 完成复盘后，调用 `save_study_note(title=..., video_url=..., markdown_content=..., topic_tags=..., summary=..., video_key=...)` 将结构化笔记存入本地知识库，并向用户提供已保存笔记的本地文件链接。
2. 告知用户随时可以针对视频任意细节继续追问（可用 `search_in_video` 秒级定位原话，或用 `extract_video_frames` 回看任意秒数画面）。
