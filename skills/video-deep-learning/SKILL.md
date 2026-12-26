---
name: video-deep-learning
description: >-
  独立使用 YouTube 与 Bilibili 检索优质视频或直接研读本地视频文件（.mp4/.mov/.mkv/.webm），从头到尾 100% 完整研读全片
  （融合完整逐字稿、PPT/代码/图表视觉关键帧与 v2.5 L3 主动动态导视/手物交互追踪），并运用深度复盘框架完成知识提炼、
  跨视频知识体系整合、费曼自测与长期知识库归档。当用户给出视频链接/BV号/本地视频路径、要求搜视频自学某个主题、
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

2. **全景元数据、分P与本地视频检查**：
   - 对目标视频（YouTube/Bilibili 链接、BV号，或本地视频路径如 `D:/videos/demo.mp4` / `file:///D:/videos/demo.mp4`）调用 `get_video_overview(url_or_id, part=1)`。
   - **本地视频零拷贝直读**：本地 `.mp4/.mov/.mkv/.webm` 无需任何网络请求，自动探测分辨率/时长、内嵌章节及同目录 `.srt`/`.vtt` 字幕（兼容 UTF-8、GBK/GB18030、UTF-16），并输出标准 `file:///...` 链接用于后续笔记溯源。
   - **多P合集识别**：Bilibili 教程常包含多个分P（`pages`）。若 `total_parts > 1`，先向用户展示分P目录，并根据用户需求研读指定分P或按序逐P攻克。

---

## 阶段二：全片多模态采集 (Full-Video Multimodal Ingestion)

调用 `prepare_full_video(url_or_id, part=..., include_visuals=True, enable_asr_fallback=True, goal="你的具体学习目标或待解问题")`：

- **四级文稿保障**：自动按 `YouTube 原生字幕 API` -> `Bilibili CC/AI 字幕` -> `yt-dlp 多轨字幕解析与去重` -> `本地 faster-whisper 离线语音转写兜底` 的顺序获取 **00:00 至片尾** 的全量逐字稿。即便视频没有任何外挂字幕，也能通过音频转写完整读懂。
- **登录态增强（可选）**：若 Bilibili 视频存在需登录才能下发的 AI 字幕或高清流，可提示用户支持传入 `cookie_file`（Netscape `cookies.txt`）或 `cookies_from_browser`（如 `"edge"` / `"firefox"`）。
- **智能场景变化抽帧**：工具会自动捕捉 PPT 翻页、代码切屏、图表切换等视觉突变点，生成带 `[MM:SS]` 水印的高清关键帧及 `3x3` 故事板拼图（`storyboard_*.jpg`）。

---

## 阶段三：100% 零遗漏全片精读与视觉放大 (Complete Reading & Visual Zoom)

**铁律：绝不漏读任何一个分段，绝不忽略画面信息。**

1. **第一步：全局视觉扫描与屏幕世界模型总览**：
   - 先浏览 `prepare_full_video` 返回的 **屏幕世界模型（Screen States & Clean Final-State Deck）**，掌握全片有哪些持久工作区/渐进演示页、状态如何来回切换以及哪些帧是**洁净终态页**（若某页标注了 `渐进终态 MM:SS→MM:SS` 且你需要核查元素先后出现顺序，可直接对该时间窗执行 `zoom_timestamps`）。
   - 对 `prepare_full_video` 返回的所有 `storyboard_*.jpg` 路径调用 `read_file`，快速标记哪些时间点出现了核心架构图、数学公式、对比表格或关键代码。

2. **第二步：从头到尾读完全部文本分段 (`1..N`)（融入「先猜后看」预测—验证协议）**：
   - 若 `prepare_full_video` 已内联全部逐字稿（短片），直接精读；
   - 若分段数较多，按序调用 `read_video_segment(video_key, start_segment=1, end_segment=3)`、`(4, 6)`……直至读完第 `N` 段。
   - **先猜后看（Predict–Verify）**：在读取每一批后续分段前，将 1~2 句预期直接传入 `read_video_segment(..., prediction="我预计接下来会...")`；读完后对照引擎返回的预测对照块与 **v2.2 认知演化摘要（代码 `git-log`、音画数值矛盾、静默反例、UI 翻转与白板擦除时间线）**，**专门记录「偏差 / 意外」以及讲者自我纠正、音画不一致之处（带精确时间戳）**——预测落空的地方往往是全片最值钱的坑点与核心洞见。
   - **超长公开课（如 > 60 分钟或多P连读）加速技巧**：在读完目录与故事板后，也可使用 `invoke_subagent` 并行派发多个分析子智能体分别精读不同分段区间并汇报详细知识点与时间戳，再由你统一交叉核对与整合。

3. **第三步：视觉放大镜、v2.5 L3 主动动态导视闭环与 Attention Hints 逐条核验**：
   - **逐条处理 `Attention Hints` 与分段 `### 🎯 本段 L3 动态导视焦点`**：`prepare_full_video` 返回的 `Attention Hints` 已融合屏幕事件与 **v2.5 L3 动态导视热点**（`l3_3d_orbit` / `l3_av_impact` / `l3_cross_cut_action`），按意外度排序并附带现成 `zoom_timestamps`（及 L3 热点的 `, zoom_mode="l3_track"`）；`read_video_segment` 亦会在对应段落展示 `### 🎯 本段 L3 动态导视焦点`（区分 `🔍 待追踪` 与 `✅ 已实测追踪`）。精读时必须逐条决策——要么调用 `read_video_segment(..., zoom_timestamps=..., zoom_mode=...)` 放大/追踪查看并吸收结论，要么明确说明跳过的理由，绝不能默默忽略。
   - 当故事板中某张幻灯片字号较小、逐字稿讲到“看这里的代码/公式/曲线”、或核心教学步骤存在 **`> 20 秒` 视觉空窗**（如白底细线手绘、缓慢画完定稿动作）时，必须调用 `read_video_segment(video_key, start_segment=..., zoom_timestamps="MM:SS, MM:SS")`（若只需看清局部代码/终端/公式区域，可同时传入 `zoom_region="右下"` / `"中央"` 或归一化 `"x0,y0,x1,y1"` 进行空间裁剪放大），随后用 `read_file` 查看 1080p 原画帧。
   - **善用音画交织稿与差异框故事板**：`read_video_segment` 默认以 `layout="interleaved"` 交织展示视觉事件（`滚动`、`连续动作`、`无讲解连续操作`、`回到旧画面`）与口语锚点（`〔指示〕`、`〔纠正〕`、`〔重点〕`），且故事板默认使用带琥珀色变化框的 `_delta.jpg` 帧，帮你一眼定位每一帧相对上一帧改了什么。
   - **动态动作、区域 Diff、原生短片切片与 L3 渐进动作记忆（`l3_action_events.json`）**：面对两帧细微代码/参数/色彩高亮变化时，使用 `zoom_timestamps="t1, t2"` + `zoom_mode="diff"`（或 `auto` 模式自动触发）输出全分辨率 RGB/HSV 差异与局部 OCR 行级 `unified diff`；面对复杂连续动画、3D 运镜或高速交互，可使用 `zoom_mode="clip"` 导出 `1–20s` 原生 MP4 动态短视频切片供原生视频模型直看，或使用亚秒级区间语法 `zoom_timestamps="MM:SS-MM:SS@0.25"`（步长最低 `0.1s`、单次最多 `36` 帧）生成运动残影轨迹图（Motion Composite）/ 绘制顺序图（Drawing Order）/ 光标点击追踪 / `Motion Burst` 连拍拼图；遇长代码或文档滚动时使用 `zoom_mode="panorama"` 拼接单张滚动全景长图；对于实拍/3D 强运镜与跨遮挡/跨切镜目标追踪场景（当本机已启用独立 Python 3.12 GPU Worker，或 `prepare_full_video(..., l3_mode="auto|on")` 自动路由至 L3），可使用 `zoom_mode="l3_track"`（`track_entities` 留空或传 `"auto"` 自动启用 4,585 类无提示开放世界发现、`Depth-Anything-V2` 2.5D 深度 3D 遮挡门控与逼近/远离/光学变焦解耦、实拍双体制手物交互 HOI `[hand]` 与跨切镜视觉 Re-ID 保号，亦可配合 `"person, bicycle"` 指定词表或 `"person, auto"` 混合追踪）运行相机解耦光流 + 2.5D 深度 + YOLOE-PF + SAM 2.1 + 每镜头隔离 CoTracker3 深度追踪——**每次完成 `l3_track` 的实测开放世界实体、`[hand]` 手物交互、2D/3D 纵深运动方向与跨切镜重识别均会自动写入 `<sdir>/l3/l3_action_events.json`**，供后续 `search_in_video(..., event_type="hoi|3d_orbit|cross_cut_reid|l3_action")` 毫秒级中英双语检索与多模态 RRF 融合；亦可用 `zoom_mode="l3_bundle"` 导出带音轨 `clip.mp4` + 0.25x 慢放伴随片 + 接触表 + `sidecar.json`（注意开放世界原始标签偶有近邻漂移，需结合叠图与逐字稿自行语义正名）。严禁凭 2~3 张离散截图武断臆测“穿模”或“跳帧”。
   - **反例必标注原则**：若某张关键帧截取的是讲师演示的错误对比（如反面透视、对称双胞胎姿势、机械线性曲线），笔记中必须显式标注 `（反例）`，并补拍对应的正例时间点作对照，绝不能把反例画面误述为正例。

---

## 阶段四：深度复盘与知识内化输出 (Knowledge Synthesis Framework)

不要输出干瘪的“首先讲了 A，其次讲了 B”式流水账！请按以下 **五维深度学习框架** 复盘整合：

### 1. 核心认知与逻辑骨架图
- 用 2~3 句话提炼视频解决的**本质问题（Core Thesis）**与**核心结论**。
- 使用 `mermaid`（`flowchart TD` 或 `flowchart LR`）绘制全片概念拓扑图或因果推导链路（注意包含括号的节点标签需加双引号，如 `A["自注意力 (Self-Attention)"]`）。

### 2. 模块化深度知识重构（音画融合 + 时间戳直达）
- 打破口语讲述中的重复、寒暄与插叙，按**知识内在逻辑模块**重新组织。
- 深入解释每个核心概念的 **Why（为什么需要） -> What（本质定义） -> How（推导/实现机制） -> Boundary（适用边界与常见误区）**。
- **还原画面干货与代码实测对拍**：将你在关键帧中看到的 PPT 架构图要点、板书公式（使用 LaTeX `$$...$$` 规范排版）或演示代码整理进对应模块；对编程/算法/SQL 类视频中的核心代码与数值算例，优先调用 `verify_video_code(code=..., language=..., expected_output=..., video_key=..., timestamp=...)` 在本地受限沙箱中执行验证并对拍视频屏幕输出（若报错或输出不匹配，立即按其返回的**自动倒带放大建议**回查原帧修正代码；若缺少 Blender `bpy` 等外部宿主运行时，可保留 `UNAVAILABLE_RUNTIME` 静态结论或传 `mock_setup` 标注为离线桩草案），把真实执行结论写入笔记。
- 每个关键论点与画面出处均附上可点击的时间戳跳转链接：`[MM:SS](直达URL)`（在线视频使用 `?t=SEC` / `&t=SECs`；**本地视频必须使用 `prepare_full_video` 返回的标准 `file:///` URI 锚点 `[MM:SS](file:///D:/path/to/video.mp4#t=SEC)`，切勿使用裸 Windows 反斜杠路径**）。

### 3. 跨视频与既有知识体系缝合
- 调用 `query_study_vault(query="相关主题")` 检查知识库中是否已有相关视频笔记。
- 若存在同领域历史笔记（或本次同时研读了多个视频），构建 **跨视频对比与互补矩阵**：明确不同作者的视角差异、术语映射、共识主干与增量细节。

### 4. 意外与坑点（Prediction Errors & Counterexamples）
- 沉淀 **≥ 2 条**精读过程中捕获的认知偏差、反例或音画反差，按 **`我原以为… → 实际… → 原因/启示 [MM:SS](直达URL)`** 格式书写，把“最容易踩坑的地方”显式固化下来。

### 5. 费曼自测与主动回忆清单 (Active Recall & Actionable Takeaways)
- 设计 **3~5 道费曼检验题**（涵盖概念辨析、原理追问、场景迁移），并在每题下方给出简明参考要点及原视频回看时间戳，帮助用户检验是否真正学懂。
- 提炼可立即执行的 **实践行动项（Action Items）**。

---

## 阶段五：沉淀归档与持续伴学 (Vault Archiving & Lint Gate)

1. 完成复盘后，调用 `save_study_note(title=..., video_url=..., markdown_content=..., topic_tags=..., summary=..., video_key=...)` 将结构化笔记存入本地知识库，并检查其自动运行的 **规范门禁 + 证据内容门禁（Evidence Linter）** 结果：
   - 确认所有 `[MM:SS](...t=SEC)` 秒数严格一致且未越界、引用的核心技术论断在对应时间点音画证据中有迹可循、包含 Mermaid 架构图、含 **3~5 道带「参考要点」与回看时间戳的费曼自测题**、含「实践行动项（Action Items）」；若触发任何门禁警告，必须修订后重新保存至零警告，并向用户提供本地文件链接。
2. 告知用户随时可以针对视频任意细节继续追问（可用跨模态 `search_in_video` 同时检索逐字稿、全关键帧布局 OCR 文字、本地多语种 SigLIP2 视觉语义 `visual_query`、非语音声学事件 `audio_query` 与 **L3 渐进动作/手物交互记忆库 `event_type="hoi|3d_orbit|cross_cut_reid|l3_action|occlusion|acoustic_impact"`**，再用 `read_video_segment(..., zoom_timestamps="MM:SS", zoom_mode="auto|diff|clip|l3_track|l3_bundle", track_entities=...)` 回看任意秒数高清画面、区域 Diff、原生短片或 L3 深度追踪包）。

---

## 阶段六：学以致用、双视频人类专家盲测闭环与反向自审协议 (Human-Expert Blind Critique & Anti-Self-Deception)

单纯“自己出题、自己答题、自己打分”极易陷入“应试背课文式似懂非懂”。当需要真正检验或深化所学能力的实战迁移时，执行以下 **人类专家盲测闭环 + 反向自审协议**：

### A. 双视频人类专家盲测法（外部真裁判，彻底告别 AI 自评）
1. **阶梯学习并沉淀「实战诊断手册（Playbook）」**：学完基础原理视频 A 后，不仅归档概念笔记，更应将核心判断规则整理成可执行的「诊断清单 + 常见误区 + 分寸边界」。
2. **检索未看过的实战点评视频 B 并物理封卷**：用 `search_videos` 找到同领域人类资深专家的**改作业 / Code Review / 案例拆解 / 实战改错**视频 B，用 `read_video_segment(..., zoom_timestamps="MM:SS-MM:SS@0.25")` 仅截取开头干净的“原始问题/新手原片”连拍画面，裁剪去除水印与点评文字，**严格封存后半段人类专家答案**。
3. **严格隔离盲测**：派发禁用 MCP、写工具和联网权限的只读盲测子智能体（`EnableMCPTools=false, EnableWriteTools=false`），**仅提供视频 A 的诊断手册 + 视频 B 干净的问题连拍帧**，要求其独立给出具体到细节的诊断与最小改动方案（严禁教条式“推倒重做”）。
4. **解封人类专家答案并诚实对拍纠偏**：读完视频 B 100% 全片专家点评后，逐条按四档如实评分——**✅ 精准命中 / ⚠️ 部分擦边 / ❌ 严重漏判 / 🚨 过度脑补误判**；把所有 **漏判的二阶实战经验与误判教训** 反哺写入知识库 Playbook，驱动下一轮真正的能力跃迁。

### B. 代码与工程交付反向自审红线
1. **严禁循环自证（No Tautological Assertions）与评测作弊**：
   - 禁止写恒等式断言自欺欺人（例如用 `(1 / sy) * sy == 1` 验证体积守恒，必须直接计算渲染多边形的实际几何面积）。
   - 检索/分类/推理类实战严禁将测试 Query 硬编码进词典或规则来虚报 100% 指标。
2. **领域特定反向自检（Domain-Specific Inverse QA）**：
   - **动画 / 图形 / 视觉渲染类**：落脚帧必须用 **2-Bone Analytical IK** 锁死地面落脚点（验证 `foot_skate_err < 1e-5` 杜绝滑步与悬空）；所有生成的 PNG/GIF/对照条必须逐张调用 `read_file` 肉眼巡检，确保无越界裁剪（Staging）、无文字遮挡曲线、无多姿势叠影、关节无反向折断；对比教学（如一拍一 vs 一拍二）必须在产出中真实呈现，不许只在标题声明。
   - **3D 建模 / 几何节点 / 外部引擎 SDK 类**：离线生成网格时验证面法线外指与非退化拓扑；若本机缺少目标运行时（如无 Blender/Unreal），必须诚实标注为**离线验证草案（Draft）**，并用静态 AST/Stub 或纯数值等价物做可验证测试，绝不假装已在真实引擎跑通。
   - **系统 / 算法 / RAG 类**：必须做端到端真实样本回归与消融对照（Baseline vs 改进版），如实暴露边界失败样本。
