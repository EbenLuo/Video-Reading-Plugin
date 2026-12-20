# Video Reading & Knowledge Synthesis Plugin (`video-reading-plugin`)

<p align="center">
  <img src="assets/logo.svg" width="112" height="112" alt="Video Reading Plugin Logo" />
</p>

一个专为 **Antigravity**（及兼容 MCP 客户端）打造的全片视频深度精读与知识内化插件。让 AI 能够独立检索 **YouTube** 与 **Bilibili（B站）** 视频，**从头到尾 100% 阅读整部视频（全量文稿 + PPT/代码/图表视觉关键帧）**，并通过体系化的复盘框架将视频内容内化为结构化知识库。

---

## 核心特性

1. **双平台独立检索与勘探（无需配置 API Key）**
   - 原生支持 **Bilibili** 与 **YouTube** 搜索（`search_videos`），自动识别 B站**多P合集课程目录**（`pages`）、原生章节时间轴（`chapters` / `view_points`）以及视频简介时间轴。
   - 支持标准链接、`b23.tv` / `youtu.be` 短链、纯 `BV` 号或 YouTube 视频 ID。

2. **四级无损全片文稿引擎（拒绝截断，无字幕也能读）**
   - **Tier 1**: YouTube 原生人工/自动字幕高速提取（`youtube-transcript-api`）
   - **Tier 2**: Bilibili CC / AI 字幕提取
   - **Tier 3**: `yt-dlp` 全站多格式字幕解析与滚动字幕智能去重
   - **Tier 4**: **离线 `faster-whisper` 自适应语音转写自动兜底（`whisper_model="auto"`）** —— 英文视频自动选用 `base.en`、10 分钟内中文视频选用 `small`、长视频选用 `base` 并结合强化简体中文提示词，即使无外挂字幕也能在本地完成全片高精度词级时间戳转写。
   - 按章节/时间窗口切分为无损段落（`1..N`），确保数小时公开课也能 **100% 完整精读**。

3. **v1.9 动态视觉、屏幕世界模型、跨模态视频检索与代码执行验证闭环**
   - **单遍顺序 1fps 全片扫描 + 硬字幕自动降权**：顺序单遍解码全片构建 `visual_timeline`（≤90 分钟视频默认 1fps），自动识别底部高频闪烁的硬字幕带并降权，防止硬字幕烧掉关键帧预算。
   - **屏幕世界模型与 PPT/白板渐进终态去重（Screen World Model）**：通过动态画布掩膜（自动剥离 IDE/Blender/Krita 等软件的静态边框与工具栏）与路径单调性增量判定，将同一页分步弹出的 PPT / 逐步绘制的白板自动推进并折叠为**切页前完整定稿帧**，把省出的帧预算回填给未覆盖的新内容；同时将全片聚类为持久屏幕状态（`S1..SK`），输出**状态目录、状态切换脉络与洁净终态页集（Clean Final-State Deck）**，并在音画交织稿中为每帧标注所属状态与 `渐进终态` 时间跨度。
   - **动态视觉事件分类、空窗盲区雷达与多样性配额 Attention Hints**：自动识别全屏切换（`scene_cut`）、回到旧画面（`revisit`）、垂直滚动（`scroll`）、连续动作（`continuous_motion`）、局部变化（`local_change`）、无讲解连续操作（`silent_active`）以及关键帧空窗内的未覆盖清晰画面（`uncovered_screen`，精准捕获 1.5–5s 闪现页/弹窗/板书并剔除渐进半成品），并与逐字稿中的指示词（`deictic`）、自我纠正/反例（`correction`）、强调词（`emphasis`）融合；按实际 `zoom` 窗口去重并实施高信号类别保底配额，杜绝 `continuous_motion` 霸榜，输出附带可执行 `zoom_timestamps` 的 **Attention Hints（建议重点审看清单）**。
   - **跨模态视频内检索（逐字稿 + 洁净终态离线 OCR + 视觉事件/屏幕状态直查）**：`search_in_video` 升级为跨模态检索——除搜索语音逐字稿外，首次视觉检索时自动对「洁净终态页集」懒建立离线本地 OCR 索引（优先 `RapidOCR` ONNX，Windows 兜底原生 `Windows.Media.Ocr`）并持久化缓存至 `session.json`（后续毫秒级命中），彻底解决 ASR 听错专有名词、报错码、代码标识符、公式或医学/工程术语导致的检索盲区；同时支持 `event_type`（直查全片 `correction` / `silent_active` / `scroll` / `uncovered_screen` 等事件）与 `state_id`（直查 `S#` 持久状态详情）。
   - **意外度贪心选帧、回访去重与差异框故事板**：以全局视觉新颖度 + 局部平台覆盖度 + 稳定态偏好 + 时间均匀分散取代等距丢弃；自动过滤回到旧画面的近重复帧；每张关键帧同时保存干净原图与 **2px 琥珀色无遮挡差异框版本（`_delta.jpg`）** 并用于 `3x3` 故事板，扫一眼即知“相对上一帧改了哪里”；仍完整保留 Bilibili 公开 DASH 流与 YouTube Storyboard 雪碧图回退。
   - **运动残影轨迹图（Motion Composite / Drawing Order）与滚动全景拼接（Scroll Panorama）**：`read_video_segment` 新增 `zoom_mode="auto" | "motion" | "panorama" | "frames"`：
     - 对 `>= 3` 帧单一主体连续动作，自动合成 **蓝（起点）→ 青 → 黄 → 红（终点）时间色带洋葱皮残影图** + 质心轨迹点距与结构化方向/节奏/平直度遥测；对累积细线绘制（板书/白板/手绘）自动切换为 **Drawing Order 绘制顺序图**；内置**可信度门禁（Reliability Gate）**，遇到全局镜头推拉、碎片化多面板 UI 或文字编辑时在 `auto` 模式下自动省略误导性残影并引导直接看 `Motion Burst` 连拍；
     - 对长代码/长文档/终端输出连续滚动区间，自动分离滚动视口、裁除顶部粘性栏与底部固定状态栏/硬字幕，以全重叠 NCC 校验支持大步幅（可达 ~80% 视口高度）并无缝拼接为**单张滚动全景长图**（左侧附 `[MM:SS]` 时间标尺），大幅减少翻帧读图次数。
   - **音画交织稿与时空双维度放大镜**：`read_video_segment` 默认以 `layout="interleaved"` 输出逐字稿、视觉事件流、Unicode 活跃度曲线与关键帧交织时间线（可传 `layout="classic"` 还原旧版）；配合 `zoom_timestamps`（单点 / 亚秒连拍 `"08:47-08:50@0.25"`）与 **`zoom_region` 空间区域放大**（支持 `"右下"`、`"中央"` 或归一化 `"x0,y0,x1,y1"` 裁剪 1080p 代码/公式区）。
   - **编程/算法视频代码执行验证闭环（`verify_video_code`）**：内置受限本地沙箱支持 **`python`**（AST 安全守卫 + 隔离进程 + 自动剥离 `>>>` 交互提示符与末行表达式回显）、**`sql`**（SQLite `:memory:` 内存库直跑并表格输出）与 **`javascript`**（Node.js 沙箱），自动将实际输出与视频屏幕 `expected_output` 做精确或四舍五入数值容差对拍（`PASS` / `PASS_NUMERIC` / `MISMATCH`）；遇本机缺失的外部宿主 SDK（如 Blender `bpy`、Unreal、CUDA）诚实返回 `UNAVAILABLE_RUNTIME`（已完成 AST 静态校验）并支持 `mock_setup` 显式标注离线桩草案（`PASS_MOCK_STUB`），验证记录自动关联时间戳深链并持久化至 `session.json`。

4. **先猜后看深度学习、确定性规范门禁与双视频人类专家盲测闭环（Knowledge Vault）**
   - 内置 `video-deep-learning` 技能（含「先猜后看 Predict–Verify」协议、Attention Hints 逐条核验与阶段六“双视频人类专家盲测验收与反向自审协议”）与常驻规则，驱动 AI 输出 **逻辑拓扑图（Mermaid）+ 模块化原理解构 + 意外与坑点（Prediction Errors）+ 实战诊断手册 + 可点击时间戳溯源 `[MM:SS](url&t=...)` + 费曼自测题**，并支持找真实人类专家改作业/点评视频做零剧透盲测对拍，暴露深层盲区。
   - 本地持久化知识库（`save_study_note` / `query_study_vault`），归档时自动运行 **确定性规范门禁（Linter）**（自动核算每个 `[MM:SS]` 与 `t=SEC` 秒数一致性、Mermaid 图、费曼自测及行动项完整性，并附非阻断「意外与坑点」深度提示），支持非破坏性版本历史备份与中文 2-gram 跨视频检索。

---

## 工作流架构

```mermaid
flowchart LR
    A["用户提问 / 主题或链接"] --> B["search_videos & get_video_overview\n双平台检索 / 多P与章节解析"]
    B --> C["prepare_full_video\n四级全量文稿 + 1fps 动态时间线\n+ 意外度选帧与 Attention Hints"]
    C --> D["3x3 差异框故事板扫描\n& zoom_timestamps / zoom_region 放大"]
    C --> E["read_video_segment 1..N\n音画交织稿 + 视觉活跃度曲线"]
    D --> F["video-deep-learning 深度复盘\n知识图谱 + 音画还原 + 费曼自测"]
    E --> F
    F --> G["Knowledge Vault 本地知识库\n跨视频知识整合与长期复习"]
```

---

## 快速安装（全局安装）

### 方式一：一键脚本全局安装（推荐）

**Windows (PowerShell):**
```powershell
git clone https://github.com/EbenLuo/Video-Reading-Plugin.git
cd Video-Reading-Plugin
powershell -ExecutionPolicy Bypass -File .\install.ps1
```

**macOS / Linux:**
```bash
git clone https://github.com/EbenLuo/Video-Reading-Plugin.git
cd Video-Reading-Plugin
chmod +x install.sh && ./install.sh
```

### 方式二：直接克隆到 Antigravity 全局插件目录

```bash
# Windows: %USERPROFILE%\.gemini\config\plugins\video-reading-plugin
# macOS / Linux: ~/.gemini/config/plugins/video-reading-plugin
git clone https://github.com/EbenLuo/Video-Reading-Plugin.git ~/.gemini/config/plugins/video-reading-plugin
pip install -r ~/.gemini/config/plugins/video-reading-plugin/requirements.txt
```

安装完成后，Antigravity 会自动发现并加载插件（可在 **Customizations -> Plugins** 或 **MCP Servers** 面板查看 `video-reading-plugin` 状态）。

---

## MCP 工具一览

| 工具名称 | 功能说明 |
| :--- | :--- |
| `search_videos` | 在 Bilibili、YouTube 或双平台同时搜索教程与公开课视频 |
| `get_video_overview` | 查看视频详情、B站分P合集目录（`pages`）、章节时间轴与可用字幕轨 |
| `prepare_full_video` | 一键拉取全片 `00:00~结尾` 逐字稿（无字幕自动 Whisper 转写）+ 1fps 视觉事件流、屏幕世界模型（`S1..SK` 与洁净终态页集）、差异框 `3x3` 故事板与多样性配额 `Attention Hints` |
| `read_video_segment` | 按段落无损读取**音画交织稿**与视觉活跃度曲线，支持 `zoom_timestamps`（单点/亚秒连拍）、`zoom_region` 无遮挡空间放大，以及 `zoom_mode` 自动合成**运动残影轨迹图**与**滚动全景长图** |
| `search_in_video` | 跨模态视频内检索：同时搜索语音逐字稿与洁净终态画面离线 OCR 文字，并支持按 `event_type`（视觉事件/锚点）与 `state_id`（屏幕状态）精准定位 |
| `verify_video_code` | 在受限本地沙箱（AST + 内核级权限钩子）中校验并运行从视频提取的 `python` / `sql` / `javascript` 代码，与画面输出做精确或数值容差对拍，诚实处理缺失外部 SDK（支持 `mock_setup` 离线草案） |
| `save_study_note` | 将复盘整合后的结构化学习笔记归档至 `Knowledge Vault`，并自动运行时间戳/结构确定性规范门禁与代码验证提示 |
| `query_study_vault` | 检索或读取历史视频学习笔记，支持中文 2-gram 模糊搜索与跨视频对比复盘 |

---

## 使用示例（Prompt Examples）

- **自主找课并精读**：
  > “帮我在 B站 和 YouTube 找一个讲透 FlashAttention 原理的高质量视频，从头到尾完整读完全片和 PPT 图示，给我做一份带时间戳和费曼自测题的深度复盘笔记。”
- **指定视频 / B站多P课程研读**：
  > “完整阅读 `BV1xx411c7mD` 的第 1P 和第 2P，注意把视频里敲的核心代码和架构图也整理出来，并保存到知识库。”
- **跨视频知识整合**：
  > “把知识库里我最近学的三篇关于 RAG 切片与检索优化的视频笔记整合起来，画一张总体的知识架构图并对比各个方案的优缺点。”

---

## 可选进阶：登录态 Cookie 支持

对于部分需要登录才能下发 B站 AI 字幕或更高清画质的视频，工具支持按需传入：
- `cookie_file`: 导出的 Netscape 格式 `cookies.txt` 路径（推荐，最稳定）；也可写入 `${PLUGIN_DATA}/config.json`（`{"cookie_file": "D:/path/to/cookies.txt"}`）持久化生效；
- `cookies_from_browser`: 浏览器名称（如 `"firefox"`, `"edge"`, `"chrome"`）。

---

## License

[MIT License](./LICENSE) © EbenLuo
