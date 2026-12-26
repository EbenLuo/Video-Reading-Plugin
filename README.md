# Video Reading & Knowledge Synthesis Plugin (`video-reading-plugin`)

<p align="center">
  <img src="assets/logo.svg" width="112" height="112" alt="Video Reading Plugin Logo" />
</p>

一个专为 **Antigravity**（及兼容 MCP 客户端）打造的全片视频深度精读、主动动态导视与知识内化插件（**v2.5.0**）。让 AI 能够独立检索 **YouTube**、**Bilibili（B站）** 视频或零拷贝直读**本地视频文件（`.mp4/.mov/.mkv/.webm`）**，**从头到尾 100% 阅读整部视频（全量文稿 + PPT/代码/图表关键帧 + L3 主动动态导视与开放世界手物交互追踪）**，并通过体系化的复盘框架将视频内容内化为结构化知识库。

---

## 核心特性

1. **双平台独立检索 + 本地视频文件零拷贝直读（无需配置 API Key）**
   - 原生支持 **Bilibili** 与 **YouTube** 搜索（`search_videos`），自动识别 B站**多P合集课程目录**（`pages`）、原生章节时间轴（`chapters` / `view_points`）以及视频简介时间轴。
   - **v2.5 本地视频一等公民支持（`platform="local"`）**：直接传入本地视频路径（如 `D:\videos\lecture.mp4`、含空格/`#` 文件名）或 `file:///...` URI，全程零网络请求、零大文件拷贝，自动解析容器时长/分辨率/内嵌章节与内嵌文本字幕（自动过滤 PGS/DVD 位图字幕并精准解析 `mov_text` 头部），智能加载同目录 UTF-8 / GBK / UTF-16 `.srt`/`.vtt` 字幕（视频或外挂字幕修改后自动感知失效刷新），并生成规范可点击 `[MM:SS](file:///...#t=SEC)` 时间戳深链（直通 `save_study_note` 规范与证据门禁）。
   - 支持标准链接、`b23.tv` / `youtu.be` 短链、纯 `BV` 号、YouTube 视频 ID 及本地媒体路径。

2. **四级无损全片文稿引擎（拒绝截断，无字幕也能读）**
   - **Tier 1**: YouTube 原生人工/自动字幕高速提取（`youtube-transcript-api`）
   - **Tier 2**: Bilibili CC / AI 字幕提取
   - **Tier 3**: `yt-dlp` 全站多格式字幕解析与滚动字幕智能去重
   - **Tier 4**: **离线 `faster-whisper` 自适应语音转写自动兜底（`whisper_model="auto"`）** —— 英文视频自动选用 `base.en`、10 分钟内中文视频选用 `small`、长视频选用 `base` 并结合强化简体中文提示词，即使无外挂字幕也能在本地完成全片高精度词级时间戳转写。
   - 按章节/时间窗口切分为无损段落（`1..N`），确保数小时公开课也能 **100% 完整精读**。

3. **v2.5 主动动态导视闭环（Active Foveation）、Pillar 2.5D 单目深度纵深解耦与双轨开放世界认知引擎**
   - **v2.5 L3 主动动态导视闭环（Active Foveation Loop & Progressive Action Memory）**：彻底打通 Tier-1 全片扫描、Tier-2 定点深追与跨模态检索的认知闭环——① **Tier-1 多信号时间热点发现**：融合相机补偿残差运动/逐帧对极 3D 视差环绕、SigLIP 2 语义新奇度峰值、CED-Mini 物理声学冲击与声画瞬态点击、中英口述指示词及快速多切镜动作蒙太奇，自动产出 4–10s 高价值动态热点（`l3_3d_orbit` / `l3_av_impact` / `l3_cross_cut_action` / `l3_dynamic_action`），主动注入 `prepare_full_video` 的 `Attention Hints`（附就绪 `zoom_mode="l3_track"` 指令与动态目标 `+0.12` 加权）及 `read_video_segment` 的 **`### 🎯 本段 L3 动态导视焦点`**（既有 `v2.4` 缓存亦可在 `< 25 ms` 内纯 CPU 无损升级，免重复跑 GPU）；② **渐进动作与手物交互记忆库（`l3_action_events.json`）**：每次完成 `zoom_mode="l3_track"` 实测追踪，自动将开放世界实体、`[hand]` 手物交互帧数/方向、3D 纵深逼近/远离状态、跨切镜 Re-ID 与遮挡恢复记录原子持久化至会话库（重跑 Tier-1 严格保留已实测 Tier-2 记录）；③ **毫秒级中英双语动作检索与 5 模态 RRF 融合**：`search_in_video` 支持 `event_type="hoi" | "3d_orbit" | "cross_cut_reid" | "l3_action" | "occlusion" | "acoustic_impact" | "onset_click"`（及 `"hoi,3d_orbit"` 组合）与 50+ 组中英实体/动作概念互搜（如 `"滑板"` ↔ `"skateboard"`、`"步枪"` ↔ `"assault rifle"`、`"手物交互"` ↔ `"hoi"`），主机侧 `< 1 ms` 优先返回实测 Tier-2 轨迹并与 Worker 侧 SigLIP 2 NaFlex + CED-Mini + OCR/逐字稿做多模态 RRF 融合。
   - **v2.5 Pillar 2.5D 单目相对深度与 3D 纵深消歧引擎（`Depth-Anything-V2-Small` BF16，`<= 340 MB` VRAM）**：① **3D 深度层手物交互遮挡门控**：在局部接触斑块上核算 `|Z_hand - Z_obj|`，精准剔除 2D 投影下前景挥手掠过深层背景墙柜/路过卡车的伪触碰误报；② **真实 3D Z 轴位移与 2D 光学变焦解耦**：基于静态背景仿射深度对齐与多跳背景光流缩放补偿，严格区分真实 **`approaching`（逼近镜头）** / **`receding`（远离镜头）** 与纯镜头变焦 **`camera_zoom_only`**；③ **2.5D 深度凸出前景种子救回**：融合局部形态学深度顶帽凸出与残差光流，救回伪装色/水花网格遮挡下的运动前景实体。
   - **v2.4 开放世界无提示发现、实拍双体制 HOI 与跨切镜视觉 Re-ID（L3 GPU Worker）**：`read_video_segment(..., zoom_mode="l3_track")` 在 `track_entities` 留空或传 `"auto"` 时无需提前猜测物体名词——① **4,585 类免文本编码器开放发现**（`yoloe-26s-seg-pf.pt` + `retina_masks=True`，离线无缝降级 `yoloe-11s-seg.pt`）融合相机解耦残差光流（`RAFT-Small`）与延迟合批 `SAM 2.1` 零种子兜底；② **实拍双体制手物交互（HOI）**：CPU 零显存 `MediaPipe HandLandmarker`（全图 + `256×256` 腕部裁剪）与 `yolo26n-pose.pt`（17 关键点安全限幅腕部外推）双轨检手，结合 Pre/Post-SAM2 像素掩码接触、双向面积加权人体判定、单手 2D 遮挡竞争消歧、全局多帧背景板审计、**3D 人-物运动学耦合门禁**（拦截逆向交叉路过、摇镜大背景与远离静物）以及 `Sam2Model` 单点偏置安全网；③ **每镜头隔离 CoTracker3 + 零抖动三阶段调度**：多镜头全查询/均匀网格均按 `shot_id` 强制可见性隔离，GPU 384px 原生限幅峰值 `<= 1.65 GB`，`RAFT + Pose + YOLOE-PF + SAM 2.1 + SigLIP 2` 全程 `<= 828 MB` 且 10/10 GPU 异常路径零滞留显存回收；④ **实拍 57 条 DAVIS 视频实机验收**：既有对抗基准 `eval_v23` 达 **`18/19 (94.7%)`**（同类异体 `4/4` 零误并），开放世界实拍 HOI 基准 `eval_v24` 达 **`14/17 (82.4%)`**（C1 通过项 100% Rank-1），19 条零重叠扩展盲测集达 **`18/19 (94.7%)`**，全部 **9/9 空手负例序列达成 `0` 误报**。*诚实边界*：实拍 HOI 主要覆盖可见人体、半身或含局部手臂的实拍场景（纯第一人称边缘裁切无躯干大裸手、躯干完全遮挡持物及极远景帆后微缩手仍受单目 2D 与轻量手检上限约束）；开放世界 4,585 类原始标签偶有近邻漂移，由上层 VLM 结合叠图与逐字稿完成最终语义正名。
   - **毫秒级认知演化引擎（`cognitive_loop`）**：纯 CPU 离线自动抽取视频动态演变——① **代码演变 `git-log` 与撤销回滚检测**（追踪变量值时序变化及犹豫撤销）；② **中英双语音画矛盾与静默反例自动报警**（对比口述参数与屏幕 OCR 数值，检测“嘴上安抚但屏幕报错”的静默反例并置顶至 `Attention Hints`）；③ **微 UI 阶跃感知与白板/GUI 时间线**（5 帧 RGB 阶跃检测捕捉静默勾选框与下拉菜单切换，结合模糊 OCR 容错还原 `OFF -> ON` / `JSON -> CSV` 顺序、白板节点绘制先后及同画布被擦除错边）；④ **光标悬停犹豫检测**（区分真点击 `click_hotspot` 与悬停未点 `hover_hesitation`）。
   - **目标驱动与先猜后看行动闭环**：`prepare_full_video(..., goal="...")` 按学习目标动态加权注意力提示；`read_video_segment(..., prediction="...")` 支持在读片前显式记录预期并与真实音画对照；`verify_video_code` 运行/对拍失败时自动生成精准倒带放大建议；`save_study_note` 新增**证据内容门禁（Evidence Linter）**，自动拦截越界捏造时间戳并提示缺乏音画支撑的技术论断。
   - **按需 1080p HTTP-Range 定点抽帧与原生 MP4 短视频切片直通（零整片 1080p 重下）**：`extract_precision_frames` 采用「本地 1080p → PyAV 原生 HTTP-Range 1080p 定点拉取 → 本地 720p 秒级兜底」三级零整片下载策略（38 分钟视频定点抽 5 帧仅传 `~2 MB`、`0.85s`，无需外部 `ffmpeg`）；`read_video_segment` 新增 `zoom_mode="clip"`，可导出 `1–20s` 原生 H.264 `.mp4` 动态短视频切片供支持原生视频输入的宿主 VLM 直看。
   - **全关键帧 ONNX 提速布局感知 OCR + 本地多语种 SigLIP2 视觉语义搜图**：`search_in_video` 全面升级——① 调优 ONNX CPU 内存池与线程数 + 跨帧静态文本框复用（单帧提速 `2.3×–2.7×`），覆盖全关键帧并保留归一化坐标与 `zoom_region` 推荐，内置 `l/1`、`O/0`、`rn/m` 形近折叠与模糊容错；② 新增 `visual_query` 本地量化 **SigLIP 2 ONNX** 中英文视觉语义搜图（零 PyTorch，帧向量 `.npz` 仅 `~46 KB`，重复查询 `<30ms`），可按视觉概念直搜无文字图表、3D 线框、棋盘格贴图或红色报错弹窗，且在逐字稿与 OCR 零命中时自动离线兜底。
   - **全分辨率 RGB/HSV 结构化区域代码/UI 文本 Diff 与光标点击追踪**：`read_video_segment` 新增 `zoom_mode="diff"`（且 `auto` 模式对 2 帧局部对比自动触发），直接在 720p/1080p 全分辨率 RGB + HSV 上捕捉单字符改动（`- → +`、`k=60 → 10`）与等亮度红绿状态灯/高亮变化，仅对局部变化裁片跑 OCR 输出标准 `unified diff` 与前后放大对照图；并在静态屏幕连拍中追踪光标轨迹与因果点击热点。
   - **长视频自适应预算与分层时空索引（Chapter → States → Events）**：默认 `max_keyframes=0` 自动按时长缩放预算（≤15m `30` 帧 / 15–35m `42` 帧 / 35–75m `54` 帧 / >75m `66` 帧），同步放宽 `Attention Hints`（`8→12→16`）与状态转移上限（`96` 条），并在 `prepare_full_video` 与 `read_video_segment` 输出每段专属的屏幕状态脉络与本段重点审看清单，彻底消除 30–120 分钟长视频后半程失忆。
   - **屏幕世界模型、差异框故事板、运动残影/滚动全景与代码执行验证闭环**：保留 v1.5–v1.9 全部硬核能力——动态画布掩膜（含 `<5%` 短时弹窗抢救）、防 IDE 底部终端误判的硬字幕检测、Whisper 词级时间戳锚点、PPT/白板渐进终态折叠、光流正交相机运动诊断、锚点链式防漂移滚动全景拼接，以及 `verify_video_code`（Python AST + CPython 审计钩子 / SQLite `:memory:` / Node `--permission`）沙箱对拍验证。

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

### 可选进阶：启用 L3 通用动态视觉 GPU Worker（方案一：双环境主从解耦）

默认安装为**纯 CPU 轻量版（Python 3.13 + ONNX）**，零 GPU 依赖，日常 PPT/代码/屏幕教学视频零显存开销秒开。  
若你的机器配备 NVIDIA GPU（已验证 RTX 5070 Blackwell `sm_120` + PyTorch CUDA 13.0）并希望解锁**实拍视频、3D 运镜解耦、非语音声学事件（CED-Mini）、开放词表跨遮挡实体追踪（YOLOE + SAM 2.1）与长程点追踪（CoTracker3）**：

1. **创建独立 Python 3.12 L3 虚拟环境**（绝不污染 Python 3.13 主插件环境；需已安装 `git` 用于拉取锁 commit 的 `cotracker` 与 `clip` 源码依赖）：
   ```powershell
   # 使用系统 Python 3.12 创建隔离虚拟环境，安装 PyTorch cu130、L3 依赖并预拉取 ~55.7 MB v2.4 可选权重
   powershell -ExecutionPolicy Bypass -File .\install.ps1 -EnableL3
   ```
   或直接指向已建好的 Python 3.12 `.venv-l3` 解释器（升级时自动保留既有 `l3_config.json`）：
   ```powershell
   powershell -ExecutionPolicy Bypass -File .\install.ps1 -L3Python "C:\path\to\.venv-l3\Scripts\python.exe"
   ```
   如需自检或离线预下载 v2.4 可选权重（`yoloe-26s-seg-pf.pt`、`yolo26n-pose.pt`、`hand_landmarker.task`，合计 `~55.7 MB`；可通过环境变量 `L3_DATA_DIR` 自定义数据与权重目录）：
   ```powershell
   # 仅检查本地权重状态（零网络请求，配合 --strict 可用于 CI/安装校验）
   python -m server.l3.weights_fetch --check
   # 手动一次性预下载权重至 <L3_DATA_DIR>/weights
   python -m server.l3.weights_fetch
   ```
2. **智能分流与优雅降级**：
   - `prepare_full_video(..., l3_mode="auto")` 自动识别视频类型：PPT/IDE/代码教学视频走路线 A（0 显存）；实拍/高运动/3D 视频按需拉起独立 Python 3.12 L3 GPU Worker。
   - `search_in_video(..., audio_query="掌声/爆炸/笑声/键盘", use_l3="auto")` 支持非语音声学事件与多模态 RRF 融合定位。
   - `read_video_segment(..., zoom_timestamps="01:10-01:16", zoom_mode="l3_track", track_entities="auto")` 启动 Tier-2 相机解耦光流（RAFT）+ 4,585 类开放世界无提示发现（YOLOE-26s-seg-pf）与实拍双体制 HOI（MediaPipe + YOLO26n-Pose + 3D 运动学耦合）+ SAM 2.1 跨遮挡追踪 + 跨切镜 SigLIP 2 Re-ID 保号 + 每镜头隔离 CoTracker3 长程点追踪 + 原生带音轨 MP4 / `0.25x` 慢放 / 全跨度联系表切片包（`sidecar.json` 透出 `detector_backend` 与 `hoi_backend`）。
   - 若环境无 Python 3.12 或无 CUDA GPU（或设置环境变量 `L3_PYTHON_EXE=off`），所有工具均自动无缝回退至路线 A，零报错、零启动开销；若缺少 v2.4 可选权重则严格离线不阻塞、自动降级至 `yoloe-11s-seg.pt`。

---

## MCP 工具一览

| 工具名称 | 功能说明 |
| :--- | :--- |
| `search_videos` | 在 Bilibili、YouTube 或双平台同时搜索教程与公开课视频 |
| `get_video_overview` | 查看在线视频或**本地视频文件（`.mp4/.mov/.mkv/.webm` / `file:///...`）**详情、B站分P合集目录（`pages`）、章节时间轴与可用字幕轨 |
| `prepare_full_video` | 一键拉取全片 `00:00~结尾` 逐字稿（支持在线字幕、本地同目录 UTF-8/GBK/UTF-16 `.srt`/`.vtt`、内嵌文本字幕及词级时间戳 Whisper 转写）+ 自适应预算关键帧、分层时空导航、屏幕世界模型（`S1..SK`）、认知演化摘要、差异框 `3x3` 故事板与**融合 L3 动态热点的自适应 `Attention Hints`**；支持 `goal` 学习目标加权与 `l3_mode="auto" \| "on" \| "off"` 智能分流至可选 L3 GPU Worker |
| `read_video_segment` | 按段落无损读取**音画交织稿**、本段状态/重点审看与 **`### 🎯 本段 L3 动态导视焦点`**，支持 `prediction` 先猜后看对照、1080p `zoom_timestamps`（含跨小时边界区间）、`zoom_region` 空间放大、悬停犹豫/点击热点追踪，以及 `zoom_mode="auto" \| "diff" \| "clip" \| "motion" \| "panorama" \| "frames" \| "l3_track" \| "l3_bundle"`（`l3_track` 完成后自动持久化实测实体/HOI/Re-ID 至 `l3_action_events.json`） |
| `search_in_video` | 跨模态视频内检索：同时搜索语音逐字稿、全关键帧布局感知离线 OCR、本地多语种 **SigLIP2** 视觉语义搜图（`visual_query`）、可选 L3 非语音声学事件（`audio_query`）、**L3 渐进动作与手物交互记忆库（`event_type="hoi" \| "3d_orbit" \| "cross_cut_reid" \| "l3_action" \| "occlusion" \| "acoustic_impact" \| "onset_click"` 或组合 `"hoi,3d_orbit"`）**与多模态 RRF 融合（`use_l3`），以及路线 A `event_type` / `state_id` 定向定位 |
| `verify_video_code` | 在受限本地沙箱（AST + 内核级权限钩子）中校验并运行从视频提取的 `python` / `sql` / `javascript` 代码，与画面输出做精确或数值容差对拍，失败时自动生成倒带放大核验指令，诚实处理缺失外部 SDK（支持 `mock_setup` 离线草案） |
| `save_study_note` | 将复盘整合后的结构化学习笔记归档至 `Knowledge Vault`，并自动运行时间戳/结构确定性规范门禁与**证据内容门禁（Evidence Linter）** |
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
