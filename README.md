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

3. **音画同步多模态阅读（看懂 PPT、暗色 IDE、白底手绘线稿与架构图）**
   - 基于 **4×4 分块亮度变化 + Sobel 局部线条边缘增量检测**（同时适配暗色 IDE / 3D 软件录屏与白底细线手绘动画示范）以及全局场景突变检测，自动捕捉关键画面并生成带 `[MM:SS]` 角标的高清帧与 **`3x3` 故事板拼图**；支持 Bilibili 公开 DASH 流无 Cookie 镜像回退与 YouTube 公开 Storyboard 雪碧图回退，杜绝零帧静默失败。
   - 内置 **`read_video_segment(zoom_timestamps=...)` 视觉放大镜与亚秒级高密连拍（Motion Burst）**：支持精确单点或亚秒连拍区间（如 `"08:47-08:50@0.25"`，最低步长 `0.1s`、单次最多 `36` 帧，满 4 帧自动合成 `Motion Burst` 连拍拼图），既看清代码公式也能连贯审看快速动作与 UI 交互。

4. **深度知识复盘、确定性规范门禁与双视频人类专家盲测闭环（Knowledge Vault）**
   - 内置 `video-deep-learning` 技能（含阶段六“双视频人类专家盲测验收与反向自审协议”）与常驻规则，驱动 AI 输出 **逻辑拓扑图（Mermaid）+ 模块化原理解构 + 实战诊断手册 + 可点击时间戳溯源 `[MM:SS](url&t=...)` + 费曼自测题**，并支持找真实人类专家改作业/点评视频做零剧透盲测对拍，暴露深层盲区。
   - 本地持久化知识库（`save_study_note` / `query_study_vault`），归档时自动运行 **确定性规范门禁（Linter）**（自动核算每个 `[MM:SS]` 与 `t=SEC` 秒数一致性、Mermaid 图、费曼自测及行动项完整性），支持非破坏性版本历史备份与中文 2-gram 跨视频检索。

---

## 工作流架构

```mermaid
flowchart LR
    A["用户提问 / 主题或链接"] --> B["search_videos & get_video_overview\n双平台检索 / 多P与章节解析"]
    B --> C["prepare_full_video\n四级全量文稿 + 场景变化抽帧"]
    C --> D["3x3 故事板视觉扫描\n& zoom_timestamps 1080p 放大"]
    C --> E["read_video_segment 1..N\n100% 零遗漏全片精读"]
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
| `prepare_full_video` | 一键拉取全片 `00:00~结尾` 逐字稿（无字幕自动自适应 Whisper 转写）+ 边缘/分块智能关键帧与 `3x3` 故事板 |
| `read_video_segment` | 按段落区间无损读取完整带时间戳逐字稿，并支持 `zoom_timestamps` 单点放大或亚秒级高密连拍拼图（如 `"08:47-08:50@0.25"`） |
| `search_in_video` | 在全片逐字稿中精确定位术语/原话出现的所有时间点与直达链接 |
| `save_study_note` | 将复盘整合后的结构化学习笔记归档至 `Knowledge Vault`，并自动运行时间戳/结构确定性规范门禁 |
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
