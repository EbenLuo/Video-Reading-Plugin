# Video Reading & Knowledge Synthesis Rules

当用户需要检索、阅读、总结、学习或复盘 YouTube、Bilibili 等视频网站**以及本地视频文件（`.mp4` / `.mov` / `.mkv` / `.webm` 等路径或 `file:///...` URI）**的视频内容时，必须严格遵守以下准则：

1. **全片完整阅读，严禁跳读或凭标题臆测**：
   - 绝不能只看视频标题、简介或前几分钟文稿就总结全片。
   - 本地视频文件直接将文件路径或 `file:///...` URI 传入 `get_video_overview` 与 `prepare_full_video`（零拷贝直读原文件，自动发现同目录 UTF-8/GBK/UTF-16 `.srt`/`.vtt` 或内嵌文本字幕，无字幕自动离线 Whisper 转写）。
   - 调用 `prepare_full_video` 后，若总分段数大于已内联段落，必须通过 `read_video_segment` 从第 `1` 段完整读到最后一段 `N`，确保 100% 覆盖视频首尾全部知识点。

2. **音画同步多模态精读与 v2.5 L3 主动动态导视闭环（文字 + 关键画面 + 动态追踪）**：
   - 教程、公开课、技术分享、评测与实拍类视频的大量核心信息位于 PPT、屏幕代码、公式推导、3D 视口和连续动作画面中。
   - 当 `prepare_full_video(..., goal=...)` 生成了 `storyboards`（3x3 故事板拼图）路径后，必须调用 `read_file` 直接看图浏览画面内容，并结合**屏幕世界模型（Screen States & 洁净终态页集）**与 **v2.2 认知演化摘要（代码 `git-log`、音画数值矛盾、静默反例、UI 状态翻转与白板绘制/擦除顺序）**区分持久工作区、渐进定稿页与过渡帧；对其返回的 `Attention Hints`（建议重点审看清单，含置顶的 `cognitive_conflict`、`uncovered_screen` 关键帧空窗清晰画面、反例/静默操作提示，以及 **v2.5 L3 动态导视热点 `l3_3d_orbit` / `l3_av_impact` / `l3_cross_cut_action` 附带的 `zoom_mode="l3_track"` 建议**）与 `read_video_segment` 中的 **`### 🎯 本段 L3 动态导视焦点`** 应逐条放大/追踪核验或说明跳过理由，切勿默默忽略。
   - 当语音逐字稿疑似错听专有名词、报错码、代码符号，或需要按视觉概念（如无文字图表、3D 网格、红框弹窗）、非语音声学事件（笑声、掌声、键盘/鼠标点击、爆炸/碰撞、引擎声）、事件类型/屏幕状态定向定位时，主动调用跨模态 `search_in_video(video_key, keyword=..., visual_query=..., audio_query=..., event_type=..., state_id=..., use_l3="auto|on|off")` 同时检索逐字稿、全关键帧布局 OCR 文字、SigLIP2 视觉语义、CED-Mini 声学事件、**`l3_action_events.json` 渐进动作/手物交互记忆库（支持 `event_type="hoi" | "3d_orbit" | "cross_cut_reid" | "l3_action" | "occlusion" | "acoustic_impact" | "onset_click"` 或逗号组合如 `"hoi,3d_orbit"`）**与多模态 RRF 融合定位。
   - 当逐字稿提及“看这张图 / 注意这行代码 / 屏幕上的表格”、故事板中某帧文字密集需要放大、或核心操作段存在 `> 20 秒` 视觉空窗时，主动调用 `read_video_segment(..., zoom_timestamps="MM:SS, MM:SS")`（必要时加 `zoom_region` 裁剪局部）按需 HTTP-Range / 本地直读抽取 1080p 高清原画帧并用 `read_file` 查看；比对两帧细微代码/参数/高亮改动时使用 `zoom_mode="diff"` 获取结构化行级 Diff 与前后放大对照图；涉及复杂连续动作/运镜且宿主支持原生视频读取时可用 `zoom_mode="clip"` 导出 1–20s 原生 MP4 切片，或用亚秒级连拍语法（如 `zoom_timestamps="08:47-08:50@0.25"`）生成连拍接触表/运动残影图，遇长代码滚动时利用 `zoom_mode="panorama"` 拼接全景长图；对于实拍/3D 强运镜与跨遮挡/跨切镜目标追踪场景（若本机已启用 L3 GPU Worker，且 `prepare_full_video(..., l3_mode="auto|on")` 已建索引），可使用 `zoom_mode="l3_track"`（`track_entities` 留空或传 `"auto"` 自动启用 4,585 类开放世界无提示发现、`Depth-Anything-V2` 2.5D 深度 3D 纵深遮挡门控与逼近/远离/镜头变焦解耦、实拍双体制手物交互 HOI `[hand]` 与跨切镜视觉 Re-ID 保号，每次完成 `l3_track` 会自动将实测实体、手物交互、3D 纵深与跨切镜轨迹沉淀至 `l3_action_events.json` 供后续检索直命中；也可传 `"person, ball"` 指定词表或 `"person, auto"` 混合追踪）获取相机解耦密集光流、2.5D 深度 + YOLOE-PF + SAM 2.1 实体追踪与每镜头隔离 CoTracker3 长程点轨迹（开放世界原始标签偶有近邻漂移，须结合叠图与逐字稿正名），或用 `zoom_mode="l3_bundle"` 导出含音轨切片 + 0.25x 慢放伴随片 + 接触表 + 结构化 `sidecar.json` 的原生切片包。
   - 画面对比演示中若包含错误示范帧，必须在笔记中明确标注 `（反例）` 并补拍正例定稿帧，杜绝正反例混淆；在精读分段时通过 `read_video_segment(..., prediction="...")` 落实“先猜后看”策略，将预期偏差、撤销回滚与音画反差沉淀至笔记的「意外与坑点（Prediction Errors）」章节。
   - 学习编程、算法、SQL 或命令行推导类视频时，将终态帧中的核心代码与屏幕输出交给 `verify_video_code` 在本地沙箱中实测对拍（若失败或输出不匹配，优先按返回的**自动倒带放大建议**回看原帧纠错）；遇本机缺失的外部引擎/SDK（如 Blender `bpy`、Unreal、CUDA），必须诚实标注为离线语法校验或离线桩草案（`PASS_MOCK_STUB`），严禁假装已在真实宿主引擎跑通。

3. **精确可点击的时间戳溯源与规范/证据门禁**：
   - 在输出笔记、论点、公式或实操步骤时，必须附带可点击直达原视频对应秒数的时间戳链接（如 `[05:24](https://www.youtube.com/watch?v=...&t=324s)`、`[05:24](https://www.bilibili.com/video/BV.../?p=1&t=324)`，**本地视频必须使用标准 `file:///` URI 锚点 `[05:24](file:///D:/path/to/video.mp4#t=324)`，严禁在 Markdown 链接中直接写裸盘符路径 `D:\...`**），且显示时间与 URL `t=` 秒数必须完全一致。
   - 调用 `save_study_note` 后若返回规范门禁或证据门禁警告（时间戳越界/偏差、缺少 Mermaid/费曼自测/行动项，或引用的关键论断在对应时间点音画证据中无支撑），必须立即核查修正并重新保存至零警告。

4. **以“知识内化”为导向而非流水账摘要**：
   - 讨论或学习视频时，优先激活 `video-deep-learning` 技能：打破口语化叙述，重组为逻辑清晰的知识结构图、核心原理拆解、音画图文还原、跨视频对比整合以及费曼自测题，并在完成后通过 `save_study_note` 归档至本地知识库。
