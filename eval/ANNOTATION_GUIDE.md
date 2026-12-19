# 评测标注指南（AI 起草版）

目的：为每个评测视频建立**独立于插件抽帧逻辑**的标准答案，用于衡量 v1.4 / v1.5 的关键帧质量与动态理解能力。

## 输入（只允许使用这些）

| 文件 | 说明 |
|---|---|
| `eval-media/scan/<key>/sheets/sheet_*.jpg` | 均匀 3 秒一帧的 5×5 接触表（与插件逻辑无关） |
| `eval-media/scan/<key>/transcript.txt` | 带时间戳的完整逐字稿 |
| `eval-media/scan/<key>/info.json` | 标题、时长、章节 |
| `python eval/grab_frame.py <key> <秒数>` | 需要精确确认时抽单帧（720p） |

> [!CAUTION]
> **禁止查看任何插件产出**：`plugin_data*`、`eval-media/runs/`、插件缓存中的 `storyboards/keyframes`。否则标注会偏向 v1.4 的选帧结果，评测失效。

## 输出：`eval/annotations/<key>.json`

```json
{
  "video_key": "bilibili_xxx_p1",
  "annotator": "ai-draft",
  "review_status": "unreviewed",
  "key_moments": [
    {
      "id": "KM01",
      "window": [132.0, 141.0],
      "type": "final_state",
      "importance": 3,
      "desc": "RRF 公式完整呈现：score(d)=Σ1/(k+rank)",
      "evidence": "sheet_002 02:18-02:27；逐字稿'一个文档的得分等于…'"
    }
  ],
  "dynamic_questions": [
    {
      "id": "Q1",
      "category": "order",
      "question": "讲者先展示 BM25 的问题还是向量检索的问题？",
      "answer": "先向量检索（01:06），后 BM25（01:26）",
      "answer_window": [66.0, 90.0],
      "why_dynamic": "需要知道两个画面出现的先后，单帧和逐字稿都不足以确定"
    }
  ]
}
```

## 关键时刻（key_moments）定义

**一个时间窗口，学习者必须看到此时画面，才能获得逐字稿里没有的信息。**

`window` = 该画面状态**可见且正确**的时间区间（例如：幻灯片最后一个元素出现 → 切走之前）。最短 1 秒；以 3 秒接触表精度即可，必要时用 `grab_frame.py` 精确确认。

| type | 含义 |
|---|---|
| `final_state` | 幻灯片/板书/代码/模型某一步的**完成态** |
| `deictic` | 讲者说"看这里/这一行/如图"时所指的画面 |
| `correction` | 错误示范、改错、撤销（反例） |
| `silent_operation` | 无讲解的连续操作 |
| `motion` | 只有看运动才能理解的演示（动画、拖拽、物理过程） |
| `transient` | 短暂出现即消失的信息（弹窗、报错、一闪而过的菜单） |
| `other` | 其他 |

`importance`：3 = 不看就学不会；2 = 重要细节；1 = 辅助。

**数量**：约每 2 分钟 1 个，最少 8 个、最多 20 个。必须覆盖视频首尾全程；如果存在，至少各包含 1 个 `deictic`、`correction`、`silent_operation`、`motion`。

## 动态题（dynamic_questions）定义

每个视频 5 道。**单看任何一帧、或只读逐字稿都无法回答**的问题。类别：

`order`（先后顺序）· `change`（改了什么）· `location`（在画面哪里发生）· `correction`（哪里改错/撤销）· `silent`（无讲解时做了什么）· `motion`（运动过程/节奏）

每题给出标准答案与 `answer_window`。

## 已知局限

- 接触表为 3 秒间隔，短于 3 秒的瞬时事件可能漏标（必要时用 `grab_frame.py` 补查）。
- 标注为 AI 起草，`review_status` 保持 `unreviewed`，直到人工审核。
