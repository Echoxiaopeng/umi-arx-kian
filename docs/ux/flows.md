<!-- Managed with super-ux (ux-contract v5). The HOW layer: inferred from collect web UI. -->

# Flows (inferred)

Provisional profile: LAN robot-lab operator tool; bilingual residue in code;
primary jobs are **record episodes** and **manage datasets**. Approved-by:
agent (delegated Improve, 2026-03-05).

### FLW-01: Enter and collect an episode
- **Traces:** unbacked provisional job — “把双臂示教录成可训 episode”
- **Goal:** operator has a saved episode on disk
- **Entry points:** Hub → 数据采集; deep resume when already in collect mode
- **Success exit:** mode READY/IDLE, episode appears in list, `saved` count +1
- **Onboarding:** none (lab tool)
- **First value:** SCR-02 — live preview + REC controls
- **Task analysis:**
  1. Pick 数据采集 (connect arms)
  2. P 进入拖拽 → C 开始录制 → 操作 → S 保存（或 D 丢弃）
  3. 必要时 X 急停 / Q 退出
- **Flow:**

```mermaid
flowchart TD
  H[Screen: Hub] -->|数据采集| C{连接 OK?}
  C -->|no| H_err[Hub log + stay]
  H_err --> H
  C -->|yes| COL[Screen: Collect]
  COL -->|P Drag| DRAG[state: DRAG]
  DRAG -->|C Start| REC[state: REC]
  REC -->|S Save| SAVING[state: SAVING]
  SAVING -->|ok| COL
  SAVING -->|fail| COL_err[msg + recover]
  COL_err --> COL
  REC -->|D Drop| COL
  COL -->|X E-Stop| HOLD[hold pose]
  HOLD --> COL
  COL -->|Q Quit| H
```

- **Screens traversed:** SCR-01 Hub; SCR-02 Collect (IDLE/READY/DRAG/REC/SAVING/REPLAY)

### FLW-02: Browse and curate episodes
- **Traces:** unbacked — “回看 / 删除 / 裁剪已有数据”
- **Goal:** dataset directory curated without arm connection
- **Entry:** Hub → 数据管理
- **First value:** SCR-03 Viewer with episode list
- **Flow:**

```mermaid
flowchart TD
  H[Screen: Hub] -->|数据管理| V[Screen: Viewer]
  V -->|选 episode| PREV[preview + chart]
  V -->|Delete| CONF[confirm] --> V
  V -->|库管理| LIB[Screen: Library]
  V -->|内容浏览| BR[Screen: Browse]
  LIB -->|合并所选| MER[Screen: Merge]
  MER --> LIB
  LIB -->|Esc| V
  BR -->|Esc| V
  V -->|返回入口| H
```

- **Screens traversed:** SCR-01, SCR-03, SCR-04, SCR-05, SCR-06
