<!-- Managed with super-ux (ux-contract v5). Design map for collect web UI. -->

## Index
| ID | Screen | Used by | Figma | Status | Coverage |
|----|--------|---------|-------|--------|----------|
| SCR-01 | Hub | FLW-01, FLW-02 | none | built | `web/collect_zmq/index.html` `#hubPage` |
| SCR-02 | Collect | FLW-01 | none | built | `#mainWrap` + `#collectRow` |
| SCR-03 | Viewer | FLW-02 | none | built | `body.viewer-mode` + `#episodePanel` |
| SCR-04 | Library | FLW-02 | none | built | `#libraryPage` |
| SCR-05 | Episode browse | FLW-02 | none | built | `#episodeBrowsePage` |
| SCR-06 | Merge LeRobot | FLW-02 | none | built | `#mergePage` |

## Design system
- **Style pack:** none — platform defaults / existing CSS variables in `index.html`
- **Director record:** none — sheleg-design not installed
- **Axes:** viewport: desktop LAN; theme: light, dark; locale: zh-CN (labels migrating)
- **Tokens in code:** `:root` / `html[data-theme]` in `web/collect_zmq/index.html`
- **Deferred:** frame sync (no Figma)

## Web surfaces
- **Web surfaces:** no

## Screens

### SCR-01: Hub
- **Fronts:** human mode choice before arm connect
- **Why human:** arms must not connect for manage-only sessions
- **States:** default, connecting, error (hub msg + log)
- **Primary action:** 数据采集
- **Coverage:** `#hubPage`, `enter_collect` / `enter_manage`

### SCR-02: Collect
- **Fronts:** live teleop + record cycle
- **States:** IDLE, READY, DRAG, REC, SAVING, REPLAY, busy
- **Primary action:** C · 开始 (within Drag→Start→Save group)
- **Coverage:** `#livePanel`, `#controlPanel`, `#collectBtns`

### SCR-03: Viewer
- **Fronts:** episode review without arms
- **States:** empty list, selected, playing, deleting
- **Primary action:** open / scrub current episode
- **Coverage:** `#episodePanel`, `#vizLayout`

### SCR-04: Library
- **Question (IS-01):** which datasets under this parent need open / sync / merge / delete?
- **States:** empty, filtered, selection, sync progress, delete progress
- **Coverage:** `#libraryPage`

### SCR-05: Episode browse
- **Question:** what is inside this episode (task / fields / curves)?
- **Coverage:** `#episodeBrowsePage`

### SCR-06: Merge LeRobot
- **Question:** merge these compatible LeRobot sets into one train-ready output?
- **Coverage:** `#mergePage`
