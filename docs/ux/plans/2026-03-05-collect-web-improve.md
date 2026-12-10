# Plan: Collect web Improve (2026-03-05)

Heuristic pass on FLW-01/02 against PRN-01..24 + IS-01..18.
Prioritized Frequency × Severity × Solvability. **Approved-by: agent (delegated).**

## Findings

| Sev | Cite | Where | Break |
|-----|------|-------|-------|
| 3 | PRN-04, PRN-22 | titles / panel chrome | EN hub vs ZH copy; mode titles in English while body Chinese |
| 3 | PRN-08, IS-01 | `#collectBtns` | eight equal-weight actions; primary cycle unclear |
| 3 | IS-01, PRN-08 | Library | browse + remote sync + batch ops one flat surface |
| 2 | PRN-04 | `.hub-manage` | hardcoded `#243044` breaks light theme |
| 2 | PRN-01 | REC/REPLAY headings | status in English only |
| 1 | PRN-08 | header `primary` | library/browse already custom-styled; competing primary class |

## This change (MODIFY)

| Screen | Action | Effect |
|--------|--------|--------|
| SCR-01 | Theme token for manage CTA | light theme readable |
| SCR-02 | Action groups + ZH chrome | Drag→Start→Save vs replay vs safety |
| SCR-02/03 | ZH page/panel titles | recognition of mode |
| SCR-04 | Sync section folded/labeled | one question above the fold: which datasets |
| all | Mode titles ZH | consistency |

## Deferred

- Split Library sync into separate SCR (needs nav change) — reopen if sync errors dominate.
- Full string registry / brand pack — reopen when multi-locale needed.
- sheleg-design style pack — offer install once; not required for lab UI.

## Expected observable effect

Operator finds Start/Save/E-Stop without scanning; library page first reads as dataset list; light theme hub no longer looks broken; titles match spoken Chinese workflow.
