# E01 vector development panel

Each row covers 16 tasks under 16 shared input orders. Costs include unresolved cases at 32. The range spans order-specific mean costs. Distances count differing vector outputs out of 512, against the nearest source task excluding self.

| Group | Mean queries | Order range | Unique by 10 | Unresolved | Min distance |
|---|---:|---:|---:|---:|---:|
| source_M | 7.840 | 6.31–11.06 | 221/256 | 0 | 506 |
| familiar_M | 7.527 | 6.06–8.88 | 230/256 | 0 | 502 |
| withheld_N | 7.441 | 6.38–8.88 | 231/256 | 0 | 504 |
| plain | 8.551 | 6.31–10.06 | 201/256 | 0 | 500 |
| shallow | 9.824 | 6.94–12.94 | 169/256 | 0 | 496 |

Withheld N minus familiar M averaged -0.086 queries on matched backgrounds. This measures baseline difficulty before learning.

At five inputs, a smaller fraction of shallow than deeper scalar behaviors was uniquely identified in 16/16 orders. The first census used a different order.

- source_M offers 32 gross tree nodes saved versus minimum primitive trees, or 26 after one standalone definition.
- familiar_M offers 32 gross tree nodes saved versus minimum primitive trees, or 26 after one standalone definition.
- withheld_N offers 32 gross tree nodes saved versus minimum primitive trees, or 26 after one standalone definition.

Only M appears in the source. N savings require a separate definition. These are authored opportunities under a toy cost convention. No learner was trained.
