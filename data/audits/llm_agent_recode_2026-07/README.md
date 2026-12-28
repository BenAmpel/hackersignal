# LLM agent re-coding of the linkage audit (July 2026)

Two LLM agents coded these files on July 27, 2026. We have no record of a person coding them. The records do not name the model that ran the agents.

- `linkage_71_rows_*.csv`: the 71 GitHub Advisory, Vulnerability-Lab and 0day.today rows for which the GPT-4o-mini prompts received empty or template text. The agents saw text restored from local source files (57 rows) or fetched again from the source site on July 25, 2026 (14 Vulnerability-Lab rows). In `link_correct`, `1` is accepted, `0` is rejected and `U` is undecidable.
- `secondary_169_rows_*.csv`: codes for ambiguity, multiple CVEs and verbatim overlap on the other 169 rows. These files have no link decisions.

`agent_A` and `agent_B` are the separate codes. `adjudicated` holds the final codes. No link decision needed resolving. In the 169-row files, the agents resolved their disagreements after written rulings on two codebook questions. The records do not say who issued the rulings.

| Source | Rows | Accepted | Undecidable |
|---|---:|---:|---:|
| GitHub Advisory | 43 | 42 | 1 |
| Vulnerability-Lab | 14 | 14 | 0 |
| 0day.today | 14 | 11 | 3 |
| Total | 71 | 67 | 4 |

The agents gave the same link decision on all 71 rows. Evidence text and free-text notes are withheld because some sources are pointer-only under the [release rules](../../../docs/release_governance.md). The overlap codes use a full-sentence threshold for the 71 rows and a clause threshold for the 169 rows, so the two rates should not be pooled.

These are automated judgments. They do not estimate linkage precision.
