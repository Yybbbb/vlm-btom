# Picture agreement (component 3)

Ablation `picture_agreement` ([reading weights](reading-weights.md#weights)), run by `run_ablations_0_3` on the main model's saved readings (`src/vlmbtom/ablations_0_3/picture_agreement.py`), after the rule check when both are run. Each determined value of a reading becomes a numbered claim; after thinking, the VLM states "yes" or "no" for each claim against the trial's pictures.

| Request | Input, in order | Asked for | Valid reply |
| --- | --- | --- | --- |
| One per reading with a claim | Instruction text (pictures not shown); the pictures the reading was read from, labelled and captioned as in the reading request (every frame as Frame t, and the question picture in `baker1`); "Picture t means the picture labelled Frame t"; the objects with their recognition cues, the coordinate frame with its description, and each claimed entry's name, kind, definition and own coordinate convention; the numbered claims | For each claim, "yes" if the pictures show what it says and "no" if not: a claim about picture t against that picture, any other claim against all the pictures. `{"answers":["..."]}` | One answer per claim, in order, exactly `yes` or `no` |

| Value in the reading | Claims | Claim text |
| --- | --- | --- |
| Entry recorded per picture, one item per picture | One per picture whose item is determined | `In picture t, <entry> is <value>.` |
| Collection; also a per-picture value without one item per picture | One per determined item (none for an empty collection) | `Item k of K in <entry> is <value>.` |
| Single value | One, judged against all the pictures | `<entry> is <value>.` |
| Undetermined value or item | None | |

Values are written as JSON, as in the reading's text. A reading with no claim gets no request: v = n = 0, so w = 1.

| Setting | Value |
| --- | --- |
| Thinking | Budget 8,000 (`PICTURE_AGREEMENT_THINKING_BUDGET`), `max_tokens` 8,256 (budget + 256), so the reply has room for 8,256 tokens ([requests](reading-weights.md#requests)). The largest estimated reply, 267 claims (a `wu2` reading of the saved runs before 2026-12-01, scaled to all frames), is 1,882 JSON characters, about 1,000 tokens; even at one character per token the room holds 1,177 claims. A collection has no item limit. JSON reply; one correction for an invalid reply. A transport failure gets no correction. |
| Readings checked | Every valid reading of every trial ([reading weights](reading-weights.md#weights)). |
| Requests | One per reading with a claim, each with at most one correction. Totals per task: [requests](reading-weights.md#requests). |
| `ablations_0_3/picture_agreement/checks.json` | Per trial, per format: each reading's claims and answers, v and n, or the reason it has none. |
| `ablations_0_3/diagnostics.json` | `invalid_picture_agreement`: one reading's reply invalid after its correction, or failed in transport. |
