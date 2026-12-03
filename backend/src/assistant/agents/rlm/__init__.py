"""The Recursive Language Model research agent (spec §6).

1. **Explore** (`plan.explore`): the catalog summary for the user's namespaces;
   no document text enters the planner's context.
2. **Plan** (`plan.write_plan`): Sonnet writes Python using `search()`,
   `filter_by()`, `batch()` and `analyze()`; it runs in the BE-15 sandbox and
   produces batch tasks.
3. **Recurse** (`batches.batch_analyst`): one `Send` per task; Haiku analyses
   each batch, splitting oversized ones up to `MAX_DEPTH`.
4. **Aggregate** (`batches.research_aggregate`): findings become themes, and
   the chunks they cite become the evidence the response agent cites.
"""
