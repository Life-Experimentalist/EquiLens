# equilens-dash

Zero-dependency live dashboard and MCP server for [EquiLens](https://github.com/Life-Experimentalist/EquiLens) benchmark runs.

It only reads the files the runner writes (`manifest.json`, `raw.jsonl`, `analysis.json`), so it works on a laptop that just receives copies of the results. No server, no CDN.

```
pip install equilens-dash            # add [health] for psutil CPU/RAM/temps
equilens-dash build L:\EquiLens\results --watch 30 --open
```

`dashboard.html` shows per-model progress, speed, ETA, stalled/unscored warnings, runner log, machine health and bias gaps (sortable, with CIs). It reloads itself every 30 s; `--watch` keeps rewriting it.

Speed/ETA are measured from snapshots taken each time the dashboard is built (kept in `<results>/.equilens-dash/history.json`), so keep `--watch` running for accurate numbers.

## Machine health

The laptop can't see the Spark's GPU, so run this where the work happens and sync `health.json` with the results:

```
equilens-dash health results --loop 30
```

## Text status

```
equilens-dash status results
```

## MCP (agents)

```json
{ "mcpServers": { "equilens": { "command": "equilens-dash", "args": ["mcp", "--root", "L:\\EquiLens\\results"] } } }
```

Tools: `status`, `run_detail`, `start_run`, `resume_run`, `stop_run`, `running_processes`, `machine_health`, `build_dashboard`.

`start_run` / `stop_run` act on the machine the MCP server runs on (needs `equilens` installed there) and only ever stop processes they started. Run the MCP server on the Spark, pointed at its results folder, to control Spark runs.
