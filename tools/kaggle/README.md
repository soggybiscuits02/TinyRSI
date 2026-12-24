# Kaggle API helpers (`tools/kaggle/`)

Small Node.js 18+ helpers for driving Kaggle kernels from the command line using the public
REST API (`https://www.kaggle.com/api/v1`). No npm dependencies — they use built-in `fetch`.
The full skill reference lives in [`../../.opencode/skills/kaggle/SKILL.md`](../../.opencode/skills/kaggle/SKILL.md).

## Authentication

Provide a Kaggle API token (`KGAT_...` from https://www.kaggle.com/settings → API) in either:

- `KAGGLE_API_TOKEN` environment variable, or
- `~/.kaggle/access_token` (or a custom path via `KAGGLE_ACCESS_TOKEN_FILE`).

Never commit the token. The project OpenCode config (`.opencode/opencode.json`) only forwards
`{env:KAGGLE_API_TOKEN}` to the experimental Kaggle MCP server.

```powershell
$env:KAGGLE_API_TOKEN = [Environment]::GetEnvironmentVariable("KAGGLE_API_TOKEN", "User")
```

## Commands

```powershell
# Read-only smoke test: list kernels on your account
node tools/kaggle/kaggle-api.mjs list --page-size 5

# Inspect the exact push body without network access or a token
node tools/kaggle/kaggle-api.mjs push YOUR_USERNAME/gpu-check --dry-run

# Push the GPU-check notebook (private, GPU enabled, internet on)
node tools/kaggle/kaggle-api.mjs push YOUR_USERNAME/gpu-check

# Poll status + print stdout/stderr (default 5s interval, up to 72 polls)
node tools/kaggle/poll-and-get.mjs YOUR_USERNAME/gpu-check

# Individual endpoint calls
node tools/kaggle/kaggle-api.mjs status YOUR_USERNAME gpu-check
node tools/kaggle/kaggle-api.mjs output YOUR_USERNAME gpu-check
node tools/kaggle/kaggle-api.mjs files YOUR_USERNAME gpu-check

# List + download output artifacts (bundle zip, or one file)
node tools/kaggle/kaggle-api.mjs download YOUR_USERNAME gpu-check --out gpu-check-output.zip
node tools/kaggle/kaggle-api.mjs download YOUR_USERNAME gpu-check --file logs/ledger.json --out ledger.json
```

`push` sends `gpu-notebook.ipynb` (a valid nbformat-4 notebook JSON) as the `text` field and
validates it before calling Kaggle. Override the notebook with `--notebook PATH` or the title
with `--title "My title"`.

`poll-and-get.mjs` options: `--interval-ms N`, `--max-polls N`, `--json` (raw output JSON),
`--dry-run`, `-h/--help`.

## Files

- `kaggle-api.mjs` — REST API CLI (`push`, `status`, `output`, `files`, `download`, `list`)
- `poll-and-get.mjs` — poll kernel status until `complete`/`error`, then print output
- `gpu-notebook.ipynb` — minimal GPU check notebook (verified to report 2× Tesla T4 on Kaggle T4 ×2)

## Notes

- Kaggle requires the `text` field to be a valid `.ipynb` JSON string; raw Python source causes a
  `JSONDecodeError` server-side. The validation in `kaggle-api.mjs` enforces this.
- The `slug` username must match the authenticated account.
- GPU provisioning on T4 ×2 can take 30–60+ seconds; keep polling.
- The hosted Kaggle MCP endpoint (`https://www.kaggle.com/mcp`) expects interactive OAuth and does
  not accept a `KGAT_...` token non-interactively via `mcp-remote`; prefer these REST helpers for
  automation.
- A GPU-check run only confirms the execution path and hardware; it is not a TinyRSI result.
