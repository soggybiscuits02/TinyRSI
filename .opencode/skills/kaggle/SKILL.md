---
name: kaggle
description: Run Kaggle kernels (notebooks), retrieve output/logs, list datasets, and manage models via the Kaggle REST API. Uses the KAGGLE_API_TOKEN bearer token for auth. Works end-to-end: push a notebook → Kaggle executes it → poll status → pull output.
version: 1.0.0
---

# Kaggle skill

Programmatic access to Kaggle via the public REST API (`https://www.kaggle.com/api/v1`).
Authentication uses your Kaggle API token (`KGAT_...`) as a `Bearer` header from the
`KAGGLE_API_TOKEN` environment variable (or `~/.kaggle/access_token`).

## Prerequisites

1. **Kaggle API token** — generate at https://www.kaggle.com/settings (API → "Create New
   Token"). It looks like `KGAT_<rest-of-token>`. Never commit the token.
2. **Set the env var** (Windows, persistent):
   ```powershell
   [Environment]::SetEnvironmentVariable("KAGGLE_API_TOKEN", "KGAT_<rest-of-token>", "User")
   # then, in a fresh shell:
   $env:KAGGLE_API_TOKEN = [Environment]::GetEnvironmentVariable("KAGGLE_API_TOKEN", "User")
   ```
   Or save it to `~/.kaggle/access_token` (the helpers fall back to this file):
   ```powershell
   mkdir -Force ~/.kaggle; Set-Content -NoNewline ~/.kaggle/access_token "KGAT_<rest-of-token>"
   ```
3. **Verify the token works** (read-only, no kernel is pushed):
   ```powershell
   node tools/kaggle/kaggle-api.mjs list --page-size 1
   ```

## API reference

Base URL: `https://www.kaggle.com/api/v1`
Auth header: `Authorization: Bearer <KGAT_...>`

| Endpoint | Method | Purpose |
|---|---|---|
| `/kernels/push` | POST | Create or update a kernel (notebook/script) |
| `/kernels/output` | GET | Retrieve latest kernel output (stdout/stderr + artifacts) |
| `/kernels/status` | GET | Get kernel execution status (queued/running/complete/error) |
| `/kernels/list` | GET | List kernels |

## Core operation: create & run a GPU notebook

### 1. Build a valid `.ipynb` notebook

Kaggle expects the kernel `text` field to be a **valid Jupyter notebook JSON**
(nbformat 4), not raw Python source. A minimal GPU-check notebook lives at
[`tools/kaggle/gpu-notebook.ipynb`](../../../tools/kaggle/gpu-notebook.ipynb):

```json
{
  "cells": [
    {
      "cell_type": "code",
      "execution_count": null,
      "metadata": {},
      "outputs": [],
      "source": [
        "import torch\n",
        "print('CUDA device count:', torch.cuda.device_count())\n",
        "for i in range(torch.cuda.device_count()):\n",
        "    print(f'GPU {i}: {torch.cuda.get_device_name(i)}')\n",
        "print('--- nvidia-smi ---')\n",
        "!nvidia-smi"
      ]
    }
  ],
  "metadata": {
    "kernelspec": { "display_name": "Python 3", "language": "python", "name": "python3" },
    "language_info": { "name": "python", "version": "3.13.0" }
  },
  "nbformat": 4,
  "nbformat_minor": 0
}
```

### 2. Push the kernel

`POST /kernels/push` with a `KernelPushRequest` body:

| Field | Type | Required | Notes |
|---|---|---|---|
| `slug` | string | Yes | `USERNAME/KERNEL-SLUG` (e.g. `YOUR_USERNAME/gpu-check`) |
| `newTitle` | string | No | Display title |
| `text` | string | Yes | Notebook `.ipynb` JSON **as a string** (required, must not be null) |
| `language` | string | Yes | `"python"` \| `"r"` \| `"rmarkdown"` |
| `kernelType` | string | Yes | `"script"` \| `"notebook"` |
| `isPrivate` | boolean | No | Default `true` |
| `enableGpu` | boolean | No | Enable GPU |
| `enableTpu` | boolean | No | Enable TPU |
| `enableInternet` | boolean | No | Enable internet access |
| `datasetDataSources` | string[] | No | `["USERNAME/DATASET-SLUG"]` |
| `competitionDataSources` | string[] | No | Competition names |
| `dockerImagePinningType` | string | No | `"original"` \| `"latest"` |

Response includes `kernelId`, `ref` (`/code/USERNAME/SLUG`), `versionNumber`.

The helper pushes the repo notebook with GPU + internet enabled and private visibility.
Inspect the exact request without sending it by adding `--dry-run`:

```powershell
node tools/kaggle/kaggle-api.mjs push YOUR_USERNAME/gpu-check --dry-run
```

### 3. Poll status

`GET /kernels/status?userName=USERNAME&kernelSlug=SLUG`

Returns `{ status: "queued" | "running" | "complete" | "error", failureMessage: string }`.

Poll every 5s until `complete` or `error`. GPU provisioning can take 1–5 minutes.
`tools/kaggle/poll-and-get.mjs` does this automatically (default: 72 polls at 5s).

### 4. Retrieve output

`GET /kernels/output?userName=USERNAME&kernelSlug=SLUG`

Returns `{ log: [{ stream_name, time, data }], files: [], nextPageToken: "" }`.
The `log` array contains stdout/stderr entries. Each entry has `stream_name`
(`"stdout"` or `"stderr"`), `time`, and `data`.

## Example: verified end-to-end (T4 × 2)

A reference run (on the `arshmicrosoft/gpu-check` kernel) produced:

```
CUDA device count: 2
GPU 0: Tesla T4
GPU 1: Tesla T4
--- nvidia-smi ---
[2× Tesla T4, 15360 MiB VRAM each, CUDA 13.0]
```

That output verifies only the Kaggle execution path, not TinyRSI results.
Reproduce it with your own account:

```powershell
$env:KAGGLE_API_TOKEN = [Environment]::GetEnvironmentVariable("KAGGLE_API_TOKEN", "User")

# 1. Push the GPU-check notebook (private, GPU T4 x2, internet on)
node tools/kaggle/kaggle-api.mjs push YOUR_USERNAME/gpu-check

# 2. Poll until complete and print stdout/stderr
node tools/kaggle/poll-and-get.mjs YOUR_USERNAME/gpu-check
```

Or call the individual endpoints:

```powershell
node tools/kaggle/kaggle-api.mjs status YOUR_USERNAME gpu-check
node tools/kaggle/kaggle-api.mjs output YOUR_USERNAME gpu-check
node tools/kaggle/kaggle-api.mjs list --page-size 5
```

## Helper scripts

All helpers are Node.js 18+ (built-in `fetch`) and live in `tools/kaggle/`:

| Command | Usage |
|---|---|
| `push <user>/<slug>` | Push `tools/kaggle/gpu-notebook.ipynb` (override with `--notebook`, `--title`) |
| `output <user> <slug>` | Retrieve kernel output logs (also accepts `<user>/<slug>`) |
| `status <user> <slug>` | Check kernel status (also accepts `<user>/<slug>`) |
| `files <user> <slug>` | List files in the kernel output bundle (`--page-size`, `--page-token`) |
| `download <user> <slug>` | Download output bundle zip or one file (`--file PATH`, `--out FILE`) |
| `list` | List kernels (`--page`, `--page-size`, `--search`) |
| `poll-and-get.mjs <user>/<slug>` | Poll status, then print output logs (`--json` for raw output) |

Every command accepts `--dry-run` where meaningful to print the request without network
or token access. See [`tools/kaggle/README.md`](../../../tools/kaggle/README.md).

## MCP server

The project config [`.opencode/opencode.json`](../../opencode.json) registers the Kaggle MCP
server (`https://www.kaggle.com/mcp`) via `npx -y mcp-remote` for OpenCode sessions in this
repo. It forwards `KAGGLE_API_TOKEN` from the environment and does not store any secret.

**Caveats:**
- The hosted Kaggle MCP endpoint expects **interactive OAuth** (device-code flow). Passing a
  `KGAT_...` token non-interactively through `mcp-remote` is not a substitute.
- Because of that, the **REST helpers above are the reliable automation path**; treat the MCP
  server as optional/experimental. If it slows session startup, remove or disable the `kaggle`
  entry in `.opencode/opencode.json`.

## Notes & traps

- **Notebook must be valid `.ipynb` JSON.** Passing plain Python source in `text` causes a
  `JSONDecodeError` on Kaggle's side. The helper validates the notebook before sending.
- **`text` is required.** Passing `null` or omitting it returns a 400.
- **`slug` format:** `USERNAME/KERNEL-SLUG` — the username must match the authenticated account.
- **GPU queues:** T4 × 2 can take 30–60 seconds to provision (sometimes longer). Poll patiently.
- **Private kernels** are recommended for iterative development; the helper defaults to private.
- **Never commit tokens.** Use `KAGGLE_API_TOKEN` or `~/.kaggle/access_token`; the repo config
  references `{env:KAGGLE_API_TOKEN}` only.
- **Runtime limit:** Kaggle sessions cap at 9–12 h / 30 GPU-h per week; checkpoint state for TinyRSI
  runs under `/kaggle/working/tinyrsi_state/` per `docs/kaggle_guide.md`.

## Files

- `.opencode/skills/kaggle/SKILL.md` — this skill (auto-discovered by OpenCode in this repo)
- `.opencode/opencode.json` — project MCP config for the Kaggle MCP server
- `tools/kaggle/kaggle-api.mjs` — Node.js helper for the Kaggle REST API
- `tools/kaggle/gpu-notebook.ipynb` — verified GPU-check notebook (T4 × 2)
- `tools/kaggle/poll-and-get.mjs` — poll status + retrieve output script
- `tools/kaggle/README.md` — usage notes for the helpers
