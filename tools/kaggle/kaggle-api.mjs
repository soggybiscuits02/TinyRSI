#!/usr/bin/env node
/**
 * TinyRSI Kaggle API helper — wraps the public Kaggle REST API
 * (https://www.kaggle.com/api/v1) using the KGAT_... bearer token from
 * KAGGLE_API_TOKEN (or ~/.kaggle/access_token).
 *
 * Endpoints used:
 *   POST /kernels/push        — create or update a kernel (notebook/script)
 *   GET  /kernels/output      — retrieve latest kernel output (stdout + artifacts)
 *   GET  /kernels/status      — get kernel execution status
 *   GET  /kernels/list        — list kernels
 */
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { homedir } from "node:os";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

export const BASE = "https://www.kaggle.com/api/v1";

const HERE = path.dirname(fileURLToPath(import.meta.url));
export const DEFAULT_NOTEBOOK = path.join(HERE, "gpu-notebook.ipynb");
const DEFAULT_TITLE = "GPU Check";
const SLUG_RE = /^[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+$/;

/** Resolve the Kaggle API token from the environment or ~/.kaggle/access_token. */
export function resolveToken(env = process.env) {
  const fromEnv = (env.KAGGLE_API_TOKEN || "").trim();
  if (fromEnv) return fromEnv;
  const tokenFile =
    env.KAGGLE_ACCESS_TOKEN_FILE ||
    path.join(homedir(), ".kaggle", "access_token");
  if (existsSync(tokenFile)) {
    const fromFile = readFileSync(tokenFile, "utf8").trim();
    if (fromFile) return fromFile;
  }
  throw new Error(
    "KAGGLE_API_TOKEN is not set (and no ~/.kaggle/access_token file was found). " +
      'Set it with: $env:KAGGLE_API_TOKEN = "KGAT_..." (see .opencode/skills/kaggle/SKILL.md)',
  );
}

/** Validate a Kaggle kernel reference of the form USERNAME/KERNEL-SLUG. */
export function validateSlug(slug) {
  if (typeof slug !== "string" || !SLUG_RE.test(slug)) {
    throw new Error(
      `Invalid slug ${JSON.stringify(slug)}: expected USERNAME/KERNEL-SLUG (e.g. yourname/gpu-check)`,
    );
  }
  return slug;
}

/** Parse `<user>/<slug>` or `<user> <slug>` positional arguments. */
export function parseKernelRef(positional) {
  if (positional.length === 1 && positional[0].includes("/")) {
    validateSlug(positional[0]);
    const [userName, kernelSlug] = positional[0].split("/");
    return { userName, kernelSlug };
  }
  if (positional.length === 2 && positional[0] && positional[1]) {
    validateSlug(`${positional[0]}/${positional[1]}`);
    return { userName: positional[0], kernelSlug: positional[1] };
  }
  throw new Error(
    "Expected kernel reference <user>/<slug> or <user> <slug>",
  );
}

/**
 * Parse a notebook `.ipynb` file and confirm it is valid nbformat 4 JSON.
 * Kaggle rejects raw Python source in the push `text` field.
 */
export function validateNotebookJson(notebookText, sourceLabel = "notebook") {
  let parsed;
  try {
    parsed = JSON.parse(notebookText);
  } catch (err) {
    throw new Error(
      `${sourceLabel} is not valid .ipynb JSON (${err.message}). ` +
        "Kaggle's /kernels/push expects a Jupyter notebook JSON string in `text`, not raw Python source.",
    );
  }
  if (!parsed || typeof parsed !== "object" || !Array.isArray(parsed.cells)) {
    throw new Error(`${sourceLabel} is missing a top-level "cells" array`);
  }
  if (parsed.nbformat !== 4) {
    throw new Error(
      `${sourceLabel} must be nbformat 4 (found ${JSON.stringify(parsed.nbformat)})`,
    );
  }
  return parsed;
}

/** Build (but do not send) the POST /kernels/push body. */
export function buildPushPayload({
  slug,
  newTitle = DEFAULT_TITLE,
  notebookText,
  language = "python",
  kernelType = "notebook",
  isPrivate = true,
  enableGpu = true,
  enableTpu = false,
  enableInternet = true,
}) {
  validateSlug(slug);
  validateNotebookJson(notebookText);
  return {
    slug,
    newTitle,
    text: notebookText,
    language,
    kernelType,
    isPrivate,
    enableGpu,
    enableTpu,
    enableInternet,
    datasetDataSources: [],
    competitionDataSources: [],
    kernelDataSources: [],
    modelDataSources: [],
    categoryIds: [],
    dockerImagePinningType: "latest",
  };
}

/** Low-level authenticated JSON request against the Kaggle REST API. */
export async function kaggleFetch(
  pathname,
  { method = "GET", body, query, token, fetchImpl = fetch } = {},
) {
  const authToken = token ?? resolveToken();
  const url = new URL(BASE + pathname);
  if (query) {
    for (const [key, value] of Object.entries(query)) {
      if (value !== undefined && value !== null) {
        url.searchParams.set(key, String(value));
      }
    }
  }
  const headers = {
    Authorization: `Bearer ${authToken}`,
    Accept: "application/json",
  };
  const init = { method, headers };
  if (body !== undefined) {
    headers["Content-Type"] = "application/json";
    init.body = JSON.stringify(body);
  }
  const res = await fetchImpl(url, init);
  const text = await res.text();
  if (!res.ok) {
    throw new Error(
      `Kaggle API ${method} ${pathname} failed: ${res.status} ${text.slice(0, 500)}`,
    );
  }
  if (!text) return null;
  return JSON.parse(text);
}

/** Create or update a Kaggle notebook kernel. */
export async function pushKernel({ slug, newTitle, notebookText, ...opts }) {
  const payload = buildPushPayload({ slug, newTitle, notebookText, ...opts });
  return kaggleFetch("/kernels/push", { method: "POST", body: payload });
}

/** Get the latest output (stdout/stderr + artifacts) of a kernel. */
export async function getKernelOutput(userName, kernelSlug) {
  return kaggleFetch("/kernels/output", { query: { userName, kernelSlug } });
}

/** Get the execution status of a kernel. */
export async function getKernelStatus(userName, kernelSlug) {
  return kaggleFetch("/kernels/status", { query: { userName, kernelSlug } });
}

/** List files saved in a kernel's output bundle. */
export async function listKernelFiles(userName, kernelSlug, { pageSize, pageToken } = {}) {
  return kaggleFetch("/kernels/files", {
    query: { userName, kernelSlug, pageSize, pageToken },
  });
}

/** Build the URL/path for downloading a kernel's output bundle or one file from it. */
export function buildKernelDownloadPath(userName, kernelSlug, filePath) {
  validateSlug(`${userName}/${kernelSlug}`);
  const base = `/kernels/output/download/${encodeURIComponent(userName)}/${encodeURIComponent(kernelSlug)}`;
  if (!filePath) return base;
  const encodedPath = filePath
    .split("/")
    .filter(Boolean)
    .map(encodeURIComponent)
    .join("/");
  return `${base}/${encodedPath}`;
}

/** Download a kernel's output bundle (zip) or a single file inside it. */
export async function downloadKernelOutput(
  userName,
  kernelSlug,
  { filePath, outFile, token, fetchImpl = fetch } = {},
) {
  const authToken = token ?? resolveToken();
  const pathname = buildKernelDownloadPath(userName, kernelSlug, filePath);
  const res = await fetchImpl(BASE + pathname, {
    headers: { Authorization: `Bearer ${authToken}` },
  });
  if (!res.ok) {
    const text = await res.text();
    throw new Error(
      `Kaggle API GET ${pathname} failed: ${res.status} ${text.slice(0, 500)}`,
    );
  }
  const bytes = Buffer.from(await res.arrayBuffer());
  const target = path.resolve(
    outFile || `${kernelSlug}-${filePath ? path.basename(filePath) : "output.zip"}`,
  );
  mkdirSync(path.dirname(target), { recursive: true });
  writeFileSync(target, bytes);
  return { path: target, bytes: bytes.length, pathname };
}

/** List kernels owned by the authenticated account. */
export async function listKernels({ page = 1, pageSize = 20, search } = {}) {
  return kaggleFetch("/kernels/list", {
    query: { page, pageSize, ...(search ? { search } : {}) },
  });
}

const USAGE = `Usage: node tools/kaggle/kaggle-api.mjs <command> [args]

Commands:
  push <user>/<slug> [--notebook PATH] [--title TITLE]   Push the GPU-check notebook
  status <user>/<slug> | <user> <slug>                   Get kernel status
  output <user>/<slug> | <user> <slug>                   Get kernel output logs
  files <user>/<slug> | <user> <slug>                    List files in the output bundle
  download <user>/<slug> | <user> <slug>                 Download output bundle/file
      [--file PATH] [--out FILE]                        (default: <slug>-output.zip)
  list [--page N] [--page-size N] [--search TERM]        List kernels

Options:
  --dry-run    Print the request summary/body without network or token access
  -h, --help   Show this help

Auth: KAGGLE_API_TOKEN env var (or ~/.kaggle/access_token).
`;

function parseOptions(args) {
  const positional = [];
  const options = {};
  for (let i = 0; i < args.length; i++) {
    const arg = args[i];
    if (arg === "--dry-run") options.dryRun = true;
    else if (arg === "--help" || arg === "-h") options.help = true;
    else if (arg.startsWith("--")) {
      const key = arg.slice(2);
      const value = args[++i];
      if (value === undefined) throw new Error(`Missing value for ${arg}`);
      options[key] = value;
    } else positional.push(arg);
  }
  return { positional, options };
}

function positiveInt(value, name) {
  const n = Number(value);
  if (!Number.isInteger(n) || n <= 0) {
    throw new Error(`${name} must be a positive integer (got ${JSON.stringify(value)})`);
  }
  return n;
}

async function main() {
  const argv = process.argv.slice(2);
  const cmd = argv[0];
  if (!cmd || cmd === "--help" || cmd === "-h") {
    console.log(USAGE);
    return;
  }
  const { positional, options } = parseOptions(argv.slice(1));
  if (options.help) {
    console.log(USAGE);
    return;
  }

  switch (cmd) {
    case "push": {
      if (positional.length !== 1) {
        throw new Error("Usage: node tools/kaggle/kaggle-api.mjs push <user>/<slug>");
      }
      const slug = validateSlug(positional[0]);
      const notebookPath = path.resolve(options.notebook || DEFAULT_NOTEBOOK);
      if (!existsSync(notebookPath)) {
        throw new Error(`Notebook not found: ${notebookPath}`);
      }
      const notebookText = readFileSync(notebookPath, "utf8");
      const payload = buildPushPayload({
        slug,
        newTitle: options.title || DEFAULT_TITLE,
        notebookText,
      });
      if (options.dryRun) {
        console.log(JSON.stringify({ method: "POST", url: `${BASE}/kernels/push`, body: payload }, null, 2));
        return;
      }
      const result = await kaggleFetch("/kernels/push", { method: "POST", body: payload });
      console.log(JSON.stringify(result, null, 2));
      break;
    }
    case "status":
    case "output":
    case "files": {
      const { userName, kernelSlug } = parseKernelRef(positional);
      const pathname =
        cmd === "status" ? "/kernels/status" : cmd === "output" ? "/kernels/output" : "/kernels/files";
      const query = { userName, kernelSlug };
      if (cmd === "files") {
        if (options["page-size"]) query.pageSize = positiveInt(options["page-size"], "--page-size");
        if (options["page-token"]) query.pageToken = options["page-token"];
      }
      if (options.dryRun) {
        const url = new URL(BASE + pathname);
        for (const [k, v] of Object.entries(query)) url.searchParams.set(k, v);
        console.log(JSON.stringify({ method: "GET", url: url.toString() }, null, 2));
        return;
      }
      const result = await kaggleFetch(pathname, { query });
      console.log(JSON.stringify(result, null, 2));
      break;
    }
    case "download": {
      const { userName, kernelSlug } = parseKernelRef(positional);
      const pathname = buildKernelDownloadPath(userName, kernelSlug, options.file);
      if (options.dryRun) {
        console.log(JSON.stringify({ method: "GET", url: BASE + pathname }, null, 2));
        return;
      }
      const result = await downloadKernelOutput(userName, kernelSlug, {
        filePath: options.file,
        outFile: options.out,
      });
      console.log(JSON.stringify(result, null, 2));
      break;
    }
    case "list": {
      const page = options.page === undefined ? 1 : positiveInt(options.page, "--page");
      const pageSize = options["page-size"] === undefined ? 20 : positiveInt(options["page-size"], "--page-size");
      const query = { page, pageSize, ...(options.search ? { search: options.search } : {}) };
      if (options.dryRun) {
        const url = new URL(BASE + "/kernels/list");
        for (const [k, v] of Object.entries(query)) url.searchParams.set(k, v);
        console.log(JSON.stringify({ method: "GET", url: url.toString() }, null, 2));
        return;
      }
      const result = await kaggleFetch("/kernels/list", { query });
      console.log(JSON.stringify(result, null, 2));
      break;
    }
    default:
      throw new Error(`Unknown command ${JSON.stringify(cmd)}.\n\n${USAGE}`);
  }
}

function isDirectRun() {
  if (!process.argv[1]) return false;
  const a = path.resolve(process.argv[1]);
  const b = fileURLToPath(import.meta.url);
  return process.platform === "win32" ? a.toLowerCase() === b.toLowerCase() : a === b;
}

if (isDirectRun()) {
  main().catch((err) => {
    console.error(`ERROR: ${err.message}`);
    process.exitCode = 1;
  });
}
