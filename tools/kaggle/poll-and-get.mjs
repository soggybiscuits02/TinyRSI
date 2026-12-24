#!/usr/bin/env node
/**
 * Poll a Kaggle kernel until it reaches `complete` or `error`, then retrieve
 * and print its output logs.
 *
 * Usage:
 *   node tools/kaggle/poll-and-get.mjs <user>/<slug> [options]
 *   node tools/kaggle/poll-and-get.mjs <user> <slug> [options]
 *
 * Options:
 *   --interval-ms N   Milliseconds between status polls (default 5000)
 *   --max-polls N     Maximum status polls before giving up (default 72 ≈ 6 min)
 *   --json            Print the raw /kernels/output JSON instead of formatted logs
 *   --dry-run         Print resolved arguments without network or token access
 *   -h, --help        Show this help
 *
 * Env: KAGGLE_API_TOKEN (or ~/.kaggle/access_token).
 */
import { BASE, kaggleFetch, parseKernelRef } from "./kaggle-api.mjs";

const USAGE = `Usage: node tools/kaggle/poll-and-get.mjs <user>/<slug> [options]

Options:
  --interval-ms N   Milliseconds between status polls (default 5000)
  --max-polls N     Maximum status polls before giving up (default 72)
  --json            Print raw /kernels/output JSON instead of formatted logs
  --dry-run         Print resolved arguments without network or token access
  -h, --help        Show this help

Auth: KAGGLE_API_TOKEN env var (or ~/.kaggle/access_token).
`;

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

function positiveInt(value, name) {
  const n = Number(value);
  if (!Number.isInteger(n) || n <= 0) {
    throw new Error(`${name} must be a positive integer (got ${JSON.stringify(value)})`);
  }
  return n;
}

function parseArgs(argv) {
  const positional = [];
  const options = { intervalMs: 5000, maxPolls: 72, json: false, dryRun: false, help: false };
  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    if (arg === "--dry-run") options.dryRun = true;
    else if (arg === "--json") options.json = true;
    else if (arg === "--help" || arg === "-h") options.help = true;
    else if (arg === "--interval-ms") options.intervalMs = positiveInt(argv[++i], "--interval-ms");
    else if (arg === "--max-polls") options.maxPolls = positiveInt(argv[++i], "--max-polls");
    else if (arg.startsWith("--")) throw new Error(`Unknown option ${arg}`);
    else positional.push(arg);
  }
  return { positional, options };
}

function printOutput(output, asJson) {
  console.log("\n=== KERNEL OUTPUT ===");
  if (asJson || !output) {
    console.log(JSON.stringify(output, null, 2));
    return;
  }
  // Kaggle returns `log` as a JSON-encoded string of [{stream_name, time, data}].
  let log = output.log;
  if (typeof log === "string") {
    try {
      log = JSON.parse(log);
    } catch {
      log = null;
    }
  }
  if (!Array.isArray(log)) {
    console.log(JSON.stringify(output, null, 2));
    return;
  }
  for (const entry of log) {
    const data = typeof entry.data === "string" ? entry.data : JSON.stringify(entry.data);
    const stream = entry.stream_name || "stdout";
    for (const line of data.replace(/\n$/, "").split("\n")) {
      console.log(`[${stream}] ${line}`);
    }
  }
  if (Array.isArray(output.files) && output.files.length > 0) {
    console.log("Files:");
    for (const file of output.files) {
      const label = file.fileName || file.file_name || JSON.stringify(file);
      console.log(`  ${label}`);
    }
  }
}

async function main() {
  const { positional, options } = parseArgs(process.argv.slice(2));
  if (options.help) {
    console.log(USAGE);
    return;
  }
  if (positional.length === 0) throw new Error(USAGE);
  const { userName, kernelSlug } = parseKernelRef(positional);

  if (options.dryRun) {
    console.log(
      JSON.stringify(
        {
          method: "GET",
          statusUrl: `${BASE}/kernels/status?userName=${encodeURIComponent(userName)}&kernelSlug=${encodeURIComponent(kernelSlug)}`,
          outputUrl: `${BASE}/kernels/output?userName=${encodeURIComponent(userName)}&kernelSlug=${encodeURIComponent(kernelSlug)}`,
          userName,
          kernelSlug,
          intervalMs: options.intervalMs,
          maxPolls: options.maxPolls,
          json: options.json,
        },
        null,
        2,
      ),
    );
    return;
  }

  let finalStatus = null;
  for (let i = 0; i < options.maxPolls; i++) {
    finalStatus = await kaggleFetch("/kernels/status", { query: { userName, kernelSlug } });
    console.log(`Poll ${i}: status=${finalStatus.status}`);
    if (finalStatus.status === "complete" || finalStatus.status === "error") break;
    if (i < options.maxPolls - 1) await sleep(options.intervalMs);
  }

  if (!finalStatus || (finalStatus.status !== "complete" && finalStatus.status !== "error")) {
    throw new Error(
      `Kernel ${userName}/${kernelSlug} did not finish after ${options.maxPolls} polls (last status: ${finalStatus?.status})`,
    );
  }

  const output = await kaggleFetch("/kernels/output", { query: { userName, kernelSlug } });
  printOutput(output, options.json);

  if (finalStatus.status === "error") {
    console.error(`ERROR: kernel finished with status=error${finalStatus.failureMessage ? `: ${finalStatus.failureMessage}` : ""}`);
    process.exitCode = 1;
  }
}

main().catch((err) => {
  console.error(`ERROR: ${err.message}`);
  process.exitCode = 1;
});
