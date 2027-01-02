#!/usr/bin/env node
/**
 * bp — backprop-trace CLI
 *
 * Subcommand surface:
 *
 *   bp reconcile receipt <file>      Reconcile a receipt against the
 *                                    reconciliation rules (per-receipt math,
 *                                    multi-step parameter-chain + trace-identity,
 *                                    softmax normalization, loss formula, GATED
 *                                    dual-form, engine-recompute differential,
 *                                    skip-basis, GATED attestation digest +
 *                                    trace-bundle binding, batch reduction,
 *                                    optimizer-state, and optimizer recurrences).
 *                                    See docs/reconciliation.md for the full,
 *                                    authoritative rule list and numbering.
 *                                    Exit 0 if all applicable rules pass within
 *                                    tolerance; exit 1 with stderr describing failures.
 *
 *   bp verify mazur [<file>]         Full Mazur gate per docs/reconciliation.md:
 *                                    schema-validate + reconcile + engine-reproduce
 *                                    + byte-equal-vs-golden + fixture_status enum
 *                                    + published-anchor drift (hard vs soft gate).
 *                                    Default subject: fixtures/mazur.golden.jsonl.
 *                                    v0.1.0-schema receipts.
 *
 *   bp verify general <file>         Generalized verify gate. Works on any
 *                                    v0.2+ receipt (XOR, iris, softmax+CE,
 *                                    observer-mode imports, arbitrary user-
 *                                    authored topology). Composes schema-validate
 *                                    (auto-detects v0.2.0 / v0.3.0 / v0.4.0) +
 *                                    the applicable reconciliation rules + engine
 *                                    reproduction (engine-authored) or Rule 14 differential
 *                                    (observer-mode imports). Skips Mazur-specific
 *                                    checks (byte-equal vs Mazur golden, published-
 *                                    anchor drift).
 *
 *   bp verify multi <file.jsonl>     Multi-record verify. Reads N-record JSONL,
 *                                    validates + reconciles each record (Rules
 *                                    1-8), then runs reconcileMultiStep for the
 *                                    parameter-chain (Rule 9) and trace-identity
 *                                    (Rule 10) cross-record checks.
 *
 *   bp generate {mazur,xor,iris,from-config}    Re-run the named engine and emit
 *                                    the canonical JSONL receipt to stdout, or to
 *                                    --out <file>, or compare against the golden
 *                                    with --check (exit 1 on drift). from-config
 *                                    reads a topology+input JSON.
 *
 *   bp import {pytorch,jax,tensorflow} <sidecar.jsonl>
 *                                    Ingest an external framework trace (v0.6+).
 *                                    Reads a framework-trace.v0.1.0 sidecar and
 *                                    produces an observer-mode v0.4.0 receipt.
 *                                    Runs Rule 14 engine-recompute differential
 *                                    at import time; downstream reconcile re-runs
 *                                    it independently (Reproducible Builds discipline).
 *                                    Per-framework subcommand discipline: no
 *                                    auto-detection from file contents.
 *
 *   bp scaffold topology --topology mazur|xor|iris    Write a starter
 *                                    GeneralInput JSON for editing.
 *
 *   bp validate-input <file>         Schema-validate a topology+input config
 *                                    without running the engine.
 *
 *   bp validate <file>               Schema-validate a receipt against the schema
 *                                    matching its declared schema_version
 *                                    (auto-detects v0.1.0 / v0.2.0 / v0.3.0 / v0.4.0).
 *                                    No math.
 *
 *   bp --version | -v                Print package version, exit 0.
 *   bp --help    | -h                Print usage, exit 0.
 *
 *   bp ... --json                    Machine-readable JSON output to stdout.
 *                                    Errors follow the Tier-1 structured shape
 *                                    {ok:false, error:{code, message, hint?,
 *                                    cause?, retryable?}}. Color is suppressed
 *                                    under --json.
 *
 *   bp ... --verbose | -V            Diagnostic stderr (file path, schema_version,
 *                                    fixture id) before the run.
 *
 *   bp ... --color=auto|never|always Control ANSI color on stderr/stdout text
 *                                    output. Honors NO_COLOR. Default: auto
 *                                    (color iff the destination is a TTY).
 *
 *   <file> = "-"                     For reconcile / validate / verify general /
 *                                    import, read from stdin. For verify multi,
 *                                    read JSONL from stdin.
 *
 * Exit codes (5-bucket; aligns with study-swarm + shellcheck convention):
 *   0  success / pass
 *   1  reconciliation or verification failure (or import differential disagreement)
 *   2  usage or I/O error (missing file, permission denied, malformed JSON, …)
 *   3  invalid CLI argument (unknown flag, malformed --color value, …)
 *   4  reserved; never emitted by the current surface. Held for a future
 *      "framework adapter declared but not implemented" state — all shipped
 *      adapters (pytorch / jax / tensorflow) are implemented, so nothing
 *      returns 4 today. (cli-B-005: the prior wording read as if 4 were a
 *      live outcome.)
 *
 * The CLI is itself a consumer of the public library API — every domain
 * primitive comes from "../index.js" (the published barrel) so the surface
 * tested by the CLI matches the surface a third-party caller would see.
 *
 * Import strategy: the generalized-engine surface (runGeneralStep,
 * emitGeneralReceipt, XOR_INPUT, IRIS_INPUT, reconcileMultiStep,
 * verifyGeneralEngineReproduces, importPytorchSidecar, importJaxSidecar,
 * importTensorflowSidecar) is consumed via the namespace import `bplib`.
 * Named-import would fail at ESM load time on a missing binding —
 * namespace import returns `undefined` at access time, so v0.1/v0.2
 * subcommands keep loading cleanly and the lazy `requireLibExport` helper
 * surfaces a clear runtime error pointing at any missing export.
 */

import { readFileSync, readSync, statSync, writeFileSync, existsSync } from "node:fs";
import { extname, dirname, resolve as resolvePath } from "node:path";
import { fileURLToPath } from "node:url";
import { createRequire } from "node:module";
import {
  reconcileReceipt,
  type ReconciliationFailure,
  type MazurReceipt,
  validateReceiptSchema,
  verifyEngineReproduces,
  runMazurStep,
  emitMazurReceipt,
  MAZUR_INPUT,
} from "../index.js";
import * as bplib from "../index.js";

const require = createRequire(import.meta.url);
// Path resolves identically from both src/bin/bp.ts (test via tsx) and
// dist/bin/bp.js (built artifact) — both live two directories deep from
// the package root.
const pkg = require("../../package.json") as { version: string };

/**
 * Human-readable label per reconciliation rule index. Matches
 * docs/reconciliation.md. All 16 rules are wired as of v0.6 (v0.7
 * adds no new rules; only a third adapter). Rule 0 is the structural-
 * failure sentinel; Rules 1-8 are per-step (fire on `bp verify mazur`
 * and `bp verify general` and once per record under `bp verify multi`);
 * Rules 9, 10 are cross-step (fire only on `bp verify multi`); Rules
 * 11, 12, 13 fire on softmax+CE receipts (v0.5+); Rules 14, 15, 16 fire
 * on observer-mode imported receipts (v0.6+).
 */
const RULE_LABELS: Record<number, string> = {
  0: "structural failure",
  1: "output_error_signal mismatch",
  2: "backpropagated_sum or contribution mismatch",
  3: "hidden_error_signal mismatch",
  4: "update.gradient mismatch",
  5: "update.update inconsistent with update.gradient",
  6: "weight_after inconsistent with weight_before + update",
  7: "parameters_after inconsistent with parameters_before + update",
  8: "factor value disagrees with provenance",
  9: "multi-step parameter chain violation (parameters_before != prior parameters_after)",
  10: "multi-step trace identity violation (trace_id or step_index)",
  11: "softmax normalization violation (sum(forward[output].out) != 1.0)",
  12: "loss formula consistency violation (loss.per_output[u] or loss.total disagrees with topology.loss formula)",
  13: "dual-form consistency violation (jacobian_terms multiplication / summation / collapsed-vs-dual)",
  14: "engine-recompute differential (observer-mode receipt's foreign claim disagrees with backprop-trace engine recomputation)",
  15: "skip-basis required (engine_recompute_skipped_with_basis verification_state needs attestor.skip_basis from closed enum)",
  16: "attestation digest binding (attestor.signed_subject_digest does not match recomputed canonical-byte digest)",
  17: "trace-bundle binding (attestor.bundle_root_digest mismatch / heterogeneous bundle binding / post-binding mutation; INTEGRITY check only, not producer-authenticity)",
  18: "batch reduction consistency (loss.total != reduction(loss.per_sample.values()) per batch.reduction; catches mean-vs-sum confusion)",
  19: "sample-set coherence (per-sample maps' key set != batch.sample_order set; missing/duplicate/extra sample IDs in any ordered projection used for reduction/emission/canonical digest)",
  20: "optimizer-state shape consistency (Adam/AdamW: state_before/state_after {m, v} + optimizer_config.{name, beta1, beta2, epsilon, t, weight_decay}; sgd_momentum: state_before/state_after {buffer} + optimizer_config.{name, momentum}; STRUCTURAL consistency check NOT producer-authenticity — Fang et al. 2023 EuroS&P spoofing class applies)",
  21: "PyTorch-style SGD momentum recurrence + effective direction + parameter update (Sutskever et al. 2013 ICML / PyTorch torch.optim.SGD; 21a: buffer_after == momentum * buffer_before + (1 - dampening) * gradient; 21b: effective == (gradient + momentum * buffer_after) if nesterov else buffer_after; 21c: update == learning_rate * effective; descent direction; v0.9.3 widens v0.9.2's classical-only to full PyTorch torch.optim.SGD surface — Nesterov + dampening accepted; nesterov=true + dampening>0 rejected mirroring PyTorch ValueError; SGD coupled L2 weight decay deferred to v0.10; STRUCTURAL CHECK NOT producer-authenticity)",
  22: "Adam moment recurrences (Kingma & Ba 2014 arXiv:1412.6980 Algorithm 1 lines 9-10: m_after == beta1*m_before + (1-beta1)*gradient; v_after == beta2*v_before + (1-beta2)*gradient²; STRUCTURAL CHECK — does not verify gradient came from real data)",
  23: "Adam bias correction + t consistency (optimizer_config.t == step_index + 1 when both present; bias-correction divisors (1 - beta^t) non-degenerate; setup for Rule 24's m_hat/v_hat derivation chain)",
  24: "Adam/AdamW parameter update (Kingma & Ba 2014 Algorithm 1 line 13: update == lr * m_hat / (sqrt(v_hat) + epsilon); pinned epsilon OUTSIDE sqrt, PyTorch convention; AdamW's decoupled weight decay applies at Rule 7's AdamW branch; STRUCTURAL CHECK)",
  25: "optimizer-state chain (multi-step: Adam/AdamW state_before[step+1].{m,v} == state_after[step].{m,v} + optimizer_config.t monotonic +1; sgd_momentum state_before[step+1].buffer == state_after[step].buffer; analog of Rule 9 for parameter chain)",
  26: "optimizer-config constancy (multi-step: per-optimizer key list — Adam/AdamW: {beta1, beta2, epsilon, weight_decay}; sgd_momentum: {momentum, nesterov, dampening} — IDENTICAL across all receipts in a bundle; name ALWAYS checked; learning_rate EXCLUDED for LR schedules; t EXCLUDED — Rule 25 handles it for Adam)",
};

// =============================================================================
// argv parsing
// =============================================================================

const rawArgv = process.argv.slice(2);

// Flags handled here are agnostic to subcommand position so users can write
// `bp --json reconcile receipt foo.json` or
// `bp reconcile receipt foo.json --json`. Help/version are intentionally
// still position-sensitive (they're meant to be the first token).
const FLAG_TOKENS = new Set([
  "--json",
  "--format=json",
  "--verbose",
  "-V",
  "--warn-as-fail",
  "--strict",
  "--check",
]);

/**
 * Is `token` shaped like a CLI flag (and therefore NOT a valid value for a
 * value-bearing flag)? The bare `-` stdin sentinel and the bare `--`
 * separator are explicitly NOT flag-shaped — they are legitimate value tokens
 * in this CLI's grammar. cli-B-006 helper.
 */
function isFlagShaped(token: string | undefined): boolean {
  return (
    typeof token === "string" &&
    token.startsWith("-") &&
    token !== "-" &&
    token !== "--"
  );
}

function valueFlag(flag: string): string | undefined {
  // Supports both `--flag value` and `--flag=value`.
  const eqPrefix = `${flag}=`;
  for (let i = 0; i < rawArgv.length; i += 1) {
    const token = rawArgv[i] ?? "";
    if (token.startsWith(eqPrefix)) return token.slice(eqPrefix.length);
    if (token === flag) {
      // cli-B-006: missing-value guard. If `--flag` is the LAST token, or the
      // next token is itself a flag (e.g. `bp ... --out --json`), the value is
      // absent — return undefined rather than silently swallowing the next
      // flag as the value (which previously produced a file literally named
      // "--json"). The `-` / `--` sentinels are still accepted as values.
      const next = rawArgv[i + 1];
      if (next === undefined || isFlagShaped(next)) return undefined;
      return next;
    }
  }
  return undefined;
}

function hasFlag(flag: string): boolean {
  return rawArgv.includes(flag);
}

const jsonMode = rawArgv.some((a) => a === "--json" || a === "--format=json");
const verboseMode = rawArgv.some((a) => a === "--verbose" || a === "-V");
const warnAsFail = hasFlag("--warn-as-fail");
const strictMode = hasFlag("--strict");
const checkMode = hasFlag("--check");
const outFile = valueFlag("--out");
const colorOpt = valueFlag("--color");
const topologyOpt = valueFlag("--topology");

// Validate --color value early so the user gets exit-3 with a clear message
// before any subcommand work begins.
if (colorOpt !== undefined && !["auto", "never", "always"].includes(colorOpt)) {
  process.stderr.write(
    `bp: invalid value for --color: '${colorOpt}'. Expected 'auto', 'never', or 'always'.\n`,
  );
  process.exit(3);
}

// Strip every flag we recognize from argv before subcommand dispatch.
// Value-bearing flags also consume their next-token form (--out FILE).
function stripFlags(args: string[]): string[] {
  const out: string[] = [];
  for (let i = 0; i < args.length; i += 1) {
    const a = args[i] ?? "";
    if (FLAG_TOKENS.has(a)) continue;
    if (a.startsWith("--color")) continue;
    if (a === "--out") {
      // cli-B-006: consume the next token as the value ONLY if it is a real
      // value (not absent, not another flag) — mirrors valueFlag's guard so a
      // following flag like `--json` is NOT swallowed and stays parseable.
      if (!isFlagShaped(args[i + 1]) && args[i + 1] !== undefined) i += 1;
      continue;
    }
    if (a.startsWith("--out=")) continue;
    if (a === "--topology") {
      if (!isFlagShaped(args[i + 1]) && args[i + 1] !== undefined) i += 1;
      continue;
    }
    if (a.startsWith("--topology=")) continue;
    out.push(a);
  }
  return out;
}

const argv = stripFlags(rawArgv);

// =============================================================================
// global unknown-flag rejection (CLI-1)
// =============================================================================

// The complete set of value-bearing flags: each consumes its next token as a
// value (the `--flag value` form) OR carries it inline (the `--flag=value`
// form). Mirrors the consumption logic in stripFlags / valueFlag exactly so a
// flag's VALUE is never mistaken for an unknown flag. Note: `-` and `--` are
// accepted as values (isFlagShaped excludes them) so a consumed `-` is never
// flagged.
const VALUE_BEARING_FLAGS = ["--out", "--topology", "--color"] as const;

// Meta flags handled POSITIONALLY by the dispatcher (not in FLAG_TOKENS, so
// stripFlags leaves them in argv on purpose — `bp --help`, `bp validate --help`,
// `bp --version` all dispatch on argv position). They are RECOGNIZED for the
// unknown-flag check so they are not wrongly rejected, but are NOT stripped.
const META_FLAG_TOKENS = new Set(["--help", "-h", "--version", "-v"]);

// Subcommand-LOCAL flags: recognized globally for the unknown-flag check (so
// `bp examples pytorch --print` is not wrongly rejected by rejectUnknownFlags)
// but, like META_FLAG_TOKENS, NOT in FLAG_TOKENS — stripFlags leaves them in
// argv so the owning subcommand handler still reads them and validates context
// (`bp examples pytorch` rejects `--print` misuse itself). These are not
// verdict-changing, so global recognition does not reintroduce the
// silent-gate-downgrade risk CLI-1 closed for --strict / --warn-as-fail.
const SUBCOMMAND_LOCAL_FLAGS = new Set(["--print"]);

// Recognized flags for suggestion + membership. Includes every FLAG_TOKENS
// entry plus the value-bearing flags and the positional meta flags. Used both
// to decide whether a token is known and (via Damerau-Levenshtein) to suggest
// the intended flag for a typo.
const RECOGNIZED_FLAGS: string[] = [
  ...FLAG_TOKENS,
  ...VALUE_BEARING_FLAGS,
  ...META_FLAG_TOKENS,
  ...SUBCOMMAND_LOCAL_FLAGS,
];

/**
 * CLI-1: suggest the intended flag for an unrecognized flag-shaped token,
 * reusing the same Damerau-Levenshtein distance the subcommand suggester uses
 * (`--strcit` -> `--strict`, `--warn-as-fials` -> `--warn-as-fail`). Compares
 * against the canonical long-flag names (the value-bearing flags are matched on
 * their bare `--flag` form, so `--colr=always` still suggests `--color`).
 * Returns null when nothing is within a length-scaled threshold so we never
 * collapse a wholly-unrelated token onto a misleading suggestion.
 */
function suggestFlag(unknown: string): string | null {
  // Strip an inline `=value` so `--colr=always` is matched as `--colr`.
  const eqIdx = unknown.indexOf("=");
  const head = eqIdx === -1 ? unknown : unknown.slice(0, eqIdx);
  let best: { flag: string; dist: number } | null = null;
  for (const flag of RECOGNIZED_FLAGS) {
    const dist = damerauLevenshtein(head, flag);
    const threshold = Math.max(2, Math.ceil(flag.length / 3));
    if (dist > threshold) continue;
    if (best === null || dist < best.dist || (dist === best.dist && flag.length < best.flag.length)) {
      best = { flag, dist };
    }
  }
  return best ? best.flag : null;
}

/**
 * CLI-1: a flag-shaped token is RECOGNIZED if it is an exact FLAG_TOKENS entry,
 * a value-bearing flag in either `--flag` or `--flag=value` form, or one of the
 * bare `-` / `--` sentinels (which are legitimate value tokens, not flags).
 */
function isRecognizedFlagToken(token: string): boolean {
  if (token === "-" || token === "--") return true;
  if (FLAG_TOKENS.has(token)) return true;
  if (META_FLAG_TOKENS.has(token)) return true;
  if (SUBCOMMAND_LOCAL_FLAGS.has(token)) return true;
  for (const flag of VALUE_BEARING_FLAGS) {
    if (token === flag || token.startsWith(`${flag}=`)) return true;
  }
  return false;
}

/**
 * CLI-1: global unknown-flag rejection. After stripFlags has removed every
 * recognized flag (and consumed each value-bearing flag's value), any token
 * that still looks like a flag — `/^--/` for long flags or `/^-[^-]/` for
 * single-dash flags — and is NOT recognized was being silently dropped, so the
 * CLI exited 0 on an unknown flag. That violates the documented exit-3 contract
 * AND silently downgrades a CI gate when a verdict-changing flag is mistyped
 * (`--warn-as-fail` -> `--warn-as-fials`, `--strict` -> `--strcit`). Walk
 * rawArgv, skip every recognized flag and every consumed value, and exit 3 with
 * a structured INVALID_FLAG envelope naming the first offending token (with a
 * cheap fuzzy suggestion when one is in range). The bare `-` (stdin) and `--`
 * (separator) sentinels stay exempt.
 */
function rejectUnknownFlags(args: string[]): void {
  for (let i = 0; i < args.length; i += 1) {
    const token = args[i] ?? "";
    // Sentinels and recognized flags are fine; recognized value-bearing flags
    // also consume their following value so it is not re-examined as a flag.
    if (isRecognizedFlagToken(token)) {
      // For the `--flag value` form (not `--flag=value`), skip the consumed
      // value token if it is a real value (present, not itself flag-shaped) —
      // mirrors stripFlags / valueFlag so a value like `-` or a filename is
      // never flag-rejected.
      const isBareValueBearing = (VALUE_BEARING_FLAGS as readonly string[]).includes(token);
      if (isBareValueBearing && !isFlagShaped(args[i + 1]) && args[i + 1] !== undefined) {
        i += 1;
      }
      continue;
    }
    // Flag-shaped? `--xxx` (long) or `-x` (single-dash, not `--`/`-`). The
    // isFlagShaped helper already excludes the bare `-` / `--` sentinels.
    if (isFlagShaped(token)) {
      const suggestion = suggestFlag(token);
      exitWithUsageError(
        `unrecognized flag ${JSON.stringify(token)}.` +
          (suggestion ? ` Did you mean ${JSON.stringify(suggestion)}?` : "") +
          ` Run 'bp --help' for the recognized options.`,
        "INVALID_FLAG",
        3,
        suggestion ? { hint: `did you mean ${suggestion}?` } : undefined,
      );
    }
    // Non-flag token (a subcommand or file argument) — not our concern here.
  }
}

rejectUnknownFlags(rawArgv);

// =============================================================================
// color helpers (FT-C-004)
// =============================================================================

function shouldUseColor(stream: NodeJS.WriteStream): boolean {
  if (jsonMode) return false; // JSON output is never colorized.
  // Explicit user flag wins over environment. --color=always is treated as
  // "I really want color even if NO_COLOR is set in the env" (matches
  // ripgrep/fd/git's convention — NO_COLOR is for "no color by default,"
  // explicit flags override it).
  if (colorOpt === "always") return true;
  if (colorOpt === "never") return false;
  if (process.env.NO_COLOR !== undefined) return false;
  // auto / undefined: only when destination is a TTY.
  return Boolean(stream.isTTY);
}

const RED = "\x1b[31m";
const YELLOW = "\x1b[33m";
const GREEN = "\x1b[32m";
const BOLD = "\x1b[1m";
const RESET = "\x1b[0m";

function color(text: string, code: string, enabled: boolean): string {
  return enabled ? `${code}${text}${RESET}` : text;
}

// =============================================================================
// output helpers
// =============================================================================

/**
 * v0.7.0 — Emit a usage/IO error in the shipcheck Tier-1 Structured Error
 * Shape (`code`, `message`, `hint`, `cause?`, `retryable?`). Additive over
 * the v0.6.x signature: `hint` / `cause` / `retryable` are optional via
 * `opts`. Existing callers that pass only (message, code, exitCode) get
 * the v0.6.x envelope shape (no hint / cause / retryable fields). Callers
 * that pass `opts` get the full Tier-1 shape — preferred for new code.
 *
 * In human mode (default): writes the message to stderr; if `opts.hint`
 * is supplied, writes "Hint: <hint>" on the following line. In JSON mode:
 * writes a structured error envelope to stdout. Stderr is suppressed under
 * --json so CI consumers can parse stdout cleanly.
 *
 * Migration strategy: legacy callers embed "Hint: …" in the message string.
 * New callers should pass hint via `opts.hint` so CI consumers can parse
 * the structured field. Migration is incremental — both styles work; the
 * Tier-1 envelope is the eventual canonical shape.
 */
function exitWithUsageError(
  message: string,
  code = "USAGE",
  exitCode = 2,
  opts?: { hint?: string; cause?: string; retryable?: boolean },
): never {
  if (jsonMode) {
    const errorBody: {
      code: string;
      message: string;
      hint?: string;
      cause?: string;
      retryable?: boolean;
    } = { code, message };
    if (opts?.hint !== undefined) errorBody.hint = opts.hint;
    if (opts?.cause !== undefined) errorBody.cause = opts.cause;
    if (opts?.retryable !== undefined) errorBody.retryable = opts.retryable;
    const envelope = JSON.stringify({ ok: false, error: errorBody });
    process.stdout.write(`${envelope}\n`);
  } else {
    process.stderr.write(`bp: ${message}\n`);
    if (opts?.hint !== undefined) {
      process.stderr.write(`Hint: ${opts.hint}\n`);
    }
  }
  process.exit(exitCode);
}

function verboseLog(message: string): void {
  if (!verboseMode) return;
  // verbose diagnostics always go to stderr, even under --json, so they
  // don't pollute the parseable stdout. Prefix with `bp:` so CI grep
  // can pick them up.
  process.stderr.write(`bp: ${message}\n`);
}

// =============================================================================
// receipt reading (file + stdin)
// =============================================================================

/**
 * Read all of stdin as UTF-8. cli-B-007: when the `-` sentinel is used but
 * stdin is an interactive TTY (no piped input), `readFileSync(0, "utf-8")`
 * blocks until the user manually sends EOF (Ctrl+D / Ctrl+Z) — which reads as
 * a silent hang. Detect that case up front and exit with an actionable Tier-1
 * envelope telling the user how to feed stdin, instead of hanging. When stdin
 * IS piped (the normal `echo '{...}' | bp validate -` case) isTTY is false and
 * the read proceeds unchanged.
 */
const MAX_CLI_SINGLE_BYTES = 16 * 1024 * 1024;
const MAX_CLI_MULTI_BYTES = 64 * 1024 * 1024;

function readBoundedFileText(file: string, maxBytes: number): string {
  const st = statSync(file);
  if (st.size > maxBytes) {
    const err = new Error(
      `Input file ${file} is ${st.size} bytes, exceeding CLI limit of ${maxBytes} bytes.`,
    );
    (err as Error & { code?: string }).code = "BP_INPUT_TOO_LARGE";
    throw err;
  }
  return readFileSync(file, "utf-8");
}

function readStdinText(maxBytes: number = MAX_CLI_SINGLE_BYTES): string {
  if (process.stdin.isTTY) {
    exitWithUsageError(
      "no data on stdin: the '-' argument means 'read from stdin', but stdin is a " +
        "terminal (nothing is piped in).",
      "STDIN_IS_TTY",
      2,
      {
        hint:
          "pipe a receipt in, e.g. `cat receipt.jsonl | bp ... -` or " +
          "`echo '{...}' | bp ... -`; or pass a file path instead of '-'.",
        retryable: false,
      },
    );
  }
  const chunks: Buffer[] = [];
  const buf = Buffer.allocUnsafe(65536);
  let total = 0;
  for (;;) {
    let n: number;
    try {
      n = readSync(0, buf, 0, buf.length, null);
    } catch (err) {
      if ((err as NodeJS.ErrnoException).code === "EAGAIN") continue;
      throw err;
    }
    if (n === 0) break;
    total += n;
    if (total > maxBytes) {
      const err = new Error(
        `Stdin input exceeded CLI limit of ${maxBytes} bytes.`,
      );
      (err as Error & { code?: string }).code = "BP_INPUT_TOO_LARGE";
      throw err;
    }
    chunks.push(Buffer.from(buf.subarray(0, n)));
  }
  return Buffer.concat(chunks, total).toString("utf-8");
}

/**
 * Read and parse a receipt file. Supports `.json` (whole-file JSON) and
 * `.jsonl` (one JSON record per line, v0.1 = exactly one record).
 *
 * For `.jsonl` we first try strict line-by-line parsing. If every
 * non-empty line is a valid standalone JSON document, that is the record
 * set and v0.1 requires exactly one. Otherwise the file may be a
 * pretty-printed JSON object with a `.jsonl` extension (the v0.1
 * mazur.bad-gradient.jsonl fixture is shaped this way) — fall back to
 * parsing the whole file as a single JSON document.
 *
 * The special filename "-" reads from stdin and assumes JSON shape
 * (no extension to sniff).
 *
 * Throws on I/O errors and on JSON SyntaxError — callers translate
 * to exit-2.
 */
function readReceipt(file: string): unknown {
  if (file === "-") {
    const raw = readStdinText(MAX_CLI_SINGLE_BYTES);
    return JSON.parse(raw);
  }

  const raw = readBoundedFileText(file, MAX_CLI_SINGLE_BYTES);
  const ext = extname(file).toLowerCase();

  if (ext === ".jsonl") {
    const nonEmptyLines = raw.split(/\r?\n/).filter((l) => l.trim().length > 0);

    // Try strict line-by-line JSONL parse first.
    const lineRecords: unknown[] = [];
    let allLinesParseStandalone = true;
    for (const line of nonEmptyLines) {
      try {
        lineRecords.push(JSON.parse(line));
      } catch {
        allLinesParseStandalone = false;
        break;
      }
    }

    if (allLinesParseStandalone && lineRecords.length > 0) {
      if (lineRecords.length !== 1) {
        const err = new Error(
          `single-record JSONL is required here; got ${lineRecords.length} records. Use 'bp verify multi <file.jsonl>' for multi-record JSONL.`,
        );
        (err as Error & { code?: string }).code = "BP_JSONL_MULTI_RECORD";
        throw err;
      }
      return lineRecords[0];
    }

    // Fallback: whole-file parse (pretty-printed JSON masquerading as
    // .jsonl). This yields exactly one record by construction.
    return JSON.parse(raw);
  }

  // .json (or anything else): parse whole file.
  return JSON.parse(raw);
}

/**
 * Read a multi-record JSONL file and return the parsed records (one per
 * non-empty line). Used by `bp verify multi`.
 *
 * Unlike `readReceipt`, this function does NOT fall back to whole-file
 * JSON parsing — multi-record JSONL strictly requires one JSON document
 * per line. The special filename "-" reads from stdin.
 *
 * Throws on I/O errors and on per-line JSON SyntaxError with the line
 * number annotated — callers translate to exit-2 via exitOnReadError.
 */
function readMultiRecordJsonl(file: string): unknown[] {
  let raw: string;
  if (file === "-") {
    raw = readStdinText(MAX_CLI_MULTI_BYTES);
  } else {
    raw = readBoundedFileText(file, MAX_CLI_MULTI_BYTES);
  }
  const lines = raw.split(/\r?\n/).filter((l) => l.trim().length > 0);
  if (lines.length === 0) {
    const err = new Error(
      `bp verify multi: ${file === "-" ? "stdin" : file} contains no JSON records (empty or whitespace-only).`,
    );
    (err as Error & { code?: string }).code = "BP_JSONL_EMPTY";
    throw err;
  }
  return lines.map((line, i) => {
    try {
      return JSON.parse(line);
    } catch (err) {
      const message = `Invalid JSON at line ${i + 1}: ${(err as Error).message}`;
      const wrapped = new Error(message);
      (wrapped as Error & { code?: string }).code = "BP_JSONL_PARSE_ERROR";
      throw wrapped;
    }
  });
}

/**
 * Translate I/O / parse errors thrown by readReceipt and
 * readMultiRecordJsonl into the canonical exit-2 envelope. Centralized
 * here so reconcile + validate + verify share the recovery hints
 * verbatim.
 */
function exitOnReadError(err: unknown, file: string): never {
  const e = err as NodeJS.ErrnoException;
  // v0.7.0: migrated to Tier-1 envelope shape — hint, cause?, retryable?
  // emitted as structured fields under --json. Human-mode output
  // unchanged for ENOENT/EACCES/EISDIR (hint appears on second stderr
  // line via exitWithUsageError's opts.hint handling).
  if (e && e.code === "ENOENT") {
    exitWithUsageError(
      `file not found: ${file}.`,
      "ENOENT",
      2,
      {
        hint: "check the path or run from the repo root.",
        retryable: false,
      },
    );
  }
  if (e && e.code === "EACCES") {
    exitWithUsageError(
      `permission denied: ${file}.`,
      "EACCES",
      2,
      { hint: "check file permissions.", retryable: false },
    );
  }
  if (e && e.code === "EISDIR") {
    exitWithUsageError(
      `path is a directory, not a file: ${file}.`,
      "EISDIR",
      2,
      { hint: "provide a file path.", retryable: false },
    );
  }
  const codeStr = (e as Error & { code?: string }).code;
  if (codeStr === "BP_JSONL_MULTI_RECORD") {
    exitWithUsageError(e.message, "BP_JSONL_MULTI_RECORD");
  }
  if (codeStr === "BP_JSONL_EMPTY") {
    exitWithUsageError(e.message, "BP_JSONL_EMPTY");
  }
  if (codeStr === "BP_JSONL_PARSE_ERROR") {
    exitWithUsageError(
      e.message,
      "BP_JSONL_PARSE_ERROR",
      2,
      {
        hint: "each line of a multi-record JSONL file must be a standalone JSON object.",
        retryable: false,
      },
    );
  }
  if (err instanceof SyntaxError) {
    exitWithUsageError(
      `invalid JSON in ${file}: ${err.message}.`,
      "INVALID_JSON",
      2,
      {
        hint: "validate the receipt structure against schemas/receipt.v0.1.0.json or schemas/receipt.v0.2.0.json before reconciling.",
        retryable: false,
      },
    );
  }
  // cli-B-001: a routine multi-step training trace can be a >512MB JSONL.
  // readFileSync(path, "utf-8") throws ERR_STRING_TOO_LONG once the file
  // exceeds V8's max string length (~512MB, buffer.constants.MAX_STRING_LENGTH);
  // a buffer read past buffer.constants.MAX_LENGTH throws ERR_FS_FILE_TOO_LARGE.
  // Before this branch the human path hit the catch-all `throw err` and dumped a
  // raw Node stack, and the JSON path mislabeled it IO_ERROR / retryable:true —
  // misleading, since re-reading the same oversized file can never succeed. Map
  // both to a Tier-1 INPUT_TOO_LARGE envelope naming the ~512MB single-string
  // limit, with an actionable hint and retryable:false.
  if (
    codeStr === "ERR_STRING_TOO_LONG" ||
    codeStr === "ERR_FS_FILE_TOO_LARGE" ||
    codeStr === "BP_INPUT_TOO_LARGE"
  ) {
    exitWithUsageError(
      `input too large to read: ${file}. A single file read is capped at ~512MB ` +
        `(V8's maximum string length); this JSONL exceeds it.`,
      "INPUT_TOO_LARGE",
      2,
      {
        hint:
          "split the JSONL into smaller files and verify in batches " +
          "(e.g. 'bp verify multi' over each chunk), or stream a single step at a time.",
        retryable: false,
      },
    );
  }
  // Catch-all: any remaining I/O failure. NEVER surface a raw Node stack to a
  // CLI user (the historic `throw err` did exactly that in human mode). Emit a
  // structured Tier-1 envelope in BOTH human and JSON mode. retryable is set by
  // error class: a small allow-list of transient errnos (resource-exhaustion /
  // contention that may clear on a retry) is retryable; everything else,
  // including unknown failures, is not.
  const RETRYABLE_ERRNOS = new Set([
    "EAGAIN",
    "EBUSY",
    "EMFILE",
    "ENFILE",
    "ENOMEM",
    "ETIMEDOUT",
    "EINTR",
  ]);
  const retryable = typeof codeStr === "string" && RETRYABLE_ERRNOS.has(codeStr);
  const message = err instanceof Error ? err.message : String(err);
  exitWithUsageError(
    `could not read ${file}: ${message}`,
    "IO_ERROR",
    2,
    {
      hint: retryable
        ? "this looks like a transient I/O error (resource contention); retry shortly."
        : "verify the path is a readable file; if this persists, the file or filesystem may be damaged.",
      // cause carries the underlying errno (when present) so CI consumers can
      // branch on the specific failure without parsing the message string.
      ...(typeof codeStr === "string" ? { cause: codeStr } : {}),
      retryable,
    },
  );
}

/**
 * Best-effort extraction of schema_version + fixture id from a parsed
 * receipt, for verbose-mode diagnostics. Tolerates any shape — never
 * throws.
 */
function describeReceipt(receipt: unknown): { schemaVersion?: string; fixtureId?: string } {
  if (typeof receipt !== "object" || receipt === null) return {};
  const r = receipt as Record<string, unknown>;
  const out: { schemaVersion?: string; fixtureId?: string } = {};
  if (typeof r.schema_version === "string") out.schemaVersion = r.schema_version;
  // fixture id can live under fixture, fixture_id, id, or under provenance.fixture_id.
  if (typeof r.fixture === "string") {
    out.fixtureId = r.fixture;
  } else if (typeof r.fixture_id === "string") {
    out.fixtureId = r.fixture_id;
  } else if (typeof r.id === "string") {
    out.fixtureId = r.id;
  } else {
    const provenance = r.provenance;
    if (typeof provenance === "object" && provenance !== null) {
      const p = provenance as Record<string, unknown>;
      if (typeof p.fixture_id === "string") out.fixtureId = p.fixture_id;
      else if (typeof p.id === "string") out.fixtureId = p.id;
    }
  }
  return out;
}

// =============================================================================
// renderers
// =============================================================================

/**
 * Render a reconciliation-failure value (stored / recomputed / delta /
 * tolerance) without assuming it's a number.
 *
 * Rules 1-8 emit numeric stored/recomputed (the historic shape, and what
 * the ReconciliationFailure type declares). Rule 10 (trace identity, new
 * in v0.3) may emit string values when the mismatch is on a `trace_id`
 * (a 128-bit hex string, not a number) or on a `step_index` rendered as
 * a labelled string for clarity. Centralizing the coercion here keeps
 * the renderer tolerant of both shapes without leaking string-handling
 * into the per-rule code paths.
 *
 * For non-number values delta + tolerance have no meaningful engineering-
 * form readout — formatValue falls back to a plain String() coercion. The
 * Reconciler agent will widen the ReconciliationFailure type to mirror
 * this in v0.3.
 */
function formatValue(v: unknown): string {
  // Both numeric and non-numeric values coerce via String(); kept as a
  // single named renderer so callers don't inline String() at each site
  // (and so a future per-type rendering can land in one place).
  return String(v);
}

/**
 * Render delta/tolerance specifically — numeric values use the engineering-
 * form exponential readout (9 decimal places, matching v0.2's display
 * convention); non-numeric values (Rule 10 trace-id / step-index) fall
 * back to plain String() coercion since exponentiation is meaningless.
 */
function formatDeltaOrTolerance(v: unknown): string {
  if (typeof v === "number") return v.toExponential(9);
  return String(v);
}

/**
 * The noun for the compared quantity in a given rule's failure readout.
 *
 * The historic renderer hardcoded "gradient" for EVERY rule, which is wrong
 * for the many rules that do not compare a gradient: Rule 1 compares an output
 * error signal, Rule 11 a softmax probability sum, Rule 12 a loss, Rules 16/17
 * digests, and so on. We derive a per-rule noun so each failure reads
 * correctly. Rules whose compared quantity genuinely IS a gradient keep
 * "gradient"; everything else falls back to the neutral "value".
 *
 * Only rules with a clearly-correct specific noun are listed; the default is
 * "value" (always accurate, never misleading). This is intentionally
 * conservative — a wrong specific noun would be worse than a neutral one.
 */
function ruleValueNoun(rule: number): string {
  switch (rule) {
    // Rule 4 compares update.gradient == product(optimizer.factors): the
    // stored/recomputed quantity literally IS the gradient.
    case 4:
      return "gradient"
    default:
      return "value"
  }
}

function renderFailure(f: ReconciliationFailure): string {
  const label = RULE_LABELS[f.rule] ?? "rule mismatch";
  // Per-rule wording: the compared-quantity noun is derived from the rule so
  // non-gradient rules (Rule 1 signal, 11 softmax sum, 12 loss, 16/17 digests)
  // no longer mislabel their values as "gradient". The full per-rule nature of
  // the mismatch is also named on the header line via RULE_LABELS[f.rule].
  const noun = ruleValueNoun(f.rule);
  // Right-pad the two value labels to a fixed column so the readout stays
  // aligned regardless of the noun's length (e.g. "gradient" vs "value").
  const VALUE_COL = 21;
  const storedLabel = `stored ${noun}:`.padEnd(VALUE_COL);
  const recomputedLabel = `recomputed ${noun}:`.padEnd(VALUE_COL);
  const lines = [
    `Rule ${f.rule}: ${label} on ${f.parameter_id ?? "(unknown parameter)"}`,
    `  field_path:          ${f.field_path}`,
    `  ${storedLabel}${formatValue(f.stored)}`,
    `  ${recomputedLabel}${formatValue(f.recomputed)}`,
    `  delta:               ${formatDeltaOrTolerance(f.delta)}`,
    `  tolerance:           ${formatDeltaOrTolerance(f.tolerance)}`,
  ];
  if (f.cascade_of_rule !== undefined) {
    lines.push(
      `  Note: cascades from Rule ${f.cascade_of_rule}. Fix Rule ${f.cascade_of_rule} first.`,
    );
  }
  lines.push("");
  return lines.join("\n");
}

// =============================================================================
// usage text
// =============================================================================

function usageText(): string {
  return [
    `bp — backprop-trace CLI v${pkg.version}`,
    "",
    "Usage:",
    "  Reconcile / verify:",
    "    bp reconcile receipt <file>     Reconcile a receipt against the reconciliation rules",
    "    bp verify mazur [<file>]        Full Mazur gate (v0.1 receipts)",
    "    bp verify general <file>        Generalized verify (v0.2+ receipts; softmax+CE; observer-mode)",
    "    bp verify multi <file.jsonl>    Multi-record verify (Rules 1-8 per record + Rules 9, 10)",
    "    bp validate <file>              Schema-validate receipt (auto-detects v0.1/0.2/0.3/0.4)",
    "",
    "  Generate canonical receipt bytes (engine-authored fixtures):",
    "    bp generate mazur [--out <file>]              Re-run Mazur engine",
    "    bp generate xor   [--out <file>]              Re-run XOR engine",
    "    bp generate iris  [--out <file>]              Re-run iris engine",
    "    bp generate from-config <file> [--out <file>] Re-run engine from a topology+input JSON",
    "",
    "  Ingest external framework traces (v0.6+; observer-mode receipts):",
    "    bp import pytorch    <sidecar.jsonl>          Ingest PyTorch framework trace + Rule 14 diff",
    "    bp import jax        <sidecar.jsonl>          Ingest JAX framework trace + Rule 14 diff",
    "    bp import tensorflow <sidecar.jsonl>          Ingest TensorFlow framework trace + Rule 14 diff",
    "",
    "  Author / validate topology+input configs:",
    "    bp scaffold topology --topology mazur|xor|iris [--out <file>]",
    "                                    Write a starter GeneralInput JSON for editing",
    "    bp validate-input <file>        Schema-validate a topology+input config",
    "",
    "  Live framework helpers (v0.10+; OBSERVER ONLY — Rule 14 is the authority):",
    "    bp examples pytorch [--print]   Print path of (or cat) the bundled PyTorch helper",
    "                                    `bp examples pytorch --print > pytorch_trace_helper.py`",
    "                                    then `from pytorch_trace_helper import TraceDumper`",
    "",
    "  Meta:",
    "    bp --version                    Print version",
    "    bp --help                       Print this message",
    "",
    "OPTIONS",
    "  --json                          Machine-readable JSON output (Tier-1 error envelope)",
    "  --verbose, -V                   Diagnostic stderr",
    "  --color=auto|never|always       Color output (auto detects TTY; honors NO_COLOR)",
    "  --out <file>                    (generate / scaffold / import) write to file",
    "  --check                         (generate) compare vs golden, exit 1 on drift",
    "  --topology <name>               (scaffold topology) which seed topology to write",
    "  --warn-as-fail                  (verify) treat WARNs as failures",
    "  --strict                        (verify) treat any non-PASS as failure",
    "  -                               (file arg) read from stdin",
    "  --help, -h                      Print this message",
    "",
    "Exit codes",
    "  0  success / pass",
    "  1  reconciliation/verification failure (or import differential disagreement)",
    "  2  usage or I/O error",
    "  3  invalid CLI argument",
    "  4  reserved (not emitted today; held for a future unimplemented-adapter state)",
    "",
    "EXAMPLES",
    "  bp reconcile receipt fixtures/mazur.golden.jsonl",
    "  bp verify mazur",
    "  bp verify general fixtures/xor.golden.jsonl",
    "  bp verify general fixtures/softmax-ce.golden.jsonl",
    "  bp verify multi fixtures/xor.multi-step.jsonl",
    "  bp generate mazur --check",
    "  bp generate xor   --out my-xor.jsonl",
    "  bp generate iris  --check",
    "  bp generate from-config my-topology.json",
    "  bp import pytorch    fixtures/external/pytorch.softmax-ce.sidecar.jsonl",
    "  bp import jax        fixtures/external/jax.softmax-ce.sidecar.jsonl",
    "  bp import tensorflow fixtures/external/tensorflow.softmax-ce.sidecar.jsonl",
    "  bp scaffold topology --topology xor --out my-xor.input.json",
    "  bp validate-input my-topology.json",
    "  bp validate fixtures/mazur.golden.jsonl",
    "  echo '{...}' | bp validate -",
    "",
    "For more information: https://github.com/mcp-tool-shop-org/backprop-trace",
    "",
  ].join("\n");
}

function receiptUsageText(): string {
  return [
    "Usage: bp reconcile receipt <file> [--json] [--verbose]",
    "",
    "  Reconcile the math claims in a receipt against the reconciliation",
    "  rules in docs/reconciliation.md (per-receipt math, multi-step",
    "  parameter-chain + trace-identity, softmax normalization, loss",
    "  formula, GATED dual-form, engine-recompute differential for",
    "  observer-mode imports, skip-basis, GATED attestation digest",
    "  binding, batch reduction, optimizer-state, and optimizer recurrences).",
    "",
    "  <file>  Path to a receipt JSON document. Accepted extensions:",
    "            .json   — parsed as a single JSON document.",
    "            .jsonl  — parsed as JSONL containing exactly one record.",
    "                      For multi-record JSONL use 'bp verify multi'.",
    "            -       — read JSON from stdin.",
    "",
    "  Options:",
    "    --json         Emit machine-readable JSON to stdout instead of human text.",
    "    --verbose, -V  Print processing diagnostics to stderr before the run.",
    "",
    "  Exit codes:",
    "    0  All implemented rules pass within tolerance.",
    "    1  At least one rule failed; details on stderr (or stdout with --json).",
    "    2  Usage or I/O error (missing file, unreadable, invalid JSON,",
    "       or >1 record in a .jsonl file).",
    "",
  ].join("\n");
}

function verifyGeneralUsageText(): string {
  return [
    "Usage: bp verify general <file> [--json] [--verbose] [--warn-as-fail] [--strict]",
    "",
    "  Generalized verify gate for v0.2+ receipts (XOR, iris, softmax+CE,",
    "  observer-mode imports). Composes:",
    "    1. Schema validation (auto-detects v0.2.0 / v0.3.0 / v0.4.0)",
    "    2. Reconciliation against the applicable reconciliation rules. For observer-mode",
    "       receipts (fixture_status.authoring_state=\"external_imported\") this",
    "       is where Rule 14 (engine-recompute differential within",
    "       attestor.differential_tolerance) fires — the governing soundness",
    "       gate for imported foreign-framework math.",
    "    3. Engine reproduction (byte-equality recompute). RUN only for",
    "       engine-authored receipts. SKIPPED for observer-mode receipts:",
    "       their canonical bytes carry foreign framework math that the engine",
    "       will not byte-match by design, so Rule 14 (step 2) is the gate",
    "       instead. The SKIP line names the reconcile/Rule-14 outcome.",
    "",
    "  This subcommand intentionally skips Mazur-specific checks:",
    "    - No byte-equal vs a Mazur golden fixture",
    "    - No published-anchor drift (Mazur-only)",
    "    - Multi-step Rules 9, 10 fire only on 'bp verify multi'",
    "",
    "  <file>  Path to a v0.2+ receipt (.json or .jsonl, single",
    "          record), or '-' to read from stdin.",
    "",
    "  Options:",
    "    --json           Emit machine-readable JSON to stdout.",
    "    --verbose, -V    Diagnostic stderr.",
    "    --warn-as-fail   Treat WARN findings as failures.",
    "    --strict         Treat any non-PASS finding (WARN, SKIP) as failure.",
    "",
    "  Exit codes:",
    "    0  All checks pass.",
    "    1  At least one check failed.",
    "    2  Usage or I/O error.",
    "    3  Invalid CLI argument.",
    "",
  ].join("\n");
}

function verifyMultiUsageText(): string {
  return [
    "Usage: bp verify multi <file.jsonl> [--json] [--verbose] [--warn-as-fail] [--strict]",
    "",
    "  Multi-record verify for training-run JSONL. Each line of the input",
    "  file is parsed as a v0.2-schema receipt representing one training",
    "  step. The gate runs:",
    "",
    "    Per record:",
    "      1. Schema validation",
    "      2. Reconciliation against Rules 1-8",
    "",
    "    Cross record:",
    "      3. Rule 9  — parameter chain (parameters_before equals prior",
    "                   record's parameters_after within tolerance)",
    "      4. Rule 10 — trace identity (shared trace_id, sequential",
    "                   step_index 0..N-1)",
    "",
    "  <file.jsonl>  Path to a multi-record JSONL file, or '-' to read",
    "                from stdin.",
    "",
    "  Options:",
    "    --json           Emit machine-readable JSON to stdout.",
    "    --verbose, -V    Diagnostic stderr (record count, schema_versions).",
    "    --warn-as-fail   Treat WARN findings as failures.",
    "    --strict         Treat any non-PASS finding (WARN, SKIP) as failure.",
    "",
    "  Exit codes:",
    "    0  All per-record + cross-record checks pass.",
    "    1  At least one check failed.",
    "    2  Usage or I/O error (missing file, bad JSON on a line, empty file).",
    "    3  Invalid CLI argument.",
    "",
  ].join("\n");
}

function verifyUsageText(): string {
  return [
    "Usage: bp verify mazur [<file>] [--json] [--verbose] [--warn-as-fail] [--strict]",
    "",
    "  Full gate per docs/reconciliation.md:264. Composes:",
    "    1. Schema validation against schemas/receipt.v0.1.0.json",
    "    2. Reconciliation against the applicable reconciliation rules",
    "    3. Engine reproduction (re-run the engine, compare receipts)",
    "    4. Byte equality against fixtures/mazur.golden.jsonl",
    "    5. Fixture status enum checks",
    "    6. Published-anchor drift against fixtures/mazur.published.json",
    "       (hard_gate=true claims fail the build; hard_gate=false claims WARN)",
    "",
    "  <file>  Optional path to the receipt to verify. Default:",
    "          fixtures/mazur.golden.jsonl.",
    "",
    "  Options:",
    "    --json           Emit machine-readable JSON to stdout.",
    "    --verbose, -V    Diagnostic stderr.",
    "    --warn-as-fail   Treat WARN findings (e.g. soft-drift) as failures.",
    "    --strict         Treat any non-PASS finding (WARN, SKIP) as failure.",
    "",
    "  Exit codes:",
    "    0  All checks pass (or warn-only with default gating).",
    "    1  At least one check failed.",
    "    2  Usage or I/O error.",
    "    3  Invalid CLI argument.",
    "",
  ].join("\n");
}

function generateUsageText(): string {
  return [
    "Usage: bp generate mazur [--out <file>] [--check] [--json] [--verbose]",
    "",
    "  Re-run the Mazur 2-2-2 engine and emit the canonical JSONL receipt.",
    "",
    "  Default (no flags): write the canonical bytes to stdout.",
    "  --out <file>     Write to <file> instead of stdout.",
    "  --check          Compare against fixtures/mazur.golden.jsonl;",
    "                   exit 0 if byte-equal, exit 1 on drift.",
    "  --json           In --check mode, emit a JSON envelope to stdout",
    "                   reporting ok/false and drift_offset.",
    "",
    "  Exit codes:",
    "    0  Success (bytes written or --check passed).",
    "    1  Drift detected under --check.",
    "    2  Usage or I/O error.",
    "",
  ].join("\n");
}

function generateXorUsageText(): string {
  return [
    "Usage: bp generate xor [--out <file>] [--check] [--json] [--verbose]",
    "",
    "  Re-run the XOR-sigmoid 2-2-1 engine and emit the canonical JSONL",
    "  receipt.",
    "",
    "  Default (no flags): write the canonical bytes to stdout.",
    "  --out <file>     Write to <file> instead of stdout.",
    "  --check          Compare against fixtures/xor.golden.jsonl;",
    "                   exit 0 if byte-equal, exit 1 on drift.",
    "  --json           In --check mode, emit a JSON envelope to stdout",
    "                   reporting ok/false and drift_offset.",
    "",
    "  Exit codes:",
    "    0  Success (bytes written or --check passed).",
    "    1  Drift detected under --check.",
    "    2  Usage or I/O error.",
    "",
  ].join("\n");
}

function generateIrisUsageText(): string {
  return [
    "Usage: bp generate iris [--out <file>] [--check] [--json] [--verbose]",
    "",
    "  Re-run the iris 4-3-3 sigmoid engine and emit the canonical JSONL",
    "  receipt for the canonical first iris sample.",
    "",
    "  Default (no flags): write the canonical bytes to stdout.",
    "  --out <file>     Write to <file> instead of stdout.",
    "  --check          Compare against fixtures/iris.golden.jsonl;",
    "                   exit 0 if byte-equal, exit 1 on drift.",
    "  --json           In --check mode, emit a JSON envelope to stdout",
    "                   reporting ok/false and drift_offset.",
    "",
    "  Exit codes:",
    "    0  Success (bytes written or --check passed).",
    "    1  Drift detected under --check.",
    "    2  Usage or I/O error.",
    "",
  ].join("\n");
}

function validateUsageText(): string {
  return [
    "Usage: bp validate <file> [--json] [--verbose]",
    "",
    "  Validate a receipt against the schema matching its declared",
    "  schema_version. Auto-detects v0.1.0 / v0.2.0 / v0.3.0 / v0.4.0.",
    "  Schema only — no math reconciliation, no engine reproduction.",
    "",
    "  <file>  Path to a receipt (.json or .jsonl), or '-' to read from stdin.",
    "",
    "  Options:",
    "    --json         Emit machine-readable JSON with errors[] array.",
    "    --verbose, -V  Diagnostic stderr.",
    "",
    "  Exit codes:",
    "    0  Receipt is structurally valid.",
    "    1  Receipt failed schema validation.",
    "    2  Usage or I/O error.",
    "",
  ].join("\n");
}

function generateFromConfigUsageText(): string {
  return [
    "Usage: bp generate from-config <file> [--out <file>] [--check] [--json] [--verbose]",
    "",
    "  Read a topology+input JSON config, run the generalized engine (Math",
    "  agent's runGeneralStep), and emit the canonical v0.2.0-schema JSONL",
    "  receipt. Reuses the same emission pipeline as `bp generate xor|iris`",
    "  so authored configs and shipped fixtures share one byte-equal contract.",
    "",
    "  The input file is validated against schemas/topology-input.v0.4.0.json",
    "  before the engine runs. Receipt-only fields (forward, loss, updates,",
    "  parameters_after, post_update_forward, post_update_loss, fixture_status)",
    "  are explicitly REJECTED by that schema — authored bytes can never",
    "  masquerade as receipt bytes (trust-boundary mitigation, design memo §7).",
    "",
    "  <file>  Path to a topology+input JSON document, or '-' to read JSON",
    "          from stdin. Use `bp scaffold topology --topology xor` to",
    "          generate a starter file to edit.",
    "",
    "  Default (no flags): write canonical bytes to stdout.",
    "  --out <file>     Write to <file> instead of stdout.",
    "  --check          Compare emitted bytes against an existing golden",
    "                   fixture (path supplied via --out, e.g.",
    "                   `bp generate from-config my.json --check --out",
    "                   fixtures/my.golden.jsonl`); exit 0 on byte-equal,",
    "                   exit 1 on drift.",
    "  --json           In --check mode, emit a JSON envelope to stdout",
    "                   reporting ok/false + drift_offset.",
    "",
    "  Exit codes:",
    "    0  Success (bytes written or --check passed).",
    "    1  Drift detected under --check, or input schema-invalid.",
    "    2  Usage or I/O error.",
    "    3  Invalid CLI argument (e.g. --check without --out).",
    "",
  ].join("\n");
}

/**
 * Resolve the absolute path of a file BUNDLED with this package — i.e. a
 * path relative to the npm package root (one level above `dist/`). Use
 * this for any built-in fixture, schema, helper, or example the CLI
 * references by default (no user-supplied path). Reading these via plain
 * `readFileSync("fixtures/mazur.golden.jsonl", ...)` works when invoked
 * from the repo root during development BUT BREAKS when the package is
 * installed via npm and invoked from a different cwd — pack-install-smoke
 * (v0.10.2) is the gate that catches this regression class.
 *
 * Returns null when the file is not found at any candidate location
 * (e.g. somebody manually trimmed scripts/ from their install). The
 * caller surfaces that as a Tier-1 user error rather than crashing.
 */
function resolveBundledFile(relPath: string): string | null {
  const here = dirname(fileURLToPath(import.meta.url));
  // dist/bin/bp.js → up two levels gets package root
  const fromDist = resolvePath(here, "..", "..", relPath);
  if (existsSync(fromDist)) return fromDist;
  // Fallback: running from src/bin/bp.ts via tsx (developer mode)
  const fromSrc = resolvePath(here, "..", "..", relPath);
  if (existsSync(fromSrc)) return fromSrc;
  return null;
}

/**
 * Resolve the absolute path of the bundled live PyTorch helper file. The
 * helper lives at `<pkg root>/scripts/extract/pytorch.py` at install time —
 * for npm-published installs it ships via `files[]: ["scripts/**"]` in
 * package.json. Convenience wrapper around resolveBundledFile.
 */
function resolvePytorchHelperPath(): string | null {
  // NOTE: pass the relPath as a plain string with forward slashes — do
  // NOT use `resolvePath(...)` on the components, since path.resolve
  // resolves relative segments against process.cwd() (the user's
  // invocation cwd), producing wrong-rooted paths in installed packages.
  return resolveBundledFile("scripts/extract/pytorch.py");
}

function examplesUsageText(): string {
  return [
    "Usage: bp examples <framework> [--print]",
    "",
    "  Print the absolute path of (or cat the contents of) a bundled live",
    "  framework helper. Ships PyTorch and JAX helpers:",
    "",
    "    bp examples pytorch              Print the path of",
    "                                     scripts/extract/pytorch.py.",
    "    bp examples pytorch --print      Cat the PyTorch helper to stdout.",
    "    bp examples jax                  Print the path of",
    "                                     scripts/extract/jax.py.",
    "    bp examples jax --print          Cat the JAX helper to stdout (pipe",
    "                                     into a local file).",
    "",
    "  TRUST BOUNDARY: a helper is an observer that extracts a framework-trace",
    "  sidecar. It is NEVER a verifier. Rule 14 (engine-recompute differential)",
    "  in `bp import <framework>` is the authority on every helper-emitted",
    "  sidecar. See docs/live-helpers.md.",
    "",
    "  Exit codes:",
    "    0  Success.",
    "    2  Usage or I/O error (helper file missing).",
    "    3  Invalid CLI argument.",
    "",
  ].join("\n");
}

function examplesPytorchUsageText(): string {
  return [
    "Usage: bp examples pytorch [--print]",
    "",
    "  Default (no flag): print the absolute filesystem path of the bundled",
    "  PyTorch helper. The user can then `cat`, `cp`, or `less` it.",
    "",
    "    --print              Cat the helper's bytes to stdout. Useful for",
    "                         pipe-into-file:",
    "                             bp examples pytorch --print > pytorch_trace_helper.py",
    "                         Then in the user's training code:",
    "                             from pytorch_trace_helper import TraceDumper",
    "",
    "  v0.10 ships PyTorch SGD + Adam only. AdamW + sgd_momentum live-helper",
    "  branches deferred to v0.10.1. See docs/live-helpers.md for the v0.10",
    "  scope + trust boundary statement.",
    "",
    "  Exit codes:",
    "    0  Success.",
    "    2  Usage or I/O error (helper file missing from package).",
    "    3  Invalid CLI argument.",
    "",
  ].join("\n");
}

function runExamplesPytorch(printFlag: string | undefined): never {
  const helperPath = resolvePytorchHelperPath();
  if (helperPath === null) {
    exitWithUsageError(
      "bp examples pytorch: helper file scripts/extract/pytorch.py not found in this package. " +
        "The helper SHOULD ship with the npm package via package.json files[] — " +
        "if you're running from a local checkout, ensure scripts/extract/pytorch.py exists; " +
        "if from a pnpm/npm install, try reinstalling @mcptoolshop/backprop-trace.",
      "HELPER_FILE_MISSING",
      2,
    );
  }
  if (printFlag === undefined) {
    // Print the path only.
    if (jsonMode) {
      process.stdout.write(JSON.stringify({ ok: true, helper_path: helperPath }) + "\n");
    } else {
      process.stdout.write(helperPath + "\n");
    }
    process.exit(0);
  }
  if (printFlag === "--print") {
    const bytes = readFileSync(helperPath, "utf-8");
    process.stdout.write(bytes);
    process.exit(0);
  }
  exitWithUsageError(
    `bp examples pytorch: unrecognized flag ${JSON.stringify(printFlag)}. Use --print or no flag. ` +
      `Run 'bp examples pytorch --help' for usage.`,
    "INVALID_FLAG",
    3,
  );
}

/**
 * Resolve the absolute path of the bundled live JAX helper file
 * (`<pkg root>/scripts/extract/jax.py`, shipped via `files[]: ["scripts/**"]`).
 */
function resolveJaxHelperPath(): string | null {
  return resolveBundledFile("scripts/extract/jax.py");
}

function examplesJaxUsageText(): string {
  return [
    "Usage: bp examples jax [--print]",
    "",
    "  Default (no flag): print the absolute filesystem path of the bundled",
    "  live JAX helper. The user can then `cat`, `cp`, or `less` it.",
    "",
    "    --print              Cat the helper's bytes to stdout. Useful for",
    "                         pipe-into-file:",
    "                             bp examples jax --print > jax_trace_helper.py",
    "",
    "  The JAX helper uses jax.grad (negated to descent) and folds a",
    "  jax.make_jaxpr(jax.grad(loss)) digest into the forensic block — a",
    "  stronger trust boundary than PyTorch eager. It REQUIRES",
    "  jax.config.update('jax_enable_x64', True) + CPU (the determinism",
    "  contract). Observer-only — Rule 14 is the authority. See",
    "  docs/live-helpers.md.",
    "",
    "  Exit codes:",
    "    0  Success.",
    "    2  Usage or I/O error (helper file missing from package).",
    "    3  Invalid CLI argument.",
    "",
  ].join("\n");
}

function runExamplesJax(printFlag: string | undefined): never {
  const helperPath = resolveJaxHelperPath();
  if (helperPath === null) {
    exitWithUsageError(
      "bp examples jax: helper file scripts/extract/jax.py not found in this package. " +
        "The helper SHOULD ship with the npm package via package.json files[] — " +
        "if you're running from a local checkout, ensure scripts/extract/jax.py exists; " +
        "if from a pnpm/npm install, try reinstalling @mcptoolshop/backprop-trace.",
      "HELPER_FILE_MISSING",
      2,
    );
  }
  if (printFlag === undefined) {
    if (jsonMode) {
      process.stdout.write(JSON.stringify({ ok: true, helper_path: helperPath }) + "\n");
    } else {
      process.stdout.write(helperPath + "\n");
    }
    process.exit(0);
  }
  if (printFlag === "--print") {
    const bytes = readFileSync(helperPath, "utf-8");
    process.stdout.write(bytes);
    process.exit(0);
  }
  exitWithUsageError(
    `bp examples jax: unrecognized flag ${JSON.stringify(printFlag)}. Use --print or no flag. ` +
      `Run 'bp examples jax --help' for usage.`,
    "INVALID_FLAG",
    3,
  );
}

function scaffoldTopologyUsageText(): string {
  return [
    "Usage: bp scaffold topology --topology mazur|xor|iris [--out <file>] [--json]",
    "",
    "  Write a starter topology+input JSON config matching one of the",
    "  shipped fixtures (Mazur 2-2-2, XOR-sigmoid 2-2-1, iris 4-3-3). The",
    "  emitted file is a valid `bp generate from-config` input — edit it to",
    "  experiment with weights, learning rates, or activations without",
    "  touching TypeScript.",
    "",
    "  Default (no flags): write the JSON to stdout.",
    "  --topology mazur|xor|iris   Which seed topology to emit. Required.",
    "  --out <file>                Write to <file> instead of stdout.",
    "  --json                      With --out, emit a {ok, output_path}",
    "                              envelope to stdout (the file itself is",
    "                              always JSON). Without --out, behaves the",
    "                              same as the default.",
    "",
    "  Note (mazur path): if the library has not yet exported a generalized",
    "  MAZUR_GENERAL_INPUT binding (Library/Engine agent coordination), this",
    "  subcommand assembles one at scaffold time by combining the v0.1",
    "  MAZUR_INPUT scalars with MAZUR_TOPOLOGY. The output is structurally a",
    "  GeneralInput either way.",
    "",
    "  Exit codes:",
    "    0  Success.",
    "    2  Usage or I/O error.",
    "    3  Invalid --topology value, or missing --topology argument.",
    "",
  ].join("\n");
}

function validateInputUsageText(): string {
  return [
    "Usage: bp validate-input <file> [--json] [--verbose]",
    "",
    "  Schema-validate a topology+input config against",
    "  schemas/topology-input.v0.4.0.json. Schema-only — does NOT run the",
    "  engine. Use `bp generate from-config <file>` to run the engine.",
    "",
    "  <file>  Path to a topology+input JSON document (.json or .jsonl with",
    "          exactly one record), or '-' to read JSON from stdin.",
    "",
    "  Options:",
    "    --json         Emit machine-readable JSON with errors[] array.",
    "    --verbose, -V  Diagnostic stderr.",
    "",
    "  Exit codes:",
    "    0  Input is structurally valid.",
    "    1  Input failed schema validation.",
    "    2  Usage or I/O error.",
    "    3  Invalid CLI argument.",
    "",
  ].join("\n");
}

function importUsageText(): string {
  return [
    "Usage: bp import <framework> <sidecar-file> [--out <file>]",
    "",
    "  Convert a framework-trace sidecar (JSONL) into an observer-mode",
    "  v0.4.0 receipt. The sidecar carries the foreign framework's",
    "  claimed math; the importer adds attestor + source_framework +",
    "  fixture_status and runs the backprop-trace engine as differential",
    "  witness. Use `bp verify general <out>` afterward to independently",
    "  re-run the verification.",
    "",
    "  Frameworks (per-framework subcommands; no auto-detection):",
    "    bp import pytorch    <sidecar.jsonl>            — single-step (v0.6.0)",
    "    bp import jax        <sidecar.jsonl>            — single-step (v0.6.1)",
    "    bp import tensorflow <sidecar.jsonl>            — single-step (v0.7.0)",
    "    bp import pytorch    multi <sidecar.jsonl>      — multi-step JSONL stream (v0.8)",
    "    bp import jax        multi <sidecar.jsonl>      — multi-step JSONL stream (v0.8)",
    "    bp import tensorflow multi <sidecar.jsonl>      — multi-step JSONL stream (v0.8)",
    "",
    "  Multi-step ingestion reads a framework-trace.v0.2.0 JSONL stream and",
    "  emits N observer-mode v0.4.0 receipts (one per line) suitable for",
    "  piping into `bp verify multi -` for cross-step Rules 9 + 10.",
    "  Optional Rule 17 (bundle-integrity binding, NOT producer authenticity)",
    "  is always added by the multi-step importer.",
    "",
    "  Run `bp import <framework> --help` for framework-specific details.",
    "",
  ].join("\n");
}

function importJaxUsageText(): string {
  return [
    "Usage: bp import jax <sidecar.jsonl> [--out <file>] [--json]",
    "",
    "  Convert a framework-trace.v0.1.0 sidecar (emitted by a JAX",
    "  training-loop helper) into an observer-mode v0.4.0 receipt.",
    "",
    "  Same trust model as bp import pytorch: foreign claims become the",
    "  canonical fields, the backprop-trace engine runs differentially",
    "  as witness, Rule 14 enforces agreement within",
    "  attestor.differential_tolerance at reconcile time.",
    "",
    "  <sidecar.jsonl>  Path to a framework-trace.v0.1.0 sidecar JSON file.",
    "                   The file must declare source_framework.name == 'jax'.",
    "                   Use '-' to read from stdin.",
    "",
    "  Options:",
    "    --out <file>   Write the receipt to <file> instead of stdout.",
    "    --json         Emit machine-readable JSON summary with the",
    "                    import result + differential check outcome.",
    "    --verbose, -V  Diagnostic stderr.",
    "",
    "  JAX-specific authoring notes (extractor side, not importer):",
    "    - Flatten jax.tree_util.tree_flatten(params) to a {param_id: value}",
    "      dict. A flatten-order swap surfaces as Rule 14 disagreement.",
    "    - JAX float32 default vs Node binary64: default differential_tolerance",
    "      {atol:1e-6, rtol:1e-4} absorbs cross-precision drift for small",
    "      networks. Larger networks may need looser per-receipt tolerance.",
    "    - vmap/scan/pmap produce batched values; emit one sidecar per step,",
    "      not one per batch. Schema validation rejects extra dimensions.",
    "",
    "  Exit codes (identical to bp import pytorch):",
    "    0  Import succeeded AND engine-recompute differential agreed.",
    "    1  Import succeeded but differential check DISAGREED.",
    "    2  Usage / I/O / schema-validation error.",
    "    3  Invalid CLI argument.",
    "",
  ].join("\n");
}

function importStreamUsageText(framework: "pytorch" | "jax" | "tensorflow"): string {
  return [
    `Usage: bp import ${framework} multi <sidecar.jsonl> [--out <file>] [--json]`,
    "",
    `  v0.8 multi-step observer-mode ingestion. Reads a framework-trace.v0.2.0`,
    `  JSONL stream (one ${framework} sidecar record per line, in step order)`,
    `  and emits N observer-mode v0.4.0 receipts (one per line on stdout, or`,
    `  to --out <file>) ready to pipe into 'bp verify multi -' for cross-step`,
    `  Rules 9 (parameter chain) + 10 (trace identity).`,
    "",
    `  Per-step Rule 14 (engine-recompute differential) fires inside the`,
    `  importer at ingest time. All receipts in the bundle are bound by a`,
    `  Rule 17 'attestor.bundle_root_digest' (recomputed sha256 over the`,
    `  canonical-byte concatenation of every receipt with bundle_root_digest`,
    `  stripped). Rule 17 catches BUNDLE INTEGRITY failures — accidental`,
    `  splice, post-binding mutation, inconsistent bundle roots — but does`,
    `  NOT prove producer authenticity (an attacker who controls all receipt`,
    `  bytes and recomputes the bundle digest passes Rule 17 trivially).`,
    `  For producer-identity binding, combine with Rule 16 signed_subject_digest`,
    `  or an external signature.`,
    "",
    `  Constraints (rejected at ingest with exit 2):`,
    `    - Every record must declare format='framework-trace.v0.2.0'`,
    `    - Every record must declare source_framework.name='${framework}'`,
    `    - source_framework.name + version must be identical across records`,
    `    - trace_id must be present on all records or absent on all`,
    `    - step_index must be dense + monotonic from 0 to N-1`,
    `    - Mid-stream framework swap, trace_id swap, or step_index gap`,
    `      fails fast at the offending record`,
    "",
    `  <sidecar.jsonl>  Path to a framework-trace.v0.2.0 JSONL stream.`,
    `                   Use '-' to read from stdin.`,
    "",
    "  Options:",
    `    --out <file>   Write the receipt stream to <file> instead of stdout.`,
    `    --json         Emit machine-readable JSON summary on stderr (or`,
    `                    stdout under -- json) with per-step + aggregate`,
    `                    differential outcome + bundle_root_digest.`,
    `    --verbose, -V  Diagnostic stderr.`,
    "",
    "  Exit codes:",
    "    0  All N steps imported AND every per-step Rule 14 differential agreed.",
    "    1  All N steps imported; ≥1 per-step differential DISAGREED. All",
    "        receipts emitted (verification_state per step) for audit.",
    "    2  Usage / I/O / schema-validation error (incl. mid-stream framework",
    "        swap, trace_id swap, step_index gap, format-const mismatch).",
    "    3  Invalid CLI argument.",
    "",
    "  Example end-to-end (PyTorch 3-step trace):",
    `    bp import ${framework} multi train.multi-step.sidecar.jsonl | bp verify multi -`,
    "",
  ].join("\n");
}

function importTensorflowUsageText(): string {
  return [
    "Usage: bp import tensorflow <sidecar.jsonl> [--out <file>] [--json]",
    "",
    "  Convert a framework-trace.v0.1.0 sidecar (emitted by a TensorFlow",
    "  training-loop helper) into an observer-mode v0.4.0 receipt.",
    "",
    "  Same trust model as bp import pytorch / bp import jax: foreign claims",
    "  become the canonical fields, the backprop-trace engine runs",
    "  differentially as witness, Rule 14 enforces agreement within",
    "  attestor.differential_tolerance at reconcile time.",
    "",
    "  <sidecar.jsonl>  Path to a framework-trace.v0.1.0 sidecar JSON file.",
    "                   The file must declare source_framework.name == 'tensorflow'.",
    "                   Use '-' to read from stdin.",
    "",
    "  Options:",
    "    --out <file>   Write the receipt to <file> instead of stdout.",
    "    --json         Emit machine-readable JSON summary with the",
    "                    import result + differential check outcome.",
    "    --verbose, -V  Diagnostic stderr.",
    "",
    "  TensorFlow-specific authoring notes (extractor side, not importer):",
    "    - model.trainable_variables returns vars in creation order (stable",
    "      but non-obvious). Sorting that list — e.g., alphabetically by",
    "      var.name — surfaces as Rule 14 disagreement on forward fields.",
    "    - BatchNorm / moving-stats parameters are non-trainable Variables.",
    "      Don't pull them into parameters_before — they have no gradient",
    "      update, and Rule 7 will fire on parameters_after.",
    "    - tf.GradientTape default is non-persistent. tape.gradient(...) may",
    "      be called only once. Use persistent=True deliberately.",
    "    - Eager vs graph mode (tf.function / XLA): constant folding + op",
    "      fusion may diverge slightly in the last few ULPs from eager-mode",
    "      recompute. Default differential_tolerance {atol:1e-6, rtol:1e-4}",
    "      absorbs this for small networks; tighten per-receipt if needed.",
    "    - Mixed precision (float16 / bfloat16 policies): per-tensor values",
    "      carry the framework precision; cross-precision drift against",
    "      engine binary64 is bounded by attestor.differential_tolerance.",
    "",
    "  Exit codes (identical to bp import pytorch / bp import jax):",
    "    0  Import succeeded AND engine-recompute differential agreed.",
    "    1  Import succeeded but differential check DISAGREED.",
    "    2  Usage / I/O / schema-validation error.",
    "    3  Invalid CLI argument.",
    "",
  ].join("\n");
}

function importPytorchUsageText(): string {
  return [
    "Usage: bp import pytorch <sidecar.jsonl> [--out <file>] [--json]",
    "",
    "  Convert a framework-trace.v0.1.0 sidecar (emitted by a PyTorch",
    "  training-loop helper) into an observer-mode v0.4.0 receipt.",
    "",
    "  The receipt carries the foreign framework's claimed forward / loss /",
    "  backward / updates / parameters_after as canonical fields, plus an",
    "  attestor block recording the import provenance + differential",
    "  tolerance. Rule 14 (engine-recompute differential) fires when the",
    "  resulting receipt is reconciled.",
    "",
    "  <sidecar.jsonl>  Path to a framework-trace.v0.1.0 sidecar JSON file.",
    "                   The file must declare source_framework.name == 'pytorch'.",
    "                   Use '-' to read from stdin.",
    "",
    "  Options:",
    "    --out <file>   Write the receipt to <file> instead of stdout.",
    "    --json         Emit machine-readable JSON summary with the",
    "                    import result + differential check outcome.",
    "    --verbose, -V  Diagnostic stderr.",
    "",
    "  Exit codes:",
    "    0  Import succeeded AND engine-recompute differential agreed",
    "         within attestor.differential_tolerance.",
    "    1  Import succeeded but differential check DISAGREED. Receipt is",
    "         still produced (verification_state == 'engine_recompute_disagreed')",
    "         for audit, but the verifier-side gate has flagged it.",
    "    2  Usage / I/O / schema-validation error.",
    "    3  Invalid CLI argument.",
    "    (Exit 4 is reserved for an unimplemented adapter and never occurs",
    "     here — the PyTorch adapter is implemented.)",
    "",
  ].join("\n");
}

/**
 * Damerau-Levenshtein (optimal string alignment) edit distance between two
 * strings: the minimum number of single-character insertions, deletions,
 * substitutions, OR adjacent transpositions to turn `a` into `b`. The
 * transposition case (over plain Levenshtein) is what lets `recouncile` →
 * `reconcile` and `verifu` → `verify` register as near-misses — a swap counts
 * as ONE edit, not two. O(len(a)·len(b)) time / O(len(b)) space; fine for the
 * handful of short subcommand tokens here.
 */
function damerauLevenshtein(a: string, b: string): number {
  const m = a.length;
  const n = b.length;
  if (m === 0) return n;
  if (n === 0) return m;
  // Full (m+1)x(n+1) matrix in a flat Int32Array. A typed-array element access
  // is typed `number` (not `number | undefined`) even under
  // noUncheckedIndexedAccess, so the recurrence stays clean. The tokens are
  // short subcommand names, so the O(m·n) allocation is negligible.
  const w = n + 1;
  const d = new Int32Array((m + 1) * w);
  for (let j = 0; j <= n; j += 1) d[j] = j; // first row: 0..n
  for (let i = 1; i <= m; i += 1) d[i * w] = i; // first column: 0..m
  for (let i = 1; i <= m; i += 1) {
    for (let j = 1; j <= n; j += 1) {
      const cost = a.charCodeAt(i - 1) === b.charCodeAt(j - 1) ? 0 : 1;
      // The `!` assertions are sound: every index here is in [0, (m+1)*w) and
      // every cell was initialized by the row/column seeding above or a prior
      // iteration. Under noUncheckedIndexedAccess, Int32Array element access is
      // typed `number | undefined`, so we assert the known-defined value.
      let v = Math.min(
        d[(i - 1) * w + j]! + 1, // deletion
        d[i * w + (j - 1)]! + 1, // insertion
        d[(i - 1) * w + (j - 1)]! + cost, // substitution
      );
      // Adjacent transposition (optimal string alignment):
      // a[i-1] a[i-2] == b[j-2] b[j-1].
      if (
        i > 1 &&
        j > 1 &&
        a.charCodeAt(i - 1) === b.charCodeAt(j - 2) &&
        a.charCodeAt(i - 2) === b.charCodeAt(j - 1)
      ) {
        v = Math.min(v, d[(i - 2) * w + (j - 2)]! + 1);
      }
      d[i * w + j] = v;
    }
  }
  return d[m * w + n]!;
}

/**
 * Damerau-Levenshtein suggestion for an unknown top-level subcommand. Three
 * passes, in priority order:
 *   1. EXACT-or-`unknown.startsWith(verb)` — the user's literal typed prefix
 *      (`validat` -> `validate`, `validate-inp` -> `validate-input`).
 *   2. `verb.startsWith(unknown)` — short prefixes (`gen` -> `generate`).
 *   3. Nearest edit-distance match within a length-scaled threshold — typos
 *      and transpositions that are NOT prefixes (`recouncile` -> `reconcile`,
 *      `verifu` -> `verify`, `genrate` -> `generate`). cli-B-004: the docstring
 *      historically promised "Levenshtein-light" but only passes 1-2 (prefix)
 *      existed; pass 3 makes the promise real.
 * The example string for each top-level verb summarizes the full subnoun set so
 * a user who typed `bp verfy` sees the valid `verify` shapes inline.
 */
function suggestSubcommand(unknown: string): string | null {
  // `validate` is a proper prefix of `validate-input`. Two-pass match:
  // 1. EXACT or `unknown.startsWith(verb)` wins first (matches the user's
  //    actual typed prefix — `validat` -> `validate`, `validate-inp` ->
  //    `validate-input`).
  // 2. Else fall through to `verb.startsWith(unknown)` (matches short typos
  //    like `gen` -> `generate`).
  const candidates: Array<{ verb: string; example: string }> = [
    { verb: "reconcile", example: "bp reconcile receipt <file>" },
    { verb: "verify", example: "bp verify mazur | general <file> | multi <file.jsonl>" },
    { verb: "generate", example: "bp generate mazur | xor | iris | from-config <file>" },
    { verb: "import", example: "bp import pytorch <sidecar.jsonl>" },
    { verb: "scaffold", example: "bp scaffold topology --topology mazur|xor|iris" },
    { verb: "examples", example: "bp examples pytorch [--print]" },
    { verb: "validate-input", example: "bp validate-input <file>" },
    { verb: "validate", example: "bp validate <file>" },
  ];
  // Pass 1 (user-typo bias): the user typed something the system doesn't
  // recognize. Prefer the SHORTEST known verb that starts with the typed
  // input — that's the canonical "you meant this" suggestion. `validat`
  // -> `validate` (not `validate-input`); `gen` -> `generate`.
  let bestSuffix: { verb: string; example: string } | null = null;
  for (const c of candidates) {
    if (c.verb.startsWith(unknown)) {
      if (bestSuffix === null || c.verb.length < bestSuffix.verb.length) {
        bestSuffix = c;
      }
    }
  }
  if (bestSuffix) return bestSuffix.example;
  // Pass 2 (overlong-input bias): if no known verb starts with the typed
  // input, see whether the typed input itself starts with a known verb
  // (likely the user typed extra characters after a real verb name).
  // Prefer the LONGEST matching verb so `validate-inp` picks
  // `validate-input` over `validate`.
  let bestPrefix: { verb: string; example: string } | null = null;
  for (const c of candidates) {
    if (unknown.startsWith(c.verb)) {
      if (bestPrefix === null || c.verb.length > bestPrefix.verb.length) {
        bestPrefix = c;
      }
    }
  }
  if (bestPrefix) return bestPrefix.example;

  // Pass 3 (typo / transposition bias): no prefix relationship in either
  // direction. Fall back to the nearest Damerau-Levenshtein match so a
  // mistyped verb still resolves (`recouncile` -> `reconcile`, `verifu` ->
  // `verify`, `genrate` -> `generate`). Threshold scales with the candidate
  // length (ceil(len/3), min 2) so short verbs ('verify') tolerate ~2 edits
  // and longer ones ('validate-input') a few more, WITHOUT collapsing every
  // garbage token onto a suggestion. Ties broken by the smallest distance,
  // then the shortest verb (the more canonical guess).
  let bestFuzzy: { verb: string; example: string; dist: number } | null = null;
  for (const c of candidates) {
    const dist = damerauLevenshtein(unknown, c.verb);
    const threshold = Math.max(2, Math.ceil(c.verb.length / 3));
    if (dist > threshold) continue;
    if (
      bestFuzzy === null ||
      dist < bestFuzzy.dist ||
      (dist === bestFuzzy.dist && c.verb.length < bestFuzzy.verb.length)
    ) {
      bestFuzzy = { verb: c.verb, example: c.example, dist };
    }
  }
  if (bestFuzzy) return bestFuzzy.example;
  return null;
}

/**
 * Suggest the canonical form of a known `verify` subnoun. Recognizes
 * `mazur`, `general`, `multi`. Returns the closest match's full example,
 * or null if no match.
 */
function suggestVerifySubnoun(unknown: string): string | null {
  const candidates: Array<{ verb: string; example: string }> = [
    { verb: "mazur", example: "bp verify mazur" },
    { verb: "general", example: "bp verify general <file>" },
    { verb: "multi", example: "bp verify multi <file.jsonl>" },
  ];
  for (const c of candidates) {
    if (c.verb.startsWith(unknown) || unknown.startsWith(c.verb)) {
      return c.example;
    }
  }
  return null;
}

/**
 * Suggest the canonical form of a known `generate` subnoun. Recognizes
 * `mazur`, `xor`, `iris`. Returns the closest match's full example, or
 * null if no match.
 */
function suggestGenerateSubnoun(unknown: string): string | null {
  const candidates: Array<{ verb: string; example: string }> = [
    { verb: "mazur", example: "bp generate mazur" },
    { verb: "xor", example: "bp generate xor" },
    { verb: "iris", example: "bp generate iris" },
    { verb: "from-config", example: "bp generate from-config <file>" },
  ];
  for (const c of candidates) {
    if (c.verb.startsWith(unknown) || unknown.startsWith(c.verb)) {
      return c.example;
    }
  }
  return null;
}

/**
 * Suggest the canonical form of a known `scaffold` subnoun. Currently
 * accepts only `topology` (per design memo §7: scaffolding receipt bytes
 * is explicitly disallowed — only INPUT scaffolding is permitted because
 * authored bytes must NEVER masquerade as receipt bytes).
 */
function suggestScaffoldSubnoun(unknown: string): string | null {
  const candidates: Array<{ verb: string; example: string }> = [
    {
      verb: "topology",
      example: "bp scaffold topology --topology mazur|xor|iris [--out <file>]",
    },
  ];
  for (const c of candidates) {
    if (c.verb.startsWith(unknown) || unknown.startsWith(c.verb)) {
      return c.example;
    }
  }
  return null;
}

// =============================================================================
// verify mazur (FT-C-001)
// =============================================================================

type VerifyCheckStatus = "pass" | "fail" | "warn" | "skip";
type VerifyCheck = {
  name: string;
  status: VerifyCheckStatus;
  message?: string;
  evidence?: unknown;
  /**
   * LOW (--strict over-rejection): a SKIP that is CORRECT-by-design and must
   * NOT be counted as a failure under `--strict`. The canonical case is the
   * engine-reproduce SKIP for observer-mode (external_imported) receipts —
   * the byte-equality recompute is N/A on foreign framework math by design,
   * and Rule 14 (the engine-recompute differential) is the real gate that
   * already ran during reconcile. Other skips remain strict-failing.
   *
   * Only meaningful on `status === "skip"`; ignored otherwise. Absent (not
   * `false`) on the normal path so the JSON report stays unchanged for every
   * check that is not deliberately strict-exempt.
   */
  strictExempt?: boolean;
};
type VerifyReport = {
  overall: "pass" | "fail" | "warn";
  checks: VerifyCheck[];
  /**
   * G-006: machine-readable signal that a self-declared math-gate skip was
   * detected (reconcileReceipt returned math_gate_skipped). Present only when
   * a receipt self-asserted
   * fixture_status.verification_state === "engine_recompute_skipped_with_basis"
   * (Rule 14, the only math gate on observer-mode imports, returned early).
   * A consumer MUST NOT treat such a report as fully verified — the strongest
   * math gate did not run; the receipt is trusted on its declared basis only.
   * Absent on the normal fully-verified path.
   */
  math_gate_skipped?: boolean;
  /** G-006: the concrete rule numbers skipped via self-assertion (e.g. [14]). */
  skipped_rules?: number[];
  /**
   * PH-ENG-02 (rule-coverage transparency): the documented rules (1..26) that
   * substantively RAN for this receipt vs were GATED OFF because their feature
   * block was absent. Sourced from reconcileReceipt's additive diagnostics.
   * Present whenever reconcile ran (i.e. schema validation passed). Let a
   * consumer reading a green PASS see which substantive rules actually fired.
   */
  rules_evaluated?: number[];
  /** PH-ENG-02: rules applicable-but-skipped (feature block absent). */
  gated_off?: number[];
};

const VALID_AUTHORING_STATES = new Set([
  "hand_derived",
  "engine_generated",
  "deliberately_corrupted",
]);
const VALID_VERIFICATION_STATES = new Set([
  "pending_engine_reproduction",
  "engine_reproduced_byte_equal",
  "expected_to_fail_reconciliation",
]);

type PublishedClaim = {
  id: string;
  value: number;
  hard_gate: boolean;
  engine_reproduced_value?: number;
  drift_absolute?: number;
};

type PublishedAnchor = {
  schema_version?: string;
  fixture?: string;
  claims?: PublishedClaim[];
};

/**
 * Drill into a parsed receipt by dot-separated key path. Returns undefined
 * if any segment is missing (does not throw — that's a soft-WARN later).
 * Tolerates numeric-indexed segments only for objects (no array indexing
 * in v0.2; the published-anchor claims target object paths).
 */
function resolveReceiptPath(receipt: unknown, path: string): unknown {
  const parts = path.split(".");
  let cur: unknown = receipt;
  for (const part of parts) {
    if (cur === null || typeof cur !== "object") return undefined;
    cur = (cur as Record<string, unknown>)[part];
    if (cur === undefined) return undefined;
  }
  return cur;
}

/**
 * Default published-claim lookup paths. The v0.1 mazur.published.json
 * ships a single claim id (`post_update_total_error`); newer ids inherit
 * the default mapping below when added. Unknown ids resolve to undefined
 * and produce a SKIP rather than a FAIL.
 */
const CLAIM_PATHS: Record<string, string> = {
  post_update_total_error: "post_update_loss.total",
};

/**
 * TST-4: convert an error thrown by the engine-reproduce recompute into a
 * user-readable, diagnosable check detail — never a raw V8 TypeError / node
 * internals stack. Mirrors reconcileReceipt's core-B-002 structured-failure
 * conversion: a corrupted or structurally-malformed receipt (e.g. a
 * post_update_forward / forward block that is a lifecycle placeholder rather
 * than per-unit {net,out} data) makes the canonical emitter dereference an
 * undefined unit and throw "Cannot read properties of undefined (reading
 * 'net')". We name the likely cause so the operator can act, and keep the raw
 * message only as a parenthetical (with its `Cannot read properties` / node:
 * internal markers stripped) so no raw-stack text reaches the structured detail.
 */
function diagnoseEngineReproduceFailure(err: unknown): string {
  const raw = err instanceof Error ? err.message : String(err);
  // A V8 property-access TypeError on an undefined unit is the canonical
  // corrupted-receipt signature (missing forward / post_update_forward unit
  // data the engine recompute + canonical emit dereference). Name the field
  // class instead of echoing the raw "Cannot read properties of undefined"
  // text. The `(reading 'X')` tail, when present, identifies the missing field.
  const readingMatch = /reading '([^']+)'/.exec(raw);
  if (/Cannot read properties|Cannot read property/.test(raw)) {
    const field = readingMatch ? readingMatch[1] : undefined;
    return (
      `engine recompute aborted: the receipt is structurally malformed — the engine ` +
      `re-run / canonical emit dereferenced a missing field` +
      (field ? ` ('${field}')` : "") +
      `, typically an absent forward / post_update_forward unit (a lifecycle ` +
      `placeholder where per-unit {net, out} data was expected). Run ` +
      `'bp validate <file>' against schemas/receipt.v0.1.0.json to locate the ` +
      `offending field precisely.`
    );
  }
  // Any other throw: surface the message, but defensively strip node-internal
  // path markers so a stack frame can never leak into the structured detail.
  const sanitized = raw.replace(/node:internal\S*/g, "(node internal)");
  return `engine recompute aborted: ${sanitized}`;
}

function runVerifyMazur(opts: {
  receiptPath: string;
  warnAsFail: boolean;
  strict: boolean;
}): VerifyReport {
  const checks: VerifyCheck[] = [];

  // 1. Read + parse the candidate receipt.
  let receipt: unknown;
  try {
    receipt = readReceipt(opts.receiptPath);
  } catch (err) {
    // Bubble up via the caller — verify is not the place to print I/O
    // hints; runVerifyMazur emits structured failures only for
    // semantic checks that ran.
    throw err;
  }

  // 2. Schema validation (FT-C-001 / FT-F-001). bp verify mazur is the
  // v0.1.0-pinned Mazur path — force-dispatch against schemas/receipt.v0.1.0.json
  // so the typed-narrow to MazurReceipt below is sound regardless of what
  // schema_version field the input declares. The CLI agent's v0.3 work
  // adds a sibling `bp verify general` for v0.2.0 receipts.
  const validation = validateReceiptSchema(receipt, { version: "0.1.0" });
  if (validation.ok) {
    checks.push({ name: "schema", status: "pass" });
  } else {
    checks.push({
      name: "schema",
      status: "fail",
      message: `schema validation failed (${validation.errors.length} error(s))`,
      evidence: validation.errors,
    });
  }

  // Short-circuit composition: don't try to reconcile or engine-reproduce
  // a receipt that doesn't structurally match the schema — the downstream
  // checks would crash on missing fields rather than report cleanly.
  if (!validation.ok) {
    return finalizeReport(checks, opts);
  }
  // validation.receipt is typed `unknown` by the multi-version validator;
  // the explicit { version: "0.1.0" } dispatch above means Ajv asserted the
  // input structurally conforms to MazurReceipt's schema, so the cast is
  // sound. CLI agent's v0.3 work splits this into per-schema-version helpers.
  const typedReceipt = validation.receipt as MazurReceipt;

  // 3. Reconciliation (engine math).
  const reconciliation = reconcileReceipt(typedReceipt);
  if (reconciliation.ok) {
    checks.push({ name: "reconcile", status: "pass" });
  } else {
    checks.push({
      name: "reconcile",
      status: "fail",
      message: `${reconciliation.failures.length} rule failure(s)`,
      evidence: reconciliation.failures,
    });
  }

  // 4. Engine reproduction (re-run engine, compare to receipt).
  try {
    const engineRepro = verifyEngineReproduces(typedReceipt);
    if (engineRepro.matches) {
      checks.push({ name: "engine-reproduce", status: "pass" });
    } else {
      checks.push({
        name: "engine-reproduce",
        status: "fail",
        message: `engine output diverges from receipt at byte ${engineRepro.firstDifferingByte}`,
        evidence: {
          first_differing_byte: engineRepro.firstDifferingByte,
          our_length: engineRepro.ourBytes.length,
          their_length: engineRepro.theirBytes.length,
        },
      });
    }
  } catch (err) {
    // TST-4: a corrupted receipt can make the engine recompute throw a raw V8
    // TypeError (e.g. emitMazurReceipt dereferencing receipt.post_update_forward
    // .<unit>.net when the block is a lifecycle placeholder, not unit data). The
    // raw "Cannot read properties of undefined (reading 'net')" must NOT leak
    // into the structured check detail (no-raw-stacks discipline). Convert it to
    // a diagnosable detail — mirroring reconcileReceipt's core-B-002 structured-
    // failure conversion — so the operator sees WHY the recompute aborted. The
    // verdict is still 'fail' (the receipt is structurally broken).
    checks.push({
      name: "engine-reproduce",
      status: "fail",
      message: diagnoseEngineReproduceFailure(err),
    });
  }

  // 5. Byte equality vs the bundled golden — re-run the engine, emit
  // canonical bytes, compare against fixtures/mazur.golden.jsonl. This
  // is the load-bearing determinism claim.
  try {
    // v0.10.2: read the bundled golden via resolveBundledFile so the
    // byte-equal-vs-golden check works from any cwd in an installed package.
    const goldenPath =
      resolveBundledFile("fixtures/mazur.golden.jsonl") ??
      "fixtures/mazur.golden.jsonl";
    const goldenBytes = readFileSync(goldenPath, "utf-8");
    const emitted = emitMazurReceipt(runMazurStep(MAZUR_INPUT));
    if (emitted === goldenBytes) {
      checks.push({ name: "byte-equal-vs-golden", status: "pass" });
    } else {
      // Find the first divergent offset so the failure message
      // pinpoints where the drift starts.
      let driftOffset = 0;
      const n = Math.min(emitted.length, goldenBytes.length);
      while (driftOffset < n && emitted[driftOffset] === goldenBytes[driftOffset]) {
        driftOffset += 1;
      }
      checks.push({
        name: "byte-equal-vs-golden",
        status: "fail",
        message: `engine bytes diverge from fixtures/mazur.golden.jsonl at offset ${driftOffset}`,
        evidence: { drift_offset: driftOffset, emitted_length: emitted.length, golden_length: goldenBytes.length },
      });
    }
  } catch (err) {
    checks.push({
      name: "byte-equal-vs-golden",
      status: "fail",
      message:
        err instanceof Error
          ? `byte-equal check could not run: ${err.message}`
          : "byte-equal check could not run",
    });
  }

  // 6. Fixture status enum checks.
  const fixtureStatus = (receipt as Record<string, unknown>).fixture_status as
    | Record<string, unknown>
    | undefined;
  if (!fixtureStatus || typeof fixtureStatus !== "object") {
    checks.push({
      name: "fixture-status",
      status: "fail",
      message: "fixture_status block is missing or not an object",
    });
  } else {
    const issues: string[] = [];
    const authoring = fixtureStatus.authoring_state;
    const verification = fixtureStatus.verification_state;
    const canonical = fixtureStatus.canonical;
    if (typeof authoring !== "string" || !VALID_AUTHORING_STATES.has(authoring)) {
      issues.push(
        `authoring_state must be one of ${[...VALID_AUTHORING_STATES].join(", ")}; got ${JSON.stringify(authoring)}`,
      );
    }
    if (
      typeof verification !== "string" ||
      !VALID_VERIFICATION_STATES.has(verification)
    ) {
      issues.push(
        `verification_state must be one of ${[...VALID_VERIFICATION_STATES].join(", ")}; got ${JSON.stringify(verification)}`,
      );
    }
    if (typeof canonical !== "boolean") {
      issues.push(`canonical must be boolean; got ${JSON.stringify(canonical)}`);
    }
    if (issues.length === 0) {
      checks.push({ name: "fixture-status", status: "pass" });
    } else {
      checks.push({
        name: "fixture-status",
        status: "fail",
        message: issues.join("; "),
        evidence: issues,
      });
    }
  }

  // 7. Published-anchor drift (hard vs soft gate).
  try {
    // v0.10.2: resolve bundled published-anchor file via package-rooted path.
    const publishedPath =
      resolveBundledFile("fixtures/mazur.published.json") ??
      "fixtures/mazur.published.json";
    const publishedRaw = readFileSync(publishedPath, "utf-8");
    const published = JSON.parse(publishedRaw) as PublishedAnchor;
    const claims = published.claims ?? [];
    if (claims.length === 0) {
      checks.push({
        name: "published-anchor-drift",
        status: "skip",
        message: "fixtures/mazur.published.json has no claims to check",
      });
    } else {
      const failures: string[] = [];
      const warnings: string[] = [];
      for (const claim of claims) {
        const lookupPath = CLAIM_PATHS[claim.id];
        if (!lookupPath) {
          // Unknown claim id — SKIP rather than FAIL; the published
          // ledger is the authority on which ids exist, and v0.2
          // ships only one known mapping.
          warnings.push(
            `claim ${claim.id}: no known receipt path (skipped); add a CLAIM_PATHS entry in bp.ts to enable.`,
          );
          continue;
        }
        const actual = resolveReceiptPath(receipt, lookupPath);
        if (typeof actual !== "number") {
          const msg = `claim ${claim.id}: receipt path '${lookupPath}' did not resolve to a number (got ${JSON.stringify(actual)})`;
          if (claim.hard_gate) failures.push(msg);
          else warnings.push(msg);
          continue;
        }
        // Tolerance: prefer the claim's documented drift if present
        // (mazur.published.json records drift_absolute for known
        // anchors), otherwise fall back to the receipt's
        // numeric_policy.tolerance.
        const documentedDrift = claim.drift_absolute;
        const policyTolerance =
          (
            (receipt as Record<string, unknown>).numeric_policy as
              | Record<string, unknown>
              | undefined
          )?.tolerance;
        const tolerance =
          typeof documentedDrift === "number"
            ? documentedDrift * 1.5 // small slack on documented drift
            : typeof policyTolerance === "number"
              ? policyTolerance
              : 1e-9;
        const drift = Math.abs(actual - claim.value);
        if (drift > tolerance) {
          const msg = `claim ${claim.id}: receipt value ${actual} drifts from published ${claim.value} by ${drift.toExponential(3)} (tolerance ${tolerance.toExponential(3)})`;
          if (claim.hard_gate) failures.push(msg);
          else warnings.push(msg);
        }
      }
      if (failures.length === 0 && warnings.length === 0) {
        checks.push({ name: "published-anchor-drift", status: "pass" });
      } else if (failures.length > 0) {
        checks.push({
          name: "published-anchor-drift",
          status: "fail",
          message: `${failures.length} hard-gate drift(s)`,
          evidence: { failures, warnings },
        });
      } else {
        checks.push({
          name: "published-anchor-drift",
          status: "warn",
          message: `${warnings.length} soft-gate drift(s) — WARN only`,
          evidence: warnings,
        });
      }
    }
  } catch (err) {
    checks.push({
      name: "published-anchor-drift",
      status: "fail",
      message:
        err instanceof Error
          ? `published-anchor check could not run: ${err.message}`
          : "published-anchor check could not run",
    });
  }

  const report = finalizeReport(checks, opts);
  // PH-ENG-02: carry the rule-coverage partition onto the report (same as the
  // verify-general path) so the --verbose render + --json envelope expose which
  // substantive rules ran vs were gated off.
  if (reconciliation.rules_evaluated !== undefined) {
    report.rules_evaluated = reconciliation.rules_evaluated;
  }
  if (reconciliation.gated_off !== undefined) {
    report.gated_off = reconciliation.gated_off;
  }
  return report;
}

function finalizeReport(
  checks: VerifyCheck[],
  opts: { warnAsFail: boolean; strict: boolean },
): VerifyReport {
  let hasFail = false;
  let hasWarn = false;
  // LOW: only NON-strict-exempt skips arm the --strict gate. A correct-by-design
  // observer-mode engine-reproduce SKIP (strictExempt) must not flip --strict to
  // fail — that skip means "Rule 14 is the gate and it ran," not "a check was
  // dodged." Every other skip still counts.
  let hasStrictFailingSkip = false;
  for (const c of checks) {
    if (c.status === "fail") hasFail = true;
    else if (c.status === "warn") hasWarn = true;
    else if (c.status === "skip" && c.strictExempt !== true) hasStrictFailingSkip = true;
  }
  let overall: VerifyReport["overall"];
  if (hasFail) overall = "fail";
  else if (opts.strict && (hasWarn || hasStrictFailingSkip)) overall = "fail";
  else if (opts.warnAsFail && hasWarn) overall = "fail";
  else if (hasWarn) overall = "warn";
  else overall = "pass";
  return { overall, checks };
}

function renderVerifyReport(report: VerifyReport): string {
  const useColor = shouldUseColor(process.stderr);
  const lines: string[] = [];
  const header =
    report.overall === "pass"
      ? color("verification passed", `${BOLD}${GREEN}`, useColor)
      : report.overall === "warn"
        ? color("verification passed with warnings", `${BOLD}${YELLOW}`, useColor)
        : color("verification failed", `${BOLD}${RED}`, useColor);
  lines.push(header);
  lines.push("");
  for (const check of report.checks) {
    const tag =
      check.status === "pass"
        ? color("PASS", GREEN, useColor)
        : check.status === "warn"
          ? color("WARN", YELLOW, useColor)
          : check.status === "skip"
            ? color("SKIP", YELLOW, useColor)
            : color("FAIL", RED, useColor);
    lines.push(`  [${tag}] ${check.name}${check.message ? `: ${check.message}` : ""}`);
    if (check.status === "fail" && check.evidence !== undefined) {
      const evidence = JSON.stringify(check.evidence, null, 2)
        .split("\n")
        .map((l) => `    ${l}`)
        .join("\n");
      lines.push(evidence);
    }
  }
  // PH-ENG-02: rule-coverage transparency. A green PASS does not tell the
  // operator WHICH of the 26 documented rules actually ran — ~14 are gated and
  // silently no-op when their feature block is absent. Render a coverage line so
  // the reader can distinguish "9 substantive rules ran" from "all 26 ran".
  // Shown in --verbose only to keep the default render concise (the machine-
  // readable arrays are always on the --json report).
  const coverageLine = formatCoverageLine(report.rules_evaluated, report.gated_off);
  if (verboseMode && coverageLine !== undefined) {
    lines.push("");
    lines.push(`  ${coverageLine}`);
  }
  lines.push("");
  return lines.join("\n");
}

/**
 * PH-ENG-02 — format the rule-coverage summary line, e.g.
 *   "rules evaluated: 9/26 (gated off, feature absent: 13,16,17,18,19,21-26)".
 * Returns undefined when coverage data is absent (schema validation failed
 * before reconcile ran, so there is nothing to report). The gated-off list
 * collapses consecutive runs (e.g. 21,22,23,24,25,26 -> "21-26") to stay
 * readable as the rule set grows.
 */
function formatCoverageLine(
  evaluated: number[] | undefined,
  gatedOff: number[] | undefined,
): string | undefined {
  if (evaluated === undefined || gatedOff === undefined) return undefined;
  const total = evaluated.length + gatedOff.length;
  const ran = evaluated.length;
  if (gatedOff.length === 0) {
    return `rules evaluated: ${ran}/${total} (all applicable rules ran)`;
  }
  return `rules evaluated: ${ran}/${total} (gated off, feature absent: ${formatRuleRanges(gatedOff)})`;
}

/**
 * Collapse a sorted-ascending list of rule numbers into a compact run notation:
 * [13,16,17,18,19,21,22,23,24,25,26] -> "13,16-19,21-26". Pure formatter.
 */
function formatRuleRanges(nums: number[]): string {
  if (nums.length === 0) return "";
  const sorted = [...nums].sort((a, b) => a - b);
  const parts: string[] = [];
  let runStart = sorted[0]!;
  let prev = sorted[0]!;
  const flush = (): void => {
    parts.push(runStart === prev ? `${runStart}` : `${runStart}-${prev}`);
  };
  for (let i = 1; i < sorted.length; i += 1) {
    const n = sorted[i]!;
    if (n === prev + 1) {
      prev = n;
    } else {
      flush();
      runStart = n;
      prev = n;
    }
  }
  flush();
  return parts.join(",");
}

// =============================================================================
// generate (FT-C-002 mazur / FT-C-007 xor / FT-C-008 iris)
// =============================================================================

/**
 * Shared --check / --out / stdout dispatch for all `bp generate <topology>`
 * subcommands. The three topologies (Mazur, XOR, iris) differ only in
 * which engine produces the bytes and which golden fixture --check
 * compares against; centralizing the dispatch here keeps the human-facing
 * behavior identical across topologies and makes adding a fourth (e.g.
 * xor-relu in v0.4) a one-line addition at the call site.
 */
function emitGenerated(args: { bytes: string; label: string; goldenPath: string }): void {
  const { bytes, label, goldenPath } = args;

  if (checkMode) {
    let goldenBytes: string;
    try {
      goldenBytes = readFileSync(goldenPath, "utf-8");
    } catch (err) {
      exitOnReadError(err, goldenPath);
    }
    if (bytes === goldenBytes) {
      if (jsonMode) {
        process.stdout.write(`${JSON.stringify({ ok: true })}\n`);
      } else if (verboseMode) {
        verboseLog(`generate ${label} --check: byte-equal`);
      }
      process.exit(0);
    }
    let driftOffset = 0;
    const n = Math.min(bytes.length, goldenBytes.length);
    while (driftOffset < n && bytes[driftOffset] === goldenBytes[driftOffset]) {
      driftOffset += 1;
    }
    if (jsonMode) {
      process.stdout.write(
        `${JSON.stringify({
          ok: false,
          drift_offset: driftOffset,
          emitted_length: bytes.length,
          golden_length: goldenBytes.length,
        })}\n`,
      );
    } else {
      const useColor = shouldUseColor(process.stderr);
      process.stderr.write(
        `${color(`generate ${label} --check: drift detected`, `${BOLD}${RED}`, useColor)}\n`,
      );
      process.stderr.write(`  drift_offset:   ${driftOffset}\n`);
      process.stderr.write(`  emitted_length: ${bytes.length}\n`);
      process.stderr.write(`  golden_length:  ${goldenBytes.length}\n`);
    }
    process.exit(1);
  }

  if (outFile !== undefined && outFile !== "") {
    try {
      writeFileSync(outFile, bytes);
    } catch (err) {
      exitOnReadError(err, outFile);
    }
    if (jsonMode) {
      process.stdout.write(`${JSON.stringify({ ok: true, out: outFile, bytes: bytes.length })}\n`);
    } else if (verboseMode) {
      verboseLog(`generate ${label}: wrote ${bytes.length} bytes to ${outFile}`);
    }
    process.exit(0);
  }

  // Default: write to stdout.
  process.stdout.write(bytes);
  process.exit(0);
}

function runGenerateMazur(): void {
  // Always re-run the engine and emit canonical bytes; downstream branches
  // dispatch on --check / --out.
  // v0.10.2: bundled-file resolution so --check works from any cwd in an
  // installed package.
  const bytes = emitMazurReceipt(runMazurStep(MAZUR_INPUT));
  emitGenerated({
    bytes,
    label: "mazur",
    goldenPath:
      resolveBundledFile("fixtures/mazur.golden.jsonl") ??
      "fixtures/mazur.golden.jsonl",
  });
}

/**
 * Require a v0.3 namespace member at the moment of use, surfacing a
 * focused error if the Math / Library / Reconciler agent hasn't landed
 * its export yet. The error path exits with code 2 (usage/I/O) and
 * names the missing export so the operator can identify which agent
 * still needs to finish.
 *
 * This pattern is preferred over `import { runGeneralStep }` because a
 * top-level named import from an ESM module errors at module-load time
 * if the binding is missing — which would break the existing v0.1/v0.2
 * subcommand surface even when the user is only running `bp verify
 * mazur`. Lazy resolution defers the error to invocation time.
 */
function requireLibExport<T>(name: string): T {
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  const v = (bplib as unknown as Record<string, unknown>)[name];
  if (v === undefined) {
    exitWithUsageError(
      `library export '${name}' is not available. This subcommand requires the v0.3 generalized-engine surface (Math + Library + Reconciler agents). Hint: ensure src/index.ts exports it, then rebuild.`,
      "MISSING_LIB_EXPORT",
    );
  }
  return v as T;
}

function runGenerateXor(): void {
  // Lazy-resolve the v0.3 exports so the binary still loads cleanly
  // even if the Math agent hasn't shipped XOR_INPUT / runGeneralStep /
  // emitGeneralReceipt yet.
  const runGeneralStep = requireLibExport<(input: unknown) => unknown>("runGeneralStep");
  const emitGeneralReceipt = requireLibExport<(r: unknown) => string>("emitGeneralReceipt");
  const XOR_INPUT = requireLibExport<unknown>("XOR_INPUT");

  const bytes = emitGeneralReceipt(runGeneralStep(XOR_INPUT));
  emitGenerated({
    bytes,
    label: "xor",
    goldenPath:
      resolveBundledFile("fixtures/xor.golden.jsonl") ??
      "fixtures/xor.golden.jsonl",
  });
}

function runGenerateIris(): void {
  const runGeneralStep = requireLibExport<(input: unknown) => unknown>("runGeneralStep");
  const emitGeneralReceipt = requireLibExport<(r: unknown) => string>("emitGeneralReceipt");
  const IRIS_INPUT = requireLibExport<unknown>("IRIS_INPUT");

  const bytes = emitGeneralReceipt(runGeneralStep(IRIS_INPUT));
  emitGenerated({
    bytes,
    label: "iris",
    goldenPath:
      resolveBundledFile("fixtures/iris.golden.jsonl") ??
      "fixtures/iris.golden.jsonl",
  });
}

// =============================================================================
// generate from-config (v0.4)
// =============================================================================

/**
 * Read the raw text of a topology+input config file, supporting `-` for
 * stdin. Translates I/O errors via exitOnReadError.
 */
function readInputConfigText(file: string): string {
  try {
    if (file === "-") return readStdinText(MAX_CLI_SINGLE_BYTES);
    return readBoundedFileText(file, MAX_CLI_SINGLE_BYTES);
  } catch (err) {
    exitOnReadError(err, file === "-" ? "<stdin>" : file);
  }
}

/**
 * Discriminated-union shape returned by the library's parseTopologyInput.
 *
 * The Library agent's src/parse-input.ts is responsible for combining
 * JSON.parse with Ajv validation against schemas/topology-input.v0.4.0.json
 * and returning this shape. Mirrors src/parse.ts ParseResult: callers
 * pattern-match on `ok` rather than try/catch. The CLI consumes it through
 * the lazy `requireLibExport` resolver so the binary still loads cleanly
 * if the Library agent hasn't shipped the export yet — invocation surfaces
 * a focused MISSING_LIB_EXPORT error pointing at `parseTopologyInput`.
 *
 * The `error.errors` array carries the structured Ajv errors so the CLI
 * can render JSON or human-readable per-error diagnostics. Each entry's
 * shape matches src/validate.ts SchemaError (instancePath / schemaPath /
 * keyword / message / params); the type below names only the fields the
 * CLI itself reads (kind, message, errors).
 */
type ParseTopologyInputResult =
  | { ok: true; input: unknown }
  | {
      ok: false;
      error: {
        kind: "JSON_SYNTAX" | "SCHEMA_VIOLATION";
        message: string;
        errors?: Array<{
          instancePath?: string;
          schemaPath?: string;
          keyword?: string;
          message?: string;
          params?: Record<string, unknown>;
        }>;
      };
    };

function runGenerateFromConfig(file: string): void {
  // Lazy-resolve the v0.4 library surface. parseTopologyInput is the
  // Library agent's new export; runGeneralStep + emitGeneralReceipt are
  // the v0.3 generalized-engine entrypoints. Each resolution surfaces a
  // distinct MISSING_LIB_EXPORT diagnostic if its agent hasn't shipped yet.
  const parseTopologyInput = requireLibExport<
    (text: string) => ParseTopologyInputResult
  >("parseTopologyInput");
  const runGeneralStep = requireLibExport<(input: unknown) => unknown>("runGeneralStep");
  const emitGeneralReceipt = requireLibExport<(r: unknown) => string>("emitGeneralReceipt");

  verboseLog(`processing ${file === "-" ? "<stdin>" : file}`);

  const text = readInputConfigText(file);
  const parsed = parseTopologyInput(text);
  if (!parsed.ok) {
    // Schema / JSON failure on input. Exit 1 ("verification failure"
    // bucket) matches `bp validate` / `bp validate-input` semantics —
    // a schema-rejecting input is a verification failure, not an I/O
    // error. Render the structured error list under --json so CI
    // consumers see the same shape as `bp validate-input --json`.
    if (jsonMode) {
      process.stdout.write(
        `${JSON.stringify({
          ok: false,
          error: {
            kind: parsed.error.kind,
            message: parsed.error.message,
            errors: parsed.error.errors ?? [],
          },
        })}\n`,
      );
      process.exit(1);
    }
    const useColor = shouldUseColor(process.stderr);
    process.stderr.write(
      `${color(`generate from-config: input rejected (${parsed.error.kind})`, `${BOLD}${RED}`, useColor)}\n`,
    );
    process.stderr.write(`  ${parsed.error.message}\n`);
    for (const e of parsed.error.errors ?? []) {
      const path = e.instancePath || "(root)";
      process.stderr.write(
        `  ${color("error", RED, useColor)} at ${path}: ${e.message ?? "(no message)"}\n`,
      );
      if (e.params && Object.keys(e.params).length > 0) {
        process.stderr.write(`    params: ${JSON.stringify(e.params)}\n`);
      }
    }
    process.stderr.write("\n");
    process.exit(1);
  }

  // Engine run + canonical emission. Any thrown error here surfaces as a
  // usage-error envelope rather than crashing the CLI — runGeneralStep
  // throws on parameter_order / unit_order mismatches that schema validation
  // cannot catch (those are runtime invariants enforced by the engine).
  let bytes: string;
  try {
    bytes = emitGeneralReceipt(runGeneralStep(parsed.input));
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    exitWithUsageError(
      `generate from-config: engine rejected input: ${msg}. Hint: validate the input first with 'bp validate-input <file>'; if that passes, the failure is a runtime invariant (parameter_order / unit_order / finite-numeric check) that the schema does not enforce.`,
      "ENGINE_RUNTIME_ERROR",
    );
  }

  // --check mode is only meaningful when paired with --out so the user
  // names the golden to compare against. Validate that pairing here rather
  // than in emitGenerated (which receives a synthetic goldenPath from the
  // mazur/xor/iris call sites and would otherwise read the wrong file).
  if (checkMode) {
    if (outFile === undefined || outFile === "") {
      exitWithUsageError(
        "generate from-config --check requires --out <file> to name the golden fixture to compare against. Example: bp generate from-config my.json --check --out fixtures/my.golden.jsonl",
        "MISSING_CHECK_GOLDEN",
        3,
      );
    }
    emitGenerated({
      bytes,
      label: "from-config",
      goldenPath: outFile,
    });
    // emitGenerated calls process.exit; the line below is unreachable.
    return;
  }

  emitGenerated({
    bytes,
    label: "from-config",
    // Unused when --check is absent; emitGenerated only reads goldenPath
    // inside the --check branch. Pass the file argument back as a
    // placeholder so verbose diagnostics stay legible.
    goldenPath: outFile ?? file,
  });
}

// =============================================================================
// scaffold topology (v0.4)
// =============================================================================

/**
 * Emit a canonical pretty-printed JSON string for a GeneralInput literal.
 *
 * Two-space indent + trailing LF. The output is deliberately NOT the
 * canonical-emission JSONL shape (that is reserved for receipts) — scaffold
 * outputs are author-facing source files, not engine-produced artifacts.
 *
 * The key order is the natural object-literal order from src/mazur.ts (or
 * the synthesized MAZUR_GENERAL_INPUT below): topology, learning_rate,
 * inputs, targets, parameters_before, numeric_policy, bias_policy,
 * fixture?, metadata?. JSON.stringify preserves insertion order for the
 * already-constructed input object.
 */
function formatInputAsJson(input: unknown): string {
  return `${JSON.stringify(input, null, 2)}\n`;
}

function runScaffoldTopology(): void {
  if (topologyOpt === undefined) {
    exitWithUsageError(
      "scaffold topology requires --topology <name>. Expected one of: mazur, xor, iris. Run 'bp scaffold topology --help' for usage.",
      "MISSING_TOPOLOGY_ARG",
      3,
    );
  }
  if (!["mazur", "xor", "iris"].includes(topologyOpt)) {
    exitWithUsageError(
      `unknown topology '${topologyOpt}'. Expected one of: mazur, xor, iris.`,
      "INVALID_TOPOLOGY_ARG",
      3,
    );
  }

  // Resolve the seed input. xor + iris are already GeneralInput literals
  // exported from src/mazur.ts. mazur is a MazurInput (v0.1 shape) — prefer
  // the library's MAZUR_GENERAL_INPUT export if Library/Engine has shipped
  // it; otherwise fall back to assembling one here from the v0.1 MAZUR_INPUT
  // scalars + MAZUR_TOPOLOGY. Either path yields a structurally-valid
  // GeneralInput (validate-input round-trip + generate-from-config use it
  // directly).
  let input: unknown;
  if (topologyOpt === "xor") {
    input = requireLibExport<unknown>("XOR_INPUT");
  } else if (topologyOpt === "iris") {
    input = requireLibExport<unknown>("IRIS_INPUT");
  } else {
    // mazur — try Library agent's MAZUR_GENERAL_INPUT first.
    const direct = (bplib as unknown as Record<string, unknown>)["MAZUR_GENERAL_INPUT"];
    if (direct !== undefined) {
      input = direct;
    } else {
      // Fallback: synthesize from the v0.1 MAZUR_INPUT + the v0.3
      // MAZUR_TOPOLOGY. The v0.1 scalars (learning_rate, inputs, targets,
      // parameters_before) carry over byte-equal; numeric_policy and
      // bias_policy are the v0.1 shapes (tolerance: scalar 1e-9) which
      // the v0.4 topology-input schema accepts via the legacy scalar
      // tolerance form. The output is a structurally-valid GeneralInput.
      const MAZUR_TOPOLOGY = requireLibExport<unknown>("MAZUR_TOPOLOGY");
      input = {
        topology: MAZUR_TOPOLOGY,
        learning_rate: MAZUR_INPUT.learning_rate,
        inputs: { ...MAZUR_INPUT.inputs },
        targets: { ...MAZUR_INPUT.targets },
        parameters_before: { ...MAZUR_INPUT.parameters_before },
        numeric_policy: MAZUR_INPUT.numeric_policy,
        bias_policy: MAZUR_INPUT.bias_policy,
        fixture: "mazur-2-2-2-engine-first-run",
        metadata: {
          source: "src/bin/bp.ts scaffold topology --topology mazur (synthesized from MAZUR_INPUT + MAZUR_TOPOLOGY; library MAZUR_GENERAL_INPUT export not yet available)",
          url_reference:
            "https://mattmazur.com/2015/03/17/a-step-by-step-backpropagation-example/",
          gradient_convention: "descent_direction",
        },
      };
    }
  }

  const text = formatInputAsJson(input);

  if (outFile !== undefined && outFile !== "") {
    try {
      writeFileSync(outFile, text);
    } catch (err) {
      exitOnReadError(err, outFile);
    }
    if (jsonMode) {
      process.stdout.write(
        `${JSON.stringify({ ok: true, output_path: outFile, bytes: text.length })}\n`,
      );
    } else if (verboseMode) {
      verboseLog(`scaffold topology ${topologyOpt}: wrote ${text.length} bytes to ${outFile}`);
    }
    process.exit(0);
  }

  // Default: write the JSON to stdout. --json without --out emits the
  // same JSON (the output IS JSON) — there's no separate envelope wrapper
  // since the stdout payload would otherwise be ambiguous.
  process.stdout.write(text);
  process.exit(0);
}

// =============================================================================
// validate-input (v0.4)
// =============================================================================

function runValidateInput(file: string): void {
  const parseTopologyInput = requireLibExport<
    (text: string) => ParseTopologyInputResult
  >("parseTopologyInput");

  verboseLog(`processing ${file === "-" ? "<stdin>" : file}`);

  const text = readInputConfigText(file);
  const parsed = parseTopologyInput(text);

  if (parsed.ok) {
    if (jsonMode) {
      process.stdout.write(`${JSON.stringify({ ok: true })}\n`);
    } else {
      const useColor = shouldUseColor(process.stdout);
      process.stdout.write(`${color("valid", GREEN, useColor)}\n`);
    }
    process.exit(0);
  }

  if (jsonMode) {
    process.stdout.write(
      `${JSON.stringify({
        ok: false,
        error: {
          kind: parsed.error.kind,
          message: parsed.error.message,
          errors: parsed.error.errors ?? [],
        },
      })}\n`,
    );
    process.exit(1);
  }
  const useColor = shouldUseColor(process.stderr);
  process.stderr.write(
    `${color(`input schema validation failed (${parsed.error.kind})`, `${BOLD}${RED}`, useColor)}\n\n`,
  );
  process.stderr.write(`  ${parsed.error.message}\n`);
  for (const e of parsed.error.errors ?? []) {
    const path = e.instancePath || "(root)";
    process.stderr.write(
      `  ${color("error", RED, useColor)} at ${path}: ${e.message ?? "(no message)"}\n`,
    );
    if (e.params && Object.keys(e.params).length > 0) {
      process.stderr.write(`    params: ${JSON.stringify(e.params)}\n`);
    }
  }
  process.stderr.write("\n");
  process.exit(1);
}

// =============================================================================
// import <framework> (v0.6 PyTorch / v0.6.1 JAX)
// =============================================================================

/**
 * Shared CLI runner for `bp import <framework>`. Reads sidecar bytes,
 * dispatches to the named library import function, writes the resulting
 * receipt to stdout (or --out file), reports the differential outcome,
 * and exits with the documented per-importer exit codes.
 *
 * Per-framework dispatch is at the bp.ts top level (the `if (framework ===
 * "pytorch")` / "jax" branches above). This runner is the common machinery
 * — it takes the resolved per-framework library export name and calls it
 * via requireLibExport so the bp binary stays free of compile-time imports
 * from the library.
 *
 * Exit codes (identical across frameworks):
 *   0  — Import succeeded; differential check agreed within tolerance.
 *   1  — Import succeeded; differential check DISAGREED. Receipt still
 *         emitted so the operator can audit the disagreement.
 *   2  — Sidecar invalid or I/O error.
 *
 * cli-B-003 stream contract (--json mode): STDOUT carries the emitted receipt
 * bytes (when no --out) and NOTHING else, so it stays parseable as a receipt.
 * The JSON RESULT envelope ({ok, differential} on success/disagreement, or
 * {ok:false, error} when the import threw) ALWAYS goes to STDERR — success and
 * failure alike — so a CI consumer reads one stream for the summary regardless
 * of outcome. Pattern: `bp import pytorch x.jsonl --json >receipt.jsonl 2>summary.json`.
 */
function runImportFramework(
  file: string,
  libExportName:
    | "importPytorchSidecar"
    | "importJaxSidecar"
    | "importTensorflowSidecar",
  callerLabel: string,
): void {
  const outPath = valueFlag("--out");

  const importSidecar = requireLibExport<
    (
      sidecarBytes: string,
      opts?: {
        differentialTolerance?: { atol: number; rtol: number };
        extractorIdentity?: string;
        importTimestamp?: string;
        fixtureLabel?: string;
      },
    ) => {
      emittedBytes: string;
      differentialPassed: boolean;
      differentialDisagreements: Array<{
        fieldPath: string;
        delta: number;
        appliedTolerance: number;
        // ING-B-004: the two operands behind `delta` — `stored` is the
        // receipt/sidecar-claimed value, `recomputed` is the engine value.
        stored: number;
        recomputed: number;
      }>;
    }
  >(libExportName);

  verboseLog(`importing ${file === "-" ? "<stdin>" : file} via ${callerLabel}`);

  const sidecarBytes = readInputConfigText(file);

  let result: ReturnType<typeof importSidecar>;
  try {
    result = importSidecar(sidecarBytes);
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    if (jsonMode) {
      // cli-B-003: result envelope to STDERR (same stream as the success
      // envelope below) — STDOUT is reserved for the receipt payload.
      process.stderr.write(
        `${JSON.stringify({
          ok: false,
          error: { kind: "IMPORT_FAILED", message },
        })}\n`,
      );
      process.exit(2);
    }
    const useColor = shouldUseColor(process.stderr);
    process.stderr.write(
      `${color("import failed", `${BOLD}${RED}`, useColor)}\n\n`,
    );
    process.stderr.write(`  ${message}\n\n`);
    process.exit(2);
  }

  if (outPath !== undefined && outPath.length > 0) {
    // cli-B-002: wrap the write so a failed --out (EACCES / ENOSPC / EISDIR /
    // EROFS) surfaces a Tier-1 envelope via exitOnReadError instead of a raw
    // stack — matching every other writeFileSync call site in this CLI.
    try {
      writeFileSync(outPath, result.emittedBytes);
    } catch (err) {
      exitOnReadError(err, outPath);
    }
    verboseLog(`wrote ${outPath}`);
  } else {
    process.stdout.write(result.emittedBytes);
  }

  if (result.differentialPassed) {
    if (jsonMode) {
      process.stderr.write(
        `${JSON.stringify({
          ok: true,
          differential: { passed: true, disagreements: [] },
        })}\n`,
      );
    } else if (outPath !== undefined) {
      const useColor = shouldUseColor(process.stderr);
      process.stderr.write(
        `${color(
          "import ok",
          GREEN,
          useColor,
        )}: differential check passed; wrote ${outPath}\n`,
      );
    }
    process.exit(0);
  }

  if (jsonMode) {
    // cli-B-003: result envelope to STDERR (same stream as the success
    // envelope above) so a CI consumer reads ONE stream for the summary
    // regardless of outcome. STDOUT already carries the receipt bytes (when
    // no --out); mixing the envelope onto STDOUT would make the receipt
    // stream unparseable.
    process.stderr.write(
      `${JSON.stringify({
        ok: false,
        differential: {
          passed: false,
          disagreements: result.differentialDisagreements,
        },
      })}\n`,
    );
    process.exit(1);
  }
  const useColor = shouldUseColor(process.stderr);
  process.stderr.write(
    `${color(
      "import warning",
      `${BOLD}${RED}`,
      useColor,
    )}: engine-recompute differential DISAGREED on ${
      result.differentialDisagreements.length
    } field(s).\n`,
  );
  process.stderr.write(
    "  The receipt was still emitted with verification_state='engine_recompute_disagreed' for audit.\n",
  );
  for (const d of result.differentialDisagreements.slice(0, 10)) {
    process.stderr.write(
      `  ${color("disagree", RED, useColor)} ${d.fieldPath}: stored=${d.stored} recomputed=${d.recomputed} delta=${d.delta} (tolerance=${d.appliedTolerance})\n`,
    );
  }
  if (result.differentialDisagreements.length > 10) {
    process.stderr.write(
      `  ... and ${result.differentialDisagreements.length - 10} more.\n`,
    );
  }
  // ING-B-004: the import-time render now carries the two operands behind each
  // delta — `stored` (the receipt/sidecar-claimed value) and `recomputed` (the
  // engine value) — so an operator can tell a real tamper (large, structured
  // divergence) from benign FP/Node drift WITHOUT re-running the gate. The
  // emitted receipt's Rule-14 failures carry the same quartet under --json, and
  // `bp verify general` remains the source of truth for the full per-field
  // differential across the whole field set; this render is the at-import
  // preview of it.
  process.stderr.write(
    `  Values above are stored (receipt-claimed) vs recomputed (engine). For the\n` +
      `  full per-field differential, run: bp verify general <emitted-receipt> --json\n`,
  );
  process.stderr.write("\n");
  process.exit(1);
}

/**
 * Per-framework thin wrapper for PyTorch. v0.6.0 shipped this as
 * runImportPytorch; v0.6.1 refactored the body into runImportFramework
 * so JAX (and TensorFlow as of v0.7.0) share the same CLI machinery.
 */
function runImportPytorch(file: string): void {
  runImportFramework(file, "importPytorchSidecar", "bp import pytorch");
}

/**
 * Per-framework thin wrapper for JAX (v0.6.1). Same CLI ergonomics as
 * runImportPytorch; same observer-mode pipeline; only the library export
 * name differs ("importJaxSidecar").
 */
function runImportJax(file: string): void {
  runImportFramework(file, "importJaxSidecar", "bp import jax");
}

/**
 * Per-framework thin wrapper for TensorFlow (v0.7.0). Third adapter on
 * the v0.6 framework-trace pattern. Same CLI ergonomics + same observer-
 * mode pipeline as PyTorch and JAX; only the library export name differs
 * ("importTensorflowSidecar"). Validates the v0.6 framework-trace pattern
 * generalizes to a third adapter without trust-model drift, schema drift,
 * or new rules.
 */
function runImportTensorflow(file: string): void {
  runImportFramework(file, "importTensorflowSidecar", "bp import tensorflow");
}

// =============================================================================
// import <framework> multi (v0.8 — multi-step observer-mode ingestion)
// =============================================================================

/**
 * v0.8 — shared CLI runner for `bp import <framework> multi <file>`.
 * Reads a JSONL stream of framework-trace.v0.2.0 sidecar records,
 * dispatches to the named library stream-import function, emits N
 * observer-mode v0.4.0 receipts (one per line on stdout, or to --out
 * file), and reports per-step + aggregate differential outcome.
 *
 * Exit codes:
 *   0  — All N steps imported AND every step's Rule 14 differential
 *         agreed within tolerance.
 *   1  — All N steps imported but ≥1 step's differential DISAGREED.
 *         All N receipts still emitted (verification_state on each
 *         disagreed step is 'engine_recompute_disagreed') for audit.
 *   2  — Usage / I/O / schema-validation error (also covers partial
 *         mid-stream failures: malformed JSONL line, schema-invalid
 *         record, mid-stream framework swap, mid-stream trace_id swap,
 *         non-sequential step_index).
 *   3  — Invalid CLI argument.
 *
 * cli-B-003 stream contract (--json mode): identical to the single-step runner.
 * STDOUT carries the emitted receipt stream (when no --out) and nothing else;
 * the JSON RESULT envelope — success, ≥1-disagreement, or import-threw — ALWAYS
 * goes to STDERR so a CI consumer reads one stream for the summary regardless of
 * outcome.
 */
function runImportFrameworkStream(
  file: string,
  libExportName:
    | "importPytorchSidecarStream"
    | "importJaxSidecarStream"
    | "importTensorflowSidecarStream",
  callerLabel: string,
): void {
  const outPath = valueFlag("--out");

  const importStream = requireLibExport<
    (
      sidecarBytes: string,
      opts?: {
        differentialTolerance?: { atol: number; rtol: number };
        extractorIdentity?: string;
        importTimestamp?: string;
        fixtureLabel?: string;
      },
    ) => {
      emittedBytes: string;
      allDifferentialsPassed: boolean;
      bundleRootDigest: string;
      steps: Array<{
        differentialPassed: boolean;
        differentialDisagreements: Array<{
          fieldPath: string;
          delta: number;
          appliedTolerance: number;
          // ING-B-004: `stored` = receipt/sidecar-claimed value;
          // `recomputed` = engine value behind `delta`.
          stored: number;
          recomputed: number;
        }>;
      }>;
    }
  >(libExportName);

  verboseLog(`importing multi-step ${file === "-" ? "<stdin>" : file} via ${callerLabel}`);

  const sidecarBytes = readInputConfigText(file);

  let result: ReturnType<typeof importStream>;
  try {
    result = importStream(sidecarBytes);
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    if (jsonMode) {
      // cli-B-003: result envelope to STDERR (same stream as success +
      // disagreement envelopes) — STDOUT is reserved for the receipt stream.
      process.stderr.write(
        `${JSON.stringify({
          ok: false,
          error: { kind: "IMPORT_STREAM_FAILED", message },
        })}\n`,
      );
      process.exit(2);
    }
    const useColor = shouldUseColor(process.stderr);
    process.stderr.write(
      `${color("multi-step import failed", `${BOLD}${RED}`, useColor)}\n\n`,
    );
    process.stderr.write(`  ${message}\n\n`);
    process.exit(2);
  }

  if (outPath !== undefined && outPath.length > 0) {
    // cli-B-002: wrap the write so a failed --out surfaces a Tier-1 envelope
    // via exitOnReadError instead of a raw stack (parity with every other
    // writeFileSync call site).
    try {
      writeFileSync(outPath, result.emittedBytes);
    } catch (err) {
      exitOnReadError(err, outPath);
    }
    verboseLog(
      `wrote ${outPath} (${result.steps.length} receipts, bundle_root_digest=${result.bundleRootDigest})`,
    );
  } else {
    process.stdout.write(result.emittedBytes);
  }

  if (result.allDifferentialsPassed) {
    if (jsonMode) {
      process.stderr.write(
        `${JSON.stringify({
          ok: true,
          steps: result.steps.length,
          bundle_root_digest: result.bundleRootDigest,
          differential: { all_passed: true },
        })}\n`,
      );
    } else if (outPath !== undefined) {
      const useColor = shouldUseColor(process.stderr);
      process.stderr.write(
        `${color(
          "multi-step import ok",
          GREEN,
          useColor,
        )}: ${result.steps.length} receipts; all per-step differentials passed; bundle_root_digest=${result.bundleRootDigest}; wrote ${outPath}\n`,
      );
    }
    process.exit(0);
  }

  // ≥1 step disagreed.
  const disagreedStepIndices = result.steps
    .map((s, i) => ({ s, i }))
    .filter((x) => !x.s.differentialPassed)
    .map((x) => x.i);
  if (jsonMode) {
    // cli-B-003: result envelope to STDERR (same stream as the success
    // envelope above) so the summary is on one stream regardless of outcome;
    // STDOUT carries the emitted receipt stream.
    process.stderr.write(
      `${JSON.stringify({
        ok: false,
        steps: result.steps.length,
        bundle_root_digest: result.bundleRootDigest,
        differential: {
          all_passed: false,
          disagreed_step_indices: disagreedStepIndices,
          disagreements: result.steps.map((s, i) => ({
            step_index: i,
            passed: s.differentialPassed,
            disagreements: s.differentialDisagreements,
          })),
        },
      })}\n`,
    );
    process.exit(1);
  }
  const useColor = shouldUseColor(process.stderr);
  process.stderr.write(
    `${color(
      "multi-step import warning",
      `${BOLD}${RED}`,
      useColor,
    )}: engine-recompute differential DISAGREED on ${disagreedStepIndices.length} of ${result.steps.length} step(s) (indices: ${disagreedStepIndices.join(", ")}).\n`,
  );
  process.stderr.write(
    "  All receipts emitted with per-step verification_state for audit.\n",
  );
  for (const idx of disagreedStepIndices.slice(0, 5)) {
    const s = result.steps[idx]!;
    process.stderr.write(`  step ${idx}: ${s.differentialDisagreements.length} field(s) disagreed\n`);
    for (const d of s.differentialDisagreements.slice(0, 5)) {
      process.stderr.write(
        `    ${color("disagree", RED, useColor)} ${d.fieldPath}: stored=${d.stored} recomputed=${d.recomputed} delta=${d.delta} (tolerance=${d.appliedTolerance})\n`,
      );
    }
  }
  // ING-B-004: see the single-step import render for rationale — the render now
  // carries each delta's two operands inline (stored = receipt-claimed,
  // recomputed = engine), so an operator can triage a real tamper vs FP/Node
  // drift without re-running the gate. `bp verify multi` of the emitted bundle
  // remains the source of truth for the full per-field differential.
  process.stderr.write(
    `  Values above are stored (receipt-claimed) vs recomputed (engine). For the\n` +
      `  full per-field differential, run: bp verify multi <emitted-bundle.jsonl> --json\n`,
  );
  process.stderr.write("\n");
  process.exit(1);
}

function runImportPytorchStream(file: string): void {
  runImportFrameworkStream(file, "importPytorchSidecarStream", "bp import pytorch multi");
}

function runImportJaxStream(file: string): void {
  runImportFrameworkStream(file, "importJaxSidecarStream", "bp import jax multi");
}

function runImportTensorflowStream(file: string): void {
  runImportFrameworkStream(file, "importTensorflowSidecarStream", "bp import tensorflow multi");
}

// =============================================================================
// verify general (v0.3, FT-C-005)
// =============================================================================

/**
 * Generalized verify gate. Works on any v0.2-schema receipt (XOR, iris,
 * arbitrary user-authored topology). Composes schema validation, Rules
 * 1-8 reconciliation, and engine-reproduction via the generalized engine
 * path. Skips Mazur-specific checks (byte-equal vs golden, published-
 * anchor drift) — those are scope-only for `bp verify mazur`.
 *
 * Multi-step Rules 9, 10 are NOT run here. They require the full per-
 * record list and fire only on `bp verify multi`.
 */
function runVerifyGeneral(opts: {
  receiptPath: string;
  warnAsFail: boolean;
  strict: boolean;
}): VerifyReport {
  const checks: VerifyCheck[] = [];

  // 1. Read + parse the candidate receipt.
  let receipt: unknown;
  try {
    receipt = readReceipt(opts.receiptPath);
  } catch (err) {
    throw err;
  }

  // v0.5.1 — early dispatch for v0.1 Mazur receipts. The general engine
  // requires unit_order + parameter_order, which v0.1 receipts don't
  // carry; running this verifier on a v0.1 receipt would always fail at
  // engine-reproduce with a cryptic schema-shape error. Redirect the
  // operator to `bp verify mazur` with an explicit diagnostic before any
  // schema validation runs. The dedicated `bp verify mazur` path handles
  // v0.1 receipts including byte-equal-vs-golden and published-anchor
  // drift checks that this verifier deliberately skips.
  //
  // Detection is purely string-level on the receipt's declared
  // schema_version field — no Ajv invocation, no engine call. A receipt
  // with no schema_version or a non-string value falls through to normal
  // validation (which will report the missing/invalid field).
  if (receipt !== null && typeof receipt === "object") {
    const sv = (receipt as { schema_version?: unknown }).schema_version;
    if (sv === "0.1.0") {
      checks.push({
        name: "schema-dispatch",
        status: "fail",
        message:
          `Receipt declares schema_version "0.1.0" (the Mazur 2-2-2 pinned schema). ` +
          `Use 'bp verify mazur ${opts.receiptPath}' instead — that verifier handles ` +
          `v0.1 receipts including byte-equal-vs-golden + published-anchor drift checks. ` +
          `'bp verify general' targets v0.2.0+ generalized receipts (XOR, iris, softmax+CE, ` +
          `custom topologies) which carry topology.unit_order + topology.parameter_order ` +
          `that the general engine requires.`,
      });
      return finalizeReport(checks, opts);
    }
  }

  // 2. Schema validation. Without an explicit version override the
  // validator dispatches on the receipt's declared schema_version
  // (Library agent's v0.3 work auto-routes "0.2.0" receipts to
  // schemas/receipt.v0.2.0.json; v0.5 adds "0.3.0" for softmax+CE).
  // The v0.1 redirect above means we only ever validate v0.2.0+ shapes
  // here.
  const validation = validateReceiptSchema(receipt);
  if (validation.ok) {
    checks.push({ name: "schema", status: "pass" });
  } else {
    checks.push({
      name: "schema",
      status: "fail",
      message: `schema validation failed (${validation.errors.length} error(s))`,
      evidence: validation.errors,
    });
  }

  if (!validation.ok) {
    return finalizeReport(checks, opts);
  }
  const typedReceipt = validation.receipt;

  // 3. Reconciliation (Rules 1-8).
  const reconciliation = reconcileReceipt(typedReceipt);
  if (reconciliation.ok) {
    checks.push({ name: "reconcile", status: "pass" });
  } else {
    checks.push({
      name: "reconcile",
      status: "fail",
      message: `${reconciliation.failures.length} rule failure(s)`,
      evidence: reconciliation.failures,
    });
  }

  // 3b. G-006 — math-gate self-skip downgrade (NON-PASS by default).
  //
  // reconcileReceipt flags math_gate_skipped:true + skipped_rules:[14] when the
  // receipt self-declares fixture_status.verification_state ===
  // "engine_recompute_skipped_with_basis" — Rule 14 (the ONLY independent math
  // gate on observer-mode imports) returned early, so the receipt's foreign math
  // was NEVER recomputed. reconcile can still be ok:true (the per-receipt rules
  // hold internally), but for a verifier with an inverted threat model that is
  // NOT a clean PASS: the strongest gate was skipped on the receipt's own say-so.
  //
  // Emit a DISTINCT, visible math-gate check with status "fail" so the default
  // outcome is overall:"fail" / exit 1, naming the skipped rule(s). No shipped
  // golden uses this verification_state (the observer goldens all declare
  // "engine_recompute_matched_within_tolerance"), so this never breaks a golden.
  const mathGateSkipped = reconciliation.math_gate_skipped === true;
  const mathGateSkippedRules = reconciliation.skipped_rules;
  if (mathGateSkipped) {
    const ruleList =
      mathGateSkippedRules && mathGateSkippedRules.length > 0
        ? mathGateSkippedRules.join(", ")
        : "14";
    checks.push({
      name: "math-gate",
      status: "fail",
      message:
        `receipt self-declares fixture_status.verification_state=` +
        `"engine_recompute_skipped_with_basis" — the engine-recompute differential ` +
        `(Rule ${ruleList}), the only independent math gate on observer-mode imports, ` +
        `was SKIPPED on the receipt's own say-so. This is NOT a verified PASS: the ` +
        `foreign framework math was never recomputed. The receipt is trusted on its ` +
        `declared attestor.skip_basis alone. Re-import without the skip (let Rule 14 ` +
        `run) to obtain a verified result, or treat this receipt as unverified.`,
      evidence: { math_gate_skipped: true, skipped_rules: mathGateSkippedRules ?? [14] },
    });
  }

  // 4. Engine reproduction — gated on authoring_state (G-011).
  //
  // The byte-equality engine-reproduce check (verifyGeneralEngineReproduces)
  // re-runs the backprop-trace engine and asserts the produced canonical bytes
  // are byte-identical to the receipt's. That is the correct soundness gate for
  // ENGINE-AUTHORED receipts (fixture_status.authoring_state in
  // {engine_generated, engine_generated_general, ...}) — those receipts ARE the
  // engine's own canonical output, so byte-equality is the strongest possible
  // check.
  //
  // For OBSERVER-MODE receipts (authoring_state === "external_imported") the
  // canonical bytes carry FOREIGN framework math (PyTorch / JAX / TensorFlow):
  // different FP rounding, optimizer-state representation, etc. The engine
  // recompute will, BY DESIGN, not byte-match those bytes — so running
  // verifyGeneralEngineReproduces here produces a guaranteed false FAIL on every
  // legitimate import (it fails SAFE — never accepts a broken receipt — but
  // makes the shipped observer-mode goldens unverifiable via this command).
  //
  // The correct gate for observer-mode is Rule 14 (engine-recompute
  // *differential* within attestor.differential_tolerance), which fires inside
  // reconcileReceipt above (step 3) — exactly mirroring Rule 14's own
  // authoring_state !== "external_imported" no-op gating at
  // reconcile.ts:checkRule14EngineRecomputeDifferential. So here we SKIP the
  // byte-equality recompute for observer-mode and surface the Rule 14 outcome
  // (carried by the `reconcile` check) rather than emitting a misleading FAIL.
  const fixtureStatus = (typedReceipt as {
    fixture_status?: { authoring_state?: unknown; verification_state?: unknown };
  } | null)?.fixture_status;
  const authoringState =
    typeof fixtureStatus?.authoring_state === "string"
      ? fixtureStatus.authoring_state
      : undefined;

  if (authoringState === "external_imported") {
    // Observer-mode: byte-equality engine-reproduce is N/A (foreign math).
    // Rule 14 — the engine-recompute differential — is the governing gate and
    // was already evaluated in step 3 (reconcile). Surface that outcome so the
    // report is honest about WHY byte-equality was skipped.
    const verificationState =
      typeof fixtureStatus?.verification_state === "string"
        ? fixtureStatus.verification_state
        : undefined;
    checks.push({
      name: "engine-reproduce",
      status: "skip",
      // LOW: this SKIP is correct-by-design for observer-mode receipts (foreign
      // framework math never byte-matches the engine; Rule 14 is the real gate
      // and ran during reconcile). Mark it strict-exempt so `--strict` does NOT
      // over-reject a legitimate observer-mode golden. Other skips still fail
      // under --strict.
      strictExempt: true,
      message:
        `observer-mode receipt (authoring_state="external_imported"): byte-equality ` +
        `engine-reproduce is N/A — canonical bytes carry foreign framework math. ` +
        `Soundness gate is Rule 14 (engine-recompute differential within ` +
        `attestor.differential_tolerance), evaluated under the 'reconcile' check ` +
        `above (reconcile=${reconciliation.ok ? "pass" : "fail"}` +
        `${verificationState ? `, verification_state="${verificationState}"` : ""}).`,
    });
  } else {
    // Engine-authored receipt: byte-equality is the correct, strongest gate.
    type GeneralEngineRepro = {
      matches: boolean;
      firstDifferingByte: number;
      ourBytes: { length: number };
      theirBytes: { length: number };
    };
    const verifyGeneralEngineReproduces = requireLibExport<
      (r: unknown) => GeneralEngineRepro
    >("verifyGeneralEngineReproduces");
    try {
      const engineRepro = verifyGeneralEngineReproduces(typedReceipt);
      if (engineRepro.matches) {
        checks.push({ name: "engine-reproduce", status: "pass" });
      } else {
        checks.push({
          name: "engine-reproduce",
          status: "fail",
          message: `engine output diverges from receipt at byte ${engineRepro.firstDifferingByte}`,
          evidence: {
            first_differing_byte: engineRepro.firstDifferingByte,
            our_length: engineRepro.ourBytes?.length,
            their_length: engineRepro.theirBytes?.length,
          },
        });
      }
    } catch (err) {
      checks.push({
        name: "engine-reproduce",
        status: "fail",
        message: err instanceof Error ? err.message : String(err),
      });
    }
  }

  const report = finalizeReport(checks, opts);
  // G-006: surface the machine-readable math-gate-skip signal on the report so a
  // --json consumer can SEE the gate was skipped (in addition to the distinct
  // failing math-gate check + the non-PASS overall).
  if (mathGateSkipped) {
    report.math_gate_skipped = true;
    report.skipped_rules = mathGateSkippedRules ?? [14];
  }
  // PH-ENG-02: carry the rule-coverage partition onto the report so the
  // --verbose render and the --json envelope both expose which substantive
  // rules ran vs were gated off (feature block absent).
  if (reconciliation.rules_evaluated !== undefined) {
    report.rules_evaluated = reconciliation.rules_evaluated;
  }
  if (reconciliation.gated_off !== undefined) {
    report.gated_off = reconciliation.gated_off;
  }
  return report;
}

// =============================================================================
// verify multi (v0.3, FT-C-006)
// =============================================================================

type MultiSubReport = {
  step_index: number;
  schema_version?: string;
  fixture_id?: string;
  schema: VerifyCheck;
  reconcile: VerifyCheck;
};

type VerifyMultiReport = {
  overall: "pass" | "fail" | "warn";
  record_count: number;
  per_record: MultiSubReport[];
  cross_record_checks: VerifyCheck[];
  /**
   * FIX-1: machine-readable signal that at least one record in the bundle
   * self-declared the engine-recompute math gate was skipped
   * (reconcileReceipt / reconcileMultiStep returned math_gate_skipped). Present
   * only when a record self-asserted fixture_status.verification_state ===
   * "engine_recompute_skipped_with_basis" — Rule 14, the only math gate on
   * observer-mode imports, returned early. A consumer MUST NOT treat such a
   * report as fully verified: the strongest gate was skipped on the bundle's own
   * say-so. Absent (not false / not []) on the normal fully-verified path, so
   * existing --json consumers that ignore these fields are unaffected. Mirrors
   * the same fields on the single-receipt VerifyReport.
   */
  math_gate_skipped?: boolean;
  /** Concrete rule numbers skipped via self-assertion (currently [14]). */
  skipped_rules?: number[];
  /**
   * PH-ENG-02: the documented rules (1..26) that substantively ran ACROSS the
   * bundle (union over records + the multi-step-only rules 9/10/17/25/26 when
   * their bundle-spanning gate is satisfied) vs were gated off. Present only
   * when the cross-record pass ran (every record passed schema). Lets a
   * consumer reading a green bundle PASS see which substantive rules fired.
   */
  rules_evaluated?: number[];
  /** PH-ENG-02: bundle rules applicable-but-skipped (feature block absent). */
  gated_off?: number[];
};

/**
 * Multi-record verify gate. Reads an N-record JSONL training run,
 * validates + reconciles each record (Rules 1-8), then runs the cross-
 * record reconcileMultiStep helper for Rule 9 (parameter chain) and
 * Rule 10 (trace identity).
 *
 * Each per-record sub-report mirrors the shape of verify general — schema
 * + reconcile checks per step — so a consumer can pinpoint which step
 * failed without re-running anything. The cross-record checks live in a
 * separate flat list so the overall report stays jq-friendly.
 *
 * Multi-step rules require ALL records to be structurally valid; if any
 * record fails schema validation, the cross-record pass is skipped (a
 * partial chain would yield meaningless Rule 9 / Rule 10 failures).
 */
function runVerifyMulti(opts: {
  receiptsPath: string;
  warnAsFail: boolean;
  strict: boolean;
}): VerifyMultiReport {
  // 1. Read + parse the multi-record file. Caller translates I/O errors.
  let records: unknown[];
  try {
    records = readMultiRecordJsonl(opts.receiptsPath);
  } catch (err) {
    throw err;
  }

  const perRecord: MultiSubReport[] = [];
  const typedReceipts: unknown[] = [];
  const perRecordResults: Array<ReturnType<typeof reconcileReceipt>> = [];

  // FIX-1 (cross-wave seam): step indices whose per-record reconcile reported a
  // self-declared math-gate skip (reconcileReceipt returned math_gate_skipped:
  // true because the record self-asserted fixture_status.verification_state ===
  // "engine_recompute_skipped_with_basis", so Rule 14 — the ONLY independent
  // math gate on observer-mode imports — returned early). A record can still
  // reconcile ok:true with this flag set; for a verifier with an inverted threat
  // model that is NOT a clean PASS, exactly as for the single-receipt
  // `verify general` path. We collect the skipped steps here and emit a distinct
  // NON-PASS math-gate check below so a self-skipped bundle does not exit 0.
  const mathGateSkippedSteps: number[] = [];
  const mathGateSkippedRulesSet = new Set<number>();

  // 2. Per-record schema + reconcile loop. Collect typed receipts for
  // the cross-record pass; if a record fails schema, skip its reconcile
  // step (it's already failed; running reconcile would crash on missing
  // fields) and DO NOT contribute it to the cross-record list (multi-
  // step rules require a structurally valid record).
  for (let i = 0; i < records.length; i += 1) {
    const rec = records[i];
    const desc = describeReceipt(rec);
    const validation = validateReceiptSchema(rec);

    const schemaCheck: VerifyCheck = validation.ok
      ? { name: `schema[${i}]`, status: "pass" }
      : {
          name: `schema[${i}]`,
          status: "fail",
          message: `schema validation failed (${validation.errors.length} error(s))`,
          evidence: validation.errors,
        };

    let reconcileCheck: VerifyCheck;
    if (validation.ok) {
      const r = reconcileReceipt(validation.receipt);
      // Capture the self-declared math-gate skip per record (additive, optional
      // field on the reconcile result; absent on the normal fully-verified
      // path). This is detected directly off the per-record reconcile so the
      // multi-step gate does NOT depend on reconcileMultiStep aggregating the
      // signal — we ALSO read the aggregated flag below when present.
      if (r.math_gate_skipped === true) {
        mathGateSkippedSteps.push(i);
        for (const rule of r.skipped_rules ?? [14]) {
          mathGateSkippedRulesSet.add(rule);
        }
      }
      reconcileCheck = r.ok
        ? { name: `reconcile[${i}]`, status: "pass" }
        : {
            name: `reconcile[${i}]`,
            status: "fail",
            message: `${r.failures.length} rule failure(s)`,
            evidence: r.failures,
          };
      typedReceipts.push(validation.receipt);
      perRecordResults.push(r);
    } else {
      reconcileCheck = {
        name: `reconcile[${i}]`,
        status: "skip",
        message: "skipped — schema validation failed for this record",
      };
    }

    perRecord.push({
      step_index: i,
      schema_version: desc.schemaVersion,
      fixture_id: desc.fixtureId,
      schema: schemaCheck,
      reconcile: reconcileCheck,
    });
  }

  // 3. Cross-record reconciliation (Rules 9, 10). Only fires if every
  // record passed schema — Rule 9 traverses parameters_before/after
  // chains and Rule 10 checks trace_id/step_index, neither of which is
  // safe on a structurally invalid record.
  const crossChecks: VerifyCheck[] = [];
  // PH-ENG-02: bundle-level rule-coverage, populated from reconcileMultiStep
  // when the cross-record pass runs (all records valid). Undefined when the
  // cross pass is skipped (a record failed schema) — nothing to report then.
  let bundleRulesEvaluated: number[] | undefined;
  let bundleGatedOff: number[] | undefined;
  const allRecordsValidated = typedReceipts.length === records.length;
  if (!allRecordsValidated) {
    crossChecks.push({
      name: "multi-step-rules-9-10",
      status: "skip",
      message:
        "skipped — at least one record failed schema validation; multi-step rules require all records to be structurally valid",
    });
  } else {
    // FIX-1: the result type carries OPTIONAL math-gate-skip diagnostics
    // (math_gate_skipped / skipped_rules). reconcileMultiStep aggregates the
    // self-declared skip across its per-receipt phase; reading it here keeps the
    // multi-step gate in lockstep with the cross-record helper. Absent on the
    // normal path, so older helper builds that don't set it are handled too (the
    // per-record detection above is the independent floor).
    type MultiStepResult =
      | {
          ok: true;
          math_gate_skipped?: boolean;
          skipped_rules?: number[];
          rules_evaluated?: number[];
          gated_off?: number[];
        }
      | {
          ok: false;
          failures: ReconciliationFailure[];
          math_gate_skipped?: boolean;
          skipped_rules?: number[];
          rules_evaluated?: number[];
          gated_off?: number[];
        };
    const reconcileMultiStep = requireLibExport<
      (
        receipts: unknown[],
        opts?: { precomputedPerRecord?: ReadonlyArray<ReturnType<typeof reconcileReceipt>> },
      ) => MultiStepResult
    >("reconcileMultiStep");
    try {
      const multi = reconcileMultiStep(typedReceipts, {
        precomputedPerRecord: perRecordResults,
      });
      // PH-ENG-02: capture the bundle-level rule-coverage partition so the
      // multi report can expose which substantive rules ran across the bundle.
      if (multi.rules_evaluated !== undefined) bundleRulesEvaluated = multi.rules_evaluated;
      if (multi.gated_off !== undefined) bundleGatedOff = multi.gated_off;
      // Fold the aggregated skip signal into the same accumulators the
      // per-record loop populated (Set/array de-dupe handle the overlap).
      if (multi.math_gate_skipped === true) {
        for (const rule of multi.skipped_rules ?? [14]) {
          mathGateSkippedRulesSet.add(rule);
        }
        // No per-step index from the aggregate; the per-record loop already
        // recorded the concrete step(s). If only the aggregate fired (a future
        // helper that detects a skip the per-record path missed), ensure the
        // math-gate check below still fires by seeding a sentinel-free flag.
        if (mathGateSkippedSteps.length === 0 && mathGateSkippedRulesSet.size > 0) {
          // mark "bundle-level" skip with no specific step index
          mathGateSkippedSteps.push(-1);
        }
      }
      if (multi.ok) {
        crossChecks.push({ name: "multi-step-rules-9-10", status: "pass" });
      } else {
        // reconcileMultiStep returns the same ReconciliationFailure
        // shape; failures with rule === 9 or rule === 10 are the new
        // multi-step rules. Anything else would indicate the helper
        // also surfaced per-record failures (the per-record loop above
        // would have already caught those; downstream consumers may
        // double-count, which is acceptable for a fail signal).
        crossChecks.push({
          name: "multi-step-rules-9-10",
          status: "fail",
          message: `${multi.failures.length} cross-record rule failure(s)`,
          evidence: multi.failures,
        });
      }
    } catch (err) {
      crossChecks.push({
        name: "multi-step-rules-9-10",
        status: "fail",
        message: err instanceof Error ? err.message : String(err),
      });
    }
  }

  // 3b. FIX-1 — math-gate self-skip downgrade (NON-PASS by default), mirroring
  // the single-receipt `verify general` path (see runVerifyGeneral step 3b /
  // G-006). If ANY record self-declared the engine-recompute skip
  // (math_gate_skipped, detected per-record above and/or aggregated by
  // reconcileMultiStep), the bundle's foreign math was NEVER recomputed on at
  // least one step. reconcile can still be ok per record (the internal rules
  // hold), but for a verifier with an inverted threat model that is NOT a clean
  // PASS: the strongest gate was skipped on the bundle's own say-so. Emit a
  // DISTINCT, visible math-gate check with status "fail" so the default outcome
  // is overall:"fail" / exit 1, naming the skipped step(s) and rule(s). No
  // shipped multi-step golden uses this verification_state (the observer goldens
  // all declare "engine_recompute_matched_within_tolerance"), so this never
  // breaks a golden.
  const mathGateSkipped = mathGateSkippedSteps.length > 0;
  const mathGateSkippedRules =
    mathGateSkippedRulesSet.size > 0
      ? Array.from(mathGateSkippedRulesSet).sort((a, b) => a - b)
      : [14];
  const mathGateCheck: VerifyCheck | null = mathGateSkipped
    ? {
        name: "math-gate",
        status: "fail",
        message:
          `${mathGateSkippedSteps.length} record(s) in the bundle self-declare ` +
          `fixture_status.verification_state=` +
          `"engine_recompute_skipped_with_basis" — the engine-recompute ` +
          `differential (Rule ${mathGateSkippedRules.join(", ")}), the only ` +
          `independent math gate on observer-mode imports, was SKIPPED on the ` +
          `bundle's own say-so. This is NOT a verified PASS: the foreign ` +
          `framework math was never recomputed for those step(s). Re-import ` +
          `without the skip (let Rule 14 run) to obtain a verified result, or ` +
          `treat this bundle as unverified.`,
        evidence: {
          math_gate_skipped: true,
          // step -1 is the bundle-level sentinel (aggregate fired without a
          // concrete per-record index); filter it from the human-facing list.
          skipped_steps: mathGateSkippedSteps.filter((s) => s >= 0),
          skipped_rules: mathGateSkippedRules,
        },
      }
    : null;

  // 4. Compute overall verdict using the same gating logic as verify
  // mazur / verify general — but over the union of all per-record +
  // cross-record checks (plus the math-gate downgrade, when it fired).
  const allChecks: VerifyCheck[] = [];
  for (const sub of perRecord) {
    allChecks.push(sub.schema, sub.reconcile);
  }
  for (const c of crossChecks) {
    allChecks.push(c);
  }
  if (mathGateCheck) {
    allChecks.push(mathGateCheck);
    // Surface the math-gate fail in the cross_record_checks list too so the
    // rendered report AND --json envelope show it (renderVerifyMultiReport and
    // the JSON consumer both iterate cross_record_checks for bundle-level
    // checks; the math-gate skip is bundle-level, not per-record).
    crossChecks.push(mathGateCheck);
  }
  const rolled = finalizeReport(allChecks, opts);

  return {
    overall: rolled.overall,
    record_count: records.length,
    per_record: perRecord,
    cross_record_checks: crossChecks,
    ...(mathGateSkipped
      ? { math_gate_skipped: true, skipped_rules: mathGateSkippedRules }
      : {}),
    ...(bundleRulesEvaluated !== undefined
      ? { rules_evaluated: bundleRulesEvaluated }
      : {}),
    ...(bundleGatedOff !== undefined ? { gated_off: bundleGatedOff } : {}),
  };
}

function renderVerifyMultiReport(report: VerifyMultiReport): string {
  const useColor = shouldUseColor(process.stderr);
  const lines: string[] = [];
  const header =
    report.overall === "pass"
      ? color(`verify multi passed (${report.record_count} record(s))`, `${BOLD}${GREEN}`, useColor)
      : report.overall === "warn"
        ? color(`verify multi passed with warnings (${report.record_count} record(s))`, `${BOLD}${YELLOW}`, useColor)
        : color(`verify multi failed (${report.record_count} record(s))`, `${BOLD}${RED}`, useColor);
  lines.push(header);
  lines.push("");

  const tagOf = (s: VerifyCheckStatus): string =>
    s === "pass"
      ? color("PASS", GREEN, useColor)
      : s === "warn"
        ? color("WARN", YELLOW, useColor)
        : s === "skip"
          ? color("SKIP", YELLOW, useColor)
          : color("FAIL", RED, useColor);

  for (const sub of report.per_record) {
    const idTag = sub.fixture_id ? ` (${sub.fixture_id})` : "";
    lines.push(`record ${sub.step_index}${idTag}:`);
    for (const check of [sub.schema, sub.reconcile]) {
      lines.push(`  [${tagOf(check.status)}] ${check.name}${check.message ? `: ${check.message}` : ""}`);
      if (check.status === "fail" && check.evidence !== undefined) {
        const evidence = JSON.stringify(check.evidence, null, 2)
          .split("\n")
          .map((l) => `    ${l}`)
          .join("\n");
        lines.push(evidence);
      }
    }
  }
  lines.push("");
  lines.push("cross-record:");
  for (const check of report.cross_record_checks) {
    lines.push(`  [${tagOf(check.status)}] ${check.name}${check.message ? `: ${check.message}` : ""}`);
    if (check.status === "fail" && check.evidence !== undefined) {
      const evidence = JSON.stringify(check.evidence, null, 2)
        .split("\n")
        .map((l) => `    ${l}`)
        .join("\n");
      lines.push(evidence);
    }
  }
  // PH-ENG-02: bundle rule-coverage transparency (--verbose only, same as the
  // single-receipt verify path). Lets the reader see which substantive rules
  // ran across the bundle vs were gated off because their feature is absent.
  const coverageLine = formatCoverageLine(report.rules_evaluated, report.gated_off);
  if (verboseMode && coverageLine !== undefined) {
    lines.push("");
    lines.push(`  ${coverageLine}`);
  }
  lines.push("");
  return lines.join("\n");
}

// =============================================================================
// validate (FT-C-003)
// =============================================================================

function runValidate(file: string): void {
  verboseLog(`processing ${file}`);

  let receipt: unknown;
  try {
    receipt = readReceipt(file);
  } catch (err) {
    exitOnReadError(err, file);
  }

  if (verboseMode) {
    const desc = describeReceipt(receipt);
    if (desc.schemaVersion) verboseLog(`schema_version: ${desc.schemaVersion}`);
    if (desc.fixtureId) verboseLog(`fixture_id: ${desc.fixtureId}`);
    verboseLog("validating...");
  }

  const result = validateReceiptSchema(receipt);
  if (result.ok) {
    if (jsonMode) {
      process.stdout.write(`${JSON.stringify({ ok: true })}\n`);
    } else {
      const useColor = shouldUseColor(process.stdout);
      process.stdout.write(`${color("valid", GREEN, useColor)}\n`);
    }
    process.exit(0);
  }

  if (jsonMode) {
    process.stdout.write(
      `${JSON.stringify({ ok: false, errors: result.errors })}\n`,
    );
    process.exit(1);
  }
  const useColor = shouldUseColor(process.stderr);
  process.stderr.write(`${color("schema validation failed", `${BOLD}${RED}`, useColor)}\n\n`);
  for (const err of result.errors) {
    const path = err.instancePath || "(root)";
    process.stderr.write(`  ${color("error", RED, useColor)} at ${path}: ${err.message}\n`);
    if (err.params && Object.keys(err.params).length > 0) {
      process.stderr.write(`    params: ${JSON.stringify(err.params)}\n`);
    }
  }
  process.stderr.write("\n");
  process.exit(1);
}

// =============================================================================
// reconcile receipt (existing v0.1 surface, refactored)
// =============================================================================

function runReconcileReceipt(file: string): void {
  verboseLog(`processing ${file}`);

  let receipt: unknown;
  try {
    receipt = readReceipt(file);
  } catch (err) {
    exitOnReadError(err, file);
  }

  if (verboseMode) {
    const desc = describeReceipt(receipt);
    if (desc.schemaVersion) verboseLog(`schema_version: ${desc.schemaVersion}`);
    if (desc.fixtureId) verboseLog(`fixture_id: ${desc.fixtureId}`);
    verboseLog("reconciling...");
  }

  // v0.1 contract preserved: pass the parsed receipt straight to the
  // reconciler. Structural failures are surfaced as Rule 0 in the
  // reconciler's failure stream, so bad-* fixtures keep working unchanged.
  // (Schema-only validation lives in `bp validate`; `bp verify mazur`
  // composes schema + reconcile + engine-reproduce + byte-equal.)
  const result = reconcileReceipt(receipt);

  // G-006: a receipt can self-declare that the engine-recompute differential
  // (Rule 14 — the ONLY independent math gate on observer-mode imports) was
  // skipped, via fixture_status.verification_state ===
  // "engine_recompute_skipped_with_basis". reconcileReceipt honors the skip
  // (by design) but flags math_gate_skipped:true + skipped_rules:[14]. The
  // per-receipt rules can still hold (result.ok === true), but the foreign math
  // was NEVER recomputed — for a verifier with an inverted threat model that is
  // NOT a clean PASS. So a skipped math gate is NON-PASS by DEFAULT here:
  //   - the --json envelope carries math_gate_skipped + skipped_rules and
  //     ok:false (the skip is not a verified pass),
  //   - the exit code is 1 (not 0).
  // No shipped golden uses this verification_state, so nothing breaks.
  const mathGateSkipped = result.math_gate_skipped === true;
  const skippedRules = result.skipped_rules ?? (mathGateSkipped ? [14] : undefined);

  if (result.ok && !mathGateSkipped) {
    if (jsonMode) {
      process.stdout.write(`${JSON.stringify({ ok: true })}\n`);
    } else if (verboseMode) {
      // PH-ENG-02: in --verbose human mode, surface which of the 26 documented
      // rules actually ran vs were gated off (feature absent). Goes to stderr so
      // the stdout contract is untouched (and --json's `{"ok":true}` stays
      // byte-exact — this branch is human-mode only).
      const coverageLine = formatCoverageLine(result.rules_evaluated, result.gated_off);
      if (coverageLine !== undefined) verboseLog(coverageLine);
    }
    process.exit(0);
  }

  if (result.ok && mathGateSkipped) {
    // Reconciled clean per-receipt, BUT the math gate was self-skipped — not a
    // verified PASS. Distinct, visible NON-PASS outcome (exit 1).
    if (jsonMode) {
      process.stdout.write(
        `${JSON.stringify({
          ok: false,
          math_gate_skipped: true,
          skipped_rules: skippedRules,
          failures: [],
        })}\n`,
      );
    } else {
      const useColor = shouldUseColor(process.stderr);
      process.stderr.write(
        `${color("not verified: math gate skipped", `${BOLD}${RED}`, useColor)}\n\n`,
      );
      process.stderr.write(
        `  The receipt self-declares fixture_status.verification_state=\n` +
          `  "engine_recompute_skipped_with_basis": the engine-recompute differential\n` +
          `  (Rule ${(skippedRules ?? [14]).join(", ")}), the only independent math gate on observer-mode\n` +
          `  imports, was SKIPPED on the receipt's own say-so. The per-receipt rules\n` +
          `  reconcile, but the foreign framework math was never recomputed — this is\n` +
          `  NOT a verified PASS. The receipt is trusted on its declared\n` +
          `  attestor.skip_basis alone.\n\n`,
      );
    }
    process.exit(1);
  }

  // result.ok === false from here. TypeScript cannot combine the two compound
  // `result.ok && ...` guards above into a clean narrowing, so assert it
  // explicitly — this branch is logically unreachable (both result.ok === true
  // cases process.exit above).
  if (result.ok) process.exit(1);
  if (jsonMode) {
    // Failures envelope — keep ReconciliationFailure shape as-is so
    // downstream consumers see the same field names as the reconciler.
    // G-006: also carry the skip signal when a failing receipt ALSO self-skipped
    // the math gate (additive; consumers that ignore it are unaffected).
    const envelope: {
      ok: false;
      failures: ReconciliationFailure[];
      math_gate_skipped?: boolean;
      skipped_rules?: number[];
    } = { ok: false, failures: result.failures };
    if (mathGateSkipped) {
      envelope.math_gate_skipped = true;
      envelope.skipped_rules = skippedRules;
    }
    process.stdout.write(`${JSON.stringify(envelope)}\n`);
    process.exit(1);
  }
  const useColor = shouldUseColor(process.stderr);
  process.stderr.write(`${color("reconciliation failed", `${BOLD}${RED}`, useColor)}\n\n`);
  for (const f of result.failures) {
    process.stderr.write(renderFailure(f));
  }
  process.exit(1);
}

// =============================================================================
// top-level dispatch
// =============================================================================

// Top-level --version / -v. Not affected by --json (usage path).
if (argv[0] === "--version" || argv[0] === "-v") {
  process.stdout.write(`${pkg.version}\n`);
  process.exit(0);
}

// Top-level --help / -h, or no args. Not affected by --json (usage path).
if (argv.length === 0 || argv[0] === "--help" || argv[0] === "-h") {
  process.stdout.write(usageText());
  process.exit(0);
}

// -----------------------------------------------------------------------------
// bp reconcile receipt <file>
// -----------------------------------------------------------------------------

if (argv[0] === "reconcile") {
  // Missing `receipt` subnoun — fuzzy-suggest the intended shape.
  if (argv[1] === undefined) {
    exitWithUsageError(
      "incomplete command 'reconcile'. Did you mean 'bp reconcile receipt <file>'? Run 'bp --help' for usage.",
    );
  }
  // cli-stageb-001: verb-level --help/-h. `bp reconcile --help` (no subnoun)
  // prints the receipt usage (reconcile's only subcommand) and exits 0 —
  // mirroring the import/examples/validate/validate-input verbs that already
  // honor --help at the verb level. Checked BEFORE the subnoun guard so
  // `--help` is not mistaken for an unknown subcommand.
  if (argv[1] === "--help" || argv[1] === "-h") {
    process.stdout.write(receiptUsageText());
    process.exit(0);
  }
  if (argv[1] !== "receipt") {
    exitWithUsageError(
      `unknown subcommand 'reconcile ${argv[1]}'. Did you mean 'bp reconcile receipt <file>'? Run 'bp --help' for usage.`,
    );
  }

  // Subcommand help.
  if (argv[2] === "--help" || argv[2] === "-h") {
    process.stdout.write(receiptUsageText());
    process.exit(0);
  }

  const file = argv[2];

  if (typeof file !== "string" || file.length === 0) {
    // Missing <file>: the receipt-usage text on stderr is the canonical
    // recovery path. JSON-mode users get a structured envelope instead.
    if (jsonMode) {
      exitWithUsageError(
        "missing required argument <file> for 'reconcile receipt'. Run 'bp reconcile receipt --help' for usage.",
        "MISSING_FILE_ARG",
      );
    }
    process.stderr.write(receiptUsageText());
    process.exit(2);
  }

  // Reject anything that looks like a flag (starts with `-`) except the
  // bare `-` stdin sentinel.
  if (file.startsWith("-") && file !== "-" && file !== "--") {
    exitWithUsageError(
      `refusing to treat ${JSON.stringify(file)} as a filename (starts with '-'). ` +
        `Use 'bp reconcile receipt --help' for usage.`,
      "INVALID_FILE_ARG",
    );
  }

  runReconcileReceipt(file);
}

// -----------------------------------------------------------------------------
// bp verify mazur [<file>] | bp verify general <file> | bp verify multi <file.jsonl>
// -----------------------------------------------------------------------------

if (argv[0] === "verify") {
  if (argv[1] === undefined) {
    exitWithUsageError(
      "incomplete command 'verify'. Did you mean 'bp verify mazur', 'bp verify general <file>', or 'bp verify multi <file.jsonl>'? Run 'bp --help' for usage.",
    );
  }
  // cli-stageb-001: verb-level --help/-h. `bp verify --help` (no subnoun)
  // prints the top-level usage (which documents all three verify subnouns —
  // mazur / general / multi) and exits 0. Each subnoun still honors its own
  // --help below; this closes the verb-level gap so every verb responds.
  if (argv[1] === "--help" || argv[1] === "-h") {
    process.stdout.write(usageText());
    process.exit(0);
  }

  // ---------------------------------------------------------------------------
  // bp verify mazur [<file>]
  // ---------------------------------------------------------------------------
  if (argv[1] === "mazur") {
    if (argv[2] === "--help" || argv[2] === "-h") {
      process.stdout.write(verifyUsageText());
      process.exit(0);
    }
    const candidateFile = argv[2];
    // v0.10.2: default fixture path resolves to the BUNDLED path inside the
    // installed package (works regardless of cwd). User-supplied paths are
    // honored verbatim (so `bp verify mazur ./my-receipt.jsonl` still works).
    const receiptPath =
      typeof candidateFile === "string" && candidateFile.length > 0
        ? candidateFile
        : (resolveBundledFile("fixtures/mazur.golden.jsonl") ??
            "fixtures/mazur.golden.jsonl");

    // Reject flag-shaped args except the bare `-` stdin sentinel.
    if (receiptPath.startsWith("-") && receiptPath !== "-") {
      exitWithUsageError(
        `refusing to treat ${JSON.stringify(receiptPath)} as a filename (starts with '-'). ` +
          `Use 'bp verify mazur --help' for usage.`,
        "INVALID_FILE_ARG",
        3,
      );
    }

    verboseLog(`verify subject: ${receiptPath}`);

    let report: VerifyReport;
    try {
      report = runVerifyMazur({
        receiptPath,
        warnAsFail,
        strict: strictMode,
      });
    } catch (err) {
      exitOnReadError(err, receiptPath);
    }

    if (jsonMode) {
      process.stdout.write(`${JSON.stringify({ ok: report.overall !== "fail", report })}\n`);
    } else {
      process.stderr.write(renderVerifyReport(report));
    }
    process.exit(report.overall === "fail" ? 1 : 0);
  }

  // ---------------------------------------------------------------------------
  // bp verify general <file>
  // ---------------------------------------------------------------------------
  if (argv[1] === "general") {
    if (argv[2] === "--help" || argv[2] === "-h") {
      process.stdout.write(verifyGeneralUsageText());
      process.exit(0);
    }
    const candidateFile = argv[2];
    if (typeof candidateFile !== "string" || candidateFile.length === 0) {
      if (jsonMode) {
        exitWithUsageError(
          "missing required argument <file> for 'verify general'. Run 'bp verify general --help' for usage.",
          "MISSING_FILE_ARG",
        );
      }
      process.stderr.write(verifyGeneralUsageText());
      process.exit(2);
    }
    if (candidateFile.startsWith("-") && candidateFile !== "-") {
      exitWithUsageError(
        `refusing to treat ${JSON.stringify(candidateFile)} as a filename (starts with '-'). ` +
          `Use 'bp verify general --help' for usage.`,
        "INVALID_FILE_ARG",
        3,
      );
    }

    verboseLog(`verify general subject: ${candidateFile}`);

    let report: VerifyReport;
    try {
      report = runVerifyGeneral({
        receiptPath: candidateFile,
        warnAsFail,
        strict: strictMode,
      });
    } catch (err) {
      exitOnReadError(err, candidateFile);
    }

    if (jsonMode) {
      process.stdout.write(`${JSON.stringify({ ok: report.overall !== "fail", report })}\n`);
    } else {
      process.stderr.write(renderVerifyReport(report));
    }
    process.exit(report.overall === "fail" ? 1 : 0);
  }

  // ---------------------------------------------------------------------------
  // bp verify multi <file.jsonl>
  // ---------------------------------------------------------------------------
  if (argv[1] === "multi") {
    if (argv[2] === "--help" || argv[2] === "-h") {
      process.stdout.write(verifyMultiUsageText());
      process.exit(0);
    }
    const candidateFile = argv[2];
    if (typeof candidateFile !== "string" || candidateFile.length === 0) {
      if (jsonMode) {
        exitWithUsageError(
          "missing required argument <file.jsonl> for 'verify multi'. Run 'bp verify multi --help' for usage.",
          "MISSING_FILE_ARG",
        );
      }
      process.stderr.write(verifyMultiUsageText());
      process.exit(2);
    }
    if (candidateFile.startsWith("-") && candidateFile !== "-") {
      exitWithUsageError(
        `refusing to treat ${JSON.stringify(candidateFile)} as a filename (starts with '-'). ` +
          `Use 'bp verify multi --help' for usage.`,
        "INVALID_FILE_ARG",
        3,
      );
    }

    verboseLog(`verify multi subject: ${candidateFile}`);

    let report: VerifyMultiReport;
    try {
      report = runVerifyMulti({
        receiptsPath: candidateFile,
        warnAsFail,
        strict: strictMode,
      });
    } catch (err) {
      exitOnReadError(err, candidateFile);
    }

    if (jsonMode) {
      process.stdout.write(`${JSON.stringify({ ok: report.overall !== "fail", report })}\n`);
    } else {
      process.stderr.write(renderVerifyMultiReport(report));
    }
    process.exit(report.overall === "fail" ? 1 : 0);
  }

  // Unknown verify subnoun — fuzzy-suggest the closest match.
  const verifySubnoun = argv[1];
  const verifySuggestion = suggestVerifySubnoun(verifySubnoun);
  exitWithUsageError(
    verifySuggestion
      ? `unknown subcommand 'verify ${verifySubnoun}'. Did you mean '${verifySuggestion}'? Run 'bp --help' for usage.`
      : `unknown subcommand 'verify ${verifySubnoun}'. Expected 'mazur', 'general', or 'multi'. Run 'bp --help' for usage.`,
  );
}

// -----------------------------------------------------------------------------
// bp generate mazur | bp generate xor | bp generate iris
// -----------------------------------------------------------------------------

if (argv[0] === "generate") {
  if (argv[1] === undefined) {
    exitWithUsageError(
      "incomplete command 'generate'. Did you mean 'bp generate mazur', 'bp generate xor', 'bp generate iris', or 'bp generate from-config <file>'? Run 'bp --help' for usage.",
    );
  }
  // cli-stageb-001: verb-level --help/-h. `bp generate --help` (no subnoun)
  // prints the top-level usage (which documents all generate subnouns —
  // mazur / xor / iris / from-config) and exits 0. Subnouns still honor
  // their own --help below.
  if (argv[1] === "--help" || argv[1] === "-h") {
    process.stdout.write(usageText());
    process.exit(0);
  }
  if (argv[1] === "mazur") {
    if (argv[2] === "--help" || argv[2] === "-h") {
      process.stdout.write(generateUsageText());
      process.exit(0);
    }
    runGenerateMazur();
  }
  if (argv[1] === "xor") {
    if (argv[2] === "--help" || argv[2] === "-h") {
      process.stdout.write(generateXorUsageText());
      process.exit(0);
    }
    runGenerateXor();
  }
  if (argv[1] === "iris") {
    if (argv[2] === "--help" || argv[2] === "-h") {
      process.stdout.write(generateIrisUsageText());
      process.exit(0);
    }
    runGenerateIris();
  }
  if (argv[1] === "from-config") {
    if (argv[2] === "--help" || argv[2] === "-h") {
      process.stdout.write(generateFromConfigUsageText());
      process.exit(0);
    }
    const candidateFile = argv[2];
    if (typeof candidateFile !== "string" || candidateFile.length === 0) {
      if (jsonMode) {
        exitWithUsageError(
          "missing required argument <file> for 'generate from-config'. Run 'bp generate from-config --help' for usage.",
          "MISSING_FILE_ARG",
        );
      }
      process.stderr.write(generateFromConfigUsageText());
      process.exit(2);
    }
    if (candidateFile.startsWith("-") && candidateFile !== "-") {
      exitWithUsageError(
        `refusing to treat ${JSON.stringify(candidateFile)} as a filename (starts with '-'). ` +
          `Use 'bp generate from-config --help' for usage.`,
        "INVALID_FILE_ARG",
        3,
      );
    }
    runGenerateFromConfig(candidateFile);
  }

  // Unknown generate subnoun — fuzzy-suggest the closest match.
  const generateSubnoun = argv[1];
  const generateSuggestion = suggestGenerateSubnoun(generateSubnoun);
  exitWithUsageError(
    generateSuggestion
      ? `unknown subcommand 'generate ${generateSubnoun}'. Did you mean '${generateSuggestion}'? Run 'bp --help' for usage.`
      : `unknown subcommand 'generate ${generateSubnoun}'. Expected 'mazur', 'xor', 'iris', or 'from-config'. Run 'bp --help' for usage.`,
  );
}

// -----------------------------------------------------------------------------
// bp validate <file>
// -----------------------------------------------------------------------------

if (argv[0] === "validate") {
  // Subcommand help.
  if (argv[1] === "--help" || argv[1] === "-h") {
    process.stdout.write(validateUsageText());
    process.exit(0);
  }

  const file = argv[1];
  if (typeof file !== "string" || file.length === 0) {
    if (jsonMode) {
      exitWithUsageError(
        "missing required argument <file> for 'validate'. Run 'bp validate --help' for usage.",
        "MISSING_FILE_ARG",
      );
    }
    process.stderr.write(validateUsageText());
    process.exit(2);
  }
  if (file.startsWith("-") && file !== "-" && file !== "--") {
    exitWithUsageError(
      `refusing to treat ${JSON.stringify(file)} as a filename (starts with '-'). ` +
        `Use 'bp validate --help' for usage.`,
      "INVALID_FILE_ARG",
      3,
    );
  }
  runValidate(file);
}

// -----------------------------------------------------------------------------
// bp scaffold topology --topology mazur|xor|iris [--out <file>] (v0.4)
// -----------------------------------------------------------------------------

if (argv[0] === "scaffold") {
  if (argv[1] === undefined) {
    exitWithUsageError(
      "incomplete command 'scaffold'. Did you mean 'bp scaffold topology --topology mazur|xor|iris'? Run 'bp --help' for usage.",
    );
  }
  // cli-stageb-001: verb-level --help/-h. `bp scaffold --help` (no subnoun)
  // prints the topology scaffold usage (scaffold's only subcommand) and
  // exits 0. The `topology` subnoun still honors its own --help below.
  if (argv[1] === "--help" || argv[1] === "-h") {
    process.stdout.write(scaffoldTopologyUsageText());
    process.exit(0);
  }
  if (argv[1] === "topology") {
    if (argv[2] === "--help" || argv[2] === "-h") {
      process.stdout.write(scaffoldTopologyUsageText());
      process.exit(0);
    }
    runScaffoldTopology();
  }

  // Unknown scaffold subnoun — only `topology` is permitted in v0.4 (see
  // design memo §7 — scaffolding receipt bytes is explicitly excluded).
  const scaffoldSubnoun = argv[1];
  const scaffoldSuggestion = suggestScaffoldSubnoun(scaffoldSubnoun);
  exitWithUsageError(
    scaffoldSuggestion
      ? `unknown subcommand 'scaffold ${scaffoldSubnoun}'. Did you mean '${scaffoldSuggestion}'? Run 'bp --help' for usage.`
      : `unknown subcommand 'scaffold ${scaffoldSubnoun}'. Expected 'topology'. Run 'bp --help' for usage.`,
  );
}

// -----------------------------------------------------------------------------
// bp validate-input <file> (v0.4)
// -----------------------------------------------------------------------------

if (argv[0] === "validate-input") {
  if (argv[1] === "--help" || argv[1] === "-h") {
    process.stdout.write(validateInputUsageText());
    process.exit(0);
  }

  const file = argv[1];
  if (typeof file !== "string" || file.length === 0) {
    if (jsonMode) {
      exitWithUsageError(
        "missing required argument <file> for 'validate-input'. Run 'bp validate-input --help' for usage.",
        "MISSING_FILE_ARG",
      );
    }
    process.stderr.write(validateInputUsageText());
    process.exit(2);
  }
  if (file.startsWith("-") && file !== "-" && file !== "--") {
    exitWithUsageError(
      `refusing to treat ${JSON.stringify(file)} as a filename (starts with '-'). ` +
        `Use 'bp validate-input --help' for usage.`,
      "INVALID_FILE_ARG",
      3,
    );
  }
  runValidateInput(file);
}

// -----------------------------------------------------------------------------
// bp import <framework> <file> (v0.6 external trace ingestion)
// -----------------------------------------------------------------------------
//
// Per-framework subcommands (Agent 3 finding, SARIF Multitool / HF Optimum
// precedent), not auto-detection. v0.6.0 ships pytorch only; jax / tensorflow
// follow as patch releases with the same shape.
//
// `bp import pytorch <sidecar.jsonl> [--out <file>]` produces an observer-mode
// v0.4.0 receipt that carries the foreign framework's claimed math as
// canonical fields + attestor + source_framework blocks. The differential
// engine check runs at import time AND again on `bp verify general` of the
// produced receipt (Reproducible Builds discipline — producer's claim is
// not the verifier's truth).

if (argv[0] === "import") {
  const framework = argv[1];
  if (framework === undefined || framework === "--help" || framework === "-h") {
    process.stdout.write(importUsageText());
    process.exit(framework === undefined ? 2 : 0);
  }

  if (framework === "pytorch") {
    // v0.8 multi-step subnoun. Same per-framework subcommand discipline
    // as single-step; the `multi` subnoun selects the JSONL-stream path.
    if (argv[2] === "multi") {
      const file = argv[3];
      if (typeof file !== "string" || file.length === 0) {
        if (jsonMode) {
          exitWithUsageError(
            "missing required argument <sidecar.jsonl> for 'import pytorch multi'. Run 'bp import pytorch multi --help' for usage.",
            "MISSING_FILE_ARG",
          );
        }
        process.stderr.write(importStreamUsageText("pytorch"));
        process.exit(2);
      }
      if (file === "--help" || file === "-h") {
        process.stdout.write(importStreamUsageText("pytorch"));
        process.exit(0);
      }
      if (file.startsWith("-") && file !== "-" && file !== "--") {
        exitWithUsageError(
          `refusing to treat ${JSON.stringify(file)} as a filename (starts with '-'). ` +
            `Use 'bp import pytorch multi --help' for usage.`,
          "INVALID_FILE_ARG",
          3,
        );
      }
      runImportPytorchStream(file);
    } else {
      // Single-step path. Guarded as the `else` of the `multi` check so the
      // (process.exit()-terminal) stream runner above cannot fall through
      // into this branch — G-049 hardening (no module-scope `return`).
      const file = argv[2];
      if (typeof file !== "string" || file.length === 0) {
        if (jsonMode) {
          exitWithUsageError(
            "missing required argument <sidecar-file> for 'import pytorch'. Run 'bp import pytorch --help' for usage.",
            "MISSING_FILE_ARG",
          );
        }
        process.stderr.write(importPytorchUsageText());
        process.exit(2);
      }
      if (file === "--help" || file === "-h") {
        process.stdout.write(importPytorchUsageText());
        process.exit(0);
      }
      if (file.startsWith("-") && file !== "-" && file !== "--") {
        exitWithUsageError(
          `refusing to treat ${JSON.stringify(file)} as a filename (starts with '-'). ` +
            `Use 'bp import pytorch --help' for usage.`,
          "INVALID_FILE_ARG",
          3,
        );
      }
      runImportPytorch(file);
    }
  }

  // v0.6.1: bp import jax — thin wrapper over the same observer-mode
  // pipeline as bp import pytorch. Same trust model, same Rule 14, same
  // observer-mode v0.4.0 receipt; only the source_framework name +
  // extractor identity differ.
  else if (framework === "jax") {
    if (argv[2] === "multi") {
      const file = argv[3];
      if (typeof file !== "string" || file.length === 0) {
        if (jsonMode) {
          exitWithUsageError(
            "missing required argument <sidecar.jsonl> for 'import jax multi'. Run 'bp import jax multi --help' for usage.",
            "MISSING_FILE_ARG",
          );
        }
        process.stderr.write(importStreamUsageText("jax"));
        process.exit(2);
      }
      if (file === "--help" || file === "-h") {
        process.stdout.write(importStreamUsageText("jax"));
        process.exit(0);
      }
      if (file.startsWith("-") && file !== "-" && file !== "--") {
        exitWithUsageError(
          `refusing to treat ${JSON.stringify(file)} as a filename (starts with '-'). ` +
            `Use 'bp import jax multi --help' for usage.`,
          "INVALID_FILE_ARG",
          3,
        );
      }
      runImportJaxStream(file);
    } else {
      // Single-step path — guarded as the `else` of the `multi` check
      // (G-049 hardening; see the pytorch branch for rationale).
      const file = argv[2];
      if (typeof file !== "string" || file.length === 0) {
        if (jsonMode) {
          exitWithUsageError(
            "missing required argument <sidecar-file> for 'import jax'. Run 'bp import jax --help' for usage.",
            "MISSING_FILE_ARG",
          );
        }
        process.stderr.write(importJaxUsageText());
        process.exit(2);
      }
      if (file === "--help" || file === "-h") {
        process.stdout.write(importJaxUsageText());
        process.exit(0);
      }
      if (file.startsWith("-") && file !== "-" && file !== "--") {
        exitWithUsageError(
          `refusing to treat ${JSON.stringify(file)} as a filename (starts with '-'). ` +
            `Use 'bp import jax --help' for usage.`,
          "INVALID_FILE_ARG",
          3,
        );
      }
      runImportJax(file);
    }
  }

  // v0.7.0: bp import tensorflow — third adapter on the v0.6 framework-
  // trace pattern. Same dispatch shape as pytorch and jax above; only the
  // source_framework name + extractor identity + library export differ.
  else if (framework === "tensorflow") {
    if (argv[2] === "multi") {
      const file = argv[3];
      if (typeof file !== "string" || file.length === 0) {
        if (jsonMode) {
          exitWithUsageError(
            "missing required argument <sidecar.jsonl> for 'import tensorflow multi'. Run 'bp import tensorflow multi --help' for usage.",
            "MISSING_FILE_ARG",
          );
        }
        process.stderr.write(importStreamUsageText("tensorflow"));
        process.exit(2);
      }
      if (file === "--help" || file === "-h") {
        process.stdout.write(importStreamUsageText("tensorflow"));
        process.exit(0);
      }
      if (file.startsWith("-") && file !== "-" && file !== "--") {
        exitWithUsageError(
          `refusing to treat ${JSON.stringify(file)} as a filename (starts with '-'). ` +
            `Use 'bp import tensorflow multi --help' for usage.`,
          "INVALID_FILE_ARG",
          3,
        );
      }
      runImportTensorflowStream(file);
    } else {
      // Single-step path — guarded as the `else` of the `multi` check
      // (G-049 hardening; see the pytorch branch for rationale).
      const file = argv[2];
      if (typeof file !== "string" || file.length === 0) {
        if (jsonMode) {
          exitWithUsageError(
            "missing required argument <sidecar-file> for 'import tensorflow'. Run 'bp import tensorflow --help' for usage.",
            "MISSING_FILE_ARG",
          );
        }
        process.stderr.write(importTensorflowUsageText());
        process.exit(2);
      }
      if (file === "--help" || file === "-h") {
        process.stdout.write(importTensorflowUsageText());
        process.exit(0);
      }
      if (file.startsWith("-") && file !== "-" && file !== "--") {
        exitWithUsageError(
          `refusing to treat ${JSON.stringify(file)} as a filename (starts with '-'). ` +
            `Use 'bp import tensorflow --help' for usage.`,
          "INVALID_FILE_ARG",
          3,
        );
      }
      runImportTensorflow(file);
    }
  }

  // Unknown framework. Reached only when none of the framework branches
  // above matched — the else-if chain + else guarantees a matched branch
  // (whose terminal runImport*/runImport*Stream call process.exit()s)
  // cannot fall through into this error. See G-049: at module scope `return`
  // is not available, so mutual exclusion is enforced structurally via
  // else-if rather than an early return after each terminal runner.
  else {
    const knownFrameworks = ["pytorch", "jax", "tensorflow"];
    exitWithUsageError(
      `unknown framework '${framework}' for 'bp import'. Known: ${knownFrameworks.join(", ")}. ` +
        `bp does NOT auto-detect framework from file contents — name it explicitly. ` +
        `Run 'bp import --help' for the current import surface.`,
      "UNKNOWN_FRAMEWORK",
      2,
    );
  }
}

// -----------------------------------------------------------------------------
// bp examples pytorch [--print] (v0.10)
//
// v0.10 ships a single auditable Python helper file at
// scripts/extract/pytorch.py. `bp examples pytorch` prints the absolute path
// of the bundled helper; `bp examples pytorch --print` cats it to stdout
// (so the user can pipe it into a local file: `bp examples pytorch --print
// > pytorch_trace_helper.py`).
//
// The verb deliberately does NOT execute Python, does NOT vendor the helper
// into a pip distribution, and does NOT grant the helper any verification
// authority. The helper is observer-only; Rule 14 (engine-recompute
// differential) remains the authority on every helper-emitted sidecar.
// See docs/live-helpers.md for the trust-boundary statement.
// -----------------------------------------------------------------------------

if (argv[0] === "examples") {
  if (argv[1] === "--help" || argv[1] === "-h" || argv[1] === undefined) {
    process.stdout.write(examplesUsageText());
    process.exit(argv[1] === undefined ? 2 : 0);
  }
  if (argv[1] === "pytorch") {
    if (argv[2] === "--help" || argv[2] === "-h") {
      process.stdout.write(examplesPytorchUsageText());
      process.exit(0);
    }
    runExamplesPytorch(argv[2]);
  }
  if (argv[1] === "jax") {
    if (argv[2] === "--help" || argv[2] === "-h") {
      process.stdout.write(examplesJaxUsageText());
      process.exit(0);
    }
    runExamplesJax(argv[2]);
  }
  const examplesSubnoun = argv[1];
  exitWithUsageError(
    `unknown subcommand 'examples ${examplesSubnoun}'. Ships 'examples pytorch' and 'examples jax'. ` +
      `Run 'bp examples --help' for usage.`,
  );
}

// -----------------------------------------------------------------------------
// unknown command — fuzzy-suggest before dumping usage.
// -----------------------------------------------------------------------------

// argv.length === 0 was already handled above, so argv[0] is defined here.
const unknown = argv[0] ?? "";
const suggestion = suggestSubcommand(unknown);
if (suggestion) {
  exitWithUsageError(
    `unknown command '${unknown}'. Did you mean '${suggestion}'? Run 'bp --help' for usage.`,
  );
}
if (jsonMode) {
  exitWithUsageError(`unknown command '${unknown}'. Run 'bp --help' for usage.`);
}
process.stderr.write(`bp: unknown command '${unknown}'. Run 'bp --help' for usage.\n\n`);
process.stderr.write(usageText());
process.exit(2);
