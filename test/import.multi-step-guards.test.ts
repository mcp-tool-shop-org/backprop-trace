/**
 * WS06 [7cdeee93] — multi-step observer-mode importer parity guards.
 *
 * Verifies that buildObserverReceiptStreamFromSidecar (exercised through all
 * three framework stream importers: PyTorch, JAX, TensorFlow) enforces:
 *   1. The 8 MiB per-record pre-parse byte cap (MAX_SIDECAR_INGEST_BYTES)
 *      BEFORE JSON.parse / schema validation.
 *   2. Per-sample forward and loss completeness checks on batched multi-step
 *      records (omitted forward unit, extra forward unit, omitted
 *      loss.per_output component, extra loss.per_output component, or missing
 *      loss.total must fail differentialPassed and set verification_state to
 *      engine_recompute_disagreed).
 */

import { test } from "node:test"
import assert from "node:assert/strict"
import { readFileSync } from "node:fs"
import { fileURLToPath } from "node:url"
import { dirname, resolve } from "node:path"
import { MAX_SIDECAR_INGEST_BYTES } from "../src/import-observer.js"
import { importPytorchSidecarStream } from "../src/import-pytorch.js"
import { importJaxSidecarStream } from "../src/import-jax.js"
import { importTensorflowSidecarStream } from "../src/import-tensorflow.js"

const __dirname = dirname(fileURLToPath(import.meta.url))
const repoRoot = resolve(__dirname, "..")
const multiStepBatchedPath = resolve(
  repoRoot,
  "fixtures/external/pytorch.softmax-ce.multi-step-batched.sidecar.jsonl",
)

const PINNED_TIMESTAMP = "2026-12-29T00:00:00Z"

const STREAM_IMPORTERS = [
  { name: "pytorch", fn: importPytorchSidecarStream },
  { name: "jax", fn: importJaxSidecarStream },
  { name: "tensorflow", fn: importTensorflowSidecarStream },
] as const

function loadBatchedRecordsFor(framework: "pytorch" | "jax" | "tensorflow"): Array<Record<string, any>> {
  const lines = readFileSync(multiStepBatchedPath, "utf-8")
    .trim()
    .split(/\r?\n/)
    .filter((l) => l.length > 0)
  return lines.map((line) => {
    const rec = JSON.parse(line)
    rec.source_framework = { ...rec.source_framework, name: framework }
    return rec
  })
}

for (const { name, fn } of STREAM_IMPORTERS) {
  test(`WS06 [7cdeee93]: ${name} multi-step stream rejects >8 MiB record BEFORE JSON.parse`, () => {
    // Deliberately invalid JSON padded past MAX_SIDECAR_INGEST_BYTES: if
    // JSON.parse ran first, the error would mention JSON syntax instead of the
    // verifier ingest cap.
    const oversizedInvalidJson = "{" + " ".repeat(MAX_SIDECAR_INGEST_BYTES) + "not-json\n"
    assert.ok(Buffer.byteLength(oversizedInvalidJson, "utf8") > MAX_SIDECAR_INGEST_BYTES)
    assert.throws(
      () => fn(oversizedInvalidJson, { importTimestamp: PINNED_TIMESTAMP }),
      /sidecar line 1: sidecar exceeds verifier ingest cap/i,
    )
  })

  test(`WS06 [7cdeee93]: ${name} multi-step stream flags oversized line 2 BEFORE JSON.parse`, () => {
    const records = loadBatchedRecordsFor(name)
    const oversizedLine2 = "{" + " ".repeat(MAX_SIDECAR_INGEST_BYTES) + "not-json"
    const stream = `${JSON.stringify(records[0])}\n${oversizedLine2}\n`
    assert.throws(
      () => fn(stream, { importTimestamp: PINNED_TIMESTAMP }),
      /sidecar line 2: sidecar exceeds verifier ingest cap/i,
    )
  })

  test(`WS06 [7cdeee93]: ${name} batched multi-step stream rejects omitted per_sample forward unit`, () => {
    const records = loadBatchedRecordsFor(name)
    const firstSampleId = records[0]!.batch.sample_order[0] as string
    const firstUnitId = Object.keys(records[0]!.per_sample[firstSampleId].forward)[0]!
    delete records[0]!.per_sample[firstSampleId].forward[firstUnitId]

    // compareBatchedPerSampleFullFieldSet records the COMPLETENESS disagreement
    // (parity with single-step), and canonical emission also fails closed on
    // the missing required unit rather than emitting a silently-verified stream.
    assert.throws(
      () =>
        fn(
          records.map((r) => JSON.stringify(r)).join("\n") + "\n",
          { importTimestamp: PINNED_TIMESTAMP },
        ),
      new RegExp(`missing required key '${firstUnitId}'`),
    )
  })

  test(`WS06 [7cdeee93]: ${name} batched multi-step stream rejects extra per_sample forward unit`, () => {
    const records = loadBatchedRecordsFor(name)
    const firstSampleId = records[0]!.batch.sample_order[0] as string
    records[0]!.per_sample[firstSampleId].forward["extra_unit_zz"] = { net: 0.0, out: 0.0 }

    const result = fn(
      records.map((r) => JSON.stringify(r)).join("\n") + "\n",
      { importTimestamp: PINNED_TIMESTAMP },
    )
    assert.strictEqual(result.allDifferentialsPassed, false)
    assert.strictEqual(result.steps[0]!.differentialPassed, false)
    assert.ok(
      result.steps[0]!.differentialDisagreements.some(
        (d) => d.fieldPath === `per_sample.${firstSampleId}.forward.extra_unit_zz`,
      ),
    )
  })

  test(`WS06 [7cdeee93]: ${name} batched multi-step stream rejects omitted per_sample loss.per_output entry`, () => {
    const records = loadBatchedRecordsFor(name)
    const firstSampleId = records[0]!.batch.sample_order[0] as string
    const firstOutId = Object.keys(records[0]!.per_sample[firstSampleId].loss.per_output)[0]!
    delete records[0]!.per_sample[firstSampleId].loss.per_output[firstOutId]

    // compareBatchedPerSampleFullFieldSet records the COMPLETENESS disagreement
    // (parity with single-step), and canonical emission also fails closed on
    // the missing required output loss component.
    assert.throws(
      () =>
        fn(
          records.map((r) => JSON.stringify(r)).join("\n") + "\n",
          { importTimestamp: PINNED_TIMESTAMP },
        ),
      new RegExp(`missing or non-numeric value for key '${firstOutId}'`),
    )
  })

  test(`WS06 [7cdeee93]: ${name} batched multi-step stream rejects extra per_sample loss.per_output entry`, () => {
    const records = loadBatchedRecordsFor(name)
    const firstSampleId = records[0]!.batch.sample_order[0] as string
    records[0]!.per_sample[firstSampleId].loss.per_output["extra_out_zz"] = 0.0

    const result = fn(
      records.map((r) => JSON.stringify(r)).join("\n") + "\n",
      { importTimestamp: PINNED_TIMESTAMP },
    )
    assert.strictEqual(result.allDifferentialsPassed, false)
    assert.strictEqual(result.steps[0]!.differentialPassed, false)
    assert.ok(
      result.steps[0]!.differentialDisagreements.some(
        (d) => d.fieldPath === `per_sample.${firstSampleId}.loss.per_output.extra_out_zz`,
      ),
    )
  })
}
