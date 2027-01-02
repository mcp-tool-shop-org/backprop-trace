import { test } from "node:test"
import assert from "node:assert/strict"
import { createHash } from "node:crypto"
import { readFileSync } from "node:fs"
import { resolve } from "node:path"
import { runGeneralStep } from "../src/general-engine.js"
import { XOR_INPUT } from "../src/mazur.js"
import { emitGeneralReceipt } from "../src/emit.js"
import {
  reconcileReceipt,
  reconcileMultiStep,
  MAX_MULTI_STEP_RECEIPTS,
} from "../src/reconcile.js"
import { parseReceipt, parseReceiptJsonl, MAX_RECEIPT_TEXT_BYTES } from "../src/parse.js"
import { checkReceiptLimits } from "../src/receipt-limits.js"

const TEST_ATTESTOR = {
  computed_by: { kind: "engine" as const, identity: "backprop-trace@unit-test" },
  verified_by: { kind: "engine" as const, identity: "backprop-trace@unit-test" },
  differential_tolerance: { atol: 1e-12, rtol: 1e-12 },
}

function makeSignedReceipt() {
  const base = JSON.parse(emitGeneralReceipt(runGeneralStep(XOR_INPUT)))
  const baseWithAttestor = {
    ...base,
    attestor: { ...TEST_ATTESTOR },
  }
  const canonical = emitGeneralReceipt(baseWithAttestor)
  const digest = "sha256:" + createHash("sha256").update(canonical).digest("hex")
  return {
    ...baseWithAttestor,
    attestor: {
      ...baseWithAttestor.attestor,
      signed_subject_digest: digest,
    },
  }
}

function makeTwoStepBundle() {
  const step0 = runGeneralStep({ ...XOR_INPUT, step_index: 0, trace_id: "g15-trace" })
  const step1 = runGeneralStep({
    ...XOR_INPUT,
    step_index: 1,
    trace_id: "g15-trace",
    parameters_before: step0.parameters_after,
  })
  const r0Base = { ...JSON.parse(emitGeneralReceipt(step0)), attestor: { ...TEST_ATTESTOR } }
  const r1Base = { ...JSON.parse(emitGeneralReceipt(step1)), attestor: { ...TEST_ATTESTOR } }
  const b0 = emitGeneralReceipt(r0Base)
  const b1 = emitGeneralReceipt(r1Base)
  const bundleDigest =
    "sha256:" + createHash("sha256").update(b0).update(b1).digest("hex")
  return [
    { ...r0Base, attestor: { ...r0Base.attestor, bundle_root_digest: bundleDigest } },
    { ...r1Base, attestor: { ...r1Base.attestor, bundle_root_digest: bundleDigest } },
  ]
}

test("Rule 16 passes on unmodified signed receipt and rejects injected unemitted fields", () => {
  const signed = makeSignedReceipt()
  assert.equal(reconcileReceipt(signed).ok, true)

  const tamperedMeta = {
    ...signed,
    metadata: { ...signed.metadata, injected_note: "unhashed" },
  }
  const resMeta = reconcileReceipt(tamperedMeta)
  assert.equal(resMeta.ok, false)
  if (!resMeta.ok) {
    assert.ok(resMeta.failures.some((f) => f.rule === 16 && /injected_note/.test(f.message ?? "")))
  }

  const tamperedStatus = {
    ...signed,
    fixture_status: { ...signed.fixture_status, promote_to: "spoofed" },
  }
  const resStatus = reconcileReceipt(tamperedStatus)
  assert.equal(resStatus.ok, false)
  if (!resStatus.ok) {
    assert.ok(resStatus.failures.some((f) => f.rule === 16 && /promote_to/.test(f.message ?? "")))
  }
})

test("Rule 17 passes on unmodified bound bundle and rejects injected unemitted fields", () => {
  const bundle = makeTwoStepBundle()
  assert.equal(reconcileMultiStep(bundle).ok, true)

  const tampered = [
    bundle[0],
    {
      ...bundle[1],
      metadata: { ...bundle[1].metadata, rogue_key: "tampered" },
    },
  ]
  const res = reconcileMultiStep(tampered)
  assert.equal(res.ok, false)
  if (!res.ok) {
    assert.ok(res.failures.some((f) => f.rule === 17 && /rogue_key/.test(f.message ?? "")))
  }
})

test("reconcileMultiStep reuses precomputedPerRecord and enforces maxReceipts cap", () => {
  const bundle = makeTwoStepBundle()
  const precomputed = bundle.map((r) => reconcileReceipt(r))
  const direct = reconcileMultiStep(bundle)
  const reused = reconcileMultiStep(bundle, { precomputedPerRecord: precomputed })
  assert.deepEqual(reused, direct)

  const capped = reconcileMultiStep(bundle, { maxReceipts: 1 })
  assert.equal(capped.ok, false)
  if (!capped.ok) {
    assert.equal(capped.failures[0]!.rule, 0)
    assert.match(capped.failures[0]!.message!, /exceeds multi-step verifier limit/)
  }
  assert.equal(MAX_MULTI_STEP_RECEIPTS, 10_000)
})

test("parseReceipt, parseReceiptJsonl, and checkReceiptLimits enforce byte and collection caps", () => {
  assert.equal(MAX_RECEIPT_TEXT_BYTES, 16 * 1024 * 1024)
  const huge = "x".repeat(512)
  const p1 = parseReceipt(huge, { maxBytes: 128 })
  assert.equal(p1.ok, false)
  if (!p1.ok) assert.match(p1.error.message, /exceeds maximum allowed size/)

  const p2 = parseReceiptJsonl(huge, { maxBytes: 128 })
  assert.equal(p2.ok, false)
  if (!p2.ok) assert.match(p2.error.message, /exceeds maximum allowed size/)

  const bigMeta: Record<string, string> = {}
  for (let i = 0; i < 4097; i += 1) bigMeta[`k${i}`] = "v"
  const limMeta = checkReceiptLimits({ metadata: bigMeta })
  assert.ok(limMeta !== undefined)
  assert.equal(limMeta!.instancePath, "/metadata")
  assert.equal(limMeta!.keyword, "maxProperties")

  const limUpdates = checkReceiptLimits({ updates: new Array(4097).fill({}) })
  assert.ok(limUpdates !== undefined)
  assert.equal(limUpdates!.instancePath, "/updates")
  assert.equal(limUpdates!.keyword, "maxItems")
})

test("global.css enforces 24px minimum target size on hero links", () => {
  const css = readFileSync(resolve(process.cwd(), "site/src/styles/global.css"), "utf-8")
  assert.match(css, /\.hero a/)
  assert.match(css, /min-height:\s*24px/)
})

test("Rule 17 accepts in-memory multi-step receipts with float64, post_update_forward.units, and forensic helper, while rejecting unemitted tamper", () => {
  const step0 = runGeneralStep({ ...XOR_INPUT, step_index: 0, trace_id: "g15-inmem" })
  const step1 = runGeneralStep({
    ...XOR_INPUT,
    step_index: 1,
    trace_id: "g15-inmem",
    parameters_before: step0.parameters_after,
  })
  const makeInMem = (s: ReturnType<typeof runGeneralStep>) => ({
    ...s,
    fixture_status: {
      authoring_state: "external_imported",
      verification_state: "engine_recompute_matched_within_tolerance",
      canonical: true,
    },
    source_framework: { name: "pytorch", version: "2.4.0" },
    attestor: { ...TEST_ATTESTOR },
    helper: { name: "backprop-trace-pytorch-helper", version: "1.0.1" },
  })
  const r0 = makeInMem(step0)
  const r1 = makeInMem(step1)
  const b0 = emitGeneralReceipt(r0 as unknown as Parameters<typeof emitGeneralReceipt>[0])
  const b1 = emitGeneralReceipt(r1 as unknown as Parameters<typeof emitGeneralReceipt>[0])
  const digest = "sha256:" + createHash("sha256").update(b0).update(b1).digest("hex")
  const bundle = [
    { ...r0, attestor: { ...r0.attestor, bundle_root_digest: digest } },
    { ...r1, attestor: { ...r1.attestor, bundle_root_digest: digest } },
  ]
  const okRes = reconcileMultiStep(bundle)
  assert.equal(okRes.ok, true, `expected in-memory observer bundle to pass; got ${okRes.ok ? "" : JSON.stringify(okRes.failures)}`)

  const tampered = [
    bundle[0]!,
    { ...bundle[1]!, metadata: { ...bundle[1]!.metadata, unhashed_key: "spoof" } },
  ]
  const failRes = reconcileMultiStep(tampered)
  assert.equal(failRes.ok, false)
  if (!failRes.ok) {
    assert.ok(failRes.failures.some((f) => f.rule === 17 && /unhashed_key/.test(f.message ?? "")))
  }
})
