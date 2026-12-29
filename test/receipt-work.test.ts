import { test } from "node:test"
import assert from "node:assert/strict"
import { runGeneralStep } from "../src/general-engine.js"
import { XOR_INPUT } from "../src/mazur.js"
import { reconcileReceipt, sumInOrder } from "../src/reconcile.js"
import { validateReceiptSchema } from "../src/validate.js"
import { emitGeneralReceipt } from "../src/emit.js"
import { hashReceipt } from "../src/hash.js"

test("ordered reduction indexes each input once, retains first matches and order", () => {
  const values = [{ k: "a", v: 2 }, { k: "b", v: 3 }, { k: "a", v: 7 }]
  let reads = 0
  assert.equal(sumInOrder(values, ["b", "a", "b"], x => { reads++; return x.k }, x => x.v), 8)
  assert.equal(reads, values.length)
  assert.ok(Number.isNaN(sumInOrder(values, ["missing"], x => x.k, x => x.v)))
})

test("indexed engine and receipt verification leave canonical inputs unchanged", () => {
  const receipt = runGeneralStep(XOR_INPUT)
  const bytes = emitGeneralReceipt(receipt)
  const wire = JSON.parse(bytes)
  assert.ok(validateReceiptSchema(wire).ok)
  assert.ok(reconcileReceipt(wire).ok)
  assert.equal(hashReceipt(receipt), hashReceipt(bytes))
  assert.equal(emitGeneralReceipt(runGeneralStep(XOR_INPUT)), bytes)
})

test("runtime admission limits apply before schema validation and direct reconciliation", () => {
  for (const key of ["downstream_contributions", "summation_order", "jacobian_terms"]) {
    const vector = { [key]: Array(4097).fill("item") }
    const backward = key === "jacobian_terms"
      ? { output_error_signals: { o1: { dual_form: vector } } }
      : { hidden_error_signals: { h1: vector } }
    const input = { ...runGeneralStep(XOR_INPUT), backward }
    const validation = validateReceiptSchema(input)
    assert.ok(!validation.ok)
    assert.equal(validation.errors[0]!.keyword, "maxItems")
    const result = reconcileReceipt(input)
    assert.ok(!result.ok)
    assert.equal(result.failures[0]!.rule, 0)
    assert.match(result.failures[0]!.message!, /4096/)
  }
})
