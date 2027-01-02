/**
 * Reconciler v0.3 — implements all 10 rules from docs/reconciliation.md
 * with hybrid (atol + rtol) tolerance.
 *
 * Each rule has at least one bad-* fixture per the Csmith anti-circularity
 * doctrine (see docs/reconciliation.md "Failure-priority rule" and the
 * Csmith / CompCert lineage cited there). The reconciler answers one
 * question: does the math the receipt claims to have done actually add up?
 *
 * v0.4 note: Rules 1-10 cover per-neuron bias updates as a one-factor
 * special case of Rule 4. No Rule 11 needed for v0.4.
 * `bias_sharing: 'per_neuron'` (v0.4) extends the schema corner; the math
 * is unchanged. Per Agent B's analysis the existing rules fire byte-
 * identically on per-neuron bias receipts:
 *   - Rule 4: factors has length 1 (`[{value: signal_u}]`).
 *     `multiplyFactorsLeftToRight` returns `factors[0].value` when the
 *     array has a single entry (the loop runs zero times).
 *   - Rule 5/6/7: work on any update, including bias updates; per-neuron
 *     bias parameters appear in `parameter_order` and have matching
 *     entries in `updates[]`, so Rule 7's update-path branch fires.
 *   - Rule 8: bias factor's `from` references
 *     `backward.<layer>_error_signals.<unit>.signal_value` — a plain
 *     dotted path that `resolvePath` already handles.
 * The v0.4 receipt-schema widening (Optimizer.factors.minItems and
 * OutputErrorSignal.factors.minItems relaxed from 2 to 1) is matched here
 * by relaxing the defense-in-depth length floor in `checkRule1` and
 * `checkRule4` from `< 2` to `< 1`. v0.1-shape Mazur receipts (always
 * `factors.length === 2`) remain byte-identical.
 *
 * v0.1 wired Rule 4 (update.gradient) only.
 * v0.2 added Rules 1-3 and 5-8 — the full single-receipt math surface.
 * v0.3 lands two cross-cutting upgrades:
 *
 *   1. **Hybrid tolerance** — `applyToleranceCheck(a, b, policy)` replaces
 *      the pure-atol `Math.abs(a-b) > tolerance` pattern at every rule
 *      site. A scalar `tolerance: <N>` (v0.1/v0.2 shape) is treated as
 *      sugar for `{ atol: N, rtol: 0 }` and produces byte-identical
 *      reconciliation results to v0.2 — the v0.3 migration is strictly
 *      additive in capability. New v0.3 receipts may emit the object form
 *      `{ atol, rtol }` and benefit from the symmetric-max-form check
 *      `|a-b| <= max(atol, rtol*max(|a|,|b|))`.
 *
 *   2. **Multi-step rules** — Rule 9 (parameter chain across step
 *      boundaries) and Rule 10 (trace_id + step_index sequencing) extend
 *      the reconciler beyond a single receipt. They fire from
 *      `reconcileMultiStep(receipts)` against a JSONL training run; the
 *      single-receipt `reconcileReceipt()` path is unchanged and still
 *      runs only Rules 1-8.
 *
 * Plus two cheap structural improvements (from v0.2):
 *   - FT-E-017: cascade wiring — when rule N fails on parameter P and rule
 *     N-1 also failed on the same P, the rule-N failure carries
 *     `cascade_of_rule: N-1` so the CLI can render a "fix this first" hint.
 *   - FT-E-018: factor decomposition on multiplication-rule failures —
 *     Rules 1, 3, and 4 populate `factors` + `product_order` on failure so
 *     the CLI can render the canonical docs-style factors block under each
 *     failure.
 *
 * Sentinel rule numbers:
 *   rule: 0 — structural failure (shape invalid, unsupported product_order,
 *             non-finite arithmetic, underdetermined Rule 7). Not a real
 *             reconciliation rule.
 *   rule: 1-8 — the eight per-receipt reconciliation rules.
 *   rule: 9-10 — the two cross-receipt (multi-step) reconciliation rules.
 *               Surfaced only from reconcileMultiStep().
 */

import type { NamedFactor } from "./engine.js"
// v0.6 — Rule 14 (engine-recompute differential) needs to invoke the
// generalized engine on external_imported receipts. Importing inside the
// reconciler creates a deliberate coupling: the reconciler IS the second
// independent witness on observer-mode receipts; without that coupling
// the trust model collapses. Engine-authored receipts skip Rule 14 so
// the import has no runtime cost on the v0.1-v0.5 paths.
import {
  runGeneralStep,
  runBatchedGeneralStep,
  MAX_BATCH_SAMPLES,
  type GeneralInput,
  type BatchedGeneralInput,
  type GeneralReceipt,
  type AdamState,
  type MomentumState,
  type OptimizerStateAny,
} from "./general-engine.js"
import type { Topology } from "./topology.js"
import { emitGeneralReceipt } from "./emit.js"
import { formatNumberForEngine } from "./runtime-format.js"
import { createHash } from "node:crypto"
import { checkReceiptLimits } from "./receipt-limits.js"

/**
 * Tolerance policy — supports both v0.1 scalar form and v0.2+ object form.
 *
 * Scalar form: `tolerance: 1e-9` (v0.1/v0.2 receipts). Treated as
 * `{ atol: 1e-9, rtol: 0 }` so behavior is byte-identical to the pre-v0.3
 * pure-atol check.
 *
 * Object form: `tolerance: { atol: 1e-12, rtol: 1e-9 }` (v0.3+ receipts).
 * Both axes are honored via the symmetric-max-form check
 * `|a - b| <= max(atol, rtol * max(|a|, |b|))`.
 */
export type TolerancePolicy = number | { readonly atol: number; readonly rtol: number }

/**
 * Normalize a tolerance policy to the object form. Scalar `<N>` becomes
 * `{ atol: N, rtol: 0 }` (preserves v0.1 pure-atol semantics).
 *
 * The ONLY place in the reconciler that handles the scalar-vs-object
 * distinction — all rule sites route through `applyToleranceCheck`, which
 * calls this normalizer. New code MUST NOT branch on `typeof policy`.
 */
export function normalizeTolerance(p: TolerancePolicy): { atol: number; rtol: number } {
  if (typeof p === "number") return { atol: p, rtol: 0 }
  return { atol: p.atol, rtol: p.rtol }
}

/**
 * Symmetric max-form tolerance check:
 *
 *     |a - b| <= max(atol, rtol * max(|a|, |b|))
 *
 * Used by all 26 reconciler rules. Returns the absolute delta + tolerance
 * threshold that was actually applied (the effective max of atol and the
 * rtol-scaled magnitude bound) so failure reports stay informative — the
 * `appliedTolerance` field is what the CLI renders.
 *
 * NaN/Infinity poisoning: if either input or the computed delta is
 * non-finite, returns `{ ok: false, delta: NaN, appliedTolerance: 0,
 * isFinite: false }`. The caller wraps as a Rule N failure with delta:
 * NaN, tolerance: 0, and an explicit non-finite annotation in `message`.
 *
 * @param a       First operand (typically the recomputed value).
 * @param b       Second operand (typically the stored value).
 * @param policy  Tolerance policy. Scalar form is treated as
 *                `{ atol: scalar, rtol: 0 }` — preserves v0.1/v0.2
 *                behavior byte-identically.
 *
 * @returns       `{ ok, delta, appliedTolerance, isFinite }`. When
 *                `isFinite` is false, `delta` is NaN and
 *                `appliedTolerance` is 0 — both sentinels for the
 *                "non-finite arithmetic" branch.
 */
export function applyToleranceCheck(
  a: number,
  b: number,
  policy: TolerancePolicy,
): { ok: boolean; delta: number; appliedTolerance: number; isFinite: boolean } {
  const { atol, rtol } = normalizeTolerance(policy)
  if (!Number.isFinite(a) || !Number.isFinite(b)) {
    return { ok: false, delta: Number.NaN, appliedTolerance: 0, isFinite: false }
  }
  const delta = Math.abs(a - b)
  if (!Number.isFinite(delta)) {
    return { ok: false, delta, appliedTolerance: 0, isFinite: false }
  }
  const magBased = rtol * Math.max(Math.abs(a), Math.abs(b))
  const appliedTolerance = Math.max(atol, magBased)
  return {
    ok: delta <= appliedTolerance,
    delta,
    appliedTolerance,
    isFinite: true,
  }
}

/**
 * One reconciliation failure surfaced by reconcileReceipt or
 * reconcileMultiStep.
 *
 * For real-rule failures (rule >= 1), the numeric quartet
 * (stored / recomputed / delta / tolerance) carries the diagnostic
 * information and `message` is typically undefined / empty — the CLI's
 * RULE_LABELS table renders a human-readable headline from `rule` and the
 * quartet does the rest.
 *
 * For structural failures (rule === 0), the numeric quartet is meaningless
 * (typically all zeros), so an optional `message` field carries a
 * developer-facing sentence explaining what was wrong with the receipt
 * (e.g. "Unsupported product_order 'right_to_left' at
 * updates[0].optimizer.product_order. v0.2 reconciler accepts only
 * 'left_to_right'."). Consumers MAY render this verbatim.
 *
 * For multiplication-rule failures (Rules 1, 3, 4), `factors` carries the
 * decomposed operand values and `product_order` names the multiplication
 * order. The CLI can use these to render the canonical docs-style block:
 *
 *   factors (product_order: left_to_right):
 *     output_error_signal: -0.138498562
 *     upstream_activation:  0.593269992
 *
 * Other rules (2, 5, 6, 7, 8, 9, 10) omit factors — their failures are
 * fully described by the numeric quartet alone, optionally accompanied by
 * a developer-facing `message`.
 *
 * `cascade_of_rule` is set when a downstream rule fails on the same
 * parameter_id as an upstream rule in the same run. The CLI renders
 * "Note: cascades from Rule N. Fix Rule N first." so a reader can
 * prioritize the root cause.
 *
 * For Rule 10 trace_id mismatches, `stored` and `recomputed` hold the
 * observed-and-expected trace_id values cast to `any` (they're strings,
 * not numbers). CLI renderers SHOULD branch on `rule === 10` when
 * presenting these — the `message` field carries the human-readable
 * description in either case.
 */
export type ReconciliationFailure = {
  rule: number
  parameter_id?: string
  field_path: string
  stored: number
  recomputed: number
  delta: number
  tolerance: number
  cascade_of_rule?: number
  /**
   * Developer-facing hint. Populated for structural failures (rule === 0),
   * Rule 9 (multi-step chain breaks), Rule 10 (trace/step-index issues),
   * and any failure where the numeric quartet alone is insufficient.
   * Undefined or empty for plain numeric rule failures — those are fully
   * described by the quartet.
   */
  message?: string
  /**
   * Operand decomposition for multiplication-rule failures (Rules 1, 3, 4).
   * Omitted for non-multiplication rules. When present, the CLI may render
   * the canonical docs-style factors block under the failure headline.
   */
  factors?: NamedFactor[]
  /**
   * Multiplication order used when `factors` is populated. Always
   * "left_to_right" in v0.2/v0.3 — the only product_order the engine
   * emits and the only one the reconciler accepts. Declared so a future
   * rtl variant can be distinguished without an additive field rename.
   */
  product_order?: "left_to_right"
}

/**
 * Diagnostic signal carried on BOTH branches of {@link ReconciliationResult}.
 *
 * G-006: a receipt can disable its own anti-laundering math gate (Rule 14) by
 * self-declaring `fixture_status.verification_state ===
 * "engine_recompute_skipped_with_basis"` — Rule 14 returns early and the
 * receipt can still reconcile `ok: true`. Before G-006 there was no signal the
 * gate was skipped, so a consumer could not tell a self-declared-skip apart
 * from full verification. These OPTIONAL fields make the skip MACHINE-READABLE
 * without changing the by-design skip behavior:
 *
 *   - `math_gate_skipped` — true iff Rule 14 (the engine-recompute differential)
 *     was skipped because the receipt self-asserted the skip-with-basis state.
 *     A consumer MUST NOT treat an `ok: true` result with this flag set as a
 *     fully-verified PASS — the strongest math gate on observer-mode imports did
 *     not run; the receipt is trusted on its declared basis only.
 *   - `skipped_rules` — the concrete rule numbers skipped via self-assertion
 *     (currently always `[14]` when `math_gate_skipped` is set). Present so
 *     future self-declared skips can be enumerated uniformly.
 *   - `math_gate_skipped_records` — FIX-1, MULTI-STEP ONLY. The 0-based record
 *     indices whose per-receipt reconcile self-declared the skip. Single-record
 *     `reconcileReceipt` never sets this (there is exactly one record); only
 *     `reconcileMultiStep` populates it so a CLI can name WHICH step in a bundle
 *     skipped the math gate. Absent when no record skipped.
 *
 * All fields are absent (not `false` / not `[]`) on the normal fully-verified
 * path so existing consumers that ignore them are unaffected (additive,
 * backward-compatible — no index.ts change required).
 *
 * PH-ENG-02 (rule-coverage transparency): ~14 of the 26 documented rules are
 * GATED — they fire only when their feature block is present (softmax outputs,
 * a `dual_form`, a `batch`, an Adam optimizer, observer-import markers, a
 * multi-step bundle, …). Before these fields, a user reading a green PASS could
 * not tell which substantive rules actually RAN from those that silently no-op'd
 * because their feature was absent. The two ADDITIVE arrays make coverage
 * machine-readable WITHOUT changing any verdict or receipt bytes (this is
 * diagnostics, computed from the receipt's feature blocks — it does not gate or
 * alter any rule):
 *
 *   - `rules_evaluated` — the documented rule numbers (1..26) whose gate was
 *     SATISFIED for this receipt, i.e. the rules that substantively ran. Sorted
 *     ascending. (Rule 0 sentinels — structural/shape failures — are not counted
 *     here; they are not "rules" in the operator's coverage mental model.)
 *   - `gated_off` — the documented rules (1..26) that were APPLICABLE-but-skipped
 *     because their feature block was absent (e.g. Rule 11 on a non-softmax
 *     receipt, Rules 22-24 on an SGD receipt, Rules 17/25/26 on a single
 *     receipt). Sorted ascending. `rules_evaluated ∪ gated_off == {1..26}` and
 *     the two sets are disjoint.
 *
 * Both arrays are present on every result (the partition is total) but, like the
 * skip fields above, consumers that ignore them are unaffected.
 */
type ReconciliationDiagnostics = {
  math_gate_skipped?: boolean
  skipped_rules?: number[]
  math_gate_skipped_records?: number[]
  rules_evaluated?: number[]
  gated_off?: number[]
}

export type ReconciliationResult =
  | ({ ok: true } & ReconciliationDiagnostics)
  | ({ ok: false; failures: ReconciliationFailure[] } & ReconciliationDiagnostics)

/**
 * Canonical human-readable description for each reconciliation rule.
 *
 * Single source of truth for rule descriptions: docs/reconciliation.md
 * "The rules" headings and src/bin/bp.ts RULE_LABELS labels should all
 * derive from this table.
 *
 * Rule 0 is the structural-failure sentinel (NOT one of the documented
 * rules, but a reconciler-internal slot for shape/typing failures so the
 * result stream stays uniformly `{ ok: false; failures: [...] }` rather
 * than mixing throws and structured failures).
 *
 * v0.3 wires all ten rules; the table also serves as a registration
 * point so CLI labels and future MCP-tool descriptions pull from one
 * source.
 */
export const RULE_DESCRIPTIONS: Record<number, string> = {
  0: "Structural failure: receipt-internal contradiction (shape invalid, unsupported product_order, non-finite arithmetic, OR v0.4.1+ cross-consistency between bias_policy.mode / bias_sharing / Update.kind / topology declarations; v0.5 adds Rule 0.8 sub-check: softmax probability bounds; v0.12 adds Rule 0.9 sub-check: forward-map completeness — forward key set == unit_order.hidden ∪ output).",
  1: "Output error signal consistency: signal_value == product(factors), left-to-right.",
  2: "Downstream contribution and backpropagated sum: contribution.value == downstream_signal * weight_value AND backpropagated_sum == sum(contributions in summation_order).",
  3: "Hidden error signal consistency: signal_value == backpropagated_sum * activation_derivative, left-to-right.",
  4: "Update gradient consistency: update.gradient == product(optimizer.factors), left-to-right.",
  5: "Update value consistency: update.update == optimizer.learning_rate * update.gradient.",
  6: "Weight progression: update.weight_after == update.weight_before + update.update.",
  7: "Final state consistency: parameters_after[param] == parameters_before[param] + sum(updates targeting param).",
  8: "Provenance reference consistency: each factor.from path resolves and factor.value matches the referenced field.",
  9: "Multi-step parameter chain: step N parameters_before == step N-1 parameters_after (within tolerance).",
  10: "Multi-step trace identity: all receipts share trace_id AND step_index is sequential (0, 1, 2, ..., N-1).",
  11: "Softmax normalization: when topology.activation_output === 'softmax', sum(forward[output_unit].out) == 1.0 within tolerance. Fires for v0.5 softmax+CE receipts.",
  12: "Loss formula consistency: loss.per_output[u] and loss.total match the formula declared by topology.loss (v0.4.2: half_squared_error; v0.5: cross_entropy_softmax). Independent of backward — closes a real v0.4.1 trust gap surfaced by the v0.5 study.",
  13: "Gated dual-form consistency (softmax+CE): when OutputErrorSignal.dual_form is present, 13a each jacobian_term.term_value == product(jacobian_term.factors), 13b dual_form.summed_value == sum(jacobian_terms.term_value) in summation_order, 13c dual_form.summed_value == OutputErrorSignal.signal_value. Skipped silently when dual_form is absent — the GATED behavior locked in the v0.5 consolidator Q1 decision.",
  14: "Engine-recompute differential (observer-mode): when fixture_status.authoring_state === 'external_imported', re-run runGeneralStep from parameters_before + inputs + targets + topology and assert engine output agrees with the receipt's claimed forward/loss/backward/updates/parameters_after within attestor.differential_tolerance. Catches the collapsed-laundering attack class (foreign claims diverge from independent engine recomputation). No-op when authoring_state !== 'external_imported'.",
  15: "Skip-basis required (observer-mode): when fixture_status.verification_state === 'engine_recompute_skipped_with_basis', attestor.skip_basis MUST be present AND in the closed enum EXTERNAL_TRUST_BASIS = {hardware_nondeterminism, framework_op_unsupported, distributed_only_field, attested_third_party}. Empty/missing/out-of-enum fires Rule 15. Leroy's verified-vs-trusted discipline applied: skipping the math gate requires naming the reason on the record.",
  16: "Attestation digest binding (gated): when attestor.signed_subject_digest is present, the digest MUST equal hashReceipt(receipt with attestor.signed_subject_digest stripped). Catches SolarWinds-style 'signed-but-substituted' attacks where a valid signature is bound to mutated bytes. Signature *validity* (cosign verification) is OUT of scope for the reconciler — Rule 16 only checks digest-binding integrity. Silently skips when signed_subject_digest is absent — the GATED behavior consistent with Rule 13.",
  17: "Trace-bundle binding (gated, multi-step): when any receipt declares attestor.bundle_root_digest, assert (a) co-presence — every receipt in the bundle declares it, (b) value consistency — all receipts carry the same digest, (c) recompute — sha256 of the concatenated canonical bytes of every receipt (each with its own bundle_root_digest stripped) equals the declared value. INTEGRITY-NOT-authenticity: an attacker who controls all bytes AND recomputes the digest passes trivially; combine with Rule 16 / external signature for producer identity. Fires only from reconcileMultiStep; silently skips when no receipt declares the field.",
  18: "Batch reduction consistency (gated): when receipt.batch is present AND loss.reduction is 'mean' or 'sum', assert loss.total == reduction(loss.per_sample.values()). Catches mean-vs-sum confusion structurally. Silently skips for unbatched receipts.",
  19: "Sample-set coherence (gated): when batch.sample_order is present, every ordered per-sample projection (loss.per_sample, top-level per_sample) MUST be derived by iterating exactly that order — its key set must EQUAL batch.sample_order. Missing, duplicate, or extra sample IDs fail. Silently skips for unbatched receipts.",
  20: "Optimizer-state shape consistency (gated): when update.optimizer.name in {adam, adamw} assert optimizer.state_before + state_after presence + finiteness, top-level optimizer_config shape + hyperparameter presence; for sgd_momentum the MomentumState ({buffer}) shape; and the SGD-must-omit-state invariant for mixed receipts. Catches optimizer.name-vs-state-shape confusion (e.g. name='adam' but factors imply an AMSGrad-only field).",
  21: "Classical PyTorch-style SGD momentum recurrence (gated on optimizer.name === 'sgd_momentum'): 21a buffer_after == momentum * buffer_before + gradient; 21b update == learning_rate * buffer_after (descent direction). v0.9.3 widens to Nesterov + dampening (branches on optimizer_config.{nesterov, dampening}; no new rule slot). STRUCTURAL CONSISTENCY, not producer-authenticity. Silently skips for SGD/Adam/AdamW.",
  22: "Adam moment recurrences (gated on optimizer.name in {adam, adamw}): 22a m_after == beta1 * m_before + (1 - beta1) * gradient; 22b v_after == beta2 * v_before + (1 - beta2) * gradient^2. Kingma & Ba 2014 arXiv:1412.6980 Algorithm 1 lines 9-10. Catches beta-swap, m/v swap, wrong-recurrence-coefficient porting bugs.",
  23: "Adam bias correction + timestep consistency (gated on optimizer.name in {adam, adamw}): assert optimizer_config.t === step_index + 1 when both present (Kingma & Ba index t from 1; PyTorch state['step'] matches after the first .step()). Recomputes m_hat / v_hat from (state_after, beta1, beta2, t) for Rule 24's use.",
  24: "Adam/AdamW parameter update (gated on optimizer.name in {adam, adamw}): update == lr * m_hat / (sqrt(v_hat) + epsilon). Epsilon placement pinned OUTSIDE the sqrt (PyTorch convention). AdamW's decoupled weight decay is checked at Rule 7's AdamW branch, not here. Catches epsilon-inside-sqrt and bias-correction-omitted bugs.",
  25: "Optimizer-state chain (gated, multi-step): when update.optimizer.name in {adam, adamw} assert m/v continuity (receipts[i+1].updates[u].optimizer.state_before == receipts[i].…state_after) and t monotonicity (receipts[i+1].optimizer_config.t == receipts[i].optimizer_config.t + 1); for sgd_momentum assert buffer continuity. Multi-step analog of Rule 9. Fires only from reconcileMultiStep; silent skip on plain SGD.",
  26: "Optimizer-config constancy (gated, multi-step): when receipt.optimizer_config is present assert name and the per-optimizer hyperparameter list are IDENTICAL across all receipts in the bundle — Adam/AdamW {beta1, beta2, epsilon, weight_decay}; sgd_momentum {momentum, nesterov, dampening}. learning_rate is EXCLUDED (LR schedules are legitimate); t is EXCLUDED (Rule 25 handles monotonicity). Fires only from reconcileMultiStep.",
}

type Factor = { name: string; from?: string; value: number }

type Optimizer = {
  name: string
  learning_rate: number
  factors: Factor[]
  product_order: "left_to_right"
}

type Update = {
  parameter_id: string
  weight_before: number
  optimizer: Optimizer
  gradient: number
  update: number
  weight_after: number
  kind?: "weight" | "bias"
}

type TopologyParameter = {
  id: string
  role: "input_to_hidden_weight" | "hidden_to_output_weight" | "hidden_bias" | "output_bias"
  from_unit?: string
  to_unit?: string
  applies_to_units?: string[]
}

type TopologyShape = {
  input_size?: number
  hidden_size?: number
  output_size?: number
  unit_order?: { input?: string[]; hidden?: string[]; output?: string[] }
  parameter_order?: string[]
  parameters?: TopologyParameter[]
  bias_sharing?: "per_layer" | "per_neuron"
  loss?: "half_squared_error" | "cross_entropy_softmax"
  /**
   * v0.5: optional output-layer activation. When "softmax", Rules 0.8
   * (probability bounds) and 11 (softmax normalization) fire on the receipt's
   * forward outputs.
   */
  activation_output?: "sigmoid" | "identity" | "relu" | "softmax"
  /**
   * v0.6: optional hidden-layer activation (needed when Rule 14 reconstructs
   * a Topology for engine recomputation on observer-mode receipts).
   */
  activation_hidden?: "sigmoid" | "identity" | "relu"
  layers?: string[]
}

type ForwardUnit = {
  net?: number
  out?: number
}

type LossShape = {
  per_output?: Record<string, number>
  total?: number
}

type Contribution = {
  from: string
  downstream_signal: number
  via_weight: string
  weight_value: number
  value: number
}

type JacobianTermShape = {
  target_unit: string
  factors: Factor[]
  term_value: number
}

type DualFormShape = {
  jacobian_terms: JacobianTermShape[]
  product_order: "left_to_right"
  summation_order: string[]
  summed_value: number
}

type OutputErrorSignalShape = {
  factors: Factor[]
  product_order: "left_to_right"
  signal_value: number
  /**
   * v0.5 dual-form Jacobian decomposition. Present only when the receipt is
   * a softmax+CE receipt that opted into dual-form emission. Rule 13 fires
   * only when this field is present (the GATED behavior). Receipts authored
   * from PyTorch / other frameworks may omit dual_form; Rule 13 is silent
   * in that case.
   */
  dual_form?: DualFormShape
}

type HiddenErrorSignalShape = {
  downstream_contributions: Contribution[]
  summation_order: string[]
  backpropagated_sum: number
  activation_derivative: number
  product_order: "left_to_right"
  signal_value: number
}

/**
 * v0.6 — closed enum of skip-basis values for Rule 15. Mirrors the
 * src/general-engine.ts EXTERNAL_TRUST_BASIS constant; duplicated here
 * (rather than imported as a value) because the reconciler MUST stay
 * self-contained for the value check — a future engine refactor that
 * deletes or renames the enum would silently weaken Rule 15.
 */
export const EXTERNAL_TRUST_BASIS_RECONCILER = [
  "hardware_nondeterminism",
  "framework_op_unsupported",
  "distributed_only_field",
  "attested_third_party",
] as const
type ExternalTrustBasisReconciler =
  (typeof EXTERNAL_TRUST_BASIS_RECONCILER)[number]

type AttestorShape = {
  computed_by?: { kind?: string; identity?: string }
  verified_by?: { kind?: string; identity?: string }
  differential_tolerance?: { atol?: number; rtol?: number }
  import_provenance?: {
    source_format?: string
    source_hash?: string
    import_timestamp?: string
  }
  skip_basis?: string
  signed_subject_digest?: string
}

type SourceFrameworkShape = {
  name?: string
  version?: string
  information_uri?: string
  extractor?: { name?: string; version?: string }
}

type Receipt = {
  schema_version?: string
  numeric_policy: { tolerance: TolerancePolicy }
  bias_policy?: { mode?: string }
  updates: Update[]
  parameters_before?: Record<string, number>
  parameters_after?: Record<string, number>
  topology?: TopologyShape
  inputs?: Record<string, number>
  targets?: Record<string, number>
  forward?: Record<string, ForwardUnit>
  loss?: LossShape
  backward?: {
    output_error_signals?: Record<string, OutputErrorSignalShape>
    hidden_error_signals?: Record<string, HiddenErrorSignalShape>
  }
  trace_id?: string
  step_index?: number
  fixture_status?: {
    authoring_state?: string
    verification_state?: string
  }
  learning_rate?: number
  source_framework?: SourceFrameworkShape
  attestor?: AttestorShape
}

/**
 * Multiply factors strictly left-to-right per docs/computation-order.md.
 *
 * Exported so tests can prove the order matters (and so a future receipt
 * that declares a different product_order can be routed to a different
 * helper rather than secretly mis-multiplying).
 *
 * @param factors  Array of `{ value: number }`. Schema requires
 *                 `minItems: 1` in v0.4 (relaxed from 2 to support
 *                 per-neuron bias single-factor gradients), but this helper
 *                 accepts any length >= 1 so it can be reused outside Rule
 *                 4 in v0.2+. A single-factor array correctly returns
 *                 `factors[0].value` (the body loop runs zero times).
 * @returns        The running product `((factors[0] * factors[1]) * factors[2]) ...`
 *                 evaluated strictly left-to-right with V8's binary64 *
 *                 operator (no FMA, no re-association). Returns `NaN` for
 *                 an empty input array — callers must flag empty factors
 *                 as a structural failure (the schema's minItems 1 catches
 *                 this upstream of the reconciler). NaN/Infinity in any
 *                 factor.value PROPAGATES through the product chain by
 *                 IEEE-754 arithmetic; downstream NaN-checks in
 *                 reconcileReceipt convert that to a rule failure with
 *                 delta: NaN (never a silent pass).
 */
export function multiplyFactorsLeftToRight(
  factors: ReadonlyArray<{ value: number }>,
): number {
  if (factors.length === 0) return Number.NaN
  let product = factors[0]!.value
  for (let j = 1; j < factors.length; j++) product = product * factors[j]!.value
  return product
}

/**
 * Multiply factors strictly right-to-left.
 *
 * Exported only so tests can prove product_order is load-bearing (a
 * fixture with operand magnitudes that round differently in each
 * direction should expose the divergence). Never called from production
 * paths in v0.2.
 *
 * @param factors  Array of `{ value: number }`. Returns `NaN` for an empty
 *                 array, mirroring multiplyFactorsLeftToRight. NaN/Infinity
 *                 in any factor.value propagates through the product chain
 *                 the same way it would left-to-right (just visiting the
 *                 factors in reverse).
 * @returns        The running product `(factors[last] * factors[last-1]) ...`
 *                 evaluated strictly right-to-left. For most binary64
 *                 inputs this equals the left-to-right product modulo a
 *                 final ULP, but choice of order is observable for
 *                 sufficiently asymmetric operand magnitudes.
 */
export function multiplyFactorsRightToLeft(
  factors: ReadonlyArray<{ value: number }>,
): number {
  if (factors.length === 0) return Number.NaN
  let product = factors[factors.length - 1]!.value
  for (let j = factors.length - 2; j >= 0; j--) product = product * factors[j]!.value
  return product
}

/**
 * Sum a heterogeneous array of items in a declared key order, looking up
 * each item by a caller-supplied key extractor.
 *
 * Used by Rule 2 to sum downstream_contributions in the receipt's
 * declared `summation_order` rather than in array-traversal order. The
 * order matters because floating-point addition is not associative; a
 * receipt that declares `summation_order: ["o1", "o2"]` but stores the
 * contributions in `[o2, o1]` order must be summed o1-first to match the
 * stored backpropagated_sum.
 *
 * @param items     Source array (any order). Items not referenced by
 *                  `order` are silently dropped from the sum — Rule 2's
 *                  contract is "sum what summation_order names," not "sum
 *                  the array."
 * @param order     The declared order to sum in (e.g. ["o1", "o2"]).
 * @param getKey    Extracts the key from an item (e.g. `c => c.from`).
 * @param getValue  Extracts the numeric value to add (e.g. `c => c.value`).
 * @returns         The running sum, evaluated strictly left-to-right over
 *                  `order`. Returns `NaN` if any referenced key is missing
 *                  from `items` OR if any extracted value is non-finite —
 *                  the caller can detect either case via Number.isFinite.
 */
export function sumInOrder<T>(
  items: ReadonlyArray<T>,
  order: readonly string[],
  getKey: (t: T) => string,
  getValue: (t: T) => number,
): number {
  if (order.length === 0) return 0
  const firstByKey = new Map<string, T>()
  for (const item of items) {
    const key = getKey(item)
    if (!firstByKey.has(key)) firstByKey.set(key, item)
  }
  let sum = 0
  let first = true
  for (const key of order) {
    const item = firstByKey.get(key)
    if (item === undefined) return Number.NaN
    const v = getValue(item)
    if (first) {
      sum = v
      first = false
    } else {
      sum = sum + v
    }
  }
  return sum
}

/**
 * Resolve a Rule-8 provenance path against the receipt root.
 *
 * Supports dotted segments (`forward.h1.out`,
 * `backward.output_error_signals.o1.signal_value`, `inputs.i1`) and
 * bracketed numeric indices (`updates[0].optimizer.factors[1].value`).
 * Mixed forms work: `updates[0].optimizer.factors[1].value` walks `updates`
 * → element 0 → `optimizer` → `factors` → element 1 → `value`.
 *
 * Returns `{ found: true, value }` only when the path resolves to a finite
 * number. Returns `{ found: false, reason }` for every other outcome
 * (path component missing, index out of bounds, leaf not a number, leaf
 * non-finite). The reason string is developer-facing and suitable for
 * inclusion in a structural-failure message.
 *
 * Note: this helper does NOT compare values — that is the caller's job.
 * It is a pure lookup primitive so Rule 8 can be tested in isolation
 * from the value-comparison contract.
 */
export function resolvePath(
  receipt: unknown,
  path: string,
): { found: true; value: number } | { found: false; reason: string } {
  if (typeof path !== "string" || path.length === 0) {
    return { found: false, reason: "path is empty or not a string" }
  }
  // Tokenize: split on '.' then expand any bracketed indices.
  // "updates[0].optimizer.factors[1].value" → ["updates", 0, "optimizer", "factors", 1, "value"]
  const tokens: Array<string | number> = []
  for (const part of path.split(".")) {
    if (part.length === 0) {
      return { found: false, reason: `path ${JSON.stringify(path)} has an empty segment` }
    }
    // Match `name[index1][index2]...` — peel the head off and then each `[N]`.
    const headMatch = part.match(/^([^[\]]+)((?:\[\d+\])*)$/)
    if (!headMatch) {
      return { found: false, reason: `path segment ${JSON.stringify(part)} is malformed` }
    }
    tokens.push(headMatch[1]!)
    const tail = headMatch[2]!
    if (tail.length > 0) {
      const indexMatches = tail.matchAll(/\[(\d+)\]/g)
      for (const m of indexMatches) {
        tokens.push(parseInt(m[1]!, 10))
      }
    }
  }
  let cursor: unknown = receipt
  for (const tok of tokens) {
    if (cursor === null || cursor === undefined) {
      return { found: false, reason: `path ${JSON.stringify(path)} hits null/undefined before token ${JSON.stringify(tok)}` }
    }
    if (typeof tok === "number") {
      if (!Array.isArray(cursor)) {
        return { found: false, reason: `path ${JSON.stringify(path)} indexes [${tok}] into a non-array at the corresponding segment` }
      }
      if (tok < 0 || tok >= cursor.length) {
        return { found: false, reason: `path ${JSON.stringify(path)} index ${tok} is out of bounds (length ${cursor.length})` }
      }
      cursor = cursor[tok]
    } else {
      if (typeof cursor !== "object" || Array.isArray(cursor)) {
        return { found: false, reason: `path ${JSON.stringify(path)} expected an object at segment ${JSON.stringify(tok)} but found ${Array.isArray(cursor) ? "array" : typeof cursor}` }
      }
      const obj = cursor as Record<string, unknown>
      if (!(tok in obj)) {
        return { found: false, reason: `path ${JSON.stringify(path)} segment ${JSON.stringify(tok)} is missing` }
      }
      cursor = obj[tok]
    }
  }
  if (typeof cursor !== "number") {
    return { found: false, reason: `path ${JSON.stringify(path)} resolved to ${typeof cursor}, expected a number` }
  }
  if (!Number.isFinite(cursor)) {
    return { found: false, reason: `path ${JSON.stringify(path)} resolved to a non-finite number (${String(cursor)})` }
  }
  return { found: true, value: cursor }
}

/**
 * Structural validity check for a tolerance policy value. Returns true if
 * the value is either:
 *   - a finite, NON-NEGATIVE number (scalar form, v0.1/v0.2 receipts), OR
 *   - an object with finite, NON-NEGATIVE `atol` AND finite, NON-NEGATIVE
 *     `rtol` (object form, v0.3+).
 *
 * Used by `reconcileReceipt` to surface a Rule-0 structural failure when
 * `numeric_policy.tolerance` is malformed BEFORE any rule runs. Schema
 * validation against receipt.v0.1.0.json / receipt.v0.2.0.json is the
 * load-bearing gate; this helper exists only so a receipt that bypasses
 * validation surfaces a typed failure rather than a cryptic crash.
 *
 * G-001: negatives are rejected explicitly. A negative tolerance is not a
 * "tighter" check — combined with the rtol-scaled magnitude bound it is pure
 * nonsense, and the threat model (a FALSE PASS is the worst defect) demands
 * that no nonsense tolerance ever reaches a rule. `Number.isFinite` alone let
 * `-1` through; the `>= 0` guards close that.
 */
export function isValidTolerancePolicy(t: unknown): t is TolerancePolicy {
  if (typeof t === "number") return Number.isFinite(t) && t >= 0
  if (t !== null && typeof t === "object") {
    const obj = t as { atol?: unknown; rtol?: unknown }
    return (
      typeof obj.atol === "number" &&
      Number.isFinite(obj.atol) &&
      obj.atol >= 0 &&
      typeof obj.rtol === "number" &&
      Number.isFinite(obj.rtol) &&
      obj.rtol >= 0
    )
  }
  return false
}

/**
 * VERIFIER-OWNED TOLERANCE CEILINGS (G-001 / G-002 / family-of-call-sites).
 *
 * The receipt under judgement must NOT control the strictness of the check
 * that judges it (Csmith/CompCert lineage — the oracle must not consult the
 * artifact it judges). A receipt can ship any `numeric_policy.tolerance` or
 * `attestor.differential_tolerance` it likes, but the verifier caps the
 * EFFECTIVE tolerance at these ceilings. Anything looser is either rejected
 * (numeric path, via a Rule 0 structural failure) or clamped down (Rule 14
 * differential path) — never honored.
 *
 * The ceilings sit one order of magnitude above the legit corpus maxima — just
 * enough headroom for honest framework FP drift, but tight enough that the
 * canonical corruptions (relative ~1e-5, i.e. 1+ orders ABOVE the numeric
 * ceiling) are now CAUGHT. The previous values (numeric 1e-6/1e-3, differential
 * 1e-3/1e-2) were too loose: an at-ceiling tolerance laundered a real ~1e-5
 * relative corruption into a clean PASS (the residual false-PASS this tightening
 * closes).
 *   - numeric:      corpus max atol 1e-9 scalar / 1e-11 object, rtol 1e-7
 *                     → ceiling 1e-8 / 1e-6  (one order of headroom)
 *   - differential: corpus max atol 1e-6 / rtol 1e-4
 *                     → ceiling 1e-5 / 1e-3  (one order of headroom)
 *
 * Inclusive maximum: an at-ceiling tolerance validates; anything strictly looser
 * on either axis is rejected (numeric path) or clamped down (differential path).
 *
 * Exported so tests can pin the values (a silent loosening of either ceiling
 * is itself a soundness regression and must surface in CI).
 */
export const NUMERIC_TOLERANCE_CEILING = { atol: 1e-8, rtol: 1e-6 } as const
export const DIFFERENTIAL_TOLERANCE_CEILING = { atol: 1e-5, rtol: 1e-3 } as const

/**
 * AUTHORING-STATE-AWARE numeric ceiling for OBSERVER receipts (FIX-3a).
 *
 * Cross-wave seam: {@link NUMERIC_TOLERANCE_CEILING} ({atol:1e-8, rtol:1e-6}) is
 * calibrated for ENGINE-authored receipts — deterministic same-engine math whose
 * only legitimate drift is sub-ULP. But a FOREIGN float32 observer trace drifts
 * ~2.3e-5 RELATIVE (float32 has ~7 significant decimal digits), which is one-plus
 * orders ABOVE the engine rtol 1e-6. Under a single engine ceiling, an honest
 * float32 import is REJECTED up front by Rule 0's numeric ceiling — a false-FAIL.
 *
 * For OBSERVER receipts (fixture_status.authoring_state === "external_imported")
 * the numeric ceiling is therefore the FLOAT32-GRADE observer bound below. This
 * only governs the INTERNAL-CONSISTENCY rules (5/6/7 et al.: do the foreign
 * numbers agree WITH EACH OTHER). It is SAFE because the load-bearing observer
 * authority is Rule 14 — the engine-recompute differential, ceiling
 * {@link DIFFERENTIAL_TOLERANCE_CEILING} (UNCHANGED) — which independently
 * re-derives the math and catches any TRUE divergence regardless of the receipt's
 * declared numeric_policy.tolerance.
 *
 * Engine-authored receipts keep the tighter {@link NUMERIC_TOLERANCE_CEILING};
 * the relaxation is gated on authoring_state at the clamp choke-point
 * ({@link numericCeilingForReceipt}) so it is not a global loosening.
 *
 * Exported so tests can pin the value (a silent tighten re-opens the float32
 * false-FAIL; a silent loosen widens laundering room — both are regressions).
 */
export const OBSERVER_NUMERIC_TOLERANCE_CEILING = { atol: 1e-5, rtol: 1e-3 } as const

/**
 * Select the verifier-owned NUMERIC tolerance ceiling for a receipt by its
 * authoring state (FIX-3a — the authoring-aware clamp choke-point).
 *
 * The SINGLE place that decides engine-vs-observer numeric ceiling. Both
 * `reconcileReceipt` (single-record Rule 0 gate) and `reconcileMultiStep`
 * (cross-record Rule 9 clamp) route through this so the two sites can never
 * drift apart.
 *
 *   - OBSERVER (fixture_status.authoring_state === "external_imported") →
 *     {@link OBSERVER_NUMERIC_TOLERANCE_CEILING} (float32-grade {1e-5,1e-3}).
 *   - everything else (engine-authored) → {@link NUMERIC_TOLERANCE_CEILING}
 *     ({1e-8,1e-6}).
 *
 * NOTE: this keys ONLY on the self-declared authoring_state — that is correct
 * here because relaxing the INTERNAL-CONSISTENCY numeric ceiling cannot launder
 * fabricated math: a relabel toward "external_imported" merely loosens the
 * rules-agree-with-each-other check while SUBJECTING the receipt to Rule 14's
 * independent engine recompute (the import markers + Rule 0 observer-provenance
 * guard handle the OPPOSITE relabel — denying external origin to dodge Rule 14).
 * The receipt cannot both claim external_imported (to get the looser numeric
 * ceiling) AND escape Rule 14, so this self-label read is not a circularity hole.
 */
export function numericCeilingForReceipt(r: {
  fixture_status?: { authoring_state?: string }
}): { atol: number; rtol: number } {
  return r.fixture_status?.authoring_state === "external_imported"
    ? OBSERVER_NUMERIC_TOLERANCE_CEILING
    : NUMERIC_TOLERANCE_CEILING
}

/**
 * Result of {@link clampTolerancePolicy}.
 *
 * `effective` is the tolerance the verifier will actually apply (input clamped
 * down to the ceiling on each axis). `exceeded` is true iff EITHER axis of the
 * input was above the ceiling (so a caller can choose to reject rather than
 * clamp). `negative` is true iff EITHER axis was negative — surfaced separately
 * because a negative tolerance is structurally invalid, not merely too loose.
 *
 * The shape of `effective` mirrors the input shape: a scalar input yields a
 * scalar `effective` (so the v0.1/v0.2 byte-equal scalar path is preserved
 * when nothing was clamped), an object input yields an object `effective`.
 */
export type ClampedTolerance = {
  effective: TolerancePolicy
  exceeded: boolean
  negative: boolean
}

/**
 * Clamp a receipt-supplied tolerance policy down to a verifier-owned ceiling.
 *
 * This is the SINGLE shared helper every receipt-tolerance read routes through
 * (G-001/G-002 and the family-of-call-sites siblings at Rules 9, 14, 25/26).
 * Closing the whole family at one chokepoint is the point: a new rule that
 * reads `.tolerance` off a receipt must call this rather than trusting the raw
 * value.
 *
 * Semantics:
 *   - Each axis (atol, rtol) is independently clamped to `min(input, ceiling)`.
 *   - `exceeded` flags whether ANY axis was above the ceiling (caller decides
 *     reject-vs-clamp).
 *   - `negative` flags whether ANY axis was below zero. The effective value on
 *     a negative axis is clamped to 0 (never negative), but callers SHOULD
 *     treat `negative === true` as a hard structural error.
 *   - A scalar input maps to `{atol: scalar, rtol: 0}` for the ceiling
 *     comparison; if nothing is clamped the scalar form is returned verbatim
 *     so downstream byte-equality is preserved.
 *
 * @param policy   The receipt-supplied tolerance (scalar or object form).
 * @param ceiling  The verifier-owned ceiling for this tolerance role.
 * @returns        {@link ClampedTolerance}.
 */
export function clampTolerancePolicy(
  policy: TolerancePolicy,
  ceiling: { atol: number; rtol: number },
): ClampedTolerance {
  const isScalar = typeof policy === "number"
  const { atol, rtol } = normalizeTolerance(policy)
  const negative = atol < 0 || rtol < 0
  const exceeded = atol > ceiling.atol || rtol > ceiling.rtol
  // Clamp each axis into [0, ceiling]. Negative -> 0; over-ceiling -> ceiling.
  const effAtol = Math.min(Math.max(atol, 0), ceiling.atol)
  const effRtol = Math.min(Math.max(rtol, 0), ceiling.rtol)
  if (!exceeded && !negative) {
    // Nothing to clamp — preserve the input shape verbatim (scalar stays
    // scalar so the v0.1/v0.2 byte-equal path is untouched).
    return { effective: policy, exceeded, negative }
  }
  if (isScalar) {
    // Scalar input that needed clamping: the rtol axis was 0 (cannot exceed),
    // so only atol could have been clamped. Return a scalar.
    return { effective: effAtol, exceeded, negative }
  }
  return { effective: { atol: effAtol, rtol: effRtol }, exceeded, negative }
}

/**
 * Reconcile the math claims in a backprop-trace receipt against the rules
 * documented in docs/reconciliation.md.
 *
 * v0.3 SCOPE: per-receipt rules (1-8) wired with hybrid-tolerance check.
 * Multi-step rules (9, 10) fire from `reconcileMultiStep` against a JSONL
 * training run — `reconcileReceipt` deliberately skips them so a
 * single-receipt verify gate (`bp verify mazur`, `bp verify general`) is
 * not muddied with multi-step assertions that don't apply.
 *
 * Cascade detection fires on Rules 5/6/7 when an upstream rule failed on
 * the same parameter_id. See RULE_DESCRIPTIONS for the canonical rule
 * descriptions.
 *
 * The function is tolerant of malformed receipts: instead of throwing, it
 * surfaces a typed Rule-0 (structural-failure) entry with a developer-
 * facing `message` explaining what was wrong (e.g. wrong product_order,
 * missing tolerance, empty factors array, NaN gradient). This keeps the
 * caller on a single discriminated-union code path.
 *
 * @param receipt  An unknown value, expected (but not enforced) to have
 *                 already passed JSON-Schema validation against
 *                 schemas/receipt.v0.1.0.json (scalar tolerance) or
 *                 schemas/receipt.v0.2.0.json (object tolerance). The
 *                 function performs a minimal structural shape guard so a
 *                 malformed receipt produces a typed failure rather than
 *                 a cryptic crash.
 * @returns        `{ ok: true }` if every implemented rule passes within
 *                 tolerance, OR `{ ok: false; failures: [...] }` listing
 *                 every failure found. The failures array is never empty
 *                 when `ok` is false. Order is deterministic: rules fire
 *                 in numeric order (1, 2, 3, 4, 5, 6, 7, 8) and within
 *                 each rule in receipt-traversal order.
 *
 * SCOPE LIMIT — engine-authored receipts are NOT forward-recomputed here.
 * ----------------------------------------------------------------------
 * For an ENGINE-AUTHORED receipt (fixture_status.authoring_state !==
 * "external_imported"), reconcileReceipt verifies INTERNAL CONSISTENCY only:
 * the per-receipt math rules (1-8, 11-13) check that the numbers the receipt
 * claims agree WITH EACH OTHER, but NO independent forward-pass ground-truth
 * recompute is performed (Rule 14, the engine-recompute differential, fires
 * ONLY for external_imported receipts — see checkRule14EngineRecomputeDifferential).
 * A self-consistent receipt whose forward pass was fabricated from the wrong
 * inputs/parameters can therefore still reconcile `ok: true` here.
 *
 * The independent ground-truth gate for engine-authored receipts lives
 * elsewhere: the CLI `bp verify` path pairs reconcileReceipt with BYTE-EQUALITY
 * against a fresh engine emit, and `verifyGeneralEngineReproduces`
 * (src/verify-engine.ts) re-runs the engine and asserts the receipt reproduces.
 * CALLERS GATING ON `.ok` FOR ENGINE-AUTHORED RECEIPTS MUST ADDITIONALLY RUN
 * `verifyGeneralEngineReproduces` (or the CLI byte-equality verify gate) — a
 * green `.ok` from reconcileReceipt ALONE is necessary but NOT sufficient
 * full verification for engine-authored receipts. (External_imported receipts
 * DO get the independent recompute via Rule 14, so `.ok` is the full gate for
 * them — modulo a self-declared engine_recompute_skipped_with_basis, which is
 * surfaced via the math_gate_skipped signal.)
 *
 * @example
 *   import { reconcileReceipt } from "@mcptoolshop/backprop-trace";
 *   import { readFileSync } from "node:fs";
 *
 *   const receipt = JSON.parse(readFileSync("receipt.json", "utf-8"));
 *   const result = reconcileReceipt(receipt);
 *   if (!result.ok) {
 *     for (const f of result.failures) {
 *       const hint = f.message ? ` -- ${f.message}` : "";
 *       console.error(`Rule ${f.rule} at ${f.field_path}: delta=${f.delta}${hint}`);
 *     }
 *     process.exit(1);
 *   }
 */
/**
 * The documented reconciliation rules a coverage readout partitions over:
 * 1..26. Rule 0 (and its 0.x sub-checks) is the structural-failure sentinel,
 * NOT a "rule" in the operator's coverage mental model, so it is excluded.
 */
const COVERAGE_RULE_NUMBERS: readonly number[] = Array.from(
  { length: 26 },
  (_, i) => i + 1,
)

/**
 * PH-ENG-02 — classify which documented rules (1..26) substantively RAN for a
 * receipt vs were GATED OFF because their feature block is absent.
 *
 * This is a PURE, READ-ONLY inspection of the receipt's feature blocks that
 * MIRRORS each rule's own gate predicate (the `if (… ) return` guards at the top
 * of each checkRuleN helper). It does NOT run, alter, or gate any rule — it is a
 * diagnostics-only second read used to populate ReconciliationDiagnostics. The
 * partition is total over 1..26 and the two sets are disjoint.
 *
 * @param r          the receipt (already shape-guarded by the caller).
 * @param multiStep  when true, the multi-step-only rules (9, 10, 17, 25, 26) are
 *                    eligible to be EVALUATED (subject to their own gate); when
 *                    false (single receipt) they are always gated off because a
 *                    bundle is the feature they require. Per-record callers from
 *                    reconcileMultiStep pass false here (each record is judged on
 *                    its 1-8/11-24 surface) and the bundle-level union folds in
 *                    9/10/17/25/26 separately.
 */
function classifyRuleCoverage(
  r: Receipt,
  multiStep: boolean,
): { rules_evaluated: number[]; gated_off: number[] } {
  const evaluated = new Set<number>()

  const hasBackward =
    r.backward !== undefined &&
    r.backward !== null &&
    typeof r.backward === "object"
  const hasLoss = r.loss !== undefined && r.loss !== null
  const batch = (r as { batch?: { reduction?: string; sample_order?: unknown } }).batch
  const hasBatch = batch !== undefined && batch !== null
  const topo = r.topology

  // --- Core backward-signal rules (1-3): gated on a backward block. ---------
  if (hasBackward) {
    evaluated.add(1)
    evaluated.add(2)
    evaluated.add(3)
  }
  // --- Update / parameter rules (4-8): updates[] is guaranteed present by the
  // top-level shape guard in reconcileReceipt, so these always run. Rule 8
  // (provenance) resolves factor.from paths that live on updates' optimizer
  // factors (and backward signals), so it runs whenever updates exist.
  evaluated.add(4)
  evaluated.add(5)
  evaluated.add(6)
  evaluated.add(7)
  evaluated.add(8)

  // --- Rule 11: gated on topology.activation_output === "softmax". ----------
  if (topo?.activation_output === "softmax") evaluated.add(11)

  // --- Rule 12: loss-formula consistency. Runs whenever loss is present and
  // the receipt is NOT batched (batched loss is checked by Rule 18 + Rule 14).
  if (hasLoss && !hasBatch) evaluated.add(12)

  // --- Rule 13: gated on ANY output_error_signal carrying a dual_form. ------
  const oes = r.backward?.output_error_signals
  if (oes && typeof oes === "object") {
    for (const k of Object.keys(oes)) {
      const sig = oes[k]
      if (sig && typeof sig === "object" && (sig as { dual_form?: unknown }).dual_form) {
        evaluated.add(13)
        break
      }
    }
  }

  // --- Rule 14: gated on observer-import markers (external_imported authoring
  // state OR a surviving import-provenance / source_framework marker). Mirrors
  // checkRule14EngineRecomputeDifferential's gate (incl. the laundering guard).
  // A self-declared skip (verification_state === engine_recompute_skipped_with_
  // basis) STILL counts as "evaluated" here — the gate was satisfied; the skip
  // is surfaced separately via math_gate_skipped.
  if (r.fixture_status?.authoring_state === "external_imported" || hasObserverMarkers(r)) {
    evaluated.add(14)
  }

  // --- Rule 15: gated on verification_state === engine_recompute_skipped_with_basis.
  if (r.fixture_status?.verification_state === "engine_recompute_skipped_with_basis") {
    evaluated.add(15)
  }

  // --- Rule 16: gated on attestor.signed_subject_digest presence. -----------
  const signedDigest = r.attestor?.signed_subject_digest
  if (typeof signedDigest === "string" && signedDigest.length > 0) evaluated.add(16)

  // --- Rule 18: gated on batch present AND reduction in {mean,sum}. ----------
  if (hasBatch && (batch!.reduction === "mean" || batch!.reduction === "sum")) {
    evaluated.add(18)
  }
  // --- Rule 19: gated on batch.sample_order presence. -----------------------
  if (hasBatch && Array.isArray((batch as { sample_order?: unknown }).sample_order)) {
    evaluated.add(19)
  }

  // --- Rules 20-24: gated on optimizer name. 20/21 fire for any stateful
  // optimizer; 21 narrows to sgd_momentum; 22/23/24 to the Adam family. We
  // classify from update.optimizer.name (the same field the rules gate on).
  let anyAdam = false
  let anyMomentum = false
  for (const u of r.updates) {
    if (isAdamFamilyUpdate(u)) anyAdam = true
    else if (isSgdMomentumUpdate(u)) anyMomentum = true
  }
  if (anyAdam || anyMomentum) evaluated.add(20)
  if (anyMomentum) evaluated.add(21)
  if (anyAdam) {
    evaluated.add(22)
    evaluated.add(23)
    evaluated.add(24)
  }

  // --- Multi-step-only rules (9, 10, 17, 25, 26): a bundle is the feature.
  // For a single receipt they are always gated off. In a bundle the union
  // helper (classifyBundleCoverage) folds them in based on bundle-wide gates.
  if (multiStep) {
    evaluated.add(9)
    evaluated.add(10)
    // 17/25/26 remain bundle-level (their gate spans receipts) — the bundle
    // union adds them; per-record classification leaves them gated off.
  }

  const rules_evaluated = COVERAGE_RULE_NUMBERS.filter((n) => evaluated.has(n))
  const gated_off = COVERAGE_RULE_NUMBERS.filter((n) => !evaluated.has(n))
  return { rules_evaluated, gated_off }
}

/**
 * PH-ENG-02 — bundle-level rule coverage for a multi-step reconcile.
 *
 * A rule counts as EVALUATED for the bundle if it was evaluated on ANY record
 * (per-record rules 1-8, 11-24) OR if its bundle-spanning gate is satisfied
 * (the multi-step-only rules 9, 10, 17, 25, 26). The union semantics match how
 * the CLI reports a bundle: "across this bundle, these rules ran somewhere."
 *
 * Pure, read-only — same diagnostics-only contract as classifyRuleCoverage.
 */
function classifyBundleCoverage(
  receipts: ReadonlyArray<unknown>,
): { rules_evaluated: number[]; gated_off: number[] } {
  const evaluated = new Set<number>()
  const valid: Receipt[] = []
  for (const raw of receipts) {
    if (raw === null || typeof raw !== "object") continue
    const r = raw as Receipt
    if (!Array.isArray(r.updates)) continue
    valid.push(r)
    for (const n of classifyRuleCoverage(r, false).rules_evaluated) evaluated.add(n)
  }

  // Multi-step-only rules: their feature is a bundle of >= 2 records.
  if (valid.length >= 2) {
    // Rule 9 (adjacent parameter chain) + Rule 10 (trace identity / step_index
    // sequencing) run unconditionally over any >=2-record bundle.
    evaluated.add(9)
    evaluated.add(10)
    // Rule 17 — gated on ANY receipt declaring attestor.bundle_root_digest.
    // (Field is read via cast to mirror checkRule17BundleBinding, which does the
    // same — bundle_root_digest is not on the AttestorShape type.)
    const anyBundleRoot = valid.some(
      (r) =>
        typeof (r as { attestor?: { bundle_root_digest?: unknown } }).attestor
          ?.bundle_root_digest === "string",
    )
    if (anyBundleRoot) evaluated.add(17)
    // Rules 25 / 26 — gated on a stateful optimizer (Adam family or
    // sgd_momentum) declared across the bundle; 26 specifically on
    // optimizer_config presence.
    const anyStatefulOptimizer = valid.some((r) =>
      r.updates.some((u) => isAdamFamilyUpdate(u) || isSgdMomentumUpdate(u)),
    )
    if (anyStatefulOptimizer) evaluated.add(25)
    const anyOptimizerConfig = valid.some(
      (r) => readOptimizerConfig(r) !== undefined,
    )
    if (anyOptimizerConfig) evaluated.add(26)
  }

  const rules_evaluated = COVERAGE_RULE_NUMBERS.filter((n) => evaluated.has(n))
  const gated_off = COVERAGE_RULE_NUMBERS.filter((n) => !evaluated.has(n))
  return { rules_evaluated, gated_off }
}

export function reconcileReceipt(receipt: unknown): ReconciliationResult {
  // Precondition: the receipt has passed schema validation against
  // schemas/receipt.v0.1.0.json or schemas/receipt.v0.2.0.json. This
  // function does not re-validate structure exhaustively; it performs a
  // minimal structural shape guard here so a malformed receipt produces
  // a typed Rule-0 failure rather than a cryptic crash (E-A-002).
  if (receipt === null || typeof receipt !== "object") {
    return {
      ok: false,
      failures: [
        {
          rule: 0,
          field_path: "root",
          stored: 0,
          recomputed: 0,
          delta: 0,
          tolerance: 0,
          message:
            "Receipt is not a JSON object (got " +
            (receipt === null ? "null" : typeof receipt) +
            "). Run schema validation against schemas/receipt.v0.1.0.json or v0.2.0.json before reconciling.",
        },
      ],
    }
  }
  const exceeded = checkReceiptLimits(receipt)
  if (exceeded) {
    return { ok: false, failures: [{
      rule: 0, field_path: exceeded.instancePath, stored: 0, recomputed: 0, delta: 0,
      tolerance: 0, message: exceeded.message,
    }] }
  }
  const raw = receipt as { numeric_policy?: unknown; updates?: unknown }
  const np = raw.numeric_policy as { tolerance?: unknown } | undefined
  if (np === null || typeof np !== "object" || !isValidTolerancePolicy(np.tolerance)) {
    return {
      ok: false,
      failures: [
        {
          rule: 0,
          field_path: "numeric_policy.tolerance",
          stored: 0,
          recomputed: 0,
          delta: 0,
          tolerance: 0,
          message:
            "Receipt is missing required field 'numeric_policy.tolerance' or it is malformed. " +
            "Expected a finite number (v0.1/v0.2 scalar form) or an object " +
            "{ atol: <finite>, rtol: <finite> } (v0.3+ object form). " +
            "Run schema validation against schemas/receipt.v0.1.0.json or v0.2.0.json before reconciling.",
        },
      ],
    }
  }
  if (!Array.isArray(raw.updates)) {
    return {
      ok: false,
      failures: [
        {
          rule: 0,
          field_path: "updates",
          stored: 0,
          recomputed: 0,
          delta: 0,
          tolerance: 0,
          message:
            "Receipt is missing required field 'updates' (expected an array of update records). " +
            "Run schema validation against schemas/receipt.v0.1.0.json or v0.2.0.json before reconciling.",
        },
      ],
    }
  }

  const r = receipt as Receipt
  const failures: ReconciliationFailure[] = []

  // --- Rule 0 (ceiling): verifier-owned tolerance cap ------------------
  // G-001: the receipt does NOT get to set the strictness of the check that
  // judges it. If numeric_policy.tolerance is looser than the verifier's
  // numeric ceiling on EITHER axis, reject up front with a Rule 0 structural
  // failure BEFORE any numeric rule runs — otherwise a receipt with corrupted
  // math + {atol:1e9,rtol:1e9} would pass every numeric rule (false PASS, the
  // worst defect for an inverted threat model). Negatives are already caught by
  // isValidTolerancePolicy above; this guard handles the over-ceiling case.
  // (isValidTolerancePolicy guaranteed a valid policy above, so the cast is
  // sound here.)
  const declaredTolerance = r.numeric_policy.tolerance as TolerancePolicy
  // FIX-3a: select the numeric ceiling by authoring state. OBSERVER
  // (external_imported) receipts get the float32-grade observer bound
  // {atol:1e-5,rtol:1e-3}; engine-authored receipts keep the tight
  // {atol:1e-8,rtol:1e-6}. The relaxation governs ONLY the internal-consistency
  // rules — Rule 14's differential ceiling (the real observer authority) is
  // unchanged, so an honest float32 import no longer false-FAILs here while a
  // fabricated foreign trace is still caught by the engine recompute.
  const numericCeiling = numericCeilingForReceipt(r)
  const clampedNumeric = clampTolerancePolicy(declaredTolerance, numericCeiling)
  if (clampedNumeric.exceeded) {
    const { atol, rtol } = normalizeTolerance(declaredTolerance)
    return {
      ok: false,
      failures: [
        {
          rule: 0,
          field_path: "numeric_policy.tolerance",
          stored: 0,
          recomputed: 0,
          delta: 0,
          tolerance: 0,
          message:
            `numeric_policy.tolerance exceeds verifier maximum. ` +
            `Declared atol=${atol}, rtol=${rtol}; verifier ceiling is ` +
            `atol<=${numericCeiling.atol}, rtol<=${numericCeiling.rtol} ` +
            `(${r.fixture_status?.authoring_state === "external_imported" ? "observer/external_imported" : "engine-authored"} authoring state). ` +
            `The receipt under judgement may NOT widen the check that judges it ` +
            `(Csmith/CompCert anti-circularity). Re-emit with a tolerance at or below the ceiling.`,
        },
      ],
    }
  }
  // Effective tolerance the rules will actually apply. For honest receipts this
  // is byte-identical to the declared value (nothing clamped); the clamp only
  // ever tightens, never loosens.
  const tolerance = clampedNumeric.effective

  // --- Rule 0 (Phase 0): structural cross-consistency -------------------
  // Catch receipt-internal contradictions BEFORE running numeric rules.
  // Numeric Rules 1-8 on a structurally-broken receipt produce confusing
  // failure quartets (e.g., Rule 7 saying "params_after disagrees with
  // before+update" when the real bug is "bias_policy.mode='constant' but
  // bias updates exist"). Short-circuit: if Phase 0 fires, return without
  // running Rules 1-8. The structural quartet alone tells the operator
  // what's actually wrong.
  //
  // Each check gracefully no-ops when the relevant v0.2+ fields aren't
  // present (e.g., v0.1 Mazur receipts skip the topology.parameters checks
  // since v0.1 schema doesn't carry that field).
  checkRule0Structural(r, failures)

  // --- Rule 0 (G-007): recognized-optimizer gate -----------------------
  // The update-equation rules are dispatched by optimizer name: Rule 5 only
  // fires for 'sgd', Rule 21 for 'sgd_momentum', Rule 24 for 'adam'/'adamw'.
  // An UNRECOGNIZED name (e.g. 'lamb', 'shampoo') would silently skip EVERY
  // update-equation rule, so a fabricated `update` would pass unchecked —
  // active false assurance. Reject any optimizer name outside the recognized
  // set with a structural Rule 0 BEFORE the numeric rules run.
  checkRule0OptimizerRecognized(r, failures)

  // --- Rule 0 (G-013): observer-provenance consistency -----------------
  // Anti-circularity on the authoring_state gate. Rule 14 (the engine-recompute
  // math gate) fires ONLY when authoring_state === "external_imported". A
  // foreign receipt carrying framework import-provenance could relabel its
  // authoring_state to dodge Rule 14 — and because such a receipt can be
  // internally consistent on every per-receipt rule, NO other rule would object,
  // turning a REJECT into a clean PASS. Reject the contradiction: a receipt that
  // declares framework import-provenance MUST also declare
  // authoring_state === "external_imported".
  checkRule0ObserverProvenanceConsistency(r, failures)

  // --- Rule 0 (Rule 0.9): forward-map completeness ---------------------
  // When topology.unit_order.output is present, the forward map's key set MUST
  // EQUAL unit_order.hidden ∪ unit_order.output (every declared forward unit
  // present with numeric net AND out; no missing, no extra). Closes the
  // gated-rule omission hole: Rules 0.8 (prob bounds), 11 (softmax norm), and
  // 12 (loss formula) each silently SKIP a forward output unit they don't find,
  // so an engine_generated softmax+CE receipt (Rule 14 off) that drops one
  // output from `forward` — while keeping it in unit_order.output and keeping a
  // legitimately-0 loss.per_output entry (G-018 satisfied) — would reconcile
  // ok:true even though the surviving outputs no longer sum to 1.0. Mirrors
  // G-018's loss-component coherence and Rule 14 ENG-2's forward completeness
  // onto the normal per-receipt path so the omission fails closed. Schema
  // does NOT catch it (ForwardMap is an open additionalProperties map).
  checkRule0ForwardCompleteness(r, failures)

  if (failures.length > 0) {
    return { ok: false, failures }
  }

  // Cascade-tracking state: for each parameter_id, remember the set of
  // rule numbers that have already failed on it in this run. Rules 5, 6,
  // 7 consult this map to set `cascade_of_rule` on their own failures.
  // The earliest (smallest-numbered) prior failure wins for naming.
  const failuresByParam = new Map<string, Set<number>>()
  function recordFailure(rule: number, parameter_id: string | undefined): void {
    if (parameter_id === undefined) return
    let set = failuresByParam.get(parameter_id)
    if (!set) {
      set = new Set<number>()
      failuresByParam.set(parameter_id, set)
    }
    set.add(rule)
  }
  function priorFailureRule(parameter_id: string | undefined, candidates: readonly number[]): number | undefined {
    if (parameter_id === undefined) return undefined
    const set = failuresByParam.get(parameter_id)
    if (!set) return undefined
    // Earliest-numbered candidate that fired wins so the cascade chain is
    // labeled at its root rather than at the immediately-prior link.
    for (const c of candidates) {
      if (set.has(c)) return c
    }
    return undefined
  }

  // core-B-002: the per-receipt numeric-rule dispatch is wrapped so that ANY
  // unexpected throw from a malformed array ELEMENT (updates:[null],
  // updates:[42], a non-object factor, etc.) is converted to a typed Rule-0
  // structural failure instead of escaping as a raw TypeError. reconcileReceipt
  // documents itself as "tolerant of malformed receipts: surfaces a typed
  // Rule-0 failure, never throws" — library callers do NOT wrap it. The
  // top-level guards above catch the coarse shape problems (not-an-object,
  // missing/invalid tolerance, updates-not-an-array); this catch is the
  // backstop for malformed ELEMENTS inside otherwise-array-shaped fields, which
  // the per-rule helpers dereference (`r.updates[i]!.optimizer.product_order`,
  // `multiplyFactorsLeftToRight([null])`) before their own per-element guards.
  // Graceful degradation: a diagnosable message, never a crash.
  //
  // `rule14` is declared in the OUTER scope (and defaulted) so the math-gate-
  // skip diagnostic assembled after the catch can read it; it is ASSIGNED
  // inside the protected block (Rule 14 also dereferences receipt fields and
  // must be guarded). On the throw path the default { mathGateSkipped: false }
  // stands — a structurally-malformed receipt that threw is a hard reject and
  // the skip signal is moot.
  let rule14: { mathGateSkipped: boolean } = { mathGateSkipped: false }
  try {
    // --- Rule 1: output error signal == product(factors) -----------------
    checkRule1(r, tolerance, failures, recordFailure)

    // --- Rule 2: contribution products + backpropagated sum --------------
    checkRule2(r, tolerance, failures, recordFailure)

  // --- Rule 3: hidden error signal == backprop_sum * activation_deriv --
  checkRule3(r, tolerance, failures, recordFailure)

  // --- Rule 4: update.gradient == product(optimizer.factors) -----------
  checkRule4(r, tolerance, failures, recordFailure)

  // --- Rule 5: update == lr * gradient (cascades from 4) ---------------
  checkRule5(r, tolerance, failures, recordFailure, priorFailureRule)

  // --- Rule 6: weight_after == weight_before + update (cascades 4/5) ---
  checkRule6(r, tolerance, failures, recordFailure, priorFailureRule)

  // --- Rule 7: parameters_after final state + bias-policy branch -------
  checkRule7(r, tolerance, failures, recordFailure, priorFailureRule)

  // --- Rule 8: provenance reference (factor.from path resolution) ------
  checkRule8(r, tolerance, failures)

  // --- Rule 11: softmax normalization ----------------------------------
  // When topology.activation_output === "softmax", the forward outputs are
  // probabilities and MUST sum to 1.0 within tolerance. Silently no-ops when
  // activation_output is anything else (sigmoid/identity/relu) — those
  // outputs are not constrained to be normalized.
  checkRule11SoftmaxNormalization(r, tolerance, failures)

  // --- Rule 12: loss formula consistency (per-output + total) ----------
  // Independent of backward (loss is a forward-side computation). Wired in
  // v0.4.2 as a polymorphic dispatcher on topology.loss; v0.5 fills in the
  // cross_entropy_softmax branch. Closes a real v0.4.1 gap: prior to v0.4.2,
  // loss.total was schema-validated but never math-checked by any rule (the
  // half_squared_error formula was effectively trust-on-faith).
  checkRule12LossFormula(r, tolerance, failures)

  // --- Rule 13: gated dual-form consistency (softmax+CE) ---------------
  // Fires ONLY when an output_error_signals[u].dual_form block is present.
  // Receipts that emit collapsed form only (the engine default for non-
  // softmax+CE, or PyTorch-style traces) silently skip Rule 13. When
  // present, three sub-checks: 13a per-term multiplication, 13b summation,
  // 13c collapsed-vs-dual sum equality. Q1 = GATED, Q2 = NO auto-synthesis
  // (the engine emits dual_form when authoring softmax+CE; it does NOT
  // back-fill dual_form on receipts that lack it).
  checkRule13GatedDualForm(r, tolerance, failures)

  // --- Rule 14: engine-recompute differential (observer-mode only) -----
  // Fires when fixture_status.authoring_state === "external_imported".
  // No-op for engine-authored receipts (the engine IS the producer, no
  // second-witness needed). Catches the collapsed-laundering attack class.
  // G-006: capture whether the math gate was SKIPPED via self-asserted
  // verification_state so the result can flag a self-declared skip — an
  // ok:true with the gate skipped is NOT full verification.
  rule14 = checkRule14EngineRecomputeDifferential(r, failures)

  // --- Rule 15: skip-basis required (observer-mode) --------------------
  // Fires when verification_state === "engine_recompute_skipped_with_basis"
  // AND attestor.skip_basis is missing or not in EXTERNAL_TRUST_BASIS.
  checkRule15SkipBasis(r, failures)

  // --- Rule 16: attestation digest binding (gated on signed_subject_digest)
  // Fires when attestor.signed_subject_digest is present AND the
  // recomputed canonical-byte digest of the receipt (with the digest field
  // stripped) does not match. Silently skips when absent.
  checkRule16AttestationBinding(receipt, r, failures)

  // --- Rule 18 (v0.9): batch reduction consistency (gated on batch presence)
  // Fires when receipt.batch is present AND loss.reduction is "mean" or
  // "sum". Asserts loss.total == reduction(loss.per_sample.values()).
  // Catches mean-vs-sum confusion structurally. Silently skips for unbatched
  // receipts.
  checkRule18BatchReduction(r, tolerance, failures)

  // --- Rule 19 (v0.9): sample-set coherence (gated on batch.sample_order)
  // When batch.sample_order is present, every ordered per-sample projection
  // used for reduction / emission / canonical digest construction MUST be
  // derived by iterating exactly that order. Missing, duplicate, or out-of-
  // order sample IDs fail. Silently skips for unbatched receipts.
  checkRule19SampleSetCoherence(r, failures)

  // --- Rule 21 (v0.9.2): classical PyTorch-style SGD momentum recurrence -+
  // sub-checks 21a (buffer_after == momentum * buffer_before + gradient) +
  // 21b (update == learning_rate * buffer_after; descent direction). Gated
  // on optimizer.name === "sgd_momentum"; silently skips for SGD/Adam/AdamW.
  // v0.9.2 ships classical PyTorch-style ONLY — Nesterov + dampening
  // reserved for v0.9.3.
  checkRule21SgdMomentumRecurrence(r, tolerance, failures)

  // --- Rule 20 (v0.9.1): optimizer-state shape consistency ----------------
  // Gated on update.optimizer.name in {adam, adamw}: asserts optimizer.state_
  // before + state_after presence + finiteness, top-level optimizer_config
  // shape + hyperparameter presence, and the SGD-must-omit invariant for
  // mixed receipts. Catches optimizer.name-vs-state-shape confusion (e.g.
  // optimizer.name='adam' but factors reference AMSGrad-only field;
  // adam.bad-amsgrad-confusion fixture).
  checkRule20OptimizerStateShape(r, failures)

  // --- Rule 21 (v0.9.2): classical PyTorch-style SGD momentum recurrence --
  // Rule 21 lands in v0.9.2; the check fires from checkRule21SgdMomentumRecurrence
  // above. Sub-checks 21a (buffer_after == momentum * buffer_before + gradient,
  // classical PyTorch-style — no dampening, no Nesterov in v0.9.2) and 21b
  // (update == learning_rate * buffer_after, descent direction). Stable
  // numbering preserved from v0.9.1's reservation; Rules 22-26 unchanged.

  // --- Rule 22 (v0.9.1): Adam moment recurrences (22a, 22b) ---------------
  // 22a: m_after == beta1 * m_before + (1 - beta1) * gradient
  // 22b: v_after == beta2 * v_before + (1 - beta2) * gradient²
  // Kingma & Ba 2014 arXiv:1412.6980 Algorithm 1 lines 9-10. Gated on
  // optimizer.name in {adam, adamw}. Catches beta-swap, m/v swap,
  // wrong-recurrence-coefficient porting bugs.
  checkRule22AdamMomentRecurrences(r, tolerance, failures)

  // --- Rule 23 (v0.9.1): Adam bias correction + t consistency -------------
  // Asserts optimizer_config.t === step_index + 1 when both present
  // (Kingma & Ba 2014 indexes t starting at 1; PyTorch state['step']
  // matches after the first .step() call). Recomputes m_hat / v_hat
  // from (state_after, beta1, beta2, t) — values used by Rule 24.
  // Bad fixtures: adam.bad-bias-correction-omitted, adam.bad-timestep-
  // off-by-one.
  checkRule23AdamBiasCorrection(r, tolerance, failures)

  // --- Rule 24 (v0.9.1): Adam/AdamW parameter update ----------------------
  // update == lr * m_hat / (sqrt(v_hat) + epsilon). Pinned epsilon
  // placement: OUTSIDE the sqrt (PyTorch convention). AdamW's decoupled
  // weight decay lives at Rule 7's AdamW branch (not here); Rule 24
  // checks the same Adam update formula for both name='adam' and
  // name='adamw'. Bad fixtures: adam.bad-epsilon-inside-sqrt,
  // adamw.bad-as-coupled-l2 (the latter mutates gradient before the
  // moment update — Rule 22 catches it first, but Rule 24 cross-fires).
  checkRule24AdamParameterUpdate(r, tolerance, failures)
  } catch (err) {
    // core-B-002 backstop: a malformed array element (or any other unexpected
    // shape the per-rule helpers dereference before their own guards) threw.
    // Convert to a typed Rule-0 structural failure so the never-throw contract
    // holds for library callers. The message names the throw so the defect is
    // diagnosable; schema validation against schemas/receipt.*.json upstream is
    // the load-bearing gate that prevents such shapes from reaching here in
    // production — this is graceful degradation for callers that bypass it.
    failures.push({
      rule: 0,
      field_path: "updates",
      stored: 0,
      recomputed: 0,
      delta: 0,
      tolerance: 0,
      message:
        `Receipt is structurally malformed: a reconciliation rule threw while ` +
        `inspecting it (${err instanceof Error ? err.message : String(err)}). ` +
        `This usually means a malformed ARRAY ELEMENT — e.g. a null/non-object ` +
        `entry in 'updates', 'optimizer.factors', or a backward signal's ` +
        `'downstream_contributions'. Run schema validation against ` +
        `schemas/receipt.v0.1.0.json or v0.2.0.json before reconciling so the ` +
        `offending field is reported precisely.`,
    })
    return { ok: false, failures }
  }

  // G-006: attach the machine-readable math-gate-skip signal to BOTH result
  // branches. When Rule 14 was skipped via the receipt's self-asserted
  // verification_state, a consumer MUST NOT read ok:true as full verification.
  //
  // PH-ENG-02: ALSO attach the rule-coverage partition (rules_evaluated /
  // gated_off) so a consumer reading a green PASS can tell which substantive
  // rules ran vs were gated off because their feature block is absent. Both are
  // ADDITIVE diagnostics computed from the receipt's feature blocks — they do
  // not change any verdict or receipt bytes. Single-receipt path → multiStep
  // false (rules 9/10/17/25/26 are gated off, a bundle being their feature).
  const coverage = classifyRuleCoverage(r, false)
  const diagnostics: ReconciliationDiagnostics = {
    ...(rule14.mathGateSkipped ? { math_gate_skipped: true, skipped_rules: [14] } : {}),
    rules_evaluated: coverage.rules_evaluated,
    gated_off: coverage.gated_off,
  }

  if (failures.length === 0) {
    return { ok: true, ...diagnostics }
  }
  return { ok: false, failures, ...diagnostics }
}

// ============================================================================
// Per-rule check helpers — each takes the receipt, tolerance policy, the
// failures accumulator, and (when relevant) the cascade-state helpers.
// Helpers push directly into `failures` and `failuresByParam` via callbacks
// rather than returning arrays so the caller's traversal order is preserved
// exactly.
//
// Every rule routes its numeric check through `applyToleranceCheck` (v0.3
// migration). The reported `tolerance` on each failure is the EFFECTIVE
// threshold (`max(atol, rtol * max(|a|, |b|))`) so failure reports stay
// informative for both the scalar (v0.1/v0.2) and object (v0.3+) policy
// shapes.
// ============================================================================

/**
 * Build the developer-facing message string for a non-finite arithmetic
 * failure. Centralized so every rule emits the same wording for the
 * same failure mode.
 */
function nonFiniteMessage(rule: number, fieldPath: string, recomputed: number, stored: number): string {
  return (
    `Non-finite arithmetic detected at ${fieldPath} (Rule ${rule}): ` +
    `recomputed=${String(recomputed)}, stored=${String(stored)}. ` +
    `Check upstream factors for NaN/Infinity.`
  )
}

/**
 * The closed set of optimizer names whose update-equation rules the reconciler
 * actually implements:
 *   - sgd          → Rule 5  (update == learning_rate * gradient)
 *   - sgd_momentum → Rule 21 (buffer recurrence + update == lr * buffer_after)
 *   - adam / adamw → Rule 24 (update == lr * m_hat / (sqrt(v_hat) + epsilon))
 *
 * G-007: any name outside this set has NO rule checking update == f(gradient),
 * so a fabricated update would pass unchecked. The recognized-optimizer gate
 * (checkRule0OptimizerRecognized) rejects unrecognized names structurally
 * rather than silently skipping the update-equation rules. When a new optimizer
 * is implemented, add its name here AND wire its update-equation rule — the two
 * MUST move together or this gate is the safety net that catches the omission.
 */
const RECOGNIZED_OPTIMIZERS = ["sgd", "sgd_momentum", "adam", "adamw"] as const

/**
 * Rule 0 (G-007): reject any receipt that names an optimizer the reconciler
 * does not recognize, on EITHER `updates[*].optimizer.name` or the top-level
 * `optimizer_config.name`.
 *
 * Why this is a soundness gate, not a nicety: the update-equation rules (5, 21,
 * 24) are dispatched BY optimizer name and each silently no-ops for names it
 * does not own. An unrecognized name therefore falls through every one of them,
 * and a fabricated `update` value is accepted — active false assurance, the
 * worst defect for this inverted threat model. Better to reject loudly than to
 * issue a green light no rule actually earned.
 *
 * Emits one Rule 0 failure per distinct offending field (the first offending
 * update index, and/or the top-level config) so the operator sees exactly where
 * the unrecognized name lives. No-ops cleanly when every name is recognized or
 * absent (an update may legitimately omit optimizer.name only if no rule needs
 * it — but in practice the schema requires it; absence is treated as
 * recognized-skip here to avoid double-reporting schema gaps).
 */
function checkRule0OptimizerRecognized(
  r: Receipt,
  failures: ReconciliationFailure[],
): void {
  const recognized = new Set<string>(RECOGNIZED_OPTIMIZERS)
  // Per-update optimizer.name. Report the FIRST offending update so the failure
  // stream stays focused; the structural failure already condemns the receipt.
  if (Array.isArray(r.updates)) {
    for (let i = 0; i < r.updates.length; i++) {
      const u = r.updates[i]
      if (!u) continue
      const name = (u as { optimizer?: { name?: unknown } }).optimizer?.name
      // A non-string name is a schema-shape problem; let schema validation own
      // it. We only condemn a present, string-but-unrecognized name here.
      if (typeof name === "string" && !recognized.has(name)) {
        failures.push({
          rule: 0,
          parameter_id: u.parameter_id,
          field_path: `updates[${i}].optimizer.name`,
          stored: 0,
          recomputed: 0,
          delta: 0,
          tolerance: 0,
          message:
            `Unrecognized optimizer.name='${name}' at updates[${i}].optimizer.name ` +
            `(parameter '${u.parameter_id}'). The reconciler implements update-equation ` +
            `rules only for {${RECOGNIZED_OPTIMIZERS.join(", ")}}; an unrecognized optimizer ` +
            `has NO rule checking update == f(gradient), so a fabricated update would pass ` +
            `unchecked. Rejecting structurally (active false assurance is the worst defect). ` +
            `Add the optimizer's update-equation rule before adding its name to the recognized set.`,
        })
        break
      }
    }
  }
  // Top-level optimizer_config.name (Adam/AdamW/sgd_momentum receipts carry it).
  const oc = readOptimizerConfig(r)
  if (oc && !recognized.has(oc.name)) {
    failures.push({
      rule: 0,
      field_path: "optimizer_config.name",
      stored: 0,
      recomputed: 0,
      delta: 0,
      tolerance: 0,
      message:
        `Unrecognized optimizer_config.name='${oc.name}'. The reconciler implements ` +
        `update-equation rules only for {${RECOGNIZED_OPTIMIZERS.join(", ")}}. An unrecognized ` +
        `optimizer has no rule checking the parameter update, so a fabricated update would pass ` +
        `unchecked — rejecting structurally.`,
    })
  }
}

/**
 * Does the receipt carry a strong OBSERVER (foreign-framework import) marker?
 * Either marker independently identifies a framework-produced trace:
 *   - attestor.import_provenance (source_format / source_hash)
 *   - source_framework (name / extractor.name)
 * Engine-authored receipts carry NEITHER. Single source of truth shared by the
 * Rule-0 provenance guard and the Rule-14 gate, so a relabeled or stripped
 * authoring_state cannot dodge the math gate while any marker survives.
 */
function hasObserverMarkers(r: Receipt): boolean {
  const ip = r.attestor?.import_provenance
  const hasImportProvenance =
    ip !== null &&
    typeof ip === "object" &&
    (typeof ip.source_format === "string" || typeof ip.source_hash === "string")
  const sf = r.source_framework
  const hasSourceFramework =
    sf !== null &&
    typeof sf === "object" &&
    (typeof sf.name === "string" ||
      (sf.extractor !== null &&
        typeof sf.extractor === "object" &&
        typeof sf.extractor.name === "string"))
  return hasImportProvenance || hasSourceFramework
}

/**
 * Rule 0 (G-013): observer-provenance consistency — close the authoring_state
 * laundering hole.
 *
 * Rule 14 (the engine-recompute differential, the ONLY math gate on
 * observer-mode imports) is GATED on
 * `fixture_status.authoring_state === "external_imported"`. An attacker holding
 * a foreign receipt with bad math could relabel `authoring_state` to anything
 * else so Rule 14 no-ops — and because an imported receipt can be internally
 * self-consistent on every per-receipt rule (1-8, 11-13), NO other rule would
 * object. The relabel would turn a REJECT into a clean PASS: the exact
 * anti-circularity failure the verifier exists to prevent.
 *
 * Two independent import markers are honored — closing the marker either of them
 * can be DELETED to dodge the gate (the G-S2 residual hole):
 *
 *   1. `attestor.import_provenance` (source_format / source_hash): the FINAL
 *      observer receipt records where it was imported from.
 *   2. `source_framework` (name / extractor): the foreign producer's identity.
 *      A receipt carrying a `source_framework` block is, by construction, a
 *      framework-produced trace — it cannot legitimately be engine-authored.
 *
 * The original guard keyed ONLY on (1). That left a laundering path: an attacker
 * could DELETE `attestor.import_provenance` (or the whole `attestor`), KEEP
 * `source_framework`, and relabel `authoring_state` to a valid engine value
 * (e.g. 'engine_generated') — dodging both this guard AND Rule 14, laundering
 * fabricated foreign forward math into a clean PASS. Treating a present
 * `source_framework` as an equally strong import marker closes that path: the
 * receipt is rejected as long as EITHER marker survives.
 *
 * If either marker is present but `authoring_state !== "external_imported"`, the
 * receipt is internally contradictory — it records a framework origin yet denies
 * being externally imported. Reject structurally.
 *
 * No mis-fire on the legit corpus:
 *   - Engine-authored goldens (mazur/xor/iris/softmax-ce/xor-per-neuron-bias)
 *     carry NEITHER an attestor NOR a `source_framework`, so this never fires.
 *   - Every legit external observer golden declares
 *     authoring_state === "external_imported", so the early-return above takes
 *     them out before the marker check.
 *   - Legit framework-trace SIDECARS are NOT reconciled as receipts (they flow
 *     through import-observer.ts, never `reconcileReceipt()`), so keying on
 *     `source_framework` here cannot mis-fire on them.
 *
 * NOTE: this guards the SCHEMA-LESS `reconcileReceipt()` export path (which does
 * not run JSON-schema validation). It is the runtime twin of the schema-level
 * provenance/authoring-state coupling and is intentionally conservative — it
 * only condemns the contradiction, never a plain engine-authored receipt.
 */
function checkRule0ObserverProvenanceConsistency(
  r: Receipt,
  failures: ReconciliationFailure[],
): void {
  const authoringState = r.fixture_status?.authoring_state
  // Fire ONLY on a PRESENT authoring_state that contradicts the import markers
  // (a deliberate relabel to a non-external value). An ABSENT authoring_state
  // (e.g. fixture_status stripped in an anti-circularity probe, or an incomplete
  // receipt) is NOT a relabel claim — it is judged by the math rules and by the
  // marker-gated Rule 14 (hasObserverMarkers), so this Rule-0 pre-check must not
  // preempt them by short-circuiting on a missing field.
  if (authoringState == null || authoringState === "external_imported") return

  const at = r.attestor
  const ip = at?.import_provenance
  const hasImportProvenance =
    ip !== null &&
    typeof ip === "object" &&
    (typeof ip.source_format === "string" ||
      typeof ip.source_hash === "string")

  // G-S2: a present `source_framework` is an equally strong import marker. A
  // foreign trace cannot legitimately deny being externally imported just
  // because the `attestor.import_provenance` tell was stripped. `name` (the
  // framework, e.g. "pytorch") OR `extractor` (the importer that produced the
  // trace) each independently mark the receipt as framework-originated. Engine-
  // authored receipts never carry a `source_framework` block at all.
  const sf = r.source_framework
  const hasSourceFramework =
    sf !== null &&
    typeof sf === "object" &&
    (typeof sf.name === "string" ||
      (sf.extractor !== null &&
        typeof sf.extractor === "object" &&
        typeof sf.extractor.name === "string"))

  if (!hasImportProvenance && !hasSourceFramework) {
    return // no strong import marker — nothing to enforce
  }

  // Name the surviving marker(s) in the diagnostic so the operator knows which
  // field condemned the receipt (helps when only one of the two is present).
  const markerNames: string[] = []
  if (hasImportProvenance) markerNames.push("attestor.import_provenance")
  if (hasSourceFramework) markerNames.push("source_framework")
  const markerList = markerNames.join(" + ")

  failures.push({
    rule: 0,
    field_path: "fixture_status.authoring_state",
    stored: 0,
    recomputed: 0,
    delta: 0,
    tolerance: 0,
    message:
      `Observer-provenance contradiction: the receipt records framework import-provenance ` +
      `(${markerList}) but fixture_status.authoring_state='${authoringState ?? "<absent>"}' ` +
      `is not 'external_imported'. An imported receipt cannot deny being externally imported — doing so ` +
      `would dodge Rule 14 (the engine-recompute math gate that fires only for external_imported ` +
      `receipts), laundering foreign bad math into a clean PASS. Set authoring_state to ` +
      `'external_imported' (so Rule 14 runs) or remove the import-provenance markers if the receipt ` +
      `is genuinely engine-authored. Csmith/CompCert anti-circularity: a receipt's self-label may ` +
      `not suppress the check that judges it.`,
  })
}

/**
 * Rule 0.9 (structural): forward-map completeness against the declared
 * topology. A Rule 0 sub-check (failure record uses `rule: 0` with "Rule 0.9"
 * in the message), gated identically to G-018's loss-component coherence and
 * mirroring Rule 14's ENG-2 forward-completeness discipline onto the NORMAL
 * per-receipt path (Rule 14 only runs for external_imported receipts).
 *
 * THE HOLE THIS CLOSES: the gated forward-side rules each iterate over the
 * forward keys they FIND and silently skip a unit they DON'T:
 *   - Rule 11 (softmax normalization): `anyMissing` → bare `return`.
 *   - Rule 0.8 (probability bounds): `if (!f || typeof f.out !== "number") continue`.
 *   - Rule 12 (cross_entropy_softmax): missing `.out` → `totalReconstructable = false`
 *     and `continue`, so neither the per-output nor the total loss is checked for it.
 * So an `engine_generated` softmax+CE receipt (Rule 14 off by design) that
 * DROPS one output unit from `forward` while keeping it declared in
 * `topology.unit_order.output` — and keeping its `loss.per_output` entry (G-018
 * stays satisfied; legitimately 0 when that unit's target is 0) — reconciles
 * ok:true even though the SURVIVING forward outputs do NOT sum to 1.0. Schema
 * validation does not catch it either: `ForwardMap` is an open
 * additionalProperties map with no per-output-unit requirement. A dropped
 * forward unit must FAIL CLOSED here, before Rules 0.8/11/12 get a chance to
 * skip it.
 *
 * The contract: when `topology.unit_order.output` is present, the forward map's
 * key set MUST EQUAL `unit_order.hidden ∪ unit_order.output` (the units that
 * carry forward activations — inputs are not in `forward`). Every such declared
 * unit must be present with BOTH a numeric `net` and a numeric `out` (mirrors
 * the schema's `ForwardUnit.required = [net, out]` and Rule 14 ENG-2's "must
 * carry BOTH"); no unit missing, no undeclared/extra unit. Hidden units get the
 * same treatment as outputs: a dropped hidden forward unit would dangle the
 * `from: "forward.h*.out"` upstream-activation provenance references that
 * Rules 4/8 resolve, so the completeness floor covers them too.
 *
 * Division of labor with Rule 14 (so the two completeness checks don't collide
 * or leave a gap): Rule 14's ENG-2 already enforces forward completeness for
 * observer-mode receipts (authoring_state === "external_imported" OR observer
 * markers present) via the engine-recompute differential. Rule 0.9 owns the
 * COMPLEMENT — engine-side / no-marker receipts, where Rule 14 no-ops "by
 * design" and the hole actually lived. The gate is the exact negation of Rule
 * 14's trigger, so an observer receipt is left for Rule 14 (its ENG-2 attributes
 * the omission to the engine recompute) rather than being short-circuited here.
 *
 * Gated identically to the rest of the unit-order-dependent behavior:
 *   - No-ops for observer-mode receipts (Rule 14 owns those — see above).
 *   - No-ops when `topology.unit_order.output` is absent or empty (v0.1 Mazur
 *     receipts declare no unit_order; byte-identical behavior for them).
 *   - A wholly-absent `forward` map under a non-empty declared output set is
 *     itself a completeness failure (every declared unit reads as missing) —
 *     the drop-the-entire-forward variant of the same omission class.
 *
 * Deterministic emission: missing-unit failures are emitted in declared order
 * (hidden then output, each in `unit_order` order); extra-key failures in
 * forward-map insertion order (`Object.keys`). Pure set/shape difference over
 * stable orders — no wall-clock, randomness, or locale formatting.
 */
function checkRule0ForwardCompleteness(
  r: Receipt,
  failures: ReconciliationFailure[],
): void {
  // DIVISION OF LABOR with Rule 14: forward-map completeness for observer-mode
  // receipts is already owned by Rule 14's ENG-2 check (engine-recompute
  // differential — "the receipt's forward key set must EQUAL the engine's
  // recomputed key set; every unit must carry BOTH net and out"). Rule 14 runs
  // whenever authoring_state === "external_imported" OR observer markers are
  // present (see the gate in checkRule14EngineRecomputeDifferential). Rule 0.9
  // owns the COMPLEMENT — the engine-side / no-marker receipts where Rule 14
  // no-ops "by design", which is EXACTLY where the hole lived (Rules 0.8/11/12
  // silently skip a dropped forward unit and nothing else re-derives the forward
  // pass). Gating on the complement keeps Rule 0.9 from short-circuiting an
  // observer receipt before Rule 14's ENG-2 differential can attribute the
  // omission to the engine recompute, while still failing the engine-side hole
  // closed.
  const authoringState = r.fixture_status?.authoring_state
  if (authoringState === "external_imported" || hasObserverMarkers(r)) return

  const unitOrder = r.topology?.unit_order
  if (!unitOrder) return
  const declaredOutput = unitOrder.output
  if (!Array.isArray(declaredOutput) || declaredOutput.length === 0) return
  const declaredHidden = Array.isArray(unitOrder.hidden) ? unitOrder.hidden : []

  // Units that carry forward activations: hidden ∪ output (inputs are not in
  // `forward`). Iterate hidden first, then output, for deterministic emission.
  const declaredForwardUnits = [...declaredHidden, ...declaredOutput]
  const declaredSet = new Set<string>(declaredForwardUnits)

  const forward = r.forward ?? {}

  // MISSING / INCOMPLETE: every declared forward unit must be present with BOTH
  // a numeric net and a numeric out. A unit absent from `forward`, or present
  // but carrying a non-numeric/absent scalar, lets Rules 0.8/11/12 skip it —
  // raise rather than skip so the omission fails closed.
  for (const unitId of declaredForwardUnits) {
    const f = forward[unitId]
    if (!f || typeof f !== "object") {
      failures.push({
        rule: 0,
        parameter_id: unitId,
        field_path: `forward.${unitId}`,
        stored: 0,
        recomputed: 0,
        delta: 0,
        tolerance: 0,
        message:
          `Rule 0.9 (forward completeness): topology.unit_order declares forward unit ${JSON.stringify(unitId)} ` +
          `but the forward map has NO entry for it. A dropped forward unit is a SELECTIVE-OMISSION laundering ` +
          `attempt — Rules 0.8/11/12 iterate only the forward keys present and silently skip a missing one, so a ` +
          `softmax+CE receipt whose surviving outputs do not sum to 1.0 would reconcile ok:true. forward's key ` +
          `set must EQUAL unit_order.hidden ∪ unit_order.output (G-018 / Rule-14 ENG-2 key-set-EQUAL discipline).`,
      })
      continue
    }
    if (typeof f.net !== "number") {
      failures.push({
        rule: 0,
        parameter_id: unitId,
        field_path: `forward.${unitId}.net`,
        stored: 0,
        recomputed: 0,
        delta: 0,
        tolerance: 0,
        message:
          `Rule 0.9 (forward completeness): forward unit ${JSON.stringify(unitId)} is missing its numeric ` +
          `net value. A forward unit must carry BOTH net and out (schema ForwardUnit.required) so neither ` +
          `escapes reconciliation by omission.`,
      })
    }
    if (typeof f.out !== "number") {
      failures.push({
        rule: 0,
        parameter_id: unitId,
        field_path: `forward.${unitId}.out`,
        stored: 0,
        recomputed: 0,
        delta: 0,
        tolerance: 0,
        message:
          `Rule 0.9 (forward completeness): forward unit ${JSON.stringify(unitId)} is missing its numeric ` +
          `out value. Rules 0.8 (probability bounds), 11 (softmax normalization), and 12 (loss formula) all ` +
          `consume forward.${unitId}.out and silently skip a non-numeric one — it must be present and numeric.`,
      })
    }
  }

  // EXTRA: a forward key that is not a declared hidden/output unit. forward
  // never carries input units, so an undeclared key is an undeclared unit
  // smuggled past the per-unit rules. Emit in insertion order for determinism.
  for (const unitId of Object.keys(forward)) {
    if (!declaredSet.has(unitId)) {
      failures.push({
        rule: 0,
        parameter_id: unitId,
        field_path: `forward.${unitId}`,
        stored: 0,
        recomputed: 0,
        delta: 0,
        tolerance: 0,
        message:
          `Rule 0.9 (forward completeness): the forward map declares unit ${JSON.stringify(unitId)} that is ` +
          `not in topology.unit_order.hidden ∪ output. forward's key set must EQUAL the declared hidden+output ` +
          `unit set (no extra/undeclared forward units).`,
      })
    }
  }
}

/**
 * Rule 0 (structural): receipt-internal cross-consistency checks that catch
 * contradictions BEFORE numeric reconciliation. Wired in v0.4.1 to close the
 * gap surfaced by v0.4's xor.bad-bias-mode-mismatch fixture.
 *
 * Checks (each gracefully no-ops when the relevant v0.2+ fields are absent,
 * so v0.1 Mazur receipts pass through cleanly):
 *
 *   0a. bias_policy.mode === "constant" but updates[] contains kind:"bias"
 *       — the policy declares biases never change, but the receipt has
 *       bias-update entries. Closes xor.bad-bias-mode-mismatch.
 *
 *   0b. bias_policy.mode === "constant" but a bias parameter's
 *       parameters_after value differs from parameters_before — same
 *       contradiction, observed at the final-state side.
 *
 *   0c. bias_policy.mode === "sgd" but the topology declares bias
 *       parameters AND updates[] contains zero kind:"bias" entries — the
 *       policy declares SGD on biases, but no bias updates were emitted.
 *
 *   0d. bias_sharing === "per_neuron" but a bias parameter's
 *       applies_to_units has length != 1 — per-neuron biases serve exactly
 *       one unit each.
 *
 *   0e. bias_sharing === "per_layer" but a bias parameter's
 *       applies_to_units length != the corresponding layer size — per-layer
 *       biases must serve every unit in their layer.
 *
 *   0f. Update.kind mismatches its parameter's role (bias kind on a weight
 *       parameter, or weight kind on a bias parameter).
 *
 *   0g. topology.{input,hidden,output}_size doesn't match
 *       unit_order.{input,hidden,output}.length.
 *
 * For all sub-checks: rule: 0, field_path identifies the contradicting
 * field, message explains the contradiction in plain English with a
 * remediation pointer.
 */
function checkRule0Structural(
  r: Receipt,
  failures: ReconciliationFailure[],
): void {
  const bp = r.bias_policy
  const topo = r.topology

  // 0a. constant mode + bias updates -----------------------------------
  if (bp?.mode === "constant" && Array.isArray(r.updates)) {
    for (let i = 0; i < r.updates.length; i++) {
      const u = r.updates[i]
      if (u && u.kind === "bias") {
        failures.push({
          rule: 0,
          parameter_id: u.parameter_id,
          field_path: `updates[${i}].kind`,
          stored: 0,
          recomputed: 0,
          delta: 0,
          tolerance: 0,
          message:
            `bias_policy.mode='constant' contradicts updates[${i}].kind='bias' on ` +
            `parameter '${u.parameter_id}'. Under mode='constant' the engine emits no ` +
            `bias-update entries (biases stay fixed). Either set bias_policy.mode='sgd' ` +
            `or remove the bias updates and restore bias parameters_after to equal ` +
            `parameters_before.`,
        })
      }
    }
  }

  // 0b. constant mode + bias parameters drifted ------------------------
  if (
    bp?.mode === "constant" &&
    topo?.parameters &&
    r.parameters_before &&
    r.parameters_after
  ) {
    for (const param of topo.parameters) {
      if (param.role === "hidden_bias" || param.role === "output_bias") {
        const before = r.parameters_before[param.id]
        const after = r.parameters_after[param.id]
        if (
          typeof before === "number" &&
          typeof after === "number" &&
          before !== after
        ) {
          failures.push({
            rule: 0,
            parameter_id: param.id,
            field_path: `parameters_after.${param.id}`,
            stored: after,
            recomputed: before,
            delta: Math.abs(after - before),
            tolerance: 0,
            message:
              `bias_policy.mode='constant' contradicts parameters_after.${param.id} ` +
              `(${after}) != parameters_before.${param.id} (${before}). Under ` +
              `mode='constant', bias parameters must be exactly equal across the step ` +
              `(tolerance=0). Either set bias_policy.mode='sgd' or restore the bias ` +
              `value.`,
          })
        }
      }
    }
  }

  // 0c. sgd mode + bias parameters declared + no bias updates ----------
  if (bp?.mode === "sgd" && topo?.parameters && Array.isArray(r.updates)) {
    const declaredBiasIds = new Set(
      topo.parameters
        .filter((p) => p.role === "hidden_bias" || p.role === "output_bias")
        .map((p) => p.id),
    )
    if (declaredBiasIds.size > 0) {
      const updatedBiasIds = new Set(
        r.updates.filter((u) => u?.kind === "bias").map((u) => u.parameter_id),
      )
      const missing: string[] = []
      for (const id of declaredBiasIds) {
        if (!updatedBiasIds.has(id)) missing.push(id)
      }
      if (missing.length > 0) {
        failures.push({
          rule: 0,
          field_path: "bias_policy.mode",
          stored: 0,
          recomputed: 0,
          delta: 0,
          tolerance: 0,
          message:
            `bias_policy.mode='sgd' declares biases are updated, but updates[] ` +
            `contains zero kind='bias' entries for declared bias parameter(s): ` +
            `${missing.join(", ")}. Either emit bias update entries or set ` +
            `bias_policy.mode='constant'.`,
        })
      }
    }
  }

  // 0d + 0e. bias_sharing vs applies_to_units length -------------------
  if (
    topo?.bias_sharing &&
    topo.parameters &&
    topo.unit_order
  ) {
    for (const param of topo.parameters) {
      if (param.role !== "hidden_bias" && param.role !== "output_bias") continue
      const layer =
        param.role === "hidden_bias"
          ? topo.unit_order.hidden
          : topo.unit_order.output
      if (!Array.isArray(layer) || !Array.isArray(param.applies_to_units)) continue
      const actual = param.applies_to_units.length
      const expected = topo.bias_sharing === "per_layer" ? layer.length : 1
      if (actual !== expected) {
        failures.push({
          rule: 0,
          parameter_id: param.id,
          field_path: `topology.parameters[id=${param.id}].applies_to_units`,
          stored: actual,
          recomputed: expected,
          delta: Math.abs(actual - expected),
          tolerance: 0,
          message:
            `topology.bias_sharing='${topo.bias_sharing}' implies bias parameter ` +
            `'${param.id}' should have applies_to_units.length === ${expected} ` +
            `(${topo.bias_sharing === "per_layer" ? "the entire layer" : "exactly one unit"}), ` +
            `got ${actual}. Either set bias_sharing='${topo.bias_sharing === "per_layer" ? "per_neuron" : "per_layer"}' ` +
            `or restructure applies_to_units to match the declared mode.`,
        })
      }
    }
  }

  // 0f. Update.kind vs parameter role ----------------------------------
  if (topo?.parameters && Array.isArray(r.updates)) {
    const roleById = new Map<string, TopologyParameter["role"]>()
    for (const p of topo.parameters) roleById.set(p.id, p.role)
    for (let i = 0; i < r.updates.length; i++) {
      const u = r.updates[i]
      if (!u) continue
      const role = roleById.get(u.parameter_id)
      if (role === undefined) continue // schema validation should have caught this
      const isBiasRole = role === "hidden_bias" || role === "output_bias"
      const isBiasKind = u.kind === "bias"
      if (u.kind !== undefined && isBiasRole !== isBiasKind) {
        failures.push({
          rule: 0,
          parameter_id: u.parameter_id,
          field_path: `updates[${i}].kind`,
          stored: 0,
          recomputed: 0,
          delta: 0,
          tolerance: 0,
          message:
            `updates[${i}].kind='${u.kind}' contradicts topology.parameters[id=${u.parameter_id}].role='${role}'. ` +
            `${isBiasRole ? "Bias-role parameters require kind='bias'" : "Weight-role parameters require kind='weight'"}. ` +
            `Either correct the update's kind or fix the parameter's role declaration.`,
        })
      }
    }
  }

  // 0.8 (v0.5). Softmax probability bounds: when topology.activation_output
  // === "softmax", each forward[output_unit].out MUST be in the inclusive
  // range [0, 1]. Softmax outputs are probabilities by construction; a
  // value outside [0, 1] is a structural impossibility for a valid receipt
  // (either a corrupted forward.out or a topology mislabeled as softmax).
  //
  // Numbered as "0.8" in docs/reconciliation.md to communicate "this is a
  // STRUCTURAL bound that precedes the numeric rules" — the failure record
  // uses rule: 0 (the structural sentinel) with the message naming "Rule
  // 0.8" so the doctrine ratchet test (which scans integer rule numbers)
  // continues to work unchanged.
  //
  // Inclusive bounds: we use [0, 1] strictly (with a small floating-point
  // slack via the numeric_policy tolerance) because the engine's softmaxVector
  // is bounded by construction within FP precision. A value of -0 or 1+ULP
  // is a Rule 0.8 violation only if it exceeds the receipt's atol.
  if (
    topo?.activation_output === "softmax" &&
    topo.unit_order &&
    Array.isArray(topo.unit_order.output) &&
    r.forward
  ) {
    // For bounds, use the receipt's atol as a one-sided slack. The hybrid
    // tolerance form (atol + rtol*max(|a|,|b|)) does not naturally express
    // "x in [a, b] within slack"; we use the atol component only here,
    // matching the convention that bounds checks are absolute-tolerance only.
    //
    // G-001 family-of-call-sites: clamp the receipt-supplied tolerance to the
    // verifier ceiling before deriving the bounds slack, so a loose atol cannot
    // widen the softmax-probability bound enough to admit an out-of-[0,1] value.
    // reconcileReceipt's ceiling guard already rejects over-ceiling receipts
    // before this runs, but checkRule0Structural reads the raw value
    // independently — route it through the same chokepoint for defense in depth.
    const { atol } = normalizeTolerance(
      clampTolerancePolicy(
        r.numeric_policy.tolerance,
        NUMERIC_TOLERANCE_CEILING,
      ).effective,
    )
    for (const oUnit of topo.unit_order.output) {
      const f = r.forward[oUnit]
      if (!f || typeof f.out !== "number") continue
      const out = f.out
      if (!Number.isFinite(out)) {
        failures.push({
          rule: 0,
          parameter_id: oUnit,
          field_path: `forward.${oUnit}.out`,
          stored: out,
          recomputed: 0,
          delta: Number.NaN,
          tolerance: 0,
          message:
            `Rule 0.8 (probability bounds): forward.${oUnit}.out is non-finite (${String(out)}). ` +
            `Under topology.activation_output='softmax' every output's .out must be a finite ` +
            `number in the closed range [0, 1].`,
        })
        continue
      }
      if (out < -atol || out > 1 + atol) {
        failures.push({
          rule: 0,
          parameter_id: oUnit,
          field_path: `forward.${oUnit}.out`,
          stored: out,
          recomputed: 0,
          delta: out < 0 ? -out : out - 1,
          tolerance: atol,
          message:
            `Rule 0.8 (probability bounds): forward.${oUnit}.out=${out} is outside [0, 1] ` +
            `(atol=${atol}). Softmax outputs are probabilities by construction; a value ` +
            `outside [0, 1] is either a corrupted forward.out or a topology mislabeled as softmax.`,
        })
      }
    }
  }

  // 0g. topology sizes vs unit_order lengths ---------------------------
  if (topo?.unit_order) {
    const checks: Array<{
      side: "input" | "hidden" | "output"
      declared: number | undefined
      actual: number | undefined
    }> = [
      { side: "input", declared: topo.input_size, actual: topo.unit_order.input?.length },
      { side: "hidden", declared: topo.hidden_size, actual: topo.unit_order.hidden?.length },
      { side: "output", declared: topo.output_size, actual: topo.unit_order.output?.length },
    ]
    for (const c of checks) {
      if (
        typeof c.declared === "number" &&
        typeof c.actual === "number" &&
        c.declared !== c.actual
      ) {
        failures.push({
          rule: 0,
          field_path: `topology.${c.side}_size`,
          stored: c.declared,
          recomputed: c.actual,
          delta: Math.abs(c.declared - c.actual),
          tolerance: 0,
          message:
            `topology.${c.side}_size=${c.declared} contradicts topology.unit_order.${c.side}.length=${c.actual}. ` +
            `These must match: the declared size is the count of unit ids in the layer.`,
        })
      }
    }
  }
}

function checkRule1(
  r: Receipt,
  tolerance: TolerancePolicy,
  failures: ReconciliationFailure[],
  recordFailure: (rule: number, parameter_id: string | undefined) => void,
): void {
  const signals = r.backward?.output_error_signals
  if (!signals || typeof signals !== "object") return
  for (const unitId of Object.keys(signals)) {
    const unit = signals[unitId]
    if (!unit || typeof unit !== "object") continue
    if (unit.product_order !== "left_to_right") {
      failures.push({
        rule: 0,
        parameter_id: unitId,
        field_path: `backward.output_error_signals.${unitId}.product_order`,
        stored: 0,
        recomputed: 0,
        delta: 0,
        tolerance: 0,
        message:
          `Unsupported product_order ${JSON.stringify(unit.product_order)} at ` +
          `backward.output_error_signals.${unitId}.product_order. v0.3 reconciler accepts only ` +
          `'left_to_right' (see docs/reconciliation.md and docs/computation-order.md).`,
      })
      continue
    }
    const factors = unit.factors
    // E-A-012 (v0.4): defense-in-depth length check. Schema guarantees
    // minItems >= 1 on factors in v0.4 (relaxed from 2 to support per-neuron
    // bias single-factor products); reject only the genuinely-empty case so
    // a malformed receipt that reaches this point surfaces as a Rule-0
    // failure instead of an out-of-bounds factors[0]! access in
    // multiplyFactorsLeftToRight.
    if (!Array.isArray(factors) || factors.length < 1) {
      failures.push({
        rule: 0,
        parameter_id: unitId,
        field_path: `backward.output_error_signals.${unitId}.factors`,
        stored: 0,
        recomputed: 0,
        delta: 0,
        tolerance: 0,
        message:
          `backward.output_error_signals.${unitId}.factors has ` +
          (Array.isArray(factors) ? `${factors.length} entries` : `non-array type ${typeof factors}`) +
          `. v0.4 receipts require >= 1 factor per output error signal (schema minItems: 1 — relaxed from v0.3's 2 to support per-neuron bias).`,
      })
      continue
    }
    const product = multiplyFactorsLeftToRight(factors)
    const stored = unit.signal_value
    const fieldPath = `backward.output_error_signals.${unitId}.signal_value`
    const check = applyToleranceCheck(product, stored, tolerance)
    if (!check.isFinite) {
      failures.push({
        rule: 1,
        parameter_id: unitId,
        field_path: fieldPath,
        stored,
        recomputed: product,
        delta: Number.NaN,
        tolerance: 0,
        factors: factors as NamedFactor[],
        product_order: "left_to_right",
        message: nonFiniteMessage(1, fieldPath, product, stored),
      })
      recordFailure(1, unitId)
      continue
    }
    if (!check.ok) {
      failures.push({
        rule: 1,
        parameter_id: unitId,
        field_path: fieldPath,
        stored,
        recomputed: product,
        delta: check.delta,
        tolerance: check.appliedTolerance,
        factors: factors as NamedFactor[],
        product_order: "left_to_right",
      })
      recordFailure(1, unitId)
    }
  }
}

function checkRule2(
  r: Receipt,
  tolerance: TolerancePolicy,
  failures: ReconciliationFailure[],
  recordFailure: (rule: number, parameter_id: string | undefined) => void,
): void {
  const signals = r.backward?.hidden_error_signals
  if (!signals || typeof signals !== "object") return
  for (const unitId of Object.keys(signals)) {
    const unit = signals[unitId]
    if (!unit || typeof unit !== "object") continue
    const contribs = unit.downstream_contributions
    if (!Array.isArray(contribs)) {
      failures.push({
        rule: 0,
        parameter_id: unitId,
        field_path: `backward.hidden_error_signals.${unitId}.downstream_contributions`,
        stored: 0,
        recomputed: 0,
        delta: 0,
        tolerance: 0,
        message:
          `backward.hidden_error_signals.${unitId}.downstream_contributions is not an array ` +
          `(got ${typeof contribs}). v0.3 receipts require an array of contribution records.`,
      })
      continue
    }
    // Rule 2a: each contribution.value == downstream_signal * weight_value.
    for (let j = 0; j < contribs.length; j++) {
      const c = contribs[j]!
      const product = c.downstream_signal * c.weight_value
      const stored = c.value
      const fieldPath = `backward.hidden_error_signals.${unitId}.downstream_contributions[${j}].value`
      const check = applyToleranceCheck(product, stored, tolerance)
      if (!check.isFinite) {
        failures.push({
          rule: 2,
          parameter_id: unitId,
          field_path: fieldPath,
          stored,
          recomputed: product,
          delta: Number.NaN,
          tolerance: 0,
          message: nonFiniteMessage(2, fieldPath, product, stored),
        })
        recordFailure(2, unitId)
        continue
      }
      if (!check.ok) {
        failures.push({
          rule: 2,
          parameter_id: unitId,
          field_path: fieldPath,
          stored,
          recomputed: product,
          delta: check.delta,
          tolerance: check.appliedTolerance,
        })
        recordFailure(2, unitId)
      }
    }
    // Rule 2b: backpropagated_sum == sum(contributions in summation_order).
    const order = unit.summation_order
    if (!Array.isArray(order)) {
      failures.push({
        rule: 0,
        parameter_id: unitId,
        field_path: `backward.hidden_error_signals.${unitId}.summation_order`,
        stored: 0,
        recomputed: 0,
        delta: 0,
        tolerance: 0,
        message:
          `backward.hidden_error_signals.${unitId}.summation_order is not an array ` +
          `(got ${typeof order}). v0.3 receipts require a declared summation_order.`,
      })
      continue
    }
    const sum = sumInOrder(contribs, order, (c) => c.from, (c) => c.value)
    const storedSum = unit.backpropagated_sum
    const fieldPath2 = `backward.hidden_error_signals.${unitId}.backpropagated_sum`
    const check2 = applyToleranceCheck(sum, storedSum, tolerance)
    if (!check2.isFinite) {
      failures.push({
        rule: 2,
        parameter_id: unitId,
        field_path: fieldPath2,
        stored: storedSum,
        recomputed: sum,
        delta: Number.NaN,
        tolerance: 0,
        message: nonFiniteMessage(2, fieldPath2, sum, storedSum),
      })
      recordFailure(2, unitId)
      continue
    }
    if (!check2.ok) {
      failures.push({
        rule: 2,
        parameter_id: unitId,
        field_path: fieldPath2,
        stored: storedSum,
        recomputed: sum,
        delta: check2.delta,
        tolerance: check2.appliedTolerance,
      })
      recordFailure(2, unitId)
    }
  }
}

function checkRule3(
  r: Receipt,
  tolerance: TolerancePolicy,
  failures: ReconciliationFailure[],
  recordFailure: (rule: number, parameter_id: string | undefined) => void,
): void {
  const signals = r.backward?.hidden_error_signals
  if (!signals || typeof signals !== "object") return
  for (const unitId of Object.keys(signals)) {
    const unit = signals[unitId]
    if (!unit || typeof unit !== "object") continue
    if (unit.product_order !== "left_to_right") {
      failures.push({
        rule: 0,
        parameter_id: unitId,
        field_path: `backward.hidden_error_signals.${unitId}.product_order`,
        stored: 0,
        recomputed: 0,
        delta: 0,
        tolerance: 0,
        message:
          `Unsupported product_order ${JSON.stringify(unit.product_order)} at ` +
          `backward.hidden_error_signals.${unitId}.product_order. v0.3 reconciler accepts only ` +
          `'left_to_right' (see docs/reconciliation.md and docs/computation-order.md).`,
      })
      continue
    }
    const bp = unit.backpropagated_sum
    const ad = unit.activation_derivative
    // Rule 3 uses the same multiplyFactorsLeftToRight primitive for
    // consistency with Rules 1 and 4 — the operand decomposition then
    // matches the canonical docs-style factors block.
    const operands: NamedFactor[] = [
      { name: "backpropagated_sum", value: bp },
      { name: "activation_derivative", value: ad },
    ]
    const product = multiplyFactorsLeftToRight(operands)
    const stored = unit.signal_value
    const fieldPath = `backward.hidden_error_signals.${unitId}.signal_value`
    const check = applyToleranceCheck(product, stored, tolerance)
    if (!check.isFinite) {
      failures.push({
        rule: 3,
        parameter_id: unitId,
        field_path: fieldPath,
        stored,
        recomputed: product,
        delta: Number.NaN,
        tolerance: 0,
        factors: operands,
        product_order: "left_to_right",
        message: nonFiniteMessage(3, fieldPath, product, stored),
      })
      recordFailure(3, unitId)
      continue
    }
    if (!check.ok) {
      failures.push({
        rule: 3,
        parameter_id: unitId,
        field_path: fieldPath,
        stored,
        recomputed: product,
        delta: check.delta,
        tolerance: check.appliedTolerance,
        factors: operands,
        product_order: "left_to_right",
      })
      recordFailure(3, unitId)
    }
  }
}

function checkRule4(
  r: Receipt,
  tolerance: TolerancePolicy,
  failures: ReconciliationFailure[],
  recordFailure: (rule: number, parameter_id: string | undefined) => void,
): void {
  for (let i = 0; i < r.updates.length; i++) {
    const update = r.updates[i]!
    if (update.optimizer.product_order !== "left_to_right") {
      // E-A-003: unsupported product_order is reported as a typed Rule-0
      // failure rather than thrown, so callers see it in the same stream
      // as math failures.
      failures.push({
        rule: 0,
        parameter_id: update.parameter_id,
        field_path: `updates[${i}].optimizer.product_order`,
        stored: 0,
        recomputed: 0,
        delta: 0,
        tolerance: 0,
        message:
          `Unsupported product_order ${JSON.stringify(update.optimizer.product_order)} at ` +
          `updates[${i}].optimizer.product_order. v0.3 reconciler accepts only 'left_to_right' ` +
          `(see docs/reconciliation.md and docs/computation-order.md).`,
      })
      continue
    }
    const factors = update.optimizer.factors
    // E-A-012 (v0.4): defense-in-depth length check. Schema guarantees
    // minItems >= 1 on factors in v0.4 (relaxed from 2 to support per-neuron
    // bias single-factor SGD updates — gradient = signal_u for the bias
    // parameter). Reject only the genuinely-empty case; a single-factor
    // array is multiplied correctly by multiplyFactorsLeftToRight (which
    // returns factors[0].value when the array has one entry).
    if (!Array.isArray(factors) || factors.length < 1) {
      failures.push({
        rule: 0,
        parameter_id: update.parameter_id,
        field_path: `updates[${i}].optimizer.factors`,
        stored: 0,
        recomputed: 0,
        delta: 0,
        tolerance: 0,
        message:
          `updates[${i}].optimizer.factors has ` +
          (Array.isArray(factors) ? `${factors.length} entries` : `non-array type ${typeof factors}`) +
          `. v0.4 receipts require >= 1 factor per optimizer (schema minItems: 1 — relaxed from v0.3's 2 to support per-neuron bias).`,
      })
      continue
    }
    // E-A-008: factor multiplication is delegated to the exported helper
    // so the order is named (multiplyFactorsLeftToRight) rather than
    // implicit, and tests can compare it against multiplyFactorsRightToLeft
    // to prove product_order is load-bearing.
    const product = multiplyFactorsLeftToRight(factors)
    const stored = update.gradient
    const fieldPath = `updates[${i}].gradient`
    // E-A-001: NaN-poisoning guard. applyToleranceCheck returns
    // isFinite: false when either input or the computed delta is
    // non-finite, so a non-finite product or stored gradient surfaces as
    // a Rule 4 failure with delta: NaN (never a silent pass).
    const check = applyToleranceCheck(product, stored, tolerance)
    if (!check.isFinite) {
      failures.push({
        rule: 4,
        parameter_id: update.parameter_id,
        field_path: fieldPath,
        stored,
        recomputed: product,
        delta: Number.NaN,
        tolerance: 0,
        factors: factors as NamedFactor[],
        product_order: "left_to_right",
        message: nonFiniteMessage(4, fieldPath, product, stored),
      })
      recordFailure(4, update.parameter_id)
      continue
    }
    if (!check.ok) {
      failures.push({
        rule: 4,
        parameter_id: update.parameter_id,
        field_path: fieldPath,
        stored,
        recomputed: product,
        delta: check.delta,
        tolerance: check.appliedTolerance,
        factors: factors as NamedFactor[],
        product_order: "left_to_right",
      })
      recordFailure(4, update.parameter_id)
    }
  }
}

function checkRule5(
  r: Receipt,
  tolerance: TolerancePolicy,
  failures: ReconciliationFailure[],
  recordFailure: (rule: number, parameter_id: string | undefined) => void,
  priorFailureRule: (parameter_id: string | undefined, candidates: readonly number[]) => number | undefined,
): void {
  // v0.13 — SGD coupled-L2 weight decay (Rule 7 third branch). For plain SGD
  // (name === "sgd") with optimizer_config.weight_decay > 0, the update folds
  // the decay into the effective descent gradient: grad_eff = gradient - wd*param.
  // wd === 0 (or absent / non-sgd) → no change, byte-equal to the no-decay path.
  const coupledWd = sgdFamilyCoupledL2WeightDecay(r)
  for (let i = 0; i < r.updates.length; i++) {
    const update = r.updates[i]!
    // v0.9.1 — Rule 5 GATED OFF for non-SGD optimizers (Adam/AdamW). The
    // SGD update equation (update == lr * gradient) does NOT hold for
    // Adam (update == lr * m_hat / (sqrt(v_hat) + epsilon)) or AdamW
    // (same as Adam; decoupled weight decay lives at Rule 7). Rule 24
    // checks the Adam/AdamW update formula directly; forcing Rule 5 to
    // dispatch would either dilute its single-equation trust narrative
    // or produce false-positive failures. Per user lock: "Rule 5: gate
    // it off for non-SGD. Do not force Adam through the SGD update
    // equation." sgd_momentum is handled by Rule 21 (incl. its own
    // coupled-L2 fold), so it is also skipped here.
    const optimizerName = (update as { optimizer?: { name?: unknown } }).optimizer?.name
    if (optimizerName !== undefined && optimizerName !== "sgd") {
      continue
    }
    // Rule 5 uses STORED gradient and STORED learning_rate so each rule
    // has independent attribution — a Rule 4 failure does not silently
    // change Rule 5's recomputed value. Cascade detection labels the
    // root cause via cascade_of_rule.
    const lr = update.optimizer.learning_rate
    const grad = update.gradient
    // v0.13 — coupled L2: grad_eff = gradient - wd*weight_before. The stored
    // `gradient` field is the BASE loss gradient (Rule 4 checks it against the
    // factors); the decay enters only the update derivation here. grad_eff ===
    // grad when coupledWd === 0 (byte-equal to the no-decay path).
    const gradEff = grad - coupledWd * update.weight_before
    const recomputed = lr * gradEff
    const stored = update.update
    const fieldPath = `updates[${i}].update`
    const check = applyToleranceCheck(recomputed, stored, tolerance)
    if (!check.isFinite) {
      const cascade = priorFailureRule(update.parameter_id, [4])
      const fail: ReconciliationFailure = {
        rule: 5,
        parameter_id: update.parameter_id,
        field_path: fieldPath,
        stored,
        recomputed,
        delta: Number.NaN,
        tolerance: 0,
        message: nonFiniteMessage(5, fieldPath, recomputed, stored),
      }
      if (cascade !== undefined) fail.cascade_of_rule = cascade
      failures.push(fail)
      recordFailure(5, update.parameter_id)
      continue
    }
    if (!check.ok) {
      const cascade = priorFailureRule(update.parameter_id, [4])
      const fail: ReconciliationFailure = {
        rule: 5,
        parameter_id: update.parameter_id,
        field_path: fieldPath,
        stored,
        recomputed,
        delta: check.delta,
        tolerance: check.appliedTolerance,
      }
      if (cascade !== undefined) fail.cascade_of_rule = cascade
      failures.push(fail)
      recordFailure(5, update.parameter_id)
    }
  }
}

function checkRule6(
  r: Receipt,
  tolerance: TolerancePolicy,
  failures: ReconciliationFailure[],
  recordFailure: (rule: number, parameter_id: string | undefined) => void,
  priorFailureRule: (parameter_id: string | undefined, candidates: readonly number[]) => number | undefined,
): void {
  // v0.9.1 — top-level optimizer_config.weight_decay needed for AdamW branch
  // (decoupled weight decay applied at the parameter step; see Rule 7's
  // AdamW branch and Loshchilov & Hutter 2017 arXiv:1711.05101 Alg 2 line 12).
  const ocWd = (r as { optimizer_config?: { weight_decay?: unknown } }).optimizer_config
    ?.weight_decay
  for (let i = 0; i < r.updates.length; i++) {
    const update = r.updates[i]!
    const before = update.weight_before
    const upd = update.update
    // v0.9.1 — AdamW branch on Rule 6 (same shape as Rule 7's AdamW branch):
    // weight_after = (1 - lr*wd) * weight_before + update, NOT weight_before + update.
    const uOptName = (update as { optimizer?: { name?: unknown } }).optimizer?.name
    let recomputed: number
    if (uOptName === "adamw" && typeof ocWd === "number" && Number.isFinite(ocWd) && ocWd >= 0) {
      const lr = update.optimizer.learning_rate
      recomputed = (1 - lr * ocWd) * before + upd
    } else {
      recomputed = before + upd
    }
    const stored = update.weight_after
    const fieldPath = `updates[${i}].weight_after`
    const check = applyToleranceCheck(recomputed, stored, tolerance)
    if (!check.isFinite) {
      const cascade = priorFailureRule(update.parameter_id, [4, 5])
      const fail: ReconciliationFailure = {
        rule: 6,
        parameter_id: update.parameter_id,
        field_path: fieldPath,
        stored,
        recomputed,
        delta: Number.NaN,
        tolerance: 0,
        message: nonFiniteMessage(6, fieldPath, recomputed, stored),
      }
      if (cascade !== undefined) fail.cascade_of_rule = cascade
      failures.push(fail)
      recordFailure(6, update.parameter_id)
      continue
    }
    if (!check.ok) {
      const cascade = priorFailureRule(update.parameter_id, [4, 5])
      const fail: ReconciliationFailure = {
        rule: 6,
        parameter_id: update.parameter_id,
        field_path: fieldPath,
        stored,
        recomputed,
        delta: check.delta,
        tolerance: check.appliedTolerance,
      }
      if (cascade !== undefined) fail.cascade_of_rule = cascade
      failures.push(fail)
      recordFailure(6, update.parameter_id)
    }
  }
}

function checkRule7(
  r: Receipt,
  tolerance: TolerancePolicy,
  failures: ReconciliationFailure[],
  recordFailure: (rule: number, parameter_id: string | undefined) => void,
  priorFailureRule: (parameter_id: string | undefined, candidates: readonly number[]) => number | undefined,
): void {
  const after = r.parameters_after
  const before = r.parameters_before
  if (!after || typeof after !== "object") return
  if (!before || typeof before !== "object") return
  // Build update lookup by parameter_id. v0.2 supports at most one update
  // per parameter (single-step SGD); v0.3+ multi-step will require summing.
  const updatesById = new Map<string, Update>()
  for (const u of r.updates) {
    updatesById.set(u.parameter_id, u)
  }
  const biasMode = r.bias_policy?.mode

  // Iterate deterministically in parameters_after key order.
  for (const paramId of Object.keys(after)) {
    const storedAfter = after[paramId]
    const beforeVal = before[paramId]
    if (typeof storedAfter !== "number") {
      failures.push({
        rule: 0,
        parameter_id: paramId,
        field_path: `parameters_after.${paramId}`,
        stored: 0,
        recomputed: 0,
        delta: 0,
        tolerance: 0,
        message:
          `parameters_after.${paramId} is not a number (got ${typeof storedAfter}). ` +
          `Run schema validation against schemas/receipt.v0.1.0.json or v0.2.0.json before reconciling.`,
      })
      continue
    }
    if (typeof beforeVal !== "number") {
      failures.push({
        rule: 0,
        parameter_id: paramId,
        field_path: `parameters_before.${paramId}`,
        stored: 0,
        recomputed: 0,
        delta: 0,
        tolerance: 0,
        message:
          `parameters_before.${paramId} is missing or not a number (got ${typeof beforeVal}). ` +
          `Cannot reconcile parameters_after.${paramId} without it.`,
      })
      continue
    }
    const u = updatesById.get(paramId)
    if (u !== undefined) {
      // v0.9.1 — AdamW branch. When this update's optimizer.name === "adamw",
      // the parameter step is `(1 - lr*wd) * before + update` (Loshchilov &
      // Hutter 2017 arXiv:1711.05101 Alg 2 line 12) — decoupled weight decay
      // applied directly to the parameter at the parameter-update step, NOT
      // folded into the gradient (the coupled-L2 alternative). For SGD and
      // Adam, the parameter step stays `before + update` (no decoupled-decay
      // term in the parameter equation; Adam decoupling-vs-coupling is moot
      // because Adam has no weight_decay hyperparameter).
      const uOptName = (u as { optimizer?: { name?: unknown } }).optimizer?.name
      let recomputed: number
      if (uOptName === "adamw") {
        const lr = u.optimizer.learning_rate
        // weight_decay lives in the top-level optimizer_config block on
        // receipt.v0.5.0 (single source of truth for hyperparameters).
        const ocWd = (r as { optimizer_config?: { weight_decay?: unknown } })
          .optimizer_config?.weight_decay
        if (typeof ocWd !== "number" || !Number.isFinite(ocWd) || ocWd < 0) {
          failures.push({
            rule: 7,
            parameter_id: paramId,
            field_path: `optimizer_config.weight_decay`,
            stored: 0,
            recomputed: 0,
            delta: 0,
            tolerance: 0,
            message:
              `Rule 7 AdamW branch: update.optimizer.name === 'adamw' on ${paramId} but ` +
              `optimizer_config.weight_decay is missing or invalid (got ${String(ocWd)}). ` +
              `AdamW requires weight_decay in the top-level optimizer_config to verify the ` +
              `decoupled weight-decay term '(1 - lr*wd) * weight_before + update' ` +
              `(Loshchilov & Hutter 2017 arXiv:1711.05101 Alg 2 line 12). ` +
              `Hint: this is the decoupled-vs-coupled-L2 distinction — coupled L2 ` +
              `folds wd into the gradient (rejected by Rule 24 AdamW branch), ` +
              `decoupled applies wd to the parameter directly.`,
          })
          recordFailure(7, paramId)
          continue
        }
        recomputed = (1 - lr * ocWd) * beforeVal + u.update
      } else {
        // SGD and Adam: stored == before + stored update (use STORED update so
        // each rule attributes independently; cascade names Rule 4/5/6 if any
        // fired first on this parameter).
        recomputed = beforeVal + u.update
      }
      const fieldPath = `parameters_after.${paramId}`
      const check = applyToleranceCheck(recomputed, storedAfter, tolerance)
      if (!check.isFinite) {
        const cascade = priorFailureRule(paramId, [4, 5, 6])
        const fail: ReconciliationFailure = {
          rule: 7,
          parameter_id: paramId,
          field_path: fieldPath,
          stored: storedAfter,
          recomputed,
          delta: Number.NaN,
          tolerance: 0,
          message: nonFiniteMessage(7, fieldPath, recomputed, storedAfter),
        }
        if (cascade !== undefined) fail.cascade_of_rule = cascade
        failures.push(fail)
        recordFailure(7, paramId)
        continue
      }
      if (!check.ok) {
        const cascade = priorFailureRule(paramId, [4, 5, 6])
        const fail: ReconciliationFailure = {
          rule: 7,
          parameter_id: paramId,
          field_path: fieldPath,
          stored: storedAfter,
          recomputed,
          delta: check.delta,
          tolerance: check.appliedTolerance,
        }
        if (cascade !== undefined) fail.cascade_of_rule = cascade
        failures.push(fail)
        recordFailure(7, paramId)
      }
    } else {
      // Parameter not in updates. Branch on bias_policy.mode:
      //   - "constant": parameters_after[id] === parameters_before[id]
      //     EXACTLY (zero-delta requirement; tolerance does not apply).
      //   - anything else: underdetermined — refuse to certify (Rule 0).
      if (biasMode === "constant") {
        if (storedAfter !== beforeVal) {
          failures.push({
            rule: 7,
            parameter_id: paramId,
            field_path: `parameters_after.${paramId}`,
            stored: storedAfter,
            recomputed: beforeVal,
            // For zero-delta failures, the "delta" is just the difference;
            // tolerance is meaningfully zero (no slack permitted).
            delta: Math.abs(storedAfter - beforeVal),
            tolerance: 0,
          })
          recordFailure(7, paramId)
        }
      } else {
        failures.push({
          rule: 0,
          parameter_id: paramId,
          field_path: `parameters_after.${paramId}`,
          stored: 0,
          recomputed: 0,
          delta: 0,
          tolerance: 0,
          message:
            `Underdetermined: parameter not in updates and bias_policy.mode is not 'constant' ` +
            `(got '${biasMode ?? "undefined"}'). v0.3 reconciler cannot certify this combination.`,
        })
      }
    }
  }
}

function checkRule8(
  r: Receipt,
  tolerance: TolerancePolicy,
  failures: ReconciliationFailure[],
): void {
  // Walk every NamedFactor with a `from` field that looks like a path.
  // Per docs/reconciliation.md, the NamedFactor sites are:
  //   - backward.output_error_signals[*].factors[*]
  //   - updates[*].optimizer.factors[*]
  // The downstream_contributions[*].from on hidden_error_signals is a
  // UNIT NAME (e.g. "o1"), not a path, so v0.2 skips provenance checks
  // there. (The contribution's value provenance is implicitly checked by
  // Rule 2a — contribution.value == downstream_signal * weight_value.)
  const outputSignals = r.backward?.output_error_signals
  if (outputSignals && typeof outputSignals === "object") {
    for (const unitId of Object.keys(outputSignals)) {
      const unit = outputSignals[unitId]
      if (!unit || typeof unit !== "object") continue
      const factors = unit.factors
      if (!Array.isArray(factors)) continue
      for (let j = 0; j < factors.length; j++) {
        const f = factors[j]!
        if (typeof f.from !== "string" || f.from.length === 0) continue
        const fieldPath = `backward.output_error_signals.${unitId}.factors[${j}].value`
        rule8CheckOne(r, f, fieldPath, unitId, tolerance, failures)
      }
    }
  }
  for (let i = 0; i < r.updates.length; i++) {
    const update = r.updates[i]!
    const factors = update.optimizer?.factors
    if (!Array.isArray(factors)) continue
    for (let j = 0; j < factors.length; j++) {
      const f = factors[j]!
      if (typeof f.from !== "string" || f.from.length === 0) continue
      const fieldPath = `updates[${i}].optimizer.factors[${j}].value`
      rule8CheckOne(r, f, fieldPath, update.parameter_id, tolerance, failures)
    }
  }
}

function rule8CheckOne(
  r: Receipt,
  factor: Factor,
  factorPath: string,
  parameter_id: string | undefined,
  tolerance: TolerancePolicy,
  failures: ReconciliationFailure[],
): void {
  // Rule 8 names the provenance path (factor.from) as the field_path on
  // failure — the failure is "this factor claims to mirror that path, but
  // doesn't." `factorPath` (the factor's own location in the receipt) is
  // recorded in the `message` so callers can locate the source factor too,
  // but the load-bearing identifier for Rule 8 is the from-path: a
  // downstream tool aggregating provenance failures groups by the path
  // being referenced, not by every consumer site.
  const fromPath = factor.from!
  const resolved = resolvePath(r, fromPath)
  if (!resolved.found) {
    failures.push({
      rule: 8,
      parameter_id,
      field_path: fromPath,
      stored: factor.value,
      recomputed: Number.NaN,
      delta: Number.NaN,
      tolerance: 0,
      message:
        `Provenance path ${JSON.stringify(fromPath)} could not be resolved (referenced from ${factorPath}): ${resolved.reason}.`,
    })
    return
  }
  const stored = factor.value
  const recomputed = resolved.value
  const check = applyToleranceCheck(recomputed, stored, tolerance)
  if (!check.isFinite) {
    failures.push({
      rule: 8,
      parameter_id,
      field_path: fromPath,
      stored,
      recomputed,
      delta: Number.NaN,
      tolerance: 0,
      message: nonFiniteMessage(8, fromPath, recomputed, stored),
    })
    return
  }
  if (!check.ok) {
    failures.push({
      rule: 8,
      parameter_id,
      field_path: fromPath,
      stored,
      recomputed,
      delta: check.delta,
      tolerance: check.appliedTolerance,
    })
  }
}

// ============================================================================
// v0.3 multi-step rules: Rule 9 (parameter chain) + Rule 10 (trace identity).
// These fire from reconcileMultiStep against a sequence of receipts in a
// training run. They are NOT run by reconcileReceipt — single-receipt verify
// paths skip them so `bp verify mazur` / `bp verify general` are not muddied
// with multi-step assertions that don't apply.
// ============================================================================

/**
 * Rule 9: Multi-step parameter chain.
 *
 * For receipt at `step_index = N` (N > 0), `parameters_before` MUST equal
 * the PRIOR receipt's `parameters_after` (within the receipt's
 * `numeric_policy.tolerance`).
 *
 * Single-step receipts (`step_index = 0` or absent) SKIP this rule — chain
 * integrity is only defined across step boundaries.
 *
 * Called by `reconcileMultiStep(receipts)` — NOT by `reconcileReceipt()`
 * which works on one receipt at a time. The caller passes adjacent pairs:
 * `checkRule9(receipts[i], receipts[i-1], policy)` for i in [1, N).
 *
 * @param current   The current step's receipt (with `parameters_before`).
 * @param prior     The prior step's receipt (with `parameters_after`).
 * @param tolerance The tolerance policy from the CURRENT receipt's
 *                  `numeric_policy.tolerance`. Multi-step receipts inherit
 *                  the per-receipt policy — there is no separate
 *                  cross-step tolerance.
 * @returns         Zero or more failures (one per parameter that
 *                  disagrees beyond tolerance). Returns an empty array
 *                  when the chain is intact.
 */
export function checkRule9(
  current: unknown,
  prior: unknown,
  tolerance: TolerancePolicy,
): ReconciliationFailure[] {
  const failures: ReconciliationFailure[] = []
  if (current === null || typeof current !== "object") return failures
  if (prior === null || typeof prior !== "object") return failures
  const cur = current as { parameters_before?: Record<string, number> }
  const prv = prior as { parameters_after?: Record<string, number> }
  if (!cur.parameters_before || typeof cur.parameters_before !== "object") return failures
  if (!prv.parameters_after || typeof prv.parameters_after !== "object") return failures
  for (const paramId of Object.keys(cur.parameters_before)) {
    const before = cur.parameters_before[paramId]
    const after = prv.parameters_after[paramId]
    // Defense-in-depth: skip parameters that aren't present in both sides
    // as numbers — schema validation should catch this upstream, but a
    // malformed receipt that reaches Rule 9 shouldn't crash the run.
    if (typeof before !== "number" || typeof after !== "number") continue
    const check = applyToleranceCheck(before, after, tolerance)
    if (!check.isFinite) {
      failures.push({
        rule: 9,
        parameter_id: paramId,
        field_path: `parameters_before.${paramId}`,
        stored: before,
        recomputed: after,
        delta: Number.NaN,
        tolerance: 0,
        message:
          `Multi-step chain non-finite value at parameters_before.${paramId}: ` +
          `before=${String(before)}, prior parameters_after=${String(after)}. ` +
          `Check upstream factors for NaN/Infinity.`,
      })
      continue
    }
    if (!check.ok) {
      failures.push({
        rule: 9,
        parameter_id: paramId,
        field_path: `parameters_before.${paramId}`,
        stored: before,
        // "recomputed" here = "value from prior step's parameters_after";
        // the field name keeps the quartet shape uniform across rules so
        // the CLI can render every failure with one template.
        recomputed: after,
        delta: check.delta,
        tolerance: check.appliedTolerance,
        message:
          `Multi-step chain violation: parameters_before.${paramId} ` +
          `disagrees with prior step's parameters_after.${paramId} ` +
          `(delta=${check.delta}, tolerance=${check.appliedTolerance}).`,
      })
    }
  }
  return failures
}

/**
 * Rule 10: Trace identity + step ordering.
 *
 * For a sequence of receipts in a multi-step training run:
 *   - All receipts MUST share the same `trace_id`.
 *   - `step_index` MUST be sequential (0, 1, 2, ..., N-1) — monotonic AND
 *     dense. Gaps, reorderings, and duplicates all fire.
 *
 * Receipts without `trace_id` are exempt (single-step usage). A mixed
 * sequence where the FIRST receipt has no trace_id is treated as the
 * single-step legacy case — the entire sequence is exempt.
 *
 * Note: stored/recomputed for Rule 10 are non-numeric in the trace_id
 * case (they're strings). The field types still match (we cast to `any`).
 * CLI renderers SHOULD branch on `rule === 10` to render the trace_id
 * comparison sensibly; the `message` field carries a human-readable
 * description in either case.
 *
 * @param receipts The full ordered sequence of receipts in the training
 *                 run (typically the parsed lines of a multi-record
 *                 JSONL file). An empty array passes trivially.
 */
export function checkRule10(receipts: ReadonlyArray<unknown>): ReconciliationFailure[] {
  const failures: ReconciliationFailure[] = []
  if (receipts.length === 0) return failures
  const first = receipts[0]
  if (first === null || typeof first !== "object") return failures
  const expectedTraceId = (first as { trace_id?: unknown }).trace_id
  // Single-step exemption: a first receipt without trace_id signals legacy
  // single-step usage; the whole sequence is exempt from Rule 10.
  if (expectedTraceId === undefined) return failures

  for (let i = 0; i < receipts.length; i++) {
    const r = receipts[i]
    if (r === null || typeof r !== "object") continue
    const rr = r as { trace_id?: unknown; step_index?: unknown }
    if (rr.trace_id !== expectedTraceId) {
      failures.push({
        rule: 10,
        field_path: `receipts[${i}].trace_id`,
        // String values cast through `any` so the numeric quartet type
        // still matches — CLI renderers branch on rule === 10 to format.
        stored: rr.trace_id as unknown as number,
        recomputed: expectedTraceId as unknown as number,
        delta: 0,
        tolerance: 0,
        message:
          `Trace ID mismatch at receipt ${i}: expected ${JSON.stringify(expectedTraceId)}, ` +
          `got ${JSON.stringify(rr.trace_id ?? "(undefined)")}. All receipts in a multi-step ` +
          `training run must share trace_id.`,
      })
    }
    if (rr.step_index !== i) {
      const observed = typeof rr.step_index === "number" ? rr.step_index : -1
      failures.push({
        rule: 10,
        field_path: `receipts[${i}].step_index`,
        stored: observed,
        recomputed: i,
        delta: Math.abs(observed - i),
        tolerance: 0,
        message:
          `step_index gap or reorder at receipt ${i}: expected ${i}, ` +
          `got ${JSON.stringify(rr.step_index ?? "(undefined)")}. Multi-step receipts must be ` +
          `0-indexed, monotonic, and dense (no gaps, no duplicates, no reorderings).`,
      })
    }
  }
  return failures
}

/**
 * Reconcile a sequence of receipts from a multi-step training run.
 *
 * Two-phase validation:
 *   1. For each receipt, run Rules 1-8 (per-receipt math correctness)
 *      via `reconcileReceipt`. Failures are prefixed with `receipts[i].`
 *      in their `field_path` so the multi-record output unambiguously
 *      locates each failure to a specific step.
 *   2. Across adjacent pairs, run Rule 9 (parameter chain). Across the
 *      entire sequence, run Rule 10 (trace identity + step_index
 *      sequencing).
 *
 * Returns the union of all failures from both phases. An empty sequence
 * passes trivially (`{ ok: true }`); a single-receipt sequence runs
 * Rules 1-8 only (Rule 9 has no prior step; Rule 10 is exempt when the
 * first receipt has no trace_id, or fires if step_index !== 0 when it
 * does).
 *
 * @param receipts  The ordered sequence of receipts in the training run
 *                  (typically the parsed lines of a multi-record JSONL
 *                  file, e.g. `fixtures/xor.golden.jsonl`).
 * @returns         `{ ok: true }` if every implemented rule passes across
 *                  the full sequence, OR `{ ok: false; failures: [...] }`
 *                  listing every failure found across both phases. The
 *                  failures array is never empty when `ok` is false.
 *
 * @example
 *   import { reconcileMultiStep, parseReceiptJsonl } from "@mcptoolshop/backprop-trace";
 *   import { readFileSync } from "node:fs";
 *
 *   const parsed = parseReceiptJsonl(readFileSync("training-run.jsonl", "utf-8"));
 *   if (!parsed.ok) throw new Error(parsed.error.message);
 *   const result = reconcileMultiStep(parsed.receipts);
 *   if (!result.ok) {
 *     for (const f of result.failures) {
 *       console.error(`Rule ${f.rule} at ${f.field_path}: ${f.message ?? ""}`);
 *     }
 *     process.exit(1);
 *   }
 */
export const MAX_MULTI_STEP_RECEIPTS = 10_000

export type ReconcileMultiStepOptions = {
  /** Precomputed per-record reconciliation results (same length and order as receipts) to avoid running reconcileReceipt twice. */
  precomputedPerRecord?: ReadonlyArray<ReconciliationResult>
  /** Maximum number of receipts accepted in a single multi-step bundle (default: MAX_MULTI_STEP_RECEIPTS). */
  maxReceipts?: number
}

function findUnemittedFieldDiff(
  input: unknown,
  emitted: unknown,
  path: string,
): string | null {
  if (input === emitted) return null
  if (typeof input === "number" && typeof emitted === "number") {
    if (Object.is(input, emitted) || input === emitted) return null
    try {
      if (Number(formatNumberForEngine(input)) === emitted) return null
    } catch {
      // Fall through to report canonical divergence.
    }
    return `${path || "<root>"}: value diverged during canonical emission`
  }
  if (
    input === null ||
    emitted === null ||
    typeof input !== "object" ||
    typeof emitted !== "object"
  ) {
    return `${path || "<root>"}: value diverged during canonical emission`
  }
  if (Array.isArray(input)) {
    if (!Array.isArray(emitted) || input.length !== emitted.length) {
      return `${path || "<root>"}: array length diverged during canonical emission`
    }
    for (let i = 0; i < input.length; i += 1) {
      const diff = findUnemittedFieldDiff(input[i], emitted[i], `${path}[${i}]`)
      if (diff !== null) return diff
    }
    return null
  }
  if (Array.isArray(emitted)) {
    return `${path || "<root>"}: object diverged to array during canonical emission`
  }
  const inObj = input as Record<string, unknown>
  const outObj = emitted as Record<string, unknown>
  const isPostUpdateForward =
    path === "post_update_forward" || path.endsWith(".post_update_forward")
  if (
    isPostUpdateForward &&
    typeof inObj.units === "object" &&
    inObj.units !== null &&
    !Array.isArray(inObj.units) &&
    !Object.prototype.hasOwnProperty.call(outObj, "units")
  ) {
    const flattened: Record<string, unknown> = {}
    for (const [k, v] of Object.entries(inObj)) {
      if (k !== "units" && v !== undefined) flattened[k] = v
    }
    for (const [uKey, uVal] of Object.entries(inObj.units as Record<string, unknown>)) {
      if (uVal !== undefined) flattened[uKey] = uVal
    }
    return findUnemittedFieldDiff(flattened, outObj, path)
  }
  const isOptimizerConfig =
    path === "optimizer_config" || path.endsWith(".optimizer_config")
  const isReceiptRoot = path === "" || /^receipts\[\d+\]$/.test(path)
  for (const key of Object.keys(inObj)) {
    const val = inObj[key]
    if (val === undefined) continue
    const childPath = path ? `${path}.${key}` : key
    if (!Object.prototype.hasOwnProperty.call(outObj, key)) {
      if (
        isOptimizerConfig &&
        ((key === "nesterov" && val === false) ||
          (key === "dampening" && val === 0))
      ) {
        continue
      }
      if (
        isReceiptRoot &&
        key === "helper" &&
        (inObj.fixture_status as { authoring_state?: unknown } | undefined)?.authoring_state ===
          "external_imported" &&
        inObj.source_framework !== undefined
      ) {
        continue
      }
      return `${childPath}: unemitted field dropped during canonical emission`
    }
    const diff = findUnemittedFieldDiff(val, outObj[key], childPath)
    if (diff !== null) return diff
  }
  return null
}

export function reconcileMultiStep(
  receipts: ReadonlyArray<unknown>,
  opts?: ReconcileMultiStepOptions,
): ReconciliationResult {
  const maxReceipts = opts?.maxReceipts ?? MAX_MULTI_STEP_RECEIPTS
  if (receipts.length > maxReceipts) {
    return {
      ok: false,
      failures: [
        {
          rule: 0,
          field_path: "receipts",
          stored: receipts.length,
          recomputed: maxReceipts,
          delta: receipts.length - maxReceipts,
          tolerance: 0,
          message: `Receipt count ${receipts.length} exceeds multi-step verifier limit of ${maxReceipts}.`,
        },
      ],
    }
  }

  const failures: ReconciliationFailure[] = []
  // FIX-1: aggregate the per-record math-gate-skip signal across the bundle.
  // reconcileReceipt returns math_gate_skipped/skipped_rules when a record
  // self-declares engine_recompute_skipped_with_basis (Rule 14, the only math
  // gate on imported math, no-ops). Pre-fix, reconcileMultiStep copied ONLY
  // ok/failures and DROPPED this signal — so a fabricated record that self-
  // declares the skip laundered to a clean bundle ok:true with NO skip
  // qualification visible to the CLI. Collect the skip here and surface it on
  // the bundle result so the skip is never silently lost in composition.
  const skippedRecordIndices: number[] = []
  const skippedRuleSet = new Set<number>()
  const precomputed =
    opts?.precomputedPerRecord && opts.precomputedPerRecord.length === receipts.length
      ? opts.precomputedPerRecord
      : undefined

  // Phase 1: per-receipt rules (1-8) on every step (reusing caller-supplied
  // results when provided so callers like `bp verify multi` do not run
  // per-record reconciliation twice).
  for (let i = 0; i < receipts.length; i++) {
    const r = receipts[i]
    const result = precomputed ? precomputed[i]! : reconcileReceipt(r)
    if (!result.ok) {
      for (const f of result.failures) {
        failures.push({ ...f, field_path: `receipts[${i}].${f.field_path}` })
      }
    }
    // Thread the per-record skip signal into the bundle aggregate regardless of
    // this record's ok/failure status — a skipped math gate is information the
    // bundle must surface even when other rules also fired.
    if (result.math_gate_skipped) {
      skippedRecordIndices.push(i)
      for (const ruleNum of result.skipped_rules ?? []) skippedRuleSet.add(ruleNum)
    }
  }

  // Phase 2: cross-record rules.
  // Rule 9: adjacent pairs, current step's tolerance policy.
  for (let i = 1; i < receipts.length; i++) {
    const cur = receipts[i]
    if (cur === null || typeof cur !== "object") continue
    const curPolicy = (cur as { numeric_policy?: { tolerance?: unknown } }).numeric_policy
      ?.tolerance
    if (!isValidTolerancePolicy(curPolicy)) continue
    // G-001 family-of-call-sites: clamp the receipt-supplied tolerance to the
    // verifier ceiling before it gates the cross-record chain. Phase 1 already
    // rejected over-ceiling receipts via reconcileReceipt's Rule 0, but Rule 9
    // reads the raw value independently — clamp here so the chain check is never
    // loosened by a receipt's own claim.
    // FIX-3a: select the ceiling by THIS record's authoring state (same
    // choke-point helper as the single-record path) so an observer record's
    // float32-grade chain check is not over-tightened to the engine bound.
    const curPolicyEffective = clampTolerancePolicy(
      curPolicy,
      numericCeilingForReceipt(cur as { fixture_status?: { authoring_state?: string } }),
    ).effective
    failures.push(...checkRule9(cur, receipts[i - 1], curPolicyEffective))
  }
  // Rule 10: full-sequence trace identity + step_index sequencing.
  failures.push(...checkRule10(receipts))

  // Rule 17 (v0.8): trace-bundle binding (GATED on bundle_root_digest).
  // Bundle-integrity check, NOT producer-authenticity. Silent skip when
  // no receipt declares the field — preserves backward compat with
  // v0.6/v0.7 multi-step receipts that pre-date Rule 17.
  checkRule17BundleBinding(receipts, failures)

  // Rule 25 (v0.9.1): optimizer-state chain across multi-step receipts.
  // GATED on update.optimizer.name in {adam, adamw}. Asserts m/v continuity
  // (receipts[i+1].updates[u].optimizer.state_before == receipts[i].updates[u].optimizer.state_after)
  // and t monotonicity (receipts[i+1].optimizer_config.t == receipts[i].optimizer_config.t + 1).
  // Silent skip on SGD receipts. Bad fixtures: adam-multi-step.bad-stale-moment-
  // state, adam-multi-step.bad-timestep-off-by-one.
  checkRule25OptimizerStateChain(receipts, failures)

  // Rule 26 (v0.9.1): optimizer-config constancy across multi-step receipts.
  // GATED on receipt.optimizer_config presence. Asserts optimizer_config.name,
  // beta1, beta2, epsilon, weight_decay (when present) are IDENTICAL across
  // all receipts in the bundle. `learning_rate` is EXCLUDED (LR schedules are
  // legitimate). `t` is EXCLUDED (covered by Rule 25's monotonicity). Bad
  // fixture: adam-multi-step.bad-hyperparameter-inconstancy.
  checkRule26OptimizerConfigConstancy(receipts, failures)

  // FIX-1: attach the aggregated math-gate-skip diagnostics to BOTH result
  // branches (mirrors the single-record reconcileReceipt G-006 contract). When
  // ANY record self-declared the skip, the bundle carries math_gate_skipped:true,
  // the union of skipped rule numbers, and the record indices that skipped — so a
  // consumer MUST NOT read the bundle ok:true as full verification. Absent when
  // no record skipped (backward-compatible with consumers that ignore them).
  //
  // PH-ENG-02: ALSO attach the bundle-level rule-coverage partition (the union
  // over records plus the multi-step-only rules 9/10/17/25/26 when their
  // bundle-spanning gate is satisfied). Additive diagnostics — no verdict / byte
  // change.
  const bundleCoverage = classifyBundleCoverage(receipts)
  const diagnostics: ReconciliationDiagnostics = {
    ...(skippedRecordIndices.length > 0
      ? {
          math_gate_skipped: true,
          skipped_rules: [...skippedRuleSet].sort((a, b) => a - b),
          math_gate_skipped_records: skippedRecordIndices,
        }
      : {}),
    rules_evaluated: bundleCoverage.rules_evaluated,
    gated_off: bundleCoverage.gated_off,
  }

  return failures.length === 0
    ? { ok: true, ...diagnostics }
    : { ok: false, failures, ...diagnostics }
}

/**
 * Rule 12: loss formula consistency.
 *
 * Polymorphic dispatcher on `topology.loss`. v0.4.2 implements the
 * `half_squared_error` branch — the only loss currently supported by the
 * engine and the only one that appears in shipped fixtures. v0.5 will
 * extend with `cross_entropy_softmax` per the v0.5 study consolidator.
 *
 * For `half_squared_error`:
 *   - Per-output: `loss.per_output[u] == 0.5 * (targets[u] - forward[u].out)^2`
 *   - Total:      `loss.total == sum(loss.per_output[u] for u in output_units)`
 *
 * Gracefully no-ops when:
 *   - `topology.loss` is absent (v0.1 Mazur receipts where topology is the
 *     narrow Mazur shape without a `loss` field) — we fall back to the
 *     receipt's implicit half_squared_error assumption only when forward +
 *     targets are present.
 *   - `loss.per_output` or `loss.total` is absent
 *   - `targets` or `forward` is absent
 *
 * This rule INDEPENDENTLY catches loss-side mutations that Rules 1-8 miss:
 * Rules 1-8 are backward-side (signal_value, gradients, updates) and never
 * read `loss.total` or `loss.per_output`. v0.4.2 closes the gap surfaced
 * by Agent C in the v0.5 study: pre-v0.4.2, a receipt could mutate
 * `loss.total` arbitrarily and reconcileReceipt would return ok===true.
 *
 * Failure quartet: `stored` = the receipt's claim, `recomputed` = what the
 * formula derives from forward + targets. Field path points at the exact
 * loss field that contradicts the formula (`loss.total` or
 * `loss.per_output.<unit>`).
 */

/**
 * G-018: Rule 12 loss-component coherence — mirrors Rule 19's sample-set
 * coherence (checkSampleKeySet).
 *
 * When `topology.unit_order.output` is present, the receipt has declared the
 * exact set of output units the loss decomposes over. `loss.per_output` MUST
 * then carry EXACTLY that key set:
 *   - MISSING: a unit declared in unit_order.output but absent from
 *     loss.per_output is a DROPPED loss component. The per-output formula loop
 *     iterates only over present keys, so without this check a dropped
 *     component is never visited — and if loss.total was reduced to match the
 *     surviving terms, the whole receipt reconciles ok:true with the dropped
 *     component fully unverified (the soundness hole G-018 closes).
 *   - EXTRA: a key in loss.per_output not declared in unit_order.output. An
 *     extra component with value 0 keeps loss.total consistent yet smuggles an
 *     undeclared output unit past the formula check.
 *
 * Gated identically to the rest of Rule 12's unit-order-dependent behavior:
 *   - Silently no-ops when topology.unit_order.output is absent (v0.1 Mazur
 *     receipts declare no unit_order, so coherence cannot be asserted and the
 *     per-output formula check remains the only loss gate — unchanged
 *     behavior, byte-identical results for those receipts).
 *   - Silently no-ops when loss / loss.per_output is absent: the per-branch
 *     "loss.per_output is missing or not an object" Rule 12 failure already
 *     covers that case, and double-reporting would be noise.
 *
 * Deterministic emission: missing-unit failures are emitted in declared
 * unit_order.output order; extra-key failures are emitted in loss.per_output
 * insertion order (Object.keys). No wall-clock, no randomness, no locale
 * formatting — pure set difference over stable orders.
 */
function checkRule12LossComponentCoherence(
  r: Receipt,
  failures: ReconciliationFailure[],
): void {
  const declaredOutputs = r.topology?.unit_order?.output
  if (!Array.isArray(declaredOutputs) || declaredOutputs.length === 0) return
  const loss = r.loss
  if (!loss) return
  const perOutput = loss.per_output
  if (!perOutput || typeof perOutput !== "object") return

  const declared = new Set<string>(declaredOutputs)
  const observed = new Set<string>(Object.keys(perOutput))

  // Missing: declared in unit_order.output but absent from loss.per_output.
  // Emit in declared order for deterministic failure streams.
  for (const unitId of declaredOutputs) {
    if (!observed.has(unitId)) {
      failures.push({
        rule: 12,
        parameter_id: unitId,
        field_path: `loss.per_output.${unitId}`,
        stored: 0,
        recomputed: 0,
        delta: 0,
        tolerance: 0,
        message:
          `Rule 12 (loss-component coherence): loss.per_output is missing output unit ${JSON.stringify(unitId)} ` +
          `declared in topology.unit_order.output. A dropped loss component must not go unverified — ` +
          `loss.per_output's key set must EQUAL the output-unit set. Mirrors Rule 19's sample-set coherence.`,
      })
    }
  }
  // Extra: present in loss.per_output but not declared in unit_order.output.
  // Emit in observed insertion order for deterministic failure streams.
  for (const unitId of observed) {
    if (!declared.has(unitId)) {
      failures.push({
        rule: 12,
        parameter_id: unitId,
        field_path: `loss.per_output.${unitId}`,
        stored: 0,
        recomputed: 0,
        delta: 0,
        tolerance: 0,
        message:
          `Rule 12 (loss-component coherence): loss.per_output contains output unit ${JSON.stringify(unitId)} ` +
          `not declared in topology.unit_order.output. loss.per_output's key set must EQUAL the output-unit set ` +
          `(no extra components). Mirrors Rule 19's sample-set coherence.`,
      })
    }
  }
}

function checkRule12LossFormula(
  r: Receipt,
  tolerance: TolerancePolicy,
  failures: ReconciliationFailure[],
): void {
  // v0.9 — Skip Rule 12 for batched receipts. The top-level loss.per_output
  // and loss.total are batch-REDUCED across samples; deriving expected values
  // from top-level forward + targets (which are FIRST-SAMPLE only by canonical
  // convention) would produce single-sample values that don't match the reduced
  // claims. Rule 18 (batch reduction consistency) catches the loss-side
  // batched mistakes via loss.per_sample. Per-sample loss formula correctness
  // is verified by Rule 14 (engine recompute) per sample.
  if ((r as { batch?: unknown }).batch !== undefined) return

  // G-018: loss-component coherence (mirrors Rule 19's sample-set coherence).
  // When topology.unit_order.output is present, the receipt has DECLARED the
  // exact set of output units. loss.per_output MUST then have EXACTLY that key
  // set — a MISSING entry (a dropped loss component) or an EXTRA entry must
  // fail. Without this, the per-output check below iterates only over the keys
  // that ARE present, so a dropped component is never visited; an attacker who
  // drops one loss component AND adjusts loss.total to match the reduced sum
  // produces a fully self-consistent receipt that reconciles ok:true — the
  // dropped component goes UNVERIFIED. The coherence check closes that hole
  // independent of the loss formula (fires for both half_squared_error and
  // cross_entropy_softmax) and independent of whether loss.total was also
  // tampered. Iteration is over the DECLARED order (then over observed keys in
  // insertion order) so failure emission is deterministic.
  checkRule12LossComponentCoherence(r, failures)

  // Determine the loss formula. Prefer topology.loss; fall back to
  // half_squared_error for receipts that don't declare one (v0.1 Mazur).
  const declared = r.topology?.loss
  const formula: "half_squared_error" | "cross_entropy_softmax" =
    declared ?? "half_squared_error"

  if (formula === "cross_entropy_softmax") {
    // v0.5 cross_entropy_softmax branch — symmetric with the
    // half_squared_error branch below but using the CE formula:
    //   per_output[u] = -y_u * log(p_u)              (forced to 0 when y_u===0
    //                                                  to match the y*log(y)→0
    //                                                  limit and avoid -0*log(0)
    //                                                  NaN propagation; see the
    //                                                  engine's loss block)
    //   total         = sum_u per_output[u]
    //
    // The reconciler MUST mirror the engine's "force 0 when y_u===0" rule
    // because a strictly-computed -0*log(0) yields NaN, which would surface
    // as a non-finite Rule 12 failure even on a valid receipt. The forced 0
    // is mathematically faithful (the limit holds at y=0 for any p).
    const loss = r.loss
    const targets = r.targets
    const forward = r.forward
    if (!loss || !targets || !forward) return

    const perOutput = loss.per_output
    if (!perOutput || typeof perOutput !== "object") {
      failures.push({
        rule: 12,
        field_path: "loss.per_output",
        stored: 0,
        recomputed: 0,
        delta: 0,
        tolerance: 0,
        message:
          "Rule 12 (cross_entropy_softmax): loss.per_output is missing or not an object. " +
          "Receipt cannot be reconciled against the loss formula without per-output entries.",
      })
      return
    }

    let expectedTotal = 0
    let totalReconstructable = true
    for (const unitId of Object.keys(perOutput)) {
      const stored = perOutput[unitId]
      if (typeof stored !== "number") continue
      const target = targets[unitId]
      const out = forward[unitId]?.out
      if (typeof target !== "number" || typeof out !== "number") {
        totalReconstructable = false
        continue
      }
      const recomputed = target === 0 ? 0 : -target * Math.log(out)
      expectedTotal = expectedTotal + recomputed
      const check = applyToleranceCheck(stored, recomputed, tolerance)
      if (!check.ok) {
        failures.push({
          rule: 12,
          parameter_id: unitId,
          field_path: `loss.per_output.${unitId}`,
          stored,
          recomputed,
          delta: check.delta,
          tolerance: check.appliedTolerance,
          message: check.isFinite
            ? undefined
            : nonFiniteMessage(12, `loss.per_output.${unitId}`, recomputed, stored),
        })
      }
    }

    if (typeof loss.total === "number" && totalReconstructable) {
      const storedTotal = loss.total
      const check = applyToleranceCheck(storedTotal, expectedTotal, tolerance)
      if (!check.ok) {
        failures.push({
          rule: 12,
          field_path: "loss.total",
          stored: storedTotal,
          recomputed: expectedTotal,
          delta: check.delta,
          tolerance: check.appliedTolerance,
          message: check.isFinite
            ? undefined
            : nonFiniteMessage(12, "loss.total", expectedTotal, storedTotal),
        })
      }
    } else if (loss.total !== undefined && typeof loss.total !== "number") {
      failures.push({
        rule: 12,
        field_path: "loss.total",
        stored: 0,
        recomputed: 0,
        delta: 0,
        tolerance: 0,
        message:
          "Rule 12 (cross_entropy_softmax): loss.total is present but not a number. " +
          "Expected the sum of -y_u * log(p_u) over output units.",
      })
    }
    return
  }

  // half_squared_error branch — the v0.4.2 ship.
  const loss = r.loss
  const targets = r.targets
  const forward = r.forward
  if (!loss || !targets || !forward) {
    // Missing required data — silently no-op. Schema validation would
    // catch a malformed receipt before reconciliation; this guard exists
    // for defensive depth.
    return
  }

  const perOutput = loss.per_output
  if (!perOutput || typeof perOutput !== "object") {
    failures.push({
      rule: 12,
      field_path: "loss.per_output",
      stored: 0,
      recomputed: 0,
      delta: 0,
      tolerance: 0,
      message:
        "Rule 12 (half_squared_error): loss.per_output is missing or not an object. " +
        "Receipt cannot be reconciled against the loss formula without per-output entries.",
    })
    return
  }

  // Per-output check: loss.per_output[u] == 0.5 * (targets[u] - forward[u].out)^2
  // Iterate over the per_output keys (which should match output unit ids).
  let expectedTotal = 0
  let totalReconstructable = true
  for (const unitId of Object.keys(perOutput)) {
    const stored = perOutput[unitId]
    if (typeof stored !== "number") continue
    const target = targets[unitId]
    const out = forward[unitId]?.out
    if (typeof target !== "number" || typeof out !== "number") {
      // Missing the inputs needed to recompute — skip this unit's check
      // but DO disqualify the total reconstruction.
      totalReconstructable = false
      continue
    }
    const diff = target - out
    const recomputed = 0.5 * diff * diff
    expectedTotal = expectedTotal + recomputed
    const check = applyToleranceCheck(stored, recomputed, tolerance)
    if (!check.ok) {
      failures.push({
        rule: 12,
        parameter_id: unitId,
        field_path: `loss.per_output.${unitId}`,
        stored,
        recomputed,
        delta: check.delta,
        tolerance: check.appliedTolerance,
        message: check.isFinite
          ? undefined
          : nonFiniteMessage(12, `loss.per_output.${unitId}`, recomputed, stored),
      })
    }
  }

  // Total check: loss.total == sum(loss.per_output[*])
  if (typeof loss.total === "number" && totalReconstructable) {
    const storedTotal = loss.total
    const check = applyToleranceCheck(storedTotal, expectedTotal, tolerance)
    if (!check.ok) {
      failures.push({
        rule: 12,
        field_path: "loss.total",
        stored: storedTotal,
        recomputed: expectedTotal,
        delta: check.delta,
        tolerance: check.appliedTolerance,
        message: check.isFinite
          ? undefined
          : nonFiniteMessage(12, "loss.total", expectedTotal, storedTotal),
      })
    }
  } else if (loss.total !== undefined && typeof loss.total !== "number") {
    failures.push({
      rule: 12,
      field_path: "loss.total",
      stored: 0,
      recomputed: 0,
      delta: 0,
      tolerance: 0,
      message:
        "Rule 12 (half_squared_error): loss.total is present but not a number. " +
        "Expected the sum of loss.per_output[*] under the half_squared_error formula.",
    })
  }
}

/**
 * Rule 11 (v0.5): softmax normalization.
 *
 * When topology.activation_output === "softmax", the forward outputs are
 * probabilities and MUST sum to 1.0 within tolerance. The sum is computed
 * left-to-right in topology.unit_order.output order — the same order the
 * engine uses when building the softmax vector — so a deterministic
 * floating-point sum can be reconciled.
 *
 * Silently no-ops when activation_output is anything other than "softmax":
 *  - sigmoid/identity/relu outputs are not constrained to sum to 1.
 *  - Receipts that don't declare an activation_output (legacy or partial
 *    receipts) are exempt.
 *
 * This is INDEPENDENT of Rule 0.8 (probability bounds): Rule 0.8 checks
 * per-output `in [0, 1]`; Rule 11 checks the sum-to-unity invariant. A
 * receipt could pass Rule 0.8 (every value in [0, 1]) while failing Rule 11
 * (sum ≠ 1, e.g., one value uniformly shrunk to make the sum 0.99) and vice
 * versa (a value of -0.5 paired with another of 1.5 sums to 1 but violates
 * 0.8).
 */
function checkRule11SoftmaxNormalization(
  r: Receipt,
  tolerance: TolerancePolicy,
  failures: ReconciliationFailure[],
): void {
  const topo = r.topology
  if (topo?.activation_output !== "softmax") return
  const order = topo.unit_order?.output
  if (!Array.isArray(order) || order.length === 0) return
  const forward = r.forward
  if (!forward) return
  let sum = 0
  let first = true
  let anyMissing = false
  for (const oUnit of order) {
    const f = forward[oUnit]
    if (!f || typeof f.out !== "number") {
      anyMissing = true
      break
    }
    if (first) {
      sum = f.out
      first = false
    } else {
      sum = sum + f.out
    }
  }
  if (anyMissing) {
    // A missing or non-numeric forward.out is a structural issue caught
    // elsewhere (schema validation, Rule 0). Don't double-report from Rule 11.
    return
  }
  const check = applyToleranceCheck(sum, 1.0, tolerance)
  if (!check.ok) {
    failures.push({
      rule: 11,
      field_path: "forward[output_units].out (sum)",
      stored: sum,
      recomputed: 1.0,
      delta: check.delta,
      tolerance: check.appliedTolerance,
      message: check.isFinite
        ? `Rule 11 (softmax normalization): sum(forward[output_unit].out) = ${sum} ` +
          `disagrees with the required normalization 1.0 (delta=${check.delta}, ` +
          `tolerance=${check.appliedTolerance}). Sum computed left-to-right in ` +
          `topology.unit_order.output order: [${order.join(", ")}].`
        : nonFiniteMessage(11, "forward[output_units].out (sum)", sum, 1.0),
    })
  }
}

/**
 * Rule 13 (v0.5): gated dual-form consistency for softmax+CE.
 *
 * Fires ONLY when an OutputErrorSignal carries a `dual_form` block. The v0.5
 * consolidator locked Rule 13 as GATED (not mandatory) so receipts can opt
 * into the extra verification surface by emitting dual_form alongside the
 * collapsed factors. The engine emits dual_form for every softmax+CE
 * output_error_signal; receipts authored from PyTorch / JAX / other
 * frameworks can omit dual_form and Rule 13 silently skips.
 *
 * Three sub-checks (each fires independently — multiple may surface per
 * output unit if the receipt is severely corrupted):
 *
 *  13a. Per-term multiplication: each jacobian_term.term_value ==
 *       multiply(jacobian_term.factors), left-to-right. Reuses the existing
 *       multiplyFactorsLeftToRight primitive so the named "product_order"
 *       contract is consistent with Rules 1, 3, 4.
 *
 *  13b. Summation: dual_form.summed_value == sum(jacobian_terms.term_value)
 *       in dual_form.summation_order order. Reuses sumInOrder so the
 *       summation contract matches Rule 2's backpropagated_sum convention.
 *
 *  13c. Collapsed-vs-dual: dual_form.summed_value == OutputErrorSignal.signal_value.
 *       This is the load-bearing cross-form check — if both the collapsed
 *       factors and the expanded Jacobian decomposition are emitted, they
 *       MUST agree at the sum level. A disagreement means either the
 *       collapsed factors lied or the dual decomposition is wrong; the
 *       message names the discrepancy without choosing sides.
 *
 * No-cascade: Rule 13 does NOT consume cascade state from Rules 1-8 because
 * its three sub-checks are independent — a per-term failure (13a) doesn't
 * make the summation check (13b) less informative, and the cross-form check
 * (13c) is orthogonal to both. All three fire if applicable.
 */
function checkRule13GatedDualForm(
  r: Receipt,
  tolerance: TolerancePolicy,
  failures: ReconciliationFailure[],
): void {
  const signals = r.backward?.output_error_signals
  if (!signals || typeof signals !== "object") return
  for (const unitId of Object.keys(signals)) {
    const unit = signals[unitId]
    if (!unit || typeof unit !== "object") continue
    const dual = unit.dual_form
    if (!dual) continue // GATED: silently skip when absent.

    // Structural guard: dual_form.product_order must be left_to_right (the
    // only order the v0.5 reconciler accepts, matching the rest of the
    // multiplication-rule sites).
    if (dual.product_order !== "left_to_right") {
      failures.push({
        rule: 0,
        parameter_id: unitId,
        field_path: `backward.output_error_signals.${unitId}.dual_form.product_order`,
        stored: 0,
        recomputed: 0,
        delta: 0,
        tolerance: 0,
        message:
          `Unsupported product_order ${JSON.stringify(dual.product_order)} at ` +
          `backward.output_error_signals.${unitId}.dual_form.product_order. ` +
          `v0.5 reconciler accepts only 'left_to_right'.`,
      })
      continue
    }

    const terms = dual.jacobian_terms
    if (!Array.isArray(terms) || terms.length === 0) {
      failures.push({
        rule: 0,
        parameter_id: unitId,
        field_path: `backward.output_error_signals.${unitId}.dual_form.jacobian_terms`,
        stored: 0,
        recomputed: 0,
        delta: 0,
        tolerance: 0,
        message:
          `backward.output_error_signals.${unitId}.dual_form.jacobian_terms is empty or ` +
          `not an array. v0.5 schema requires minItems: 1.`,
      })
      continue
    }

    // 13a: per-term multiplication.
    for (let j = 0; j < terms.length; j++) {
      const term = terms[j]!
      if (!Array.isArray(term.factors) || term.factors.length < 1) {
        failures.push({
          rule: 0,
          parameter_id: unitId,
          field_path: `backward.output_error_signals.${unitId}.dual_form.jacobian_terms[${j}].factors`,
          stored: 0,
          recomputed: 0,
          delta: 0,
          tolerance: 0,
          message:
            `backward.output_error_signals.${unitId}.dual_form.jacobian_terms[${j}].factors ` +
            `has ` +
            (Array.isArray(term.factors) ? `${term.factors.length} entries` : `non-array type ${typeof term.factors}`) +
            `. v0.5 schema requires minItems: 1 per Jacobian term.`,
        })
        continue
      }
      const product = multiplyFactorsLeftToRight(term.factors)
      const stored = term.term_value
      const fieldPath = `backward.output_error_signals.${unitId}.dual_form.jacobian_terms[${j}].term_value`
      const check = applyToleranceCheck(product, stored, tolerance)
      if (!check.isFinite) {
        failures.push({
          rule: 13,
          parameter_id: unitId,
          field_path: fieldPath,
          stored,
          recomputed: product,
          delta: Number.NaN,
          tolerance: 0,
          factors: term.factors as NamedFactor[],
          product_order: "left_to_right",
          message: nonFiniteMessage(13, fieldPath, product, stored),
        })
        continue
      }
      if (!check.ok) {
        failures.push({
          rule: 13,
          parameter_id: unitId,
          field_path: fieldPath,
          stored,
          recomputed: product,
          delta: check.delta,
          tolerance: check.appliedTolerance,
          factors: term.factors as NamedFactor[],
          product_order: "left_to_right",
          message:
            `Rule 13a (dual-form term multiplication): jacobian_terms[${j}].term_value ` +
            `disagrees with the product of its factors (left_to_right). target_unit='${term.target_unit}'.`,
        })
      }
    }

    // 13b: summation.
    if (!Array.isArray(dual.summation_order)) {
      failures.push({
        rule: 0,
        parameter_id: unitId,
        field_path: `backward.output_error_signals.${unitId}.dual_form.summation_order`,
        stored: 0,
        recomputed: 0,
        delta: 0,
        tolerance: 0,
        message:
          `backward.output_error_signals.${unitId}.dual_form.summation_order is not an array.`,
      })
      continue
    }
    const dualSumRecomputed = sumInOrder(
      terms,
      dual.summation_order,
      (t) => t.target_unit,
      (t) => t.term_value,
    )
    const dualSumStored = dual.summed_value
    const sumFieldPath = `backward.output_error_signals.${unitId}.dual_form.summed_value`
    const sumCheck = applyToleranceCheck(dualSumRecomputed, dualSumStored, tolerance)
    if (!sumCheck.isFinite) {
      failures.push({
        rule: 13,
        parameter_id: unitId,
        field_path: sumFieldPath,
        stored: dualSumStored,
        recomputed: dualSumRecomputed,
        delta: Number.NaN,
        tolerance: 0,
        message: nonFiniteMessage(13, sumFieldPath, dualSumRecomputed, dualSumStored),
      })
    } else if (!sumCheck.ok) {
      failures.push({
        rule: 13,
        parameter_id: unitId,
        field_path: sumFieldPath,
        stored: dualSumStored,
        recomputed: dualSumRecomputed,
        delta: sumCheck.delta,
        tolerance: sumCheck.appliedTolerance,
        message:
          `Rule 13b (dual-form summation): summed_value disagrees with sum of jacobian_terms ` +
          `in summation_order [${dual.summation_order.join(", ")}].`,
      })
    }

    // 13c: collapsed-vs-dual cross-form check.
    const collapsedStored = unit.signal_value
    if (typeof collapsedStored === "number" && Number.isFinite(dualSumStored)) {
      const crossFieldPath = `backward.output_error_signals.${unitId}.dual_form.summed_value`
      const crossCheck = applyToleranceCheck(dualSumStored, collapsedStored, tolerance)
      if (!crossCheck.isFinite) {
        failures.push({
          rule: 13,
          parameter_id: unitId,
          field_path: crossFieldPath,
          stored: dualSumStored,
          recomputed: collapsedStored,
          delta: Number.NaN,
          tolerance: 0,
          message: nonFiniteMessage(13, crossFieldPath, collapsedStored, dualSumStored),
        })
      } else if (!crossCheck.ok) {
        failures.push({
          rule: 13,
          parameter_id: unitId,
          field_path: crossFieldPath,
          stored: dualSumStored,
          recomputed: collapsedStored,
          delta: crossCheck.delta,
          tolerance: crossCheck.appliedTolerance,
          message:
            `Rule 13c (collapsed-vs-dual): dual_form.summed_value (${dualSumStored}) disagrees ` +
            `with OutputErrorSignal.signal_value (${collapsedStored}). The collapsed factors ` +
            `and the dual-form Jacobian decomposition must agree at the sum level for ` +
            `softmax+CE — one of them is wrong.`,
        })
      }
    }
  }
}

// ============================================================================
// v0.6 — Rules 14 / 15 / 16 (external trace ingestion)
//
// These rules fire on observer-mode receipts (fixture_status.authoring_state
// === "external_imported"). Rules 14 + 15 are mandatory for observer
// receipts; Rule 16 is GATED on attestor.signed_subject_digest presence.
// All three are no-ops for engine-authored receipts so the v0.1-v0.5
// reconciliation paths are unchanged.
// ============================================================================

/**
 * Rule 14 (v0.6): engine-recompute differential.
 *
 * For observer-mode receipts (authoring_state === "external_imported"),
 * re-run runGeneralStep from `parameters_before + inputs + targets +
 * topology + learning_rate + numeric_policy + bias_policy` (everything
 * the engine needs to deterministically produce a step). Compare the
 * engine's output against the receipt's claimed forward / loss /
 * backward / updates / parameters_after within `attestor.differential_
 * tolerance` (defaults to {atol: 1e-6, rtol: 1e-4} if absent).
 *
 * Each per-field disagreement is a Rule 14 failure with the specific
 * field_path. This catches the collapsed-laundering attack class: a
 * mutated `signal_value` or `loss.total` that's internally consistent
 * within the receipt but disagrees with what the engine produces from
 * the same inputs.
 *
 * Skip conditions:
 *   - authoring_state !== "external_imported" → no-op (engine-authored
 *     receipts ARE the byte-equal source; differential is meaningless)
 *   - verification_state === "engine_recompute_skipped_with_basis" →
 *     no-op (the receipt declares recompute was deliberately skipped;
 *     Rule 15 enforces the basis-naming requirement instead)
 *   - Required engine inputs (parameters_before, inputs, targets,
 *     learning_rate, topology) are missing → no-op (schema validation
 *     catches malformed observer receipts; Rule 14 doesn't double-report)
 *
 * On engine-throw (e.g., topology cross-reference invalid), Rule 14
 * emits ONE failure naming the throw site rather than letting the
 * reconciler crash.
 */
function checkRule14EngineRecomputeDifferential(
  r: Receipt,
  failures: ReconciliationFailure[],
): { mathGateSkipped: boolean } {
  const authoringState = r.fixture_status?.authoring_state
  // Gate Rule 14 on observer-marker PRESENCE, not solely on the self-declared
  // authoring_state. A foreign receipt cannot dodge the only math gate on
  // imported math by relabeling authoring_state away from "external_imported"
  // (or stripping it) while a source_framework / import_provenance marker
  // survives. Engine-authored receipts carry NEITHER marker, so they still
  // no-op here (their ground-truth gate is byte-equality in the CLI verify path).
  //
  // ING-1 (KNOWN BOUNDARY — anti-circularity envelope): when an unknown-
  // provenance receipt arrives with BOTH observer markers stripped (no
  // attestor.import_provenance AND no source_framework) AND authoring_state
  // relabeled to an engine value, this gate no-ops and Rule 14 does NOT run.
  // No per-receipt rule (1-13) re-derives the forward pass from
  // parameters_before, so a receipt with a tampered forward.<u>.net that is
  // otherwise internally consistent reconciles ok:true. THIS IS BY DESIGN:
  // reconcileReceipt is an INTERNAL-CONSISTENCY checker, NOT a standalone trust
  // gate for receipts of unknown provenance. The anti-circularity envelope for
  // such receipts is closed by the byte-equality / engine-reproduce backstop in
  // the CLI verify path (`bp verify general`, which independently re-runs the
  // engine and compares emitted bytes) — NOT by reconcileReceipt alone. Callers
  // that ingest receipts from untrusted sources MUST run the engine-reproduce
  // path, not rely on reconcileReceipt as the sole gate. This residual is pinned
  // by a regression test in test/reconcile.bad-external.test.ts so any future
  // weakening (e.g. a per-receipt rule that starts re-deriving forward and would
  // change this boundary) is visible.
  if (authoringState !== "external_imported" && !hasObserverMarkers(r)) {
    return { mathGateSkipped: false }
  }
  const verificationState = r.fixture_status?.verification_state
  // G-006: the observer receipt self-declares that the engine-recompute
  // differential was deliberately skipped (Rule 15 enforces a valid skip_basis
  // separately). Honor the skip (by-design per docs) but REPORT it so the
  // caller can qualify an ok:true result — a self-declared skip is NOT full
  // verification.
  if (verificationState === "engine_recompute_skipped_with_basis") {
    return { mathGateSkipped: true }
  }

  // Resolve differential tolerance: attestor.differential_tolerance preferred;
  // fall back to a permissive default if absent (Agent 2's "looser than
  // engine-authored" guidance — foreign FP precision drifts across CUDA /
  // JIT / vector instructions).
  //
  // G-002: attestor.differential_tolerance is the RECEIPT'S OWN CLAIM about how
  // much FP drift to forgive. Treat it as INFORMATIONAL ONLY — the verifier owns
  // the effective tolerance. Route it through the shared clamp helper so a
  // receipt cannot disable Rule 14 (the only math gate on observer-mode imports)
  // by declaring differential_tolerance {atol:1e9,rtol:1e9}. The clamp only ever
  // tightens; the legit-corpus max (atol 1e-6 / rtol 1e-4) and the absent-field
  // default both sit under the differential ceiling, so honest receipts are
  // unaffected.
  const at = r.attestor
  const declaredDiffTol: TolerancePolicy =
    at?.differential_tolerance &&
    typeof at.differential_tolerance.atol === "number" &&
    typeof at.differential_tolerance.rtol === "number"
      ? { atol: at.differential_tolerance.atol, rtol: at.differential_tolerance.rtol }
      : { atol: 1e-6, rtol: 1e-4 }
  const diffTol: TolerancePolicy = clampTolerancePolicy(
    declaredDiffTol,
    DIFFERENTIAL_TOLERANCE_CEILING,
  ).effective

  // Required engine inputs. These are schema-level structural issues (a
  // malformed observer receipt), NOT a self-declared skip — the math gate was
  // not deliberately skipped, it simply could not run, so the skip signal stays
  // off (schema validation is the load-bearing gate for these cases).
  const topo = r.topology
  if (!topo || !topo.unit_order || !topo.parameter_order || !topo.parameters) {
    return { mathGateSkipped: false } // schema-level structural issue; not Rule 14's domain
  }
  if (
    typeof r.learning_rate !== "number" ||
    !r.inputs ||
    !r.targets ||
    !r.parameters_before
  ) {
    return { mathGateSkipped: false }
  }
  if (!r.bias_policy?.mode) return { mathGateSkipped: false }
  if (!r.numeric_policy?.tolerance) return { mathGateSkipped: false }

  // Build a GeneralInput from the receipt's parameters_before + inputs +
  // targets + topology + policies. The shape mirrors what bp.ts builds
  // when running runGeneralStep on an engine-authored input.
  // v0.9 — batched receipts (receipt.batch present) dispatch to
  // runBatchedGeneralStep; the engine recomputes per-sample state via the
  // sidecar's per_sample data plus reduces the gradient. Unbatched receipts
  // continue to use runGeneralStep on the single sample at top-level
  // inputs/targets (v0.6-v0.8 behavior).
  //
  // core-B-006 — the `as unknown as Topology` / `as unknown as
  // GeneralInput[...]` casts below reshape RECEIPT-DERIVED data (already-parsed
  // JSON) into the engine's input types without compile-time structural
  // checking. This is SAFE, not a latent crash, because: (1) the entire build +
  // dispatch is inside the try/catch above, which converts ANY throw to a
  // structured Rule-14 failure (never an escaping exception); and (2) the engine
  // re-validates everything it consumes at runtime — assertTopologyValid (incl.
  // the core-B-003 size ceiling), assertFiniteGeneralInput, and
  // assertSupportedPolicy all run at the top of runGeneralStep /
  // runBatchedGeneralStep and throw a path-naming Error on any malformed field.
  // A receipt with a malformed topology/policy therefore yields a diagnosable
  // Rule-14 failure, not a TypeError. The casts buy us reuse of the engine as
  // the second independent witness without duplicating its input types here.
  let engineReceipt: Awaited<ReturnType<typeof runGeneralStep>>
  try {
    const batch = (r as { batch?: { size: number; sample_order: string[]; reduction: "mean" | "sum" | "none" } }).batch
    const perSample = (r as { per_sample?: Record<string, { inputs: Record<string, number>; targets: Record<string, number> }> }).per_sample
    if (batch && perSample) {
      // core-B-001: verifier-owned batched-recompute cap, checked BEFORE the
      // per_sample map build + the engine dispatch. Without this an untrusted
      // batch.size:100000 would build a 100k-entry map and then run the engine
      // 100k times (~10h CPU + OOM) inside the differential gate. The throw is
      // caught below and converted to a structured Rule-14 failure — a clear
      // "exceeds recompute cap" message, never a hang. (Validates batch.size
      // against sample_order length too so a size that lies about its length
      // cannot dodge the cap.)
      const declaredBatchSize =
        typeof batch.size === "number" ? batch.size : (batch.sample_order?.length ?? 0)
      const effectiveBatchSize = Math.max(
        declaredBatchSize,
        Array.isArray(batch.sample_order) ? batch.sample_order.length : 0,
      )
      if (effectiveBatchSize > MAX_BATCH_SAMPLES) {
        throw new Error(
          `batch exceeds verifier recompute cap: batch.size=${effectiveBatchSize} > MAX_BATCH_SAMPLES=${MAX_BATCH_SAMPLES}. ` +
            `Rule 14 re-runs the engine once per sample; an unbounded batch would run the engine ` +
            `${effectiveBatchSize} times (hours of CPU + OOM) instead of failing cleanly. Split the batch ` +
            `into chunks of <= ${MAX_BATCH_SAMPLES} samples and verify them as separate steps.`,
        )
      }
      const batchedInput: BatchedGeneralInput = {
        topology: topo as unknown as Topology,
        learning_rate: r.learning_rate,
        batch,
        parameters_before: r.parameters_before,
        per_sample: Object.fromEntries(
          batch.sample_order.map((sid) => {
            const s = perSample[sid]
            if (!s) {
              throw new Error(
                `Rule 14 (engine-recompute differential): per_sample missing entry for sample_id ${JSON.stringify(sid)} declared in batch.sample_order.`,
              )
            }
            return [sid, { inputs: s.inputs, targets: s.targets }]
          }),
        ),
        numeric_policy: r.numeric_policy as unknown as GeneralInput["numeric_policy"],
        bias_policy: r.bias_policy as unknown as GeneralInput["bias_policy"],
      }
      engineReceipt = runBatchedGeneralStep(batchedInput)
    } else {
      const baseInput: GeneralInput = {
        topology: topo as unknown as Topology,
        learning_rate: r.learning_rate,
        inputs: r.inputs,
        targets: r.targets,
        parameters_before: r.parameters_before,
        numeric_policy: r.numeric_policy as unknown as GeneralInput["numeric_policy"],
        bias_policy: r.bias_policy as unknown as GeneralInput["bias_policy"],
      }
      // v0.9.1 — Adam/AdamW dispatch. v0.9.2 — sgd_momentum dispatch.
      // When receipt declares optimizer_config with name in {adam, adamw,
      // sgd_momentum}, re-run engine with the same optimizer hyperparameters
      // + per-update state_before. Engine emits state_after; Rule 14
      // differential compares engine state_after against stored.
      const oc = readOptimizerConfig(r)
      if (oc && (oc.name === "adam" || oc.name === "adamw")) {
        const stateBefore: Record<string, AdamState> = {}
        for (const u of r.updates) {
          const optAny = (u as { optimizer?: { state_before?: AdamState } }).optimizer
          const sb = optAny?.state_before
          if (sb !== undefined && typeof sb.m === "number" && typeof sb.v === "number") {
            stateBefore[u.parameter_id] = { m: sb.m, v: sb.v }
          }
        }
        const adamInput: GeneralInput = {
          ...baseInput,
          optimizer_config: {
            name: oc.name,
            learning_rate: oc.learning_rate ?? r.learning_rate,
            ...(oc.beta1 !== undefined ? { beta1: oc.beta1 } : {}),
            ...(oc.beta2 !== undefined ? { beta2: oc.beta2 } : {}),
            ...(oc.epsilon !== undefined ? { epsilon: oc.epsilon } : {}),
            ...(oc.t !== undefined ? { t: oc.t } : {}),
            ...(oc.weight_decay !== undefined
              ? { weight_decay: oc.weight_decay }
              : {}),
          },
          optimizer_state_before: stateBefore,
        }
        engineReceipt = runGeneralStep(adamInput)
      } else if (oc && oc.name === "sgd_momentum") {
        const stateBefore: Record<string, MomentumState> = {}
        for (const u of r.updates) {
          const optAny = (u as { optimizer?: { state_before?: MomentumState } }).optimizer
          const sb = optAny?.state_before
          if (sb !== undefined && typeof sb.buffer === "number") {
            stateBefore[u.parameter_id] = { buffer: sb.buffer }
          }
        }
        // v0.9.3 — forward nesterov + dampening through Rule 14's engine
        // recompute so the differential check sees the same configuration
        // the receipt's update was computed under.
        // v0.13 — forward weight_decay (coupled L2) too, so the engine recompute
        // folds the same decay into the buffer/update the receipt claims.
        const momentumInput: GeneralInput = {
          ...baseInput,
          optimizer_config: {
            name: "sgd_momentum",
            learning_rate: oc.learning_rate ?? r.learning_rate,
            ...(oc.momentum !== undefined ? { momentum: oc.momentum } : {}),
            ...(oc.nesterov === true ? { nesterov: true } : {}),
            ...(typeof oc.dampening === "number" && oc.dampening !== 0
              ? { dampening: oc.dampening }
              : {}),
            ...(typeof oc.weight_decay === "number" && oc.weight_decay !== 0
              ? { weight_decay: oc.weight_decay }
              : {}),
          },
          optimizer_state_before: stateBefore,
        }
        engineReceipt = runGeneralStep(momentumInput)
      } else if (
        oc &&
        oc.name === "sgd" &&
        typeof oc.weight_decay === "number" &&
        oc.weight_decay !== 0
      ) {
        // v0.13 — plain SGD coupled L2: forward weight_decay through the engine
        // recompute so the differential check folds the same decay into the
        // update the receipt claims. weight_decay === 0 falls through to the
        // plain baseInput path (byte-equal to the no-decay recompute).
        const sgdCoupledInput: GeneralInput = {
          ...baseInput,
          optimizer_config: {
            name: "sgd",
            learning_rate: oc.learning_rate ?? r.learning_rate,
            weight_decay: oc.weight_decay,
          },
        }
        engineReceipt = runGeneralStep(sgdCoupledInput)
      } else {
        engineReceipt = runGeneralStep(baseInput)
      }
    }
  } catch (err) {
    failures.push({
      rule: 14,
      field_path: "engine_recompute",
      stored: 0,
      recomputed: 0,
      delta: 0,
      tolerance: 0,
      message:
        `Rule 14 (engine-recompute differential): engine threw while recomputing the receipt ` +
        `for observer-mode validation: ${err instanceof Error ? err.message : String(err)}. ` +
        `Check topology cross-references and finite-input invariants.`,
    })
    // The gate RAN (and threw) — this is a Rule 14 failure, not a skip.
    return { mathGateSkipped: false }
  }

  // Compare engine output to receipt's claimed values, field by field.
  // Each disagreement is a separate Rule 14 failure with the field path.
  const compareScalar = (
    fieldPath: string,
    engineVal: number,
    receiptVal: number | undefined,
  ): void => {
    if (typeof receiptVal !== "number") return // schema-level; not Rule 14's domain
    const check = applyToleranceCheck(engineVal, receiptVal, diffTol)
    if (!check.isFinite) {
      failures.push({
        rule: 14,
        field_path: fieldPath,
        stored: receiptVal,
        recomputed: engineVal,
        delta: Number.NaN,
        tolerance: 0,
        message:
          `Rule 14 (engine-recompute differential): non-finite arithmetic at ${fieldPath}. ` +
          `Engine recomputed ${String(engineVal)}; receipt claimed ${String(receiptVal)}.`,
      })
      return
    }
    if (!check.ok) {
      failures.push({
        rule: 14,
        field_path: fieldPath,
        stored: receiptVal,
        recomputed: engineVal,
        delta: check.delta,
        tolerance: check.appliedTolerance,
        message:
          `Rule 14 (engine-recompute differential): foreign claim at ${fieldPath} ` +
          `(${receiptVal}) disagrees with engine recomputation (${engineVal}) beyond ` +
          `differential_tolerance (atol=${typeof diffTol === "number" ? diffTol : diffTol.atol}, ` +
          `rtol=${typeof diffTol === "number" ? 0 : diffTol.rtol}).`,
      })
    }
  }

  // forward[*].{net, out}
  //
  // ENG-2 (COMPLETENESS): the pre-fix loop iterated the ENGINE's forward keys
  // with `if (!eUnit || !rUnit) continue` — so a forward unit ABSENT from the
  // receipt (drop forward.o1 entirely) was SILENTLY skipped, and a unit that
  // carried only `out` (drop forward.o1.net) had its missing field early-return
  // out of compareScalar. Either way a fabricated/omitted forward field escaped
  // the differential (false PASS). Apply the same key-set-EQUAL discipline used
  // for updates/parameters_after below (FIX-2): the receipt's forward key set
  // must EQUAL the engine's recomputed key set, and every ForwardUnit must carry
  // BOTH net and out. Comparison still happens through compareScalar; the
  // completeness check raises a Rule 14 failure for any missing/extra unit or
  // missing scalar so omission cannot launder a clean PASS.
  const engineForwardKeys = Object.keys(engineReceipt.forward)
  const engineForwardSet = new Set<string>(engineForwardKeys)
  const receiptForward = r.forward ?? {}
  const receiptForwardKeys = Object.keys(receiptForward)
  const receiptForwardSet = new Set<string>(receiptForwardKeys)
  for (const uId of engineForwardKeys) {
    const eUnit = engineReceipt.forward[uId]!
    const rUnit = r.forward?.[uId]
    // COMPLETENESS — unit absent from the receipt: the engine recomputed a
    // forward unit the receipt never reported. A dropped forward unit escapes
    // the differential by omission; raise rather than skip.
    if (!rUnit) {
      failures.push({
        rule: 14,
        field_path: `forward.${uId}`,
        stored: 0,
        recomputed: 0,
        delta: 0,
        tolerance: 0,
        message:
          `Rule 14 (engine-recompute COMPLETENESS): the engine recomputed forward unit ${JSON.stringify(uId)} ` +
          `(net=${eUnit.net}, out=${eUnit.out}) but the receipt's forward map has NO entry for it. A dropped ` +
          `forward unit is a SELECTIVE-OMISSION laundering attempt — the receipt's forward key set must EQUAL ` +
          `the engine's recomputed key set so no forward field escapes the differential by omission ` +
          `(G-018 / Rule-19 key-set-EQUAL discipline, forward dimension).`,
      })
      continue
    }
    // COMPLETENESS — a present unit must carry BOTH net and out. compareScalar
    // early-returns on a non-number value (schema's domain), so a unit that
    // drops just .net (keeping .out) would otherwise skip the net comparison
    // entirely. Raise on either missing scalar.
    if (typeof rUnit.net !== "number") {
      failures.push({
        rule: 14,
        field_path: `forward.${uId}.net`,
        stored: 0,
        recomputed: eUnit.net,
        delta: 0,
        tolerance: 0,
        message:
          `Rule 14 (engine-recompute COMPLETENESS): receipt forward unit ${JSON.stringify(uId)} is missing its ` +
          `net value but the engine recomputed net=${eUnit.net}. A forward unit must carry BOTH net and out so ` +
          `neither escapes the differential by omission.`,
      })
    } else {
      compareScalar(`forward.${uId}.net`, eUnit.net, rUnit.net)
    }
    if (typeof rUnit.out !== "number") {
      failures.push({
        rule: 14,
        field_path: `forward.${uId}.out`,
        stored: 0,
        recomputed: eUnit.out,
        delta: 0,
        tolerance: 0,
        message:
          `Rule 14 (engine-recompute COMPLETENESS): receipt forward unit ${JSON.stringify(uId)} is missing its ` +
          `out value but the engine recomputed out=${eUnit.out}. A forward unit must carry BOTH net and out so ` +
          `neither escapes the differential by omission.`,
      })
    } else {
      compareScalar(`forward.${uId}.out`, eUnit.out, rUnit.out)
    }
  }
  // COMPLETENESS — extra forward unit in the receipt not produced by the engine.
  // Emit in observed insertion order for determinism.
  for (const uId of receiptForwardKeys) {
    if (!engineForwardSet.has(uId)) {
      failures.push({
        rule: 14,
        field_path: `forward.${uId}`,
        stored: 0,
        recomputed: 0,
        delta: 0,
        tolerance: 0,
        message:
          `Rule 14 (engine-recompute COMPLETENESS): the receipt's forward map declares unit ${JSON.stringify(uId)} ` +
          `that the engine did NOT recompute. forward's key set must EQUAL the engine's recomputed key set ` +
          `(no extra/undeclared forward units).`,
      })
    }
  }
  void receiptForwardSet

  // loss.per_output[*] and loss.total
  for (const uId of Object.keys(engineReceipt.loss.per_output)) {
    compareScalar(
      `loss.per_output.${uId}`,
      engineReceipt.loss.per_output[uId]!,
      r.loss?.per_output?.[uId],
    )
  }
  compareScalar("loss.total", engineReceipt.loss.total, r.loss?.total)

  // ENG-1: post_update_forward.units + post_update_loss differential.
  //
  // The engine recomputes the FULL training step including the post-update
  // re-forward (post_update_forward) and post-update loss (post_update_loss).
  // Pre-fix the differential compared forward/loss/backward/updates/
  // parameters_after but NEVER the engine's recomputed post_update_* — so an
  // external_imported receipt could fabricate post_update_loss.total or any
  // post_update_forward.units[u].{net,out} and still reconcile ok:true (a false
  // PASS, mirroring the original forward/loss hole).
  //
  // Wire-shape note (see emitPostUpdateForwardGeneral in emit.ts): the engine's
  // RUNTIME post_update_forward nests units under `.units`, but a JSON-parsed
  // receipt carries each unit as a FLAT sibling key alongside `status`. Read the
  // engine side from `.units` and the receipt side from the flat top-level keys.
  //
  // Gating: only compare when the engine ACTUALLY emits post_update_* AND the
  // receipt DECLARES them (a receipt that omits the whole block is a schema-
  // shape concern, not Rule 14's domain — matching the forward/loss
  // continue-on-absent-section convention). But a receipt that DECLARES
  // post_update_forward and DROPS a unit must FAIL completeness (mirrors the
  // FIX-2 key-set-EQUAL discipline for updates/parameters_after), so omission
  // cannot launder a clean PASS. The same verifier-clamped `diffTol` used by
  // every comparison above flows through compareScalar — no looser window.
  const enginePostFwd = engineReceipt.post_update_forward
  const enginePostLoss = engineReceipt.post_update_loss
  const receiptPostFwd = (
    r as { post_update_forward?: Record<string, unknown> }
  ).post_update_forward
  const receiptPostLoss = (
    r as { post_update_loss?: { per_output?: Record<string, number>; total?: number } }
  ).post_update_loss

  if (enginePostFwd?.units && receiptPostFwd) {
    // The receipt's post_update_forward units appear in ONE OF TWO shapes:
    //  - in-memory / imported shape nests them under `.units`
    //    (importPytorchSidecar + runGeneralStep build
    //    `{ status, units: { h1: {net,out}, ... } }`);
    //  - canonical-emitted shape carries them as FLAT sibling keys alongside
    //    `status` (engine goldens: `{ status, h1: {...}, ... }`).
    // emitPostUpdateForwardGeneral reads BOTH ("looked in p.units and as flat
    // key"); mirror that here so neither shape misfires the completeness check.
    const rpfObj = receiptPostFwd as Record<string, unknown>
    const nestedUnits = rpfObj["units"]
    const receiptUnits: Record<string, unknown> =
      nestedUnits !== null && typeof nestedUnits === "object"
        ? (nestedUnits as Record<string, unknown>)
        : rpfObj
    const engineUnits = enginePostFwd.units
    const engineUnitKeys = Object.keys(engineUnits)
    const engineUnitSet = new Set<string>(engineUnitKeys)
    for (const uId of engineUnitKeys) {
      const eUnit = engineUnits[uId]!
      const rUnitRaw = receiptUnits[uId]
      const rUnit =
        rUnitRaw !== null && typeof rUnitRaw === "object"
          ? (rUnitRaw as { net?: number; out?: number })
          : undefined
      // COMPLETENESS — unit absent from the declared post_update_forward.
      if (!rUnit) {
        failures.push({
          rule: 14,
          field_path: `post_update_forward.${uId}`,
          stored: 0,
          recomputed: 0,
          delta: 0,
          tolerance: 0,
          message:
            `Rule 14 (engine-recompute COMPLETENESS): the engine recomputed post_update_forward unit ` +
            `${JSON.stringify(uId)} (net=${eUnit.net}, out=${eUnit.out}) but the receipt's post_update_forward ` +
            `has NO entry for it. A dropped post-update unit is a SELECTIVE-OMISSION laundering attempt — the ` +
            `receipt's post_update_forward key set must EQUAL the engine's recomputed key set so no post-update ` +
            `forward field escapes the differential by omission (G-018 / Rule-19 key-set-EQUAL discipline).`,
        })
        continue
      }
      if (typeof rUnit.net !== "number") {
        failures.push({
          rule: 14,
          field_path: `post_update_forward.${uId}.net`,
          stored: 0,
          recomputed: eUnit.net,
          delta: 0,
          tolerance: 0,
          message:
            `Rule 14 (engine-recompute COMPLETENESS): receipt post_update_forward unit ${JSON.stringify(uId)} is ` +
            `missing its net value but the engine recomputed net=${eUnit.net}. A post-update forward unit must ` +
            `carry BOTH net and out so neither escapes the differential by omission.`,
        })
      } else {
        compareScalar(`post_update_forward.${uId}.net`, eUnit.net, rUnit.net)
      }
      if (typeof rUnit.out !== "number") {
        failures.push({
          rule: 14,
          field_path: `post_update_forward.${uId}.out`,
          stored: 0,
          recomputed: eUnit.out,
          delta: 0,
          tolerance: 0,
          message:
            `Rule 14 (engine-recompute COMPLETENESS): receipt post_update_forward unit ${JSON.stringify(uId)} is ` +
            `missing its out value but the engine recomputed out=${eUnit.out}. A post-update forward unit must ` +
            `carry BOTH net and out so neither escapes the differential by omission.`,
        })
      } else {
        compareScalar(`post_update_forward.${uId}.out`, eUnit.out, rUnit.out)
      }
    }
    // COMPLETENESS — extra post-update unit in the receipt not produced by the
    // engine. Skip the reserved `status` key (it is not a unit). Emit in
    // observed insertion order for determinism.
    for (const key of Object.keys(receiptUnits)) {
      if (key === "status" || key === "units") continue
      if (!engineUnitSet.has(key)) {
        failures.push({
          rule: 14,
          field_path: `post_update_forward.${key}`,
          stored: 0,
          recomputed: 0,
          delta: 0,
          tolerance: 0,
          message:
            `Rule 14 (engine-recompute COMPLETENESS): the receipt's post_update_forward declares unit ` +
            `${JSON.stringify(key)} that the engine did NOT recompute. post_update_forward's key set must EQUAL ` +
            `the engine's recomputed key set (no extra/undeclared post-update forward units).`,
        })
      }
    }
  }

  if (enginePostLoss && receiptPostLoss) {
    // post_update_loss.per_output[*]
    const enginePostPerOutput = enginePostLoss.per_output
    const enginePostOutputKeys = Object.keys(enginePostPerOutput)
    const enginePostOutputSet = new Set<string>(enginePostOutputKeys)
    const receiptPostPerOutput = receiptPostLoss.per_output ?? {}
    for (const uId of enginePostOutputKeys) {
      const rVal = receiptPostPerOutput[uId]
      if (typeof rVal !== "number") {
        // COMPLETENESS — output declared by the engine's post-update loss but
        // absent from the receipt's post_update_loss.per_output.
        failures.push({
          rule: 14,
          field_path: `post_update_loss.per_output.${uId}`,
          stored: 0,
          recomputed: enginePostPerOutput[uId]!,
          delta: 0,
          tolerance: 0,
          message:
            `Rule 14 (engine-recompute COMPLETENESS): the engine recomputed post_update_loss.per_output ` +
            `${JSON.stringify(uId)} (=${enginePostPerOutput[uId]}) but the receipt's post_update_loss.per_output ` +
            `has NO entry for it. A dropped post-update per-output loss escapes the differential by omission — the ` +
            `key set must EQUAL the engine's recomputed key set.`,
        })
      } else {
        compareScalar(
          `post_update_loss.per_output.${uId}`,
          enginePostPerOutput[uId]!,
          rVal,
        )
      }
    }
    // COMPLETENESS — extra per-output key not produced by the engine.
    for (const uId of Object.keys(receiptPostPerOutput)) {
      if (!enginePostOutputSet.has(uId)) {
        failures.push({
          rule: 14,
          field_path: `post_update_loss.per_output.${uId}`,
          stored: 0,
          recomputed: 0,
          delta: 0,
          tolerance: 0,
          message:
            `Rule 14 (engine-recompute COMPLETENESS): the receipt's post_update_loss.per_output declares output ` +
            `${JSON.stringify(uId)} that the engine did NOT recompute. The key set must EQUAL the engine's ` +
            `recomputed key set (no extra/undeclared post-update per-output losses).`,
        })
      }
    }
    // post_update_loss.total
    compareScalar(
      "post_update_loss.total",
      enginePostLoss.total,
      receiptPostLoss.total,
    )
  }

  // G-S1: per-sample forward + per-sample loss differential (batched receipts).
  //
  // For a batched observer receipt, the TOP-LEVEL forward/loss are batch-REDUCED
  // (or first-sample-only by canonical convention) — so a forged value in a
  // SINGLE per_sample[*].forward entry can survive: the reduced gradient /
  // update / weight_after / parameters_after are recomputed by the engine from
  // per_sample[*].inputs (not from the forged per_sample.forward), so they stay
  // consistent, and the top-level loop above never inspects per_sample. That is
  // a residual false-PASS (G-S1). Close it by mirroring the importer's stricter
  // per-sample check (import-observer.ts): when the engine produced per-sample
  // state (runBatchedGeneralStep) AND the receipt carries per_sample, compare
  // each sample's forward.{net,out} and loss.{per_output,total} against the
  // engine's recomputation. Same continue-on-missing guard as the top-level
  // loops (schema validation owns shape; Rule 14 owns math).
  const enginePerSample = engineReceipt.per_sample
  const receiptPerSample = (
    r as {
      per_sample?: Record<
        string,
        {
          forward?: Record<string, { net?: number; out?: number }>
          loss?: { per_output?: Record<string, number>; total?: number }
        }
      >
    }
  ).per_sample
  if (enginePerSample && receiptPerSample) {
    for (const sid of Object.keys(enginePerSample)) {
      const eSample = enginePerSample[sid]
      const rSample = receiptPerSample[sid]
      // A whole per-sample entry absent from the receipt is Rule 19's domain
      // (it asserts per_sample's KEY SET equals batch.sample_order). Don't
      // double-report here; the per-sample sub-field completeness below owns
      // the NESTED dimension (forward unit / loss component / loss.total).
      if (!eSample || !rSample) continue
      // R14-PERSAMPLE-OMISSION (COMPLETENESS), per-sample forward dimension.
      // Pre-fix this loop iterated the ENGINE's per-sample forward keys with
      // `if (!eUnit || !rUnit) continue`, and fed rUnit.net/out into
      // compareScalar (which early-returns on a non-number). So a batched
      // observer receipt could DROP a nested per_sample[sid].forward.<u>.net
      // (or .out, or the whole unit) and the omitted forward value escaped — a
      // residual false-PASS. Rule 19 only checks the per_sample KEY SET (catches
      // a dropped WHOLE sample), NOT a dropped NESTED forward field; this
      // per-sample differential is the SOLE check on per-sample forward values.
      // Mirror the top-level forward fix (ENG-2): the receipt's per-sample
      // forward key set must EQUAL the engine's recomputed per-sample forward
      // key set, and each present unit must carry BOTH net and out (raise rather
      // than skip/early-return).
      const rForward = rSample.forward ?? {}
      const eForwardKeys = Object.keys(eSample.forward)
      const eForwardSet = new Set<string>(eForwardKeys)
      for (const uId of eForwardKeys) {
        const eUnit = eSample.forward[uId]!
        const rUnit = rForward[uId]
        // COMPLETENESS — per-sample forward unit absent from the receipt.
        if (!rUnit) {
          failures.push({
            rule: 14,
            field_path: `per_sample.${sid}.forward.${uId}`,
            stored: 0,
            recomputed: 0,
            delta: 0,
            tolerance: 0,
            message:
              `Rule 14 (engine-recompute COMPLETENESS): the engine recomputed per-sample forward unit ` +
              `${JSON.stringify(uId)} for sample ${JSON.stringify(sid)} (net=${eUnit.net}, out=${eUnit.out}) but ` +
              `the receipt's per_sample.${sid}.forward map has NO entry for it. A dropped per-sample forward ` +
              `unit is a SELECTIVE-OMISSION laundering attempt — per_sample[sid].forward's key set must EQUAL ` +
              `the engine's recomputed per-sample forward key set (G-018 / Rule-19 key-set-EQUAL discipline, ` +
              `per-sample forward dimension).`,
          })
          continue
        }
        // COMPLETENESS — a present per-sample forward unit must carry BOTH net
        // and out. compareScalar early-returns on a non-number, so a unit that
        // drops just .net (keeping .out) would otherwise skip the comparison.
        if (typeof rUnit.net !== "number") {
          failures.push({
            rule: 14,
            field_path: `per_sample.${sid}.forward.${uId}.net`,
            stored: 0,
            recomputed: eUnit.net,
            delta: 0,
            tolerance: 0,
            message:
              `Rule 14 (engine-recompute COMPLETENESS): receipt per-sample forward unit ${JSON.stringify(uId)} ` +
              `(sample ${JSON.stringify(sid)}) is missing its net value but the engine recomputed net=${eUnit.net}. ` +
              `A per-sample forward unit must carry BOTH net and out so neither escapes the differential by omission.`,
          })
        } else {
          compareScalar(`per_sample.${sid}.forward.${uId}.net`, eUnit.net, rUnit.net)
        }
        if (typeof rUnit.out !== "number") {
          failures.push({
            rule: 14,
            field_path: `per_sample.${sid}.forward.${uId}.out`,
            stored: 0,
            recomputed: eUnit.out,
            delta: 0,
            tolerance: 0,
            message:
              `Rule 14 (engine-recompute COMPLETENESS): receipt per-sample forward unit ${JSON.stringify(uId)} ` +
              `(sample ${JSON.stringify(sid)}) is missing its out value but the engine recomputed out=${eUnit.out}. ` +
              `A per-sample forward unit must carry BOTH net and out so neither escapes the differential by omission.`,
          })
        } else {
          compareScalar(`per_sample.${sid}.forward.${uId}.out`, eUnit.out, rUnit.out)
        }
      }
      // COMPLETENESS — extra per-sample forward unit in the receipt not produced
      // by the engine. Emit in receipt insertion order for determinism.
      for (const uId of Object.keys(rForward)) {
        if (!eForwardSet.has(uId)) {
          failures.push({
            rule: 14,
            field_path: `per_sample.${sid}.forward.${uId}`,
            stored: 0,
            recomputed: 0,
            delta: 0,
            tolerance: 0,
            message:
              `Rule 14 (engine-recompute COMPLETENESS): the receipt's per_sample.${sid}.forward map declares unit ` +
              `${JSON.stringify(uId)} that the engine did NOT recompute. per_sample[sid].forward's key set must ` +
              `EQUAL the engine's recomputed per-sample forward key set (no extra/undeclared forward units).`,
          })
        }
      }
      // COMPLETENESS — per-sample loss.per_output dimension. The receipt's
      // per-sample loss.per_output key set must EQUAL the engine's recomputed
      // per-sample loss.per_output key set (a dropped per-sample loss component
      // escapes the differential exactly as a dropped top-level component does).
      const rLossPerOutput = rSample.loss?.per_output ?? {}
      const eLossPerOutputKeys = Object.keys(eSample.loss.per_output)
      const eLossPerOutputSet = new Set<string>(eLossPerOutputKeys)
      for (const uId of eLossPerOutputKeys) {
        const rVal = rLossPerOutput[uId]
        if (typeof rVal !== "number") {
          failures.push({
            rule: 14,
            field_path: `per_sample.${sid}.loss.per_output.${uId}`,
            stored: 0,
            recomputed: eSample.loss.per_output[uId]!,
            delta: 0,
            tolerance: 0,
            message:
              `Rule 14 (engine-recompute COMPLETENESS): the engine recomputed per-sample loss.per_output ` +
              `${JSON.stringify(uId)} (sample ${JSON.stringify(sid)}) = ${eSample.loss.per_output[uId]} but the ` +
              `receipt is missing it. per_sample[sid].loss.per_output's key set must EQUAL the engine's recomputed ` +
              `key set so no per-sample loss component escapes the differential by omission.`,
          })
        } else {
          compareScalar(
            `per_sample.${sid}.loss.per_output.${uId}`,
            eSample.loss.per_output[uId]!,
            rVal,
          )
        }
      }
      for (const uId of Object.keys(rLossPerOutput)) {
        if (!eLossPerOutputSet.has(uId)) {
          failures.push({
            rule: 14,
            field_path: `per_sample.${sid}.loss.per_output.${uId}`,
            stored: 0,
            recomputed: 0,
            delta: 0,
            tolerance: 0,
            message:
              `Rule 14 (engine-recompute COMPLETENESS): the receipt's per_sample.${sid}.loss.per_output declares ` +
              `output ${JSON.stringify(uId)} that the engine did NOT recompute. The key set must EQUAL the engine's ` +
              `recomputed key set (no extra/undeclared per-sample per-output losses).`,
          })
        }
      }
      // COMPLETENESS — per_sample[sid].loss.total must be present and numeric.
      // compareScalar early-returns on a non-number, so a DROPPED per-sample
      // loss.total would otherwise skip the comparison entirely (false PASS).
      if (typeof rSample.loss?.total !== "number") {
        failures.push({
          rule: 14,
          field_path: `per_sample.${sid}.loss.total`,
          stored: 0,
          recomputed: eSample.loss.total,
          delta: 0,
          tolerance: 0,
          message:
            `Rule 14 (engine-recompute COMPLETENESS): receipt per-sample ${JSON.stringify(sid)} is missing its ` +
            `loss.total but the engine recomputed loss.total=${eSample.loss.total}. A dropped per-sample loss.total ` +
            `escapes the differential by omission; it must be present and numeric.`,
        })
      } else {
        compareScalar(
          `per_sample.${sid}.loss.total`,
          eSample.loss.total,
          rSample.loss.total,
        )
      }
    }
  }

  // backward.output_error_signals[*].signal_value
  for (const uId of Object.keys(engineReceipt.backward.output_error_signals)) {
    const eSig = engineReceipt.backward.output_error_signals[uId]!
    const rSig = r.backward?.output_error_signals?.[uId]
    if (!rSig) continue
    compareScalar(
      `backward.output_error_signals.${uId}.signal_value`,
      eSig.signal_value,
      rSig.signal_value,
    )
  }

  // backward.hidden_error_signals[*].{backpropagated_sum, activation_derivative, signal_value}
  for (const uId of Object.keys(engineReceipt.backward.hidden_error_signals)) {
    const eSig = engineReceipt.backward.hidden_error_signals[uId]!
    const rSig = r.backward?.hidden_error_signals?.[uId]
    if (!rSig) continue
    compareScalar(
      `backward.hidden_error_signals.${uId}.backpropagated_sum`,
      eSig.backpropagated_sum,
      rSig.backpropagated_sum,
    )
    compareScalar(
      `backward.hidden_error_signals.${uId}.activation_derivative`,
      eSig.activation_derivative,
      rSig.activation_derivative,
    )
    compareScalar(
      `backward.hidden_error_signals.${uId}.signal_value`,
      eSig.signal_value,
      rSig.signal_value,
    )
  }

  // updates[*].{gradient, update, weight_after, optimizer.state_after.{m, v}}
  const rUpdatesByParam = new Map<string, Update>()
  for (const u of r.updates) rUpdatesByParam.set(u.parameter_id, u)
  for (const eUpdate of engineReceipt.updates) {
    const rUpdate = rUpdatesByParam.get(eUpdate.parameter_id)
    if (!rUpdate) {
      // FIX-2 (COMPLETENESS): the engine produced an update for this parameter
      // but the receipt has NO counterpart. Pre-fix this `continue` silently
      // skipped the parameter, so a receipt could launder fabricated math by
      // simply DROPPING a weight's update entry (selective omission) — its
      // gradient / update / final-state were never checked. AGREEMENT-on-present
      // is not enough; the receipt's update key set must COVER every engine-
      // updated parameter. Raise a Rule 14 failure rather than skipping.
      failures.push({
        rule: 14,
        parameter_id: eUpdate.parameter_id,
        field_path: `updates[${eUpdate.parameter_id}]`,
        stored: 0,
        recomputed: 0,
        delta: 0,
        tolerance: 0,
        message:
          `Rule 14 (engine-recompute COMPLETENESS): the engine produced an update for parameter ` +
          `${JSON.stringify(eUpdate.parameter_id)} (gradient=${eUpdate.gradient}, update=${eUpdate.update}) ` +
          `but the receipt's updates[] has NO entry for it. A dropped update entry is a SELECTIVE-` +
          `OMISSION laundering attempt — the receipt's updates key set must COVER every engine-updated ` +
          `parameter so no gradient/update/final-state escapes the differential by omission ` +
          `(generalizes the G-018 / Rule-19 key-set-EQUAL discipline to the parameter dimension).`,
      })
      continue
    }
    compareScalar(
      `updates[${eUpdate.parameter_id}].gradient`,
      eUpdate.gradient,
      rUpdate.gradient,
    )
    compareScalar(
      `updates[${eUpdate.parameter_id}].update`,
      eUpdate.update,
      rUpdate.update,
    )
    compareScalar(
      `updates[${eUpdate.parameter_id}].weight_after`,
      eUpdate.weight_after,
      rUpdate.weight_after,
    )
    // v0.9.1 — Adam/AdamW state_after differential. v0.9.2 — sgd_momentum
    // state_after differential. When engine emits optimizer state, compare
    // against receipt's stored values. Catches state-forge attacks where
    // moments / buffer are claimed but recomputation differs.
    const eOpt = (eUpdate as { optimizer?: { name?: unknown; state_after?: unknown } }).optimizer
    const rOpt = (rUpdate as { optimizer?: { name?: unknown; state_after?: unknown } }).optimizer
    if (eOpt?.state_after && rOpt?.state_after && eOpt.name === rOpt.name) {
      const eName = eOpt.name as string
      if (eName === "adam" || eName === "adamw") {
        const ea = eOpt.state_after as AdamState
        const ra = rOpt.state_after as AdamState
        compareScalar(
          `updates[${eUpdate.parameter_id}].optimizer.state_after.m`,
          ea.m,
          ra.m,
        )
        compareScalar(
          `updates[${eUpdate.parameter_id}].optimizer.state_after.v`,
          ea.v,
          ra.v,
        )
      } else if (eName === "sgd_momentum") {
        const ea = eOpt.state_after as MomentumState
        const ra = rOpt.state_after as MomentumState
        compareScalar(
          `updates[${eUpdate.parameter_id}].optimizer.state_after.buffer`,
          ea.buffer,
          ra.buffer,
        )
      }
    }
  }

  // parameters_after[*]
  for (const pid of Object.keys(engineReceipt.parameters_after)) {
    compareScalar(
      `parameters_after.${pid}`,
      engineReceipt.parameters_after[pid]!,
      r.parameters_after?.[pid],
    )
  }

  // FIX-2 (COMPLETENESS): parameters_after key set must EQUAL
  // topology.parameter_order. The per-key loop above only VISITS keys the engine
  // produced, and compareScalar early-returns when the receipt's value is
  // undefined — so a DROPPED parameters_after value (the parameter still declared
  // in parameter_order + parameters_before) escaped the differential entirely
  // (false PASS by selective omission). Mirror the G-018 / Rule-19 key-set-EQUAL
  // discipline on the parameter dimension: every declared parameter MUST have a
  // final-state value, and no extra/undeclared key may smuggle in.
  // `topo` + `topo.parameter_order` were validated non-null above (the early
  // schema-shape guards returned mathGateSkipped:false otherwise).
  const declaredParamOrder = topo.parameter_order!
  const declaredParamSet = new Set<string>(declaredParamOrder)
  const receiptParamsAfter = r.parameters_after ?? {}
  const observedParamKeys = Object.keys(receiptParamsAfter)
  const observedParamSet = new Set<string>(observedParamKeys)
  // Missing: declared in parameter_order but absent from parameters_after. Emit
  // in declared order for a deterministic failure stream.
  for (const pid of declaredParamOrder) {
    if (!observedParamSet.has(pid)) {
      failures.push({
        rule: 14,
        parameter_id: pid,
        field_path: `parameters_after.${pid}`,
        stored: 0,
        recomputed: 0,
        delta: 0,
        tolerance: 0,
        message:
          `Rule 14 (engine-recompute COMPLETENESS): parameter ${JSON.stringify(pid)} is declared in ` +
          `topology.parameter_order but ABSENT from parameters_after. A dropped final-state value ` +
          `escapes the engine-recompute differential by omission — parameters_after's key set must ` +
          `EQUAL topology.parameter_order (G-018 / Rule-19 key-set-EQUAL discipline, parameter dimension).`,
      })
    }
  }
  // Extra: present in parameters_after but not declared in parameter_order. Emit
  // in observed insertion order for determinism.
  for (const pid of observedParamKeys) {
    if (!declaredParamSet.has(pid)) {
      failures.push({
        rule: 14,
        parameter_id: pid,
        field_path: `parameters_after.${pid}`,
        stored: 0,
        recomputed: 0,
        delta: 0,
        tolerance: 0,
        message:
          `Rule 14 (engine-recompute COMPLETENESS): parameters_after contains parameter ${JSON.stringify(pid)} ` +
          `NOT declared in topology.parameter_order. parameters_after's key set must EQUAL ` +
          `topology.parameter_order (no extra/undeclared final-state keys).`,
      })
    }
  }

  // The gate RAN to completion (any disagreements are already in `failures`).
  return { mathGateSkipped: false }
}

/**
 * Rule 15 (v0.6): skip-basis required when recompute is skipped.
 *
 * When fixture_status.verification_state === "engine_recompute_skipped_
 * with_basis", attestor.skip_basis MUST be present AND in the closed
 * enum EXTERNAL_TRUST_BASIS_RECONCILER. Empty / missing / out-of-enum
 * fires Rule 15.
 *
 * Closed enum (mirrors src/general-engine.ts EXTERNAL_TRUST_BASIS):
 *   - hardware_nondeterminism
 *   - framework_op_unsupported
 *   - distributed_only_field
 *   - attested_third_party
 *
 * Leroy's verified-vs-trusted discipline applied: skipping the math gate
 * requires naming the reason on the record. Silent skipping is rejected.
 */
function checkRule15SkipBasis(
  r: Receipt,
  failures: ReconciliationFailure[],
): void {
  const verificationState = r.fixture_status?.verification_state
  if (verificationState !== "engine_recompute_skipped_with_basis") return

  const skipBasis = r.attestor?.skip_basis
  if (typeof skipBasis !== "string" || skipBasis.length === 0) {
    failures.push({
      rule: 15,
      field_path: "attestor.skip_basis",
      stored: 0,
      recomputed: 0,
      delta: 0,
      tolerance: 0,
      message:
        `Rule 15 (skip-basis required): fixture_status.verification_state is ` +
        `"engine_recompute_skipped_with_basis" but attestor.skip_basis is ` +
        (skipBasis === undefined ? "absent" : `empty (${JSON.stringify(skipBasis)})`) +
        `. Operator must name the basis from the closed enum ` +
        `EXTERNAL_TRUST_BASIS = [${EXTERNAL_TRUST_BASIS_RECONCILER.join(", ")}] on the record. ` +
        `Silent skipping is rejected — Leroy's verified-vs-trusted discipline.`,
    })
    return
  }
  if (
    !(EXTERNAL_TRUST_BASIS_RECONCILER as readonly string[]).includes(skipBasis)
  ) {
    failures.push({
      rule: 15,
      field_path: "attestor.skip_basis",
      stored: 0,
      recomputed: 0,
      delta: 0,
      tolerance: 0,
      message:
        `Rule 15 (skip-basis required): attestor.skip_basis=${JSON.stringify(skipBasis)} ` +
        `is not in the closed enum EXTERNAL_TRUST_BASIS = ` +
        `[${EXTERNAL_TRUST_BASIS_RECONCILER.join(", ")}]. Extending the vocabulary requires ` +
        `a coordinated source-code change — silent additions are rejected.`,
    })
  }
}

/**
 * Rule 16 (v0.6): attestation digest binding (gated).
 *
 * Fires ONLY when attestor.signed_subject_digest is present. When present,
 * recompute the canonical-byte hash of the receipt (with the
 * signed_subject_digest field stripped from the attestor block) and
 * assert it matches the declared digest.
 *
 * Catches SolarWinds-style "signed-but-substituted" attacks where a
 * valid signature is bound to mutated bytes. Signature *validity* (e.g.,
 * cosign verification of a cryptographic signature over the digest) is
 * OUT of scope for the reconciler — that's a CI-side concern. Rule 16
 * only checks the digest-binding integrity within the receipt itself.
 *
 * Silently skips when signed_subject_digest is absent — consistent with
 * Rule 13's GATED behavior.
 *
 * Format: "sha256:<64-hex>" (matches the schema's pattern constraint).
 *
 * @param rawReceipt  The original unknown receipt value (for canonical-
 *                    byte hashing — must be the JSON-parsed object, not
 *                    the narrowed Receipt type, because hashReceipt
 *                    re-emits via the canonical emitter and needs the
 *                    full object).
 */
function checkRule16AttestationBinding(
  rawReceipt: unknown,
  r: Receipt,
  failures: ReconciliationFailure[],
): void {
  const digest = r.attestor?.signed_subject_digest
  if (typeof digest !== "string" || digest.length === 0) return // GATED

  // Validate digest format BEFORE recomputing — saves a hash call on
  // structurally-broken receipts.
  const match = digest.match(/^sha256:([0-9a-f]{64})$/)
  if (!match) {
    failures.push({
      rule: 16,
      field_path: "attestor.signed_subject_digest",
      stored: 0,
      recomputed: 0,
      delta: 0,
      tolerance: 0,
      message:
        `Rule 16 (attestation digest binding): attestor.signed_subject_digest ` +
        `${JSON.stringify(digest)} is not in the expected "sha256:<64-hex>" format.`,
    })
    return
  }

  // Copy only the branch being stripped. The emitter validates its own bytes.
  let recomputedDigest: string
  try {
    const receipt = rawReceipt as GeneralReceipt
    const attestor = { ...receipt.attestor! }
    delete attestor.signed_subject_digest
    const stripped = { ...receipt, attestor }
    const bytes = emitGeneralReceipt(stripped)
    const unemittedDiff = findUnemittedFieldDiff(stripped, JSON.parse(bytes), "")
    if (unemittedDiff !== null) {
      failures.push({
        rule: 16,
        field_path: "attestor.signed_subject_digest",
        stored: 0,
        recomputed: 0,
        delta: 0,
        tolerance: 0,
        message:
          `Rule 16 (attestation digest binding): receipt contains unhashed or modified field ` +
          `not preserved by canonical emission (${unemittedDiff}).`,
      })
      return
    }
    recomputedDigest = "sha256:" + createHash("sha256").update(bytes).digest("hex")
  } catch (err) {
    failures.push({
      rule: 16,
      field_path: "attestor.signed_subject_digest",
      stored: 0,
      recomputed: 0,
      delta: 0,
      tolerance: 0,
      message:
        `Rule 16 (attestation digest binding): canonical-emit/hash threw on the stripped receipt: ` +
        `${err instanceof Error ? err.message : String(err)}.`,
    })
    return
  }

  if (recomputedDigest !== digest) {
    failures.push({
      rule: 16,
      field_path: "attestor.signed_subject_digest",
      stored: 0,
      recomputed: 0,
      delta: 0,
      tolerance: 0,
      message:
        `Rule 16 (attestation digest binding): declared digest ${digest} does not match ` +
        `recomputed digest ${recomputedDigest}. The receipt bytes have been mutated after ` +
        `the digest was bound — SolarWinds-style "signed-but-substituted" attack signature. ` +
        `Signature validity (cosign verification) is out of scope for the reconciler; this ` +
        `check only catches digest-binding integrity within the receipt itself.`,
    })
  }
}

/**
 * Rule 18 (v0.9): batch reduction consistency (GATED).
 *
 * Fires when `receipt.batch` is present AND `loss.reduction` is "mean" or
 * "sum". Asserts:
 *
 *   loss.total == reduction(loss.per_sample.values(), batch.reduction)
 *
 * Catches mean-vs-sum confusion structurally — the canonical attack class
 * where a producer claims `reduction: "mean"` but emits
 * `loss.total = sum(per_sample)` (off by a factor of N).
 *
 * Silently skips:
 *   - Unbatched receipts (no `batch` block).
 *   - Batched receipts with `loss.reduction = "none"` (no reduction claimed).
 *   - Batched receipts where `loss.per_sample` is absent (the importer/producer
 *     chose not to expose per-sample loss; Rule 18 cannot verify what isn't
 *     declared). Note: for observer-mode imports, the importer ALWAYS populates
 *     `loss.per_sample` when batch is present, so this skip-path only applies
 *     to engine-authored receipts that opted out.
 */
function checkRule18BatchReduction(
  r: Receipt,
  tolerance: TolerancePolicy,
  failures: ReconciliationFailure[],
): void {
  // GATED on batch presence + reduction in {mean, sum} + per_sample present.
  const batch = (r as { batch?: { reduction: string; sample_order: string[] } }).batch
  if (!batch) return
  if (batch.reduction !== "mean" && batch.reduction !== "sum") return
  const loss = r.loss as { per_sample?: Record<string, number>; total: number }
  if (!loss.per_sample) return

  // Compute expected total via reduction over sample_order (canonical iteration).
  const perSampleValues: number[] = []
  for (const sid of batch.sample_order) {
    const v = loss.per_sample[sid]
    if (typeof v !== "number") {
      // Sample missing from per_sample map — Rule 19 catches this directly;
      // Rule 18 silently skips the reduction check to avoid duplicate fires.
      return
    }
    perSampleValues.push(v)
  }
  let expectedTotal: number
  if (batch.reduction === "mean") {
    expectedTotal = perSampleValues.reduce((a, b) => a + b, 0) / perSampleValues.length
  } else {
    expectedTotal = perSampleValues.reduce((a, b) => a + b, 0)
  }
  const declared = loss.total
  const check = applyToleranceCheck(declared, expectedTotal, tolerance)
  if (!check.ok) {
    failures.push({
      rule: 18,
      field_path: "loss.total",
      stored: declared,
      recomputed: expectedTotal,
      delta: check.delta,
      tolerance: check.appliedTolerance,
      message:
        `Rule 18 (batch reduction consistency): loss.total ${declared} does not match ` +
        `${batch.reduction}(loss.per_sample.values()) = ${expectedTotal} ` +
        `(${perSampleValues.length} samples, reduction=${batch.reduction}). ` +
        `Catches the mean-vs-sum confusion attack class — a producer claiming reduction=${batch.reduction} ` +
        `but emitting loss.total with the OTHER reduction (off by a factor of N).`,
    })
  }
}

/**
 * Rule 19 (v0.9): sample-set coherence (GATED).
 *
 * Precisely scoped per the v0.9 lock: "When batch.sample_order is present,
 * every ordered per-sample projection used for reduction, emission, or
 * canonical digest construction must be derived by iterating exactly that
 * order. Missing, duplicate, or out-of-order sample IDs fail."
 *
 * Concretely, this rule asserts:
 *   (a) batch.sample_order has no duplicates (already enforced by schema's
 *       uniqueItems but re-checked at reconcile time as defense in depth).
 *   (b) For every per-sample MAP in the receipt (loss.per_sample, top-level
 *       per_sample), the key set EQUALS the set of batch.sample_order entries.
 *       Missing IDs (gap), extra IDs (extra), or wrong IDs (substitution)
 *       all fire.
 *
 * Does NOT fire on:
 *   - Unbatched receipts (no batch block).
 *   - Maps that aren't declared as per-sample projections (e.g.,
 *     parameters_before, which is keyed by parameter_id not sample_id).
 *
 * Canonical-emission discipline handles the ordering: emit.ts emitPerSample
 * iterates batch.sample_order. Rule 19 verifies the underlying data has the
 * right key set so that iteration is correct.
 */
function checkRule19SampleSetCoherence(
  r: Receipt,
  failures: ReconciliationFailure[],
): void {
  const batch = (r as { batch?: { sample_order: string[] } }).batch
  if (!batch) return
  const sampleOrder = batch.sample_order

  // (a) Duplicate detection (defense in depth — schema's uniqueItems already
  // catches this at validation time).
  const seen = new Set<string>()
  for (let i = 0; i < sampleOrder.length; i += 1) {
    const sid = sampleOrder[i]!
    if (seen.has(sid)) {
      failures.push({
        rule: 19,
        field_path: `batch.sample_order[${i}]`,
        stored: 0,
        recomputed: 0,
        delta: 0,
        tolerance: 0,
        message:
          `Rule 19 (sample-set coherence): batch.sample_order contains duplicate sample_id ${JSON.stringify(sid)} ` +
          `at index ${i}. Per-sample projections must be derived by iterating an unambiguous order.`,
      })
      return // Don't cascade further — duplicate sample_order makes set comparisons meaningless.
    }
    seen.add(sid)
  }

  const declared = new Set(sampleOrder)

  // (b) Per-sample map key-set checks. Iterate every per-sample map in the
  // receipt and assert its keys EQUAL batch.sample_order set.
  const lossPerSample = (r.loss as { per_sample?: Record<string, number> }).per_sample
  if (lossPerSample) {
    checkSampleKeySet(
      declared,
      lossPerSample,
      "loss.per_sample",
      failures,
    )
  }
  const topPerSample = (r as { per_sample?: Record<string, unknown> }).per_sample
  if (topPerSample) {
    checkSampleKeySet(declared, topPerSample, "per_sample", failures)
  }
}

/**
 * Helper for Rule 19: assert per-sample map's key set equals declared set.
 * Surfaces missing IDs (in declared but not in map) and extra IDs (in map
 * but not in declared) as separate failures with clear field_paths.
 */
function checkSampleKeySet(
  declared: ReadonlySet<string>,
  perSampleMap: Record<string, unknown>,
  mapPath: string,
  failures: ReconciliationFailure[],
): void {
  const observed = new Set(Object.keys(perSampleMap))
  // Missing: in declared but not in observed.
  for (const sid of declared) {
    if (!observed.has(sid)) {
      failures.push({
        rule: 19,
        field_path: `${mapPath}.${sid}`,
        stored: 0,
        recomputed: 0,
        delta: 0,
        tolerance: 0,
        message:
          `Rule 19 (sample-set coherence): ${mapPath} is missing sample_id ${JSON.stringify(sid)} ` +
          `declared in batch.sample_order. Every ordered per-sample projection must include all sample IDs.`,
      })
    }
  }
  // Extra: in observed but not in declared.
  for (const sid of observed) {
    if (!declared.has(sid)) {
      failures.push({
        rule: 19,
        field_path: `${mapPath}.${sid}`,
        stored: 0,
        recomputed: 0,
        delta: 0,
        tolerance: 0,
        message:
          `Rule 19 (sample-set coherence): ${mapPath} contains sample_id ${JSON.stringify(sid)} ` +
          `not declared in batch.sample_order. Per-sample projections must use only declared sample IDs.`,
      })
    }
  }
}

/**
 * Rule 17 (v0.8): trace-bundle binding (GATED).
 *
 * Fires ONLY when any receipt in the multi-record input declares
 * `attestor.bundle_root_digest`. When fired, asserts three properties:
 *   (a) Co-presence: every receipt in the bundle declares the field
 *       (heterogeneous binding is rejected).
 *   (b) Value consistency: every receipt's bundle_root_digest is the
 *       same string.
 *   (c) Recompute: concatenate canonical bytes of every receipt with
 *       its own bundle_root_digest field stripped, sha256 the stream,
 *       and assert the result matches the declared value.
 *
 * Catches BUNDLE INTEGRITY failures: accidental splice, post-binding
 * mutation of a receipt's bytes, inconsistent bundle roots when the
 * digest was not recomputed after the change, receipt reordering after
 * binding.
 *
 * Rule 17 is NOT a producer-authenticity check. An attacker who controls
 * all receipt bytes AND recomputes the bundle digest passes Rule 17
 * trivially. For producer-identity binding, combine bundle_root_digest
 * with Rule 16's signed_subject_digest, an external signature, or an
 * out-of-band attestation. Rule 17 is a tamper-evidence layer, not an
 * authentication layer.
 *
 * Silently skips when no receipt declares the field — consistent with
 * Rule 16's GATED behavior. Fires only from `reconcileMultiStep` because
 * the bundle context (which receipts comprise the trace) is meaningful
 * only across a multi-record sequence.
 */
function checkRule17BundleBinding(
  rawReceipts: ReadonlyArray<unknown>,
  failures: ReconciliationFailure[],
): void {
  // Collect declared bundle_root_digest from each receipt's attestor.
  const digests = rawReceipts.map((r) => {
    if (r === null || typeof r !== "object") return undefined
    const a = (r as { attestor?: { bundle_root_digest?: unknown } }).attestor
    if (!a || typeof a !== "object") return undefined
    const d = (a as { bundle_root_digest?: unknown }).bundle_root_digest
    return typeof d === "string" ? d : undefined
  })

  const anyDeclared = digests.some((d) => d !== undefined)
  if (!anyDeclared) return // GATED — silent skip

  // (a) Co-presence: every receipt must declare the field once any does.
  const allDeclared = digests.every((d) => d !== undefined)
  if (!allDeclared) {
    const firstMissing = digests.findIndex((d) => d === undefined)
    failures.push({
      rule: 17,
      field_path: `receipts[${firstMissing}].attestor.bundle_root_digest`,
      stored: 0,
      recomputed: 0,
      delta: 0,
      tolerance: 0,
      message:
        `Rule 17 (trace-bundle binding): heterogeneous binding — some receipts declare ` +
        `attestor.bundle_root_digest and others do not. First receipt missing the field: ` +
        `index ${firstMissing}. Either bind the whole bundle (all receipts carry the same ` +
        `bundle_root_digest) or none. Rule 17 is a BUNDLE INTEGRITY check, NOT a producer-` +
        `authenticity check.`,
    })
    return
  }

  // (b) Value consistency: every receipt's digest must be identical.
  const first = digests[0]!
  for (let i = 1; i < digests.length; i += 1) {
    if (digests[i] !== first) {
      failures.push({
        rule: 17,
        field_path: `receipts[${i}].attestor.bundle_root_digest`,
        stored: 0,
        recomputed: 0,
        delta: 0,
        tolerance: 0,
        message:
          `Rule 17 (trace-bundle binding): bundle_root_digest mismatch at receipt[${i}]. ` +
          `Expected ${first} (from receipt[0]); got ${digests[i]}. All receipts in a bundle ` +
          `MUST declare the same bundle_root_digest value.`,
      })
      return
    }
  }

  // Validate digest format BEFORE recomputing.
  const match = first.match(/^sha256:([0-9a-f]{64})$/)
  if (!match) {
    failures.push({
      rule: 17,
      field_path: "receipts[0].attestor.bundle_root_digest",
      stored: 0,
      recomputed: 0,
      delta: 0,
      tolerance: 0,
      message:
        `Rule 17 (trace-bundle binding): bundle_root_digest ${JSON.stringify(first)} ` +
        `is not in the expected "sha256:<64-hex>" format.`,
    })
    return
  }

  // (c) Recompute: strip bundle_root_digest from each receipt, re-emit
  // canonical bytes, verify no unemitted fields were dropped, concatenate,
  // sha256, compare.
  let recomputedDigest: string
  try {
    const hash = createHash("sha256")
    for (let i = 0; i < rawReceipts.length; i += 1) {
      const receipt = rawReceipts[i] as GeneralReceipt
      const attestor = { ...receipt.attestor! }
      delete attestor.bundle_root_digest
      const stripped = { ...receipt, attestor }
      const bytes = emitGeneralReceipt(stripped)
      const unemittedDiff = findUnemittedFieldDiff(stripped, JSON.parse(bytes), `receipts[${i}]`)
      if (unemittedDiff !== null) {
        failures.push({
          rule: 17,
          field_path: `receipts[${i}].attestor.bundle_root_digest`,
          stored: 0,
          recomputed: 0,
          delta: 0,
          tolerance: 0,
          message:
            `Rule 17 (trace-bundle binding): receipt[${i}] contains unhashed or modified field ` +
            `not preserved by canonical emission (${unemittedDiff}).`,
        })
        return
      }
      hash.update(bytes)
    }
    recomputedDigest = "sha256:" + hash.digest("hex")
  } catch (err) {
    failures.push({
      rule: 17,
      field_path: "receipts[*].attestor.bundle_root_digest",
      stored: 0,
      recomputed: 0,
      delta: 0,
      tolerance: 0,
      message:
        `Rule 17 (trace-bundle binding): canonical-emit threw while recomputing the bundle ` +
        `digest from receipts: ${err instanceof Error ? err.message : String(err)}.`,
    })
    return
  }

  if (recomputedDigest !== first) {
    failures.push({
      rule: 17,
      field_path: "receipts[*].attestor.bundle_root_digest",
      stored: 0,
      recomputed: 0,
      delta: 0,
      tolerance: 0,
      message:
        `Rule 17 (trace-bundle binding): declared bundle_root_digest ${first} does not match ` +
        `recomputed digest ${recomputedDigest}. Receipt bytes have been mutated, spliced, or ` +
        `reordered after the bundle digest was bound. NOTE: Rule 17 is a BUNDLE INTEGRITY ` +
        `check, NOT a producer-authenticity check — an attacker who controls all receipt ` +
        `bytes and recomputes the bundle digest passes Rule 17 trivially. Combine with Rule 16 ` +
        `signed_subject_digest or an external signature for producer-identity binding.`,
    })
  }
}

// ============================================================================
// v0.9.1 — Adam + AdamW rules (20, 22, 23, 24, 25, 26). Rule 21 RESERVED for
// momentum SGD in v0.9.2 — no Rule-21 failure record is emitted here, and the
// doctrine test does not expect a paired fixture for it. (The comment
// intentionally avoids the literal lowercase-rule pattern that the doctrine
// test scans for.) Trust framing: all Adam rules are structural-consistency
// checks, NOT producer-authenticity
// checks. An attacker who controls every byte of the sidecar and recomputes
// a consistent (g, m, v, update) quadruple passes Rules 22-24 trivially —
// analogous to Rule 17's bundle-integrity caveat and the Fang et al. 2023
// EuroS&P spoofing class against Proof-of-Learning (arXiv:2208.03567). For
// producer-identity binding, combine with Rule 16 (signed_subject_digest),
// Sigstore / cosign signature, or out-of-band attestation.
// ============================================================================

/**
 * Read optimizer_config off a receipt with type narrowing. Returns undefined
 * when the field is absent (SGD-only receipts) — callers of Adam-family
 * rules silently no-op when this returns undefined.
 */
function readOptimizerConfig(
  r: Receipt,
): {
  name: string
  learning_rate?: number
  beta1?: number
  beta2?: number
  epsilon?: number
  weight_decay?: number
  t?: number
  momentum?: number
  nesterov?: unknown
  dampening?: unknown
} | undefined {
  const oc = (r as { optimizer_config?: unknown }).optimizer_config
  if (oc === null || oc === undefined || typeof oc !== "object") return undefined
  const ocAny = oc as Record<string, unknown>
  const name = ocAny.name
  if (typeof name !== "string") return undefined
  return {
    name,
    ...(typeof ocAny.learning_rate === "number" ? { learning_rate: ocAny.learning_rate } : {}),
    ...(typeof ocAny.beta1 === "number" ? { beta1: ocAny.beta1 } : {}),
    ...(typeof ocAny.beta2 === "number" ? { beta2: ocAny.beta2 } : {}),
    ...(typeof ocAny.epsilon === "number" ? { epsilon: ocAny.epsilon } : {}),
    ...(typeof ocAny.weight_decay === "number" ? { weight_decay: ocAny.weight_decay } : {}),
    ...(typeof ocAny.t === "number" ? { t: ocAny.t } : {}),
    ...(typeof ocAny.momentum === "number" ? { momentum: ocAny.momentum } : {}),
    ...(ocAny.nesterov !== undefined ? { nesterov: ocAny.nesterov } : {}),
    ...(ocAny.dampening !== undefined ? { dampening: ocAny.dampening } : {}),
  }
}

/**
 * True iff the update's optimizer.name is "adam" or "adamw".
 */
function isAdamFamilyUpdate(u: Receipt["updates"][number]): boolean {
  const name = (u as { optimizer?: { name?: unknown } }).optimizer?.name
  return name === "adam" || name === "adamw"
}

/**
 * v0.13 — SGD coupled-L2 weight-decay coefficient (the documented Rule 7 third
 * branch). Returns the top-level optimizer_config.weight_decay ONLY when the
 * optimizer is the SGD family ("sgd" or "sgd_momentum") and weight_decay is a
 * non-negative finite number; otherwise 0 (no coupled L2).
 *
 * Coupled L2 (PyTorch torch.optim.SGD(weight_decay=lambda)) folds the decay
 * into the GRADIENT before the buffer/update. The receipt's stored `gradient`
 * is the BASE loss gradient (Rule 4 checks gradient == product(factors), so
 * the decay is NOT in the factors). The reconciler re-derives the effective
 * descent gradient `grad_eff = gradient - wd*param` here and feeds it into
 * Rules 5 (plain sgd) and 21a/21b/21c (sgd_momentum). The sign is MINUS
 * because the engine stores the loss gradient in DESCENT direction, the
 * negation of PyTorch's ascent `d_p += wd*param`.
 *
 * This is DISTINCT from AdamW's DECOUPLED weight decay (Rule 6/7 AdamW branch),
 * which applies (1 - lr*wd) to the parameter at the update step and NEVER
 * enters the gradient/buffer. Adam/AdamW carry weight_decay too but with the
 * decoupled meaning — this helper returns 0 for them, so the coupled-L2
 * gradient fold never fires on the Adam family.
 *
 * Returns 0 (and never re-derives) when weight_decay is absent or 0, so
 * existing no-decay SGD-family receipts reconcile byte-equivalently.
 */
function sgdFamilyCoupledL2WeightDecay(r: Receipt): number {
  const oc = readOptimizerConfig(r)
  if (!oc) return 0
  if (oc.name !== "sgd" && oc.name !== "sgd_momentum") return 0
  const wd = oc.weight_decay
  if (typeof wd !== "number" || !Number.isFinite(wd) || wd < 0) return 0
  return wd
}

/**
 * v0.9.2 — true iff the update's optimizer.name is "sgd_momentum"
 * (classical PyTorch-style SGD momentum; Nesterov reserved for v0.9.3).
 */
function isSgdMomentumUpdate(u: Receipt["updates"][number]): boolean {
  const name = (u as { optimizer?: { name?: unknown } }).optimizer?.name
  return name === "sgd_momentum"
}

/**
 * v0.9.2 — true iff the update's optimizer.name names any optimizer
 * that carries per-parameter state ({adam, adamw, sgd_momentum}).
 * Used by Rule 20 (state-shape consistency) to gate state-presence checks.
 */
function isOptimizerWithStateUpdate(u: Receipt["updates"][number]): boolean {
  return isAdamFamilyUpdate(u) || isSgdMomentumUpdate(u)
}

/**
 * Rule 20 (v0.9.1): optimizer-state shape consistency (GATED).
 *
 * Fires when ANY update has optimizer.name in {adam, adamw}. Checks:
 *   (a) Top-level optimizer_config block is present.
 *   (b) optimizer_config.name matches the per-update optimizer.name (consistent
 *       across all updates in the receipt — uniform optimizer per receipt).
 *   (c) Every Adam/AdamW update carries state_before + state_after, each with
 *       finite numeric m and non-negative finite v.
 *   (d) optimizer_config.beta1, beta2, epsilon, t present and within bounds.
 *   (e) For adamw, optimizer_config.weight_decay present and >= 0.
 *
 * Catches optimizer-name-vs-state-shape mismatch (e.g. name='adam' but no
 * state block; name='adam' but factors reference AMSGrad-only field —
 * adam.bad-amsgrad-confusion fixture mutates a factor name to fire this
 * rule via the "extra field" path; in v0.9.1 we narrow the fixture to
 * mutating optimizer.name rather than introducing a max_v field since
 * the AdamState schema rejects max_v as additionalProperties:false).
 */
function checkRule20OptimizerStateShape(
  r: Receipt,
  failures: ReconciliationFailure[],
): void {
  const adamUpdates = r.updates.filter(isAdamFamilyUpdate)
  const momentumUpdates = r.updates.filter(isSgdMomentumUpdate)
  if (adamUpdates.length === 0 && momentumUpdates.length === 0) return // GATED — no stateful optimizer updates, silent skip
  const oc = readOptimizerConfig(r)
  const declaredOptimizerName = adamUpdates.length > 0
    ? (adamUpdates[0]! as { optimizer: { name: string } }).optimizer.name
    : (momentumUpdates[0]! as { optimizer: { name: string } }).optimizer.name
  if (!oc) {
    failures.push({
      rule: 20,
      field_path: "optimizer_config",
      stored: 0,
      recomputed: 0,
      delta: 0,
      tolerance: 0,
      message:
        `Rule 20 (optimizer-state shape consistency): updates declare ${declaredOptimizerName} (e.g. ` +
        `updates[0].optimizer.name='${declaredOptimizerName}') but top-level optimizer_config block is ` +
        `missing. Adam/AdamW/sgd_momentum receipts MUST carry optimizer_config with name + learning_rate ` +
        `+ optimizer-specific hyperparameters (Adam/AdamW: beta1/beta2/epsilon/t + weight_decay for adamw; ` +
        `sgd_momentum: momentum). NOTE: Rule 20 is a STRUCTURAL CONSISTENCY check, NOT a producer-` +
        `authenticity check — an attacker can populate optimizer_config consistently and pass this rule.`,
    })
    return
  }
  if (oc.name !== "adam" && oc.name !== "adamw" && oc.name !== "sgd_momentum") {
    failures.push({
      rule: 20,
      field_path: "optimizer_config.name",
      stored: 0,
      recomputed: 0,
      delta: 0,
      tolerance: 0,
      message:
        `Rule 20 (optimizer-state shape consistency): updates declare a stateful optimizer but ` +
        `optimizer_config.name='${oc.name}' (expected 'adam', 'adamw', or 'sgd_momentum'). Per-update ` +
        `and top-level optimizer name MUST agree.`,
    })
    return
  }
  // (b) Per-update name agreement with optimizer_config.name.
  for (let i = 0; i < r.updates.length; i += 1) {
    const u = r.updates[i]!
    const uName = (u as { optimizer: { name: string } }).optimizer.name
    if (uName !== "sgd" && uName !== oc.name) {
      failures.push({
        rule: 20,
        parameter_id: u.parameter_id,
        field_path: `updates[${i}].optimizer.name`,
        stored: 0,
        recomputed: 0,
        delta: 0,
        tolerance: 0,
        message:
          `Rule 20: updates[${i}].optimizer.name='${uName}' but optimizer_config.name='${oc.name}'. ` +
          `Per-update and top-level optimizer name MUST agree (uniform optimizer per receipt in v0.9.1+; ` +
          `per-parameter-group heterogeneity deferred to v0.9.x).`,
      })
    }
  }
  // (d) hyperparameter presence — dispatch on optimizer family.
  if (oc.name === "adam" || oc.name === "adamw") {
    if (typeof oc.beta1 !== "number" || oc.beta1 <= 0 || oc.beta1 >= 1) {
      failures.push({
        rule: 20,
        field_path: "optimizer_config.beta1",
        stored: typeof oc.beta1 === "number" ? oc.beta1 : 0,
        recomputed: 0, delta: 0, tolerance: 0,
        message: `Rule 20: optimizer_config.beta1 must be a number in (0, 1) (got ${String(oc.beta1)}). ` +
          `Kingma & Ba 2014 Algorithm 1 defaults beta1=0.9.`,
      })
    }
    if (typeof oc.beta2 !== "number" || oc.beta2 <= 0 || oc.beta2 >= 1) {
      failures.push({
        rule: 20,
        field_path: "optimizer_config.beta2",
        stored: typeof oc.beta2 === "number" ? oc.beta2 : 0,
        recomputed: 0, delta: 0, tolerance: 0,
        message: `Rule 20: optimizer_config.beta2 must be a number in (0, 1) (got ${String(oc.beta2)}). ` +
          `Kingma & Ba 2014 Algorithm 1 defaults beta2=0.999.`,
      })
    }
    if (typeof oc.epsilon !== "number" || oc.epsilon <= 0) {
      failures.push({
        rule: 20,
        field_path: "optimizer_config.epsilon",
        stored: typeof oc.epsilon === "number" ? oc.epsilon : 0,
        recomputed: 0, delta: 0, tolerance: 0,
        message: `Rule 20: optimizer_config.epsilon must be a positive number (got ${String(oc.epsilon)}). ` +
          `Kingma & Ba 2014 Algorithm 1 defaults epsilon=1e-8.`,
      })
    }
    if (typeof oc.t !== "number" || !Number.isInteger(oc.t) || oc.t < 1) {
      failures.push({
        rule: 20,
        field_path: "optimizer_config.t",
        stored: typeof oc.t === "number" ? oc.t : 0,
        recomputed: 0, delta: 0, tolerance: 0,
        message: `Rule 20: optimizer_config.t must be a positive integer (got ${String(oc.t)}). ` +
          `Kingma & Ba 2014 Algorithm 1 indexes the timestep starting at 1.`,
      })
    }
    if (oc.name === "adamw") {
      if (typeof oc.weight_decay !== "number" || !Number.isFinite(oc.weight_decay) || oc.weight_decay < 0) {
        failures.push({
          rule: 20,
          field_path: "optimizer_config.weight_decay",
          stored: typeof oc.weight_decay === "number" ? oc.weight_decay : 0,
          recomputed: 0, delta: 0, tolerance: 0,
          message:
            `Rule 20: optimizer_config.weight_decay is REQUIRED for AdamW (got ${String(oc.weight_decay)}). ` +
            `AdamW adds decoupled weight decay (Loshchilov & Hutter 2017 arXiv:1711.05101 Alg 2 line 12) — ` +
            `applied directly to the parameter at the parameter-update step. Explicitly contrasted with ` +
            `coupled L2 (which folds wd into the gradient; rejected by Rule 24 AdamW branch).`,
        })
      }
    }
  } else if (oc.name === "sgd_momentum") {
    // v0.9.2 — classical PyTorch-style SGD momentum hyperparameter checks.
    if (typeof oc.momentum !== "number" || oc.momentum <= 0 || oc.momentum >= 1) {
      failures.push({
        rule: 20,
        field_path: "optimizer_config.momentum",
        stored: typeof oc.momentum === "number" ? oc.momentum : 0,
        recomputed: 0, delta: 0, tolerance: 0,
        message:
          `Rule 20: optimizer_config.momentum must be a number in (0, 1) (got ${String(oc.momentum)}). ` +
          `Classical PyTorch-style SGD momentum (Sutskever et al. 2013 ICML / PyTorch torch.optim.SGD) ` +
          `uses mu in (0, 1); typically 0.9.`,
      })
    }
    // v0.9.3 — Nesterov + dampening accepted. Bounds + PyTorch combo check.
    if (oc.nesterov !== undefined && typeof oc.nesterov !== "boolean") {
      failures.push({
        rule: 20,
        field_path: "optimizer_config.nesterov",
        stored: 0, recomputed: 0, delta: 0, tolerance: 0,
        message:
          `Rule 20: optimizer_config.nesterov must be a boolean when present (got ${String(oc.nesterov)}). ` +
          `v0.9.3 widens nesterov from v0.9.2's const false to boolean; the schema's enum/type clause ` +
          `should have already rejected this — reconciler defense-in-depth.`,
      })
    }
    if (oc.dampening !== undefined) {
      if (typeof oc.dampening !== "number" || !Number.isFinite(oc.dampening) || oc.dampening < 0 || oc.dampening >= 1) {
        failures.push({
          rule: 20,
          field_path: "optimizer_config.dampening",
          stored: typeof oc.dampening === "number" ? oc.dampening : 0,
          recomputed: 0, delta: 0, tolerance: 0,
          message:
            `Rule 20: optimizer_config.dampening must be a finite number in [0, 1) when present ` +
            `(got ${String(oc.dampening)}). PyTorch's torch.optim.SGD(dampening=tau) recurrence: ` +
            `buffer_t = momentum * buffer_{t-1} + (1 - tau) * gradient.`,
        })
      }
    }
    // v0.9.3 NEW: PyTorch's torch.optim.SGD.__init__ raises ValueError on
    // nesterov=true && dampening>0. Schema mirrors via allOf if/then; this
    // is defense-in-depth at the reconciler.
    if (oc.nesterov === true && typeof oc.dampening === "number" && oc.dampening !== 0) {
      failures.push({
        rule: 20,
        field_path: "optimizer_config.dampening",
        stored: oc.dampening,
        recomputed: 0,
        delta: 0,
        tolerance: 0,
        message:
          `Rule 20: optimizer_config.nesterov === true requires optimizer_config.dampening absent or === 0 ` +
          `(got dampening=${oc.dampening}). PyTorch's torch.optim.SGD.__init__ raises ValueError ` +
          `("Nesterov momentum requires a momentum and zero dampening") on this exact combination — ` +
          `Sutskever et al. 2013 ICML §2 Nesterov lookahead derivation assumes an undamped buffer.`,
      })
    }
    // v0.13 — SGD coupled L2 weight decay (the documented Rule 7 third branch).
    // weight_decay is OPTIONAL for sgd_momentum; when present it must be a
    // non-negative finite number (PyTorch torch.optim.SGD(weight_decay=lambda),
    // lambda >= 0). Coupled L2 folds the decay into the gradient before the
    // momentum buffer — DISTINCT from AdamW's DECOUPLED weight decay. The actual
    // recurrence + update check (with grad_eff = gradient - wd*param) is Rule 21;
    // Rule 20 only validates the hyperparameter shape here.
    if (oc.weight_decay !== undefined) {
      if (typeof oc.weight_decay !== "number" || !Number.isFinite(oc.weight_decay) || oc.weight_decay < 0) {
        failures.push({
          rule: 20,
          field_path: "optimizer_config.weight_decay",
          stored: typeof oc.weight_decay === "number" ? oc.weight_decay : 0,
          recomputed: 0, delta: 0, tolerance: 0,
          message:
            `Rule 20: optimizer_config.weight_decay must be a non-negative finite number for ` +
            `name === 'sgd_momentum' (got ${String(oc.weight_decay)}). PyTorch torch.optim.SGD(weight_decay=lambda) ` +
            `with lambda >= 0 applies COUPLED L2 (folded into the gradient before the momentum buffer) — ` +
            `DISTINCT from AdamW's DECOUPLED weight decay. weight_decay === 0 collapses to the no-decay path.`,
        })
      }
    }
  }
  // (c) per-update state_before + state_after presence + finiteness — dispatch on optimizer family.
  for (let i = 0; i < r.updates.length; i += 1) {
    const u = r.updates[i]!
    if (!isOptimizerWithStateUpdate(u)) continue
    const opt = (u as { optimizer: { name: string; state_before?: unknown; state_after?: unknown } }).optimizer
    const uName = opt.name
    for (const which of ["state_before", "state_after"] as const) {
      const st = opt[which]
      if (st === null || st === undefined || typeof st !== "object") {
        failures.push({
          rule: 20,
          parameter_id: u.parameter_id,
          field_path: `updates[${i}].optimizer.${which}`,
          stored: 0, recomputed: 0, delta: 0, tolerance: 0,
          message:
            `Rule 20: updates[${i}].optimizer.${which} is REQUIRED when optimizer.name in {adam, adamw, sgd_momentum} ` +
            `(got ${String(st)} on optimizer.name='${uName}'). ` +
            (uName === "sgd_momentum"
              ? `sgd_momentum state shape is MomentumState ({buffer}); PyTorch's state['momentum_buffer'].`
              : `Adam/AdamW state shape is AdamState ({m, v}); Kingma & Ba 2014 Algorithm 1.`),
        })
        continue
      }
      const stAny = st as Record<string, unknown>
      if (uName === "sgd_momentum") {
        // MomentumState shape: {buffer: number}.
        if (typeof stAny.buffer !== "number" || !Number.isFinite(stAny.buffer)) {
          failures.push({
            rule: 20,
            parameter_id: u.parameter_id,
            field_path: `updates[${i}].optimizer.${which}.buffer`,
            stored: typeof stAny.buffer === "number" ? stAny.buffer : 0, recomputed: 0, delta: 0, tolerance: 0,
            message: `Rule 20: updates[${i}].optimizer.${which}.buffer must be a finite number ` +
              `(got ${String(stAny.buffer)}). MomentumState ({buffer}) is the sgd_momentum state shape.`,
          })
        }
        // Reject Adam fields on a MomentumState shape (cross-validation).
        if (stAny.m !== undefined || stAny.v !== undefined) {
          failures.push({
            rule: 20,
            parameter_id: u.parameter_id,
            field_path: `updates[${i}].optimizer.${which}`,
            stored: 0, recomputed: 0, delta: 0, tolerance: 0,
            message:
              `Rule 20: updates[${i}].optimizer.${which} on sgd_momentum carries Adam-shape fields ` +
              `({m, v}) but should be MomentumState ({buffer}). Cross-shape mismatch — optimizer.name ` +
              `says sgd_momentum but state shape suggests Adam.`,
          })
        }
      } else {
        // AdamState shape: {m: number, v: number (>= 0)}.
        if (typeof stAny.m !== "number" || !Number.isFinite(stAny.m)) {
          failures.push({
            rule: 20,
            parameter_id: u.parameter_id,
            field_path: `updates[${i}].optimizer.${which}.m`,
            stored: typeof stAny.m === "number" ? stAny.m : 0, recomputed: 0, delta: 0, tolerance: 0,
            message: `Rule 20: updates[${i}].optimizer.${which}.m must be a finite number (got ${String(stAny.m)}).`,
          })
        }
        if (typeof stAny.v !== "number" || !Number.isFinite(stAny.v) || stAny.v < 0) {
          failures.push({
            rule: 20,
            parameter_id: u.parameter_id,
            field_path: `updates[${i}].optimizer.${which}.v`,
            stored: typeof stAny.v === "number" ? stAny.v : 0, recomputed: 0, delta: 0, tolerance: 0,
            message: `Rule 20: updates[${i}].optimizer.${which}.v must be a non-negative finite number (got ${String(stAny.v)}). ` +
              `v is the second moment estimate = E[g²], always non-negative.`,
          })
        }
        // Reject MomentumState fields on an AdamState shape (cross-validation).
        if (stAny.buffer !== undefined) {
          failures.push({
            rule: 20,
            parameter_id: u.parameter_id,
            field_path: `updates[${i}].optimizer.${which}`,
            stored: 0, recomputed: 0, delta: 0, tolerance: 0,
            message:
              `Rule 20: updates[${i}].optimizer.${which} on ${uName} carries Momentum-shape field ` +
              `({buffer}) but should be AdamState ({m, v}). Cross-shape mismatch — optimizer.name ` +
              `says ${uName} but state shape suggests sgd_momentum.`,
          })
        }
      }
    }
  }
}

/**
 * Rule 21 (v0.9.2): classical PyTorch-style SGD momentum buffer recurrence
 * + parameter update (GATED). Sub-checks 21a + 21b.
 *
 * 21a: buffer_after == momentum * buffer_before + gradient
 *     (PyTorch convention: lr OUTSIDE the buffer; classical only — no
 *     Nesterov lookahead, no dampening factor in v0.9.2)
 * 21b: update == learning_rate * buffer_after
 *     (descent-direction sign convention; sign already lives in gradient)
 *
 * Sutskever et al. 2013 ICML §2 ("On the importance of initialization and
 * momentum in deep learning"; https://www.cs.toronto.edu/~hinton/absps/momentum.pdf)
 * documents the PyTorch-style reformulation where lr lives outside the
 * buffer (so LR schedules don't retroactively rescale momentum history).
 * Polyak 1964 ("Some methods of speeding up the convergence of iteration
 * methods", USSR Comput. Math. and Math. Phys. 4(5):1-17) is the
 * heavy-ball foundation. PyTorch torch.optim.SGD source is the production
 * reference: https://github.com/pytorch/pytorch/blob/main/torch/optim/sgd.py
 *
 * GATED on optimizer.name === "sgd_momentum". v0.9.2 ships CLASSICAL
 * PyTorch-style ONLY — Nesterov accelerated gradient is reserved for
 * v0.9.3 (Rule 21 in v0.9.3 will branch on optimizer_config.nesterov);
 * dampening is reserved for v0.9.3 (Rule 21a in v0.9.3 will use the
 * dampened recurrence buffer_t = mu * buffer_{t-1} + (1-tau) * gradient).
 * SGD coupled L2 weight decay deferred to v0.10 (Rule 7 third branch).
 *
 * Trust framing (load-bearing): Rule 21 is a STRUCTURAL CONSISTENCY check
 * (does the recorded buffer recurrence and parameter update match the
 * classical PyTorch-style equations?), NOT a producer-authenticity check.
 * Internally consistent (g, buffer, update) triples pass — an attacker
 * who controls every byte of the sidecar and recomputes a consistent
 * triple passes Rule 21 trivially. Analogous to Rule 17 bundle-integrity
 * caveat, Rule 22-24 Adam-rule caveat, and the Fang et al. 2023 EuroS&P
 * PoL spoofing class (arXiv:2208.03567). Combine with Rule 16
 * signed_subject_digest or external Sigstore signature for producer-
 * identity binding.
 */
function checkRule21SgdMomentumRecurrence(
  r: Receipt,
  tolerance: TolerancePolicy,
  failures: ReconciliationFailure[],
): void {
  const oc = readOptimizerConfig(r)
  if (!oc || oc.name !== "sgd_momentum") return
  if (typeof oc.momentum !== "number") return // Rule 20 already fired
  const mu = oc.momentum
  // v0.9.3 — widened recurrence reads optional dampening (default 0) and
  // optional nesterov (default false). Classical v0.9.2 behavior collapses
  // exactly when dampening=0 + nesterov=false (preserves byte-equality).
  const tau = typeof oc.dampening === "number" ? oc.dampening : 0
  const useNesterov = oc.nesterov === true
  // v0.13 — SGD coupled-L2 weight decay (Rule 7 third branch). When
  // optimizer_config.weight_decay > 0, the decay folds into the effective
  // descent gradient BEFORE the buffer recurrence (PyTorch d_p = grad + wd*param
  // THEN buf = mu*buf + (1-dampening)*d_p). grad_eff = gradient - wd*param
  // (minus because the engine stores the loss gradient in descent direction).
  // coupledWd === 0 (or absent) → grad_eff === gradient, byte-equal to no-decay.
  const coupledWd = sgdFamilyCoupledL2WeightDecay(r)
  for (let i = 0; i < r.updates.length; i += 1) {
    const u = r.updates[i]!
    if (!isSgdMomentumUpdate(u)) continue
    const opt = (u as {
      optimizer: {
        learning_rate: number
        state_before?: { buffer?: number }
        state_after?: { buffer?: number }
      }
    }).optimizer
    if (!opt.state_before || !opt.state_after) continue // Rule 20 already fired
    if (typeof opt.state_before.buffer !== "number") continue // Rule 20 fired
    if (typeof opt.state_after.buffer !== "number") continue // Rule 20 fired
    const lr = opt.learning_rate
    const grad = u.gradient
    // v0.13 — effective descent gradient with coupled L2 folded in. Used by
    // 21a (buffer), 21b (effective), 21c (update). grad_eff === grad when
    // coupledWd === 0 (byte-equal to the no-decay path).
    const gradEff = grad - coupledWd * u.weight_before
    const bufBefore = opt.state_before.buffer
    const bufAfter = opt.state_after.buffer
    //
    // 21a — buffer recurrence (widened for dampening; coupled L2 in grad_eff):
    //   buffer_after == momentum * buffer_before + (1 - dampening) * grad_eff
    //
    const expectedBufAfter = mu * bufBefore + (1 - tau) * gradEff
    const check21a = applyToleranceCheck(expectedBufAfter, bufAfter, tolerance)
    if (!check21a.ok) {
      failures.push({
        rule: 21,
        parameter_id: u.parameter_id,
        field_path: `updates[${i}].optimizer.state_after.buffer`,
        stored: bufAfter,
        recomputed: expectedBufAfter,
        delta: check21a.delta,
        tolerance: check21a.appliedTolerance,
        message:
          `Rule 21a (PyTorch-style SGD momentum buffer recurrence): buffer_after ${bufAfter} does not ` +
          `match momentum * buffer_before + (1 - dampening) * gradient = ${mu} * ${bufBefore} + ` +
          `${1 - tau} * ${grad} = ${expectedBufAfter}. Sutskever et al. 2013 ICML / PyTorch ` +
          `torch.optim.SGD reference; Polyak 1964 heavy-ball foundation. Common bugs caught here: ` +
          `dampening coefficient ignored when declared non-zero, wrong momentum coefficient, sign-flip ` +
          `omitted on PyTorch import (PyTorch stores ascent-direction momentum_buffer; backprop-trace ` +
          `stores descent-direction buffer — live-helper importer MUST negate, see MomentumState ` +
          `docstring). STRUCTURAL CHECK — does not verify producer authenticity (Fang et al. 2023 ` +
          `EuroS&P PoL spoofing class applies).`,
      })
      continue // 21a broken — skip 21b/21c on this update
    }
    //
    // 21b — effective gradient direction (coupled L2 in grad_eff for Nesterov):
    //   effective == (grad_eff + momentum * buffer_after)  if nesterov === true
    //   effective == buffer_after                          otherwise
    //
    // `effective` is DERIVED (never stored on receipt). We back-compute it
    // from the stored update via `effective = update / lr` and compare to
    // the formula-expected value. Diagnostically clean: a classical-vs-
    // Nesterov confusion bug surfaces precisely at 21b. grad_eff === grad when
    // coupledWd === 0 (byte-equal to the no-decay path).
    //
    const expectedEffective = useNesterov ? gradEff + mu * bufAfter : bufAfter
    const storedEffective = u.update / lr
    const check21b = applyToleranceCheck(expectedEffective, storedEffective, tolerance)
    if (!check21b.ok) {
      const variantLabel = useNesterov
        ? "Nesterov (lookahead) — effective == gradient + momentum * buffer_after"
        : "classical — effective == buffer_after"
      const otherVariantHint = useNesterov
        ? `${gradEff + mu * bufAfter} (Nesterov, declared) vs ${bufAfter} (classical, not declared)`
        : `${bufAfter} (classical, declared) vs ${gradEff + mu * bufAfter} (Nesterov, not declared)`
      failures.push({
        rule: 21,
        parameter_id: u.parameter_id,
        field_path: `updates[${i}].update`,
        stored: storedEffective,
        recomputed: expectedEffective,
        delta: check21b.delta,
        tolerance: check21b.appliedTolerance,
        message:
          `Rule 21b (PyTorch-style SGD momentum effective-gradient direction): effective gradient ` +
          `implied by stored update / learning_rate = ${storedEffective} does not match the formula ` +
          `required by optimizer_config.nesterov = ${useNesterov}. Expected ${variantLabel}: ` +
          `${expectedEffective}. ` +
          `Classical-vs-Nesterov confusion is the canonical bug class here — values: ${otherVariantHint}. ` +
          `Sutskever et al. 2013 ICML §2 (lookahead form) / Nesterov 1983 (original accelerated gradient). ` +
          `STRUCTURAL CHECK — does not verify producer authenticity.`,
      })
      continue // 21b broken — skip 21c (it would cascade)
    }
    //
    // 21c — parameter update (always):
    //   update == learning_rate * effective_gradient
    //
    // 21a + 21b already passed at this point. If 21c fails, the bug is a
    // scalar lr mismatch or numerical drift, NOT a recurrence/Nesterov
    // shape error.
    //
    const expectedUpdate = lr * expectedEffective
    const stored = u.update
    const check21c = applyToleranceCheck(expectedUpdate, stored, tolerance)
    if (!check21c.ok) {
      failures.push({
        rule: 21,
        parameter_id: u.parameter_id,
        field_path: `updates[${i}].update`,
        stored,
        recomputed: expectedUpdate,
        delta: check21c.delta,
        tolerance: check21c.appliedTolerance,
        message:
          `Rule 21c (PyTorch-style SGD momentum parameter update): update ${stored} does not match ` +
          `learning_rate * effective_gradient = ${lr} * ${expectedEffective} = ${expectedUpdate}. ` +
          `Descent-direction sign convention (sign lives in gradient; engine adds lr * effective). ` +
          `21a + 21b passed — the bug here is a scalar lr mismatch or numerical drift, NOT a ` +
          `recurrence/Nesterov shape error. STRUCTURAL CHECK.`,
      })
    }
  }
}

/**
 * Rule 22 (v0.9.1): Adam moment recurrences (GATED). Sub-checks 22a + 22b.
 *
 * 22a: m_after == beta1 * m_before + (1 - beta1) * gradient
 * 22b: v_after == beta2 * v_before + (1 - beta2) * gradient²
 *
 * Kingma & Ba 2014 arXiv:1412.6980 Algorithm 1 lines 9-10.
 *
 * GATED on optimizer.name in {adam, adamw}. Catches beta-swap (adam.bad-
 * beta-swap), m/v swap, wrong-recurrence-coefficient porting bugs. STRUCTURAL
 * CHECK — internally consistent (g, m, v) triples pass; producer-authenticity
 * caveat per the Fang et al. 2023 PoL spoofing class still applies.
 */
function checkRule22AdamMomentRecurrences(
  r: Receipt,
  tolerance: TolerancePolicy,
  failures: ReconciliationFailure[],
): void {
  const oc = readOptimizerConfig(r)
  if (!oc || (oc.name !== "adam" && oc.name !== "adamw")) return
  if (typeof oc.beta1 !== "number" || typeof oc.beta2 !== "number") return // Rule 20 already fired
  const beta1 = oc.beta1
  const beta2 = oc.beta2
  for (let i = 0; i < r.updates.length; i += 1) {
    const u = r.updates[i]!
    if (!isAdamFamilyUpdate(u)) continue
    const opt = (u as { optimizer: { state_before?: { m: number; v: number }; state_after?: { m: number; v: number } } }).optimizer
    if (!opt.state_before || !opt.state_after) continue // Rule 20 already fired
    const grad = u.gradient
    const mBefore = opt.state_before.m
    const vBefore = opt.state_before.v
    const mAfter = opt.state_after.m
    const vAfter = opt.state_after.v
    // 22a
    const expectedM = beta1 * mBefore + (1 - beta1) * grad
    const checkM = applyToleranceCheck(expectedM, mAfter, tolerance)
    if (!checkM.ok) {
      failures.push({
        rule: 22,
        parameter_id: u.parameter_id,
        field_path: `updates[${i}].optimizer.state_after.m`,
        stored: mAfter,
        recomputed: expectedM,
        delta: checkM.delta,
        tolerance: checkM.appliedTolerance,
        message:
          `Rule 22a (Adam first-moment recurrence): m_after ${mAfter} does not match ` +
          `beta1 * m_before + (1 - beta1) * gradient = ${beta1} * ${mBefore} + ${1 - beta1} * ${grad} ` +
          `= ${expectedM} (Kingma & Ba 2014 arXiv:1412.6980 Alg 1 line 9). Common bugs: beta-swap ` +
          `(adam.bad-beta-swap), wrong recurrence coefficient, m/v variable swap. STRUCTURAL CHECK — ` +
          `does not verify the gradient came from real data.`,
      })
    }
    // 22b
    const expectedV = beta2 * vBefore + (1 - beta2) * (grad * grad)
    const checkV = applyToleranceCheck(expectedV, vAfter, tolerance)
    if (!checkV.ok) {
      failures.push({
        rule: 22,
        parameter_id: u.parameter_id,
        field_path: `updates[${i}].optimizer.state_after.v`,
        stored: vAfter,
        recomputed: expectedV,
        delta: checkV.delta,
        tolerance: checkV.appliedTolerance,
        message:
          `Rule 22b (Adam second-moment recurrence): v_after ${vAfter} does not match ` +
          `beta2 * v_before + (1 - beta2) * gradient² = ${beta2} * ${vBefore} + ${1 - beta2} * ${grad * grad} ` +
          `= ${expectedV} (Kingma & Ba 2014 arXiv:1412.6980 Alg 1 line 10). STRUCTURAL CHECK.`,
      })
    }
  }
}

/**
 * Rule 23 (v0.9.1): Adam bias correction + t consistency (GATED).
 *
 * Asserts:
 *   (a) optimizer_config.t === step_index + 1 when both present (Kingma & Ba 2014
 *       indexes t starting at 1; PyTorch state["step"] matches after first .step()).
 *   (b) m_hat / v_hat values implied by (state_after, beta1, beta2, t) are
 *       finite and non-degenerate. The bias-correction divisor (1 - beta^t)
 *       must be strictly positive (it always is for beta in (0, 1) and t >= 1,
 *       but check explicitly to catch invalid (beta, t) combinations.
 *
 * The recomputed m_hat / v_hat values are NOT compared against a stored
 * value (none stored — derived field). The DOWNSTREAM consumer is Rule 24,
 * which recomputes m_hat / v_hat from the same inputs to verify update.
 *
 * Bad fixtures: adam.bad-bias-correction-omitted (mutates update value to
 * use m/v directly instead of m_hat/v_hat — Rule 24 fires), adam.bad-
 * timestep-off-by-one (mutates step_index OR t — Rule 23 fires here on
 * the t === step_index + 1 check).
 */
function checkRule23AdamBiasCorrection(
  r: Receipt,
  _tolerance: TolerancePolicy,
  failures: ReconciliationFailure[],
): void {
  const oc = readOptimizerConfig(r)
  if (!oc || (oc.name !== "adam" && oc.name !== "adamw")) return
  if (typeof oc.t !== "number") return // Rule 20 already fired
  const t = oc.t
  // (a) t === step_index + 1 when step_index present
  const stepIndex = (r as { step_index?: unknown }).step_index
  if (typeof stepIndex === "number") {
    const expected = stepIndex + 1
    if (t !== expected) {
      failures.push({
        rule: 23,
        field_path: "optimizer_config.t",
        stored: t,
        recomputed: expected,
        delta: Math.abs(t - expected),
        tolerance: 0,
        message:
          `Rule 23 (Adam bias correction t consistency): optimizer_config.t=${t} but step_index=${stepIndex} ` +
          `(expected t === step_index + 1 = ${expected}). Kingma & Ba 2014 indexes the Adam timestep ` +
          `starting at 1 (after the first .step() call); step_index is 0-indexed. PyTorch's torch.optim.Adam ` +
          `state["step"] is incremented BEFORE bias correction, so step 0 in our receipt corresponds to ` +
          `t=1 in the paper.`,
      })
      return
    }
  }
  if (typeof oc.beta1 !== "number" || typeof oc.beta2 !== "number") return
  // (b) bias-correction divisor non-degeneracy. (1 - beta^t) > 0 always holds
  // for beta in (0, 1) and t >= 1; check defensively to catch validation gaps.
  const denomM = 1 - Math.pow(oc.beta1, t)
  const denomV = 1 - Math.pow(oc.beta2, t)
  if (!(denomM > 0 && Number.isFinite(denomM))) {
    failures.push({
      rule: 23,
      field_path: "optimizer_config.beta1",
      stored: oc.beta1, recomputed: 0,
      delta: 0, tolerance: 0,
      message:
        `Rule 23: bias-correction divisor (1 - beta1^t) = ${denomM} is non-positive or non-finite ` +
        `for beta1=${oc.beta1}, t=${t}. Bias correction m_hat = m / (1 - beta1^t) cannot proceed.`,
    })
  }
  if (!(denomV > 0 && Number.isFinite(denomV))) {
    failures.push({
      rule: 23,
      field_path: "optimizer_config.beta2",
      stored: oc.beta2, recomputed: 0,
      delta: 0, tolerance: 0,
      message:
        `Rule 23: bias-correction divisor (1 - beta2^t) = ${denomV} is non-positive or non-finite ` +
        `for beta2=${oc.beta2}, t=${t}.`,
    })
  }
}

/**
 * Rule 24 (v0.9.1): Adam/AdamW parameter update (GATED).
 *
 * Asserts: update == lr * m_hat / (sqrt(v_hat) + epsilon)
 *   where m_hat = m_after / (1 - beta1^t)
 *         v_hat = v_after / (1 - beta2^t)
 *
 * Kingma & Ba 2014 arXiv:1412.6980 Algorithm 1 line 13. Pinned epsilon
 * placement: OUTSIDE the sqrt (PyTorch convention) — sqrt(v_hat) + epsilon,
 * NOT sqrt(v_hat + epsilon). Bad fixture adam.bad-epsilon-inside-sqrt
 * covers this silent-porting-bug case.
 *
 * For AdamW: Rule 24 checks the SAME update formula (decoupled weight decay
 * applies at the parameter step via Rule 7's AdamW branch; the update value
 * itself is identical to Adam). adamw.bad-as-coupled-l2 mutates gradient
 * to include wd*weight_before BEFORE the moment update — Rule 22 fires first
 * because m_after no longer matches the recurrence with the contaminated
 * gradient; Rule 24 cross-fires because update derivation diverges.
 *
 * STRUCTURAL CHECK — internally consistent quadruples pass; producer
 * authenticity caveat per Rule 17 / Fang et al. 2023 still applies.
 */
function checkRule24AdamParameterUpdate(
  r: Receipt,
  tolerance: TolerancePolicy,
  failures: ReconciliationFailure[],
): void {
  const oc = readOptimizerConfig(r)
  if (!oc || (oc.name !== "adam" && oc.name !== "adamw")) return
  if (
    typeof oc.beta1 !== "number" ||
    typeof oc.beta2 !== "number" ||
    typeof oc.epsilon !== "number" ||
    typeof oc.t !== "number"
  ) {
    return // Rule 20/23 already fired
  }
  const beta1 = oc.beta1
  const beta2 = oc.beta2
  const epsilon = oc.epsilon
  const t = oc.t
  const denomM = 1 - Math.pow(beta1, t)
  const denomV = 1 - Math.pow(beta2, t)
  if (!(denomM > 0) || !(denomV > 0)) return // Rule 23 already fired
  for (let i = 0; i < r.updates.length; i += 1) {
    const u = r.updates[i]!
    if (!isAdamFamilyUpdate(u)) continue
    const opt = (u as { optimizer: { learning_rate: number; state_after?: { m: number; v: number } } }).optimizer
    if (!opt.state_after) continue // Rule 20 already fired
    const lr = opt.learning_rate
    const mAfter = opt.state_after.m
    const vAfter = opt.state_after.v
    const mHat = mAfter / denomM
    const vHat = vAfter / denomV
    const expectedUpdate = (lr * mHat) / (Math.sqrt(vHat) + epsilon)
    const stored = u.update
    const check = applyToleranceCheck(expectedUpdate, stored, tolerance)
    if (!check.ok) {
      failures.push({
        rule: 24,
        parameter_id: u.parameter_id,
        field_path: `updates[${i}].update`,
        stored,
        recomputed: expectedUpdate,
        delta: check.delta,
        tolerance: check.appliedTolerance,
        message:
          `Rule 24 (Adam/AdamW parameter update): update ${stored} does not match ` +
          `lr * m_hat / (sqrt(v_hat) + epsilon) = ${lr} * ${mHat} / (sqrt(${vHat}) + ${epsilon}) ` +
          `= ${expectedUpdate} (Kingma & Ba 2014 arXiv:1412.6980 Alg 1 line 13). ` +
          `Pinned epsilon placement: OUTSIDE sqrt (PyTorch convention) — sqrt(v_hat) + epsilon, ` +
          `NOT sqrt(v_hat + epsilon); the adam.bad-epsilon-inside-sqrt fixture covers the ` +
          `silent-porting-bug case. For AdamW: same Adam update formula here; decoupled weight ` +
          `decay applies at the parameter step (Rule 7 AdamW branch). STRUCTURAL CHECK — ` +
          `does not verify the gradient came from real data (Fang et al. 2023 EuroS&P spoofing ` +
          `class applies).`,
      })
    }
  }
}

/**
 * Rule 25 (v0.9.1): optimizer-state chain across multi-step receipts (GATED).
 *
 * Multi-step analog of Rule 9 (parameter chain). Asserts:
 *   (a) For each Adam/AdamW parameter, state_before at step (k+1) ==
 *       state_after at step (k) within tolerance. m and v separately.
 *   (b) optimizer_config.t monotonically increments by 1 across consecutive
 *       receipts when both declare a t value.
 *
 * Fires from reconcileMultiStep only (single-step has no chain to check).
 * Silently skips on SGD-only receipts. Bad fixtures: adam-multi-step.bad-
 * stale-moment-state, adam-multi-step.bad-timestep-off-by-one.
 */
function checkRule25OptimizerStateChain(
  rawReceipts: ReadonlyArray<unknown>,
  failures: ReconciliationFailure[],
): void {
  if (rawReceipts.length < 2) return
  for (let i = 1; i < rawReceipts.length; i += 1) {
    const cur = rawReceipts[i]
    const prev = rawReceipts[i - 1]
    if (cur === null || typeof cur !== "object" || prev === null || typeof prev !== "object") continue
    const curR = cur as Receipt
    const prevR = prev as Receipt
    const curOc = readOptimizerConfig(curR)
    const prevOc = readOptimizerConfig(prevR)
    if (!curOc || !prevOc) continue
    const isAdamPair =
      (curOc.name === "adam" || curOc.name === "adamw") &&
      (prevOc.name === "adam" || prevOc.name === "adamw")
    const isMomentumPair =
      curOc.name === "sgd_momentum" && prevOc.name === "sgd_momentum"
    if (!isAdamPair && !isMomentumPair) continue
    // Pull per-step tolerance from current receipt's numeric_policy (Rule 9 precedent).
    const curTolRaw = (curR as { numeric_policy?: { tolerance?: unknown } }).numeric_policy?.tolerance
    if (!isValidTolerancePolicy(curTolRaw)) continue
    // G-001 family-of-call-sites: clamp to the verifier ceiling so the
    // optimizer-state chain (Rule 25/26) cannot be loosened by a receipt's own
    // tolerance claim. The clamp only ever tightens.
    const tol = clampTolerancePolicy(curTolRaw, NUMERIC_TOLERANCE_CEILING).effective
    if (isAdamPair) {
      // (a) per-parameter state chain m + v
      const prevAfterByParam = new Map<string, { m: number; v: number }>()
      for (const u of prevR.updates) {
        if (!isAdamFamilyUpdate(u)) continue
        const sa = (u as { optimizer: { state_after?: { m: number; v: number } } }).optimizer.state_after
        if (sa) prevAfterByParam.set(u.parameter_id, sa)
      }
      for (let j = 0; j < curR.updates.length; j += 1) {
        const u = curR.updates[j]!
        if (!isAdamFamilyUpdate(u)) continue
        const sb = (u as { optimizer: { state_before?: { m: number; v: number } } }).optimizer.state_before
        if (!sb) continue
        const prevAfter = prevAfterByParam.get(u.parameter_id)
        if (!prevAfter) {
          failures.push({
            rule: 25,
            parameter_id: u.parameter_id,
            field_path: `receipts[${i}].updates[${j}].optimizer.state_before`,
            stored: 0, recomputed: 0, delta: 0, tolerance: 0,
            message:
              `Rule 25 (optimizer-state chain): parameter '${u.parameter_id}' has state_before at step ${i} ` +
              `but no matching state_after at prior step ${i - 1} (parameter not present in prior step's ` +
              `Adam updates). Multi-step Adam requires every Adam/AdamW parameter to chain forward.`,
          })
          continue
        }
        const checkM = applyToleranceCheck(prevAfter.m, sb.m, tol)
        if (!checkM.ok) {
          failures.push({
            rule: 25,
            parameter_id: u.parameter_id,
            field_path: `receipts[${i}].updates[${j}].optimizer.state_before.m`,
            stored: sb.m,
            recomputed: prevAfter.m,
            delta: checkM.delta,
            tolerance: checkM.appliedTolerance,
            message:
              `Rule 25 (optimizer-state chain): receipts[${i}].updates[${j}].optimizer.state_before.m=${sb.m} ` +
              `does not match receipts[${i - 1}].state_after.m=${prevAfter.m} for parameter '${u.parameter_id}'. ` +
              `Adam moments MUST chain forward unbroken across multi-step receipts (Rule 9 analog for Adam state). ` +
              `Bad fixture: adam-multi-step.bad-stale-moment-state.`,
          })
        }
        const checkV = applyToleranceCheck(prevAfter.v, sb.v, tol)
        if (!checkV.ok) {
          failures.push({
            rule: 25,
            parameter_id: u.parameter_id,
            field_path: `receipts[${i}].updates[${j}].optimizer.state_before.v`,
            stored: sb.v,
            recomputed: prevAfter.v,
            delta: checkV.delta,
            tolerance: checkV.appliedTolerance,
            message:
              `Rule 25: receipts[${i}].updates[${j}].optimizer.state_before.v=${sb.v} ` +
              `does not match receipts[${i - 1}].state_after.v=${prevAfter.v} for parameter '${u.parameter_id}'.`,
          })
        }
      }
      // (b) t monotonicity (Adam-only — momentum has no t field)
      if (typeof curOc.t === "number" && typeof prevOc.t === "number") {
        const expectedT = prevOc.t + 1
        if (curOc.t !== expectedT) {
          failures.push({
            rule: 25,
            field_path: `receipts[${i}].optimizer_config.t`,
            stored: curOc.t,
            recomputed: expectedT,
            delta: Math.abs(curOc.t - expectedT),
            tolerance: 0,
            message:
              `Rule 25 (optimizer-state chain): receipts[${i}].optimizer_config.t=${curOc.t} ` +
              `but receipts[${i - 1}].optimizer_config.t=${prevOc.t} (expected t to increment by 1 = ${expectedT}). ` +
              `Adam timestep MUST advance by 1 per training step. Bad fixture: ` +
              `adam-multi-step.bad-timestep-off-by-one.`,
          })
        }
      }
    } else if (isMomentumPair) {
      // v0.9.2 — momentum buffer chain. Same Rule-9-analog shape as Adam,
      // but state is MomentumState ({buffer}) instead of AdamState ({m, v}).
      const prevAfterByParam = new Map<string, { buffer: number }>()
      for (const u of prevR.updates) {
        if (!isSgdMomentumUpdate(u)) continue
        const sa = (u as { optimizer: { state_after?: { buffer?: number } } }).optimizer.state_after
        if (sa && typeof sa.buffer === "number") {
          prevAfterByParam.set(u.parameter_id, { buffer: sa.buffer })
        }
      }
      for (let j = 0; j < curR.updates.length; j += 1) {
        const u = curR.updates[j]!
        if (!isSgdMomentumUpdate(u)) continue
        const sb = (u as { optimizer: { state_before?: { buffer?: number } } }).optimizer.state_before
        if (!sb || typeof sb.buffer !== "number") continue
        const prevAfter = prevAfterByParam.get(u.parameter_id)
        if (!prevAfter) {
          failures.push({
            rule: 25,
            parameter_id: u.parameter_id,
            field_path: `receipts[${i}].updates[${j}].optimizer.state_before`,
            stored: 0, recomputed: 0, delta: 0, tolerance: 0,
            message:
              `Rule 25 (optimizer-state chain): parameter '${u.parameter_id}' has state_before at step ${i} ` +
              `but no matching state_after at prior step ${i - 1} (parameter not present in prior step's ` +
              `sgd_momentum updates). Multi-step classical PyTorch-style SGD momentum requires every ` +
              `parameter's momentum buffer to chain forward.`,
          })
          continue
        }
        const checkBuf = applyToleranceCheck(prevAfter.buffer, sb.buffer, tol)
        if (!checkBuf.ok) {
          failures.push({
            rule: 25,
            parameter_id: u.parameter_id,
            field_path: `receipts[${i}].updates[${j}].optimizer.state_before.buffer`,
            stored: sb.buffer,
            recomputed: prevAfter.buffer,
            delta: checkBuf.delta,
            tolerance: checkBuf.appliedTolerance,
            message:
              `Rule 25 (optimizer-state chain): receipts[${i}].updates[${j}].optimizer.state_before.buffer=${sb.buffer} ` +
              `does not match receipts[${i - 1}].state_after.buffer=${prevAfter.buffer} for parameter '${u.parameter_id}'. ` +
              `Classical PyTorch-style SGD momentum buffer MUST chain forward unbroken across multi-step receipts ` +
              `(Rule 9 analog for momentum state). Bad fixture: momentum-multi-step.bad-stale-buffer.`,
          })
        }
      }
      // momentum has no t field — no t-monotonicity check (the multi-step
      // bundle's step ordering is handled by Rule 10's step_index check).
    }
  }
}

/**
 * Rule 26 (v0.9.1): optimizer-config constancy across multi-step receipts (GATED).
 *
 * Multi-step analog of Rule 10 (trace identity). Asserts: optimizer_config.name,
 * beta1, beta2, epsilon, weight_decay (when present) are IDENTICAL across all
 * receipts in the bundle. EXCLUDES:
 *   - learning_rate: LR schedules across steps are legitimate (warmup, cosine
 *     decay, etc.).
 *   - t: covered by Rule 25's monotonicity check (NOT a constancy check).
 *
 * Bad fixture: adam-multi-step.bad-hyperparameter-inconstancy.
 *
 * Fires from reconcileMultiStep only. Silently skips when no receipt declares
 * optimizer_config (SGD-only multi-step bundles unchanged).
 */
function checkRule26OptimizerConfigConstancy(
  rawReceipts: ReadonlyArray<unknown>,
  failures: ReconciliationFailure[],
): void {
  if (rawReceipts.length < 2) return
  const ocs = rawReceipts.map((r) => {
    if (r === null || typeof r !== "object") return undefined
    return readOptimizerConfig(r as Receipt)
  })
  // GATED: skip if no receipt declares optimizer_config.
  if (ocs.every((oc) => oc === undefined)) return
  // If some declare and some don't, that's a constancy failure too.
  for (let i = 0; i < ocs.length; i += 1) {
    if (ocs[i] === undefined) {
      failures.push({
        rule: 26,
        field_path: `receipts[${i}].optimizer_config`,
        stored: 0, recomputed: 0, delta: 0, tolerance: 0,
        message:
          `Rule 26 (optimizer-config constancy): receipts[${i}] is missing optimizer_config but ` +
          `other receipts in the bundle declare it. Either all receipts in a multi-step bundle ` +
          `carry optimizer_config (Adam/AdamW/sgd_momentum) or none (SGD).`,
      })
      return
    }
  }
  const first = ocs[0]!
  // v0.9.2 — per-optimizer constancy key list (dispatch on first.name).
  // learning_rate EXCLUDED (LR schedules legitimate); t EXCLUDED (Rule 25
  // handles t monotonicity for Adam; momentum has no t).
  // v0.13 — weight_decay is a hyperparameter (coupled L2 for the SGD family;
  // decoupled for Adam/AdamW): it MUST stay constant across a multi-step bundle,
  // so it is added to sgd_momentum's and sgd's constancy key list. learning_rate
  // stays EXCLUDED (LR schedules legitimate); a weight-decay schedule is not a
  // recognized pattern, so a drifting weight_decay is a Rule 26 failure.
  const CONSTANCY_KEYS_BY_NAME: Record<string, readonly string[]> = {
    adam: ["beta1", "beta2", "epsilon", "weight_decay"],
    adamw: ["beta1", "beta2", "epsilon", "weight_decay"],
    sgd_momentum: ["momentum", "nesterov", "dampening", "weight_decay"],
    sgd: ["weight_decay"],
  }
  const constancyKeys = CONSTANCY_KEYS_BY_NAME[first.name] ?? []
  for (let i = 1; i < ocs.length; i += 1) {
    const cur = ocs[i]!
    // name is ALWAYS checked.
    if (cur.name !== first.name) {
      failures.push({
        rule: 26,
        field_path: `receipts[${i}].optimizer_config.name`,
        stored: 0,
        recomputed: 0,
        delta: 0,
        tolerance: 0,
        message:
          `Rule 26 (optimizer-config constancy): receipts[${i}].optimizer_config.name='${cur.name}' ` +
          `differs from receipts[0].optimizer_config.name='${first.name}'. Optimizer name MUST be ` +
          `IDENTICAL across all receipts in a multi-step bundle (a training run cannot switch optimizers ` +
          `mid-stream).`,
      })
      continue // skip per-optimizer-specific key checks when name disagrees
    }
    for (const key of constancyKeys) {
      const a = (first as unknown as Record<string, unknown>)[key]
      const b = (cur as unknown as Record<string, unknown>)[key]
      if (a !== b) {
        failures.push({
          rule: 26,
          field_path: `receipts[${i}].optimizer_config.${key}`,
          stored: typeof b === "number" ? b : 0,
          recomputed: typeof a === "number" ? a : 0,
          delta: typeof a === "number" && typeof b === "number" ? Math.abs(a - b) : 0,
          tolerance: 0,
          message:
            `Rule 26 (optimizer-config constancy): receipts[${i}].optimizer_config.${key}=${String(b)} ` +
            `differs from receipts[0].optimizer_config.${key}=${String(a)}. ` +
            `For optimizer.name='${first.name}', the constancy key list is [${constancyKeys.join(", ")}] — ` +
            `all MUST be IDENTICAL across all receipts in a multi-step bundle. (learning_rate is EXCLUDED ` +
            `for LR schedule legitimacy; t is EXCLUDED — Rule 25 handles t monotonicity for Adam; momentum ` +
            `has no t field.) Bad fixtures: adam-multi-step.bad-hyperparameter-inconstancy (Adam beta1); ` +
            `momentum-multi-step.bad-hyperparameter-inconstancy (momentum mu).`,
        })
      }
    }
  }
}
