/**
 * Deterministic property-based fuzz tests powered by `fast-check`.
 *
 * Exercises core parser, schema validator, canonical number formatter,
 * digest/emission, softmax probability simplex, hybrid tolerance, and
 * full engine->reconcile->anti-circularity invariants under fixed seeds
 * (overridable via BPT_FUZZ_SEED for exploration).
 */

import { test } from "node:test";
import assert from "node:assert/strict";
import fc from "fast-check";
import {
  MAZUR_INPUT,
  applyToleranceCheck,
  emitMazurReceipt,
  formatNumberForEngine,
  FormatPolicyError,
  hashReceipt,
  parseReceipt,
  parseReceiptJsonl,
  parseTopologyInput,
  reconcileReceipt,
  runMazurStep,
  scientificToPlain,
  softmaxVector,
  validateReceiptSchema,
  verifyEngineReproduces,
  type MazurInput,
} from "../src/index.js";
import { EmitError } from "../src/emit.js";

const FUZZ_SEED = (() => {
  const env = process.env.BPT_FUZZ_SEED;
  if (env !== undefined && /^\d+$/.test(env)) return Number(env) >>> 0;
  return 0x5eed2026;
})();

const FC_OPTS = { seed: FUZZ_SEED, numRuns: 100 } as const;
const FC_ENGINE_OPTS = { seed: FUZZ_SEED, numRuns: 40 } as const;

// Bounded non-degenerate finite weights in [-1.5, -0.05] U [0.05, 1.5]
// (in 0.001 increments) so every intermediate sigmoid, loss, gradient, and
// post-update value stays strictly inside the plain-decimal range [1e-13, 1e7).
const smallWeightArb = fc
  .tuple(fc.integer({ min: 50, max: 1500 }), fc.boolean())
  .map(([milli, neg]) => (neg ? -milli / 1000 : milli / 1000));

// Bounded target/input in [0.05, 0.95] (0.001 increments) avoids subnormals
// while exercising the full Mazur forward/backward/update arithmetic.
const unitIntervalArb = fc
  .integer({ min: 50, max: 950 })
  .map((milli) => milli / 1000);

const learningRateArb = fc
  .integer({ min: 10, max: 1000 })
  .map((milli) => milli / 1000);

const mazurInputArb: fc.Arbitrary<MazurInput> = fc
  .record({
    learning_rate: learningRateArb,
    i1: unitIntervalArb,
    i2: unitIntervalArb,
    o1: unitIntervalArb,
    o2: unitIntervalArb,
    w1: smallWeightArb,
    w2: smallWeightArb,
    w3: smallWeightArb,
    w4: smallWeightArb,
    w5: smallWeightArb,
    w6: smallWeightArb,
    w7: smallWeightArb,
    w8: smallWeightArb,
    b1: smallWeightArb,
    b2: smallWeightArb,
  })
  .map((draw) => ({
    topology: { ...MAZUR_INPUT.topology, layers: [...MAZUR_INPUT.topology.layers] as ["input", "hidden", "output"] },
    learning_rate: draw.learning_rate,
    inputs: { i1: draw.i1, i2: draw.i2 },
    targets: { o1: draw.o1, o2: draw.o2 },
    parameters_before: {
      w1: draw.w1,
      w2: draw.w2,
      w3: draw.w3,
      w4: draw.w4,
      w5: draw.w5,
      w6: draw.w6,
      w7: draw.w7,
      w8: draw.w8,
      b1: draw.b1,
      b2: draw.b2,
    },
    numeric_policy: structuredClone(MAZUR_INPUT.numeric_policy),
    bias_policy: { ...MAZUR_INPUT.bias_policy },
  }));

// =============================================================================
// 1. Parser fuzzing: crash-freedom & structured error invariants
// =============================================================================

test("fuzz: parseReceipt, parseReceiptJsonl, and parseTopologyInput never throw on arbitrary strings", () => {
  fc.assert(
    fc.property(
      fc.oneof(
        fc.string({ maxLength: 512 }),
        fc.string({ maxLength: 256 }).map((s) => `\ufeff${s}`),
        fc.array(fc.string({ maxLength: 64 }), { minLength: 0, maxLength: 5 }).map((lines) => lines.join("\r\n")),
      ),
      (raw) => {
        for (const res of [
          parseReceipt(raw),
          parseReceiptJsonl(raw),
          parseTopologyInput(raw),
        ]) {
          assert.equal(typeof res.ok, "boolean");
          if (!res.ok) {
            assert.ok(
              res.error.kind === "JSON_SYNTAX" || res.error.kind === "SCHEMA_VIOLATION",
              `unexpected error kind: ${String(res.error.kind)}`,
            );
            assert.equal(typeof res.error.message, "string");
            assert.ok(res.error.message.length > 0);
          }
        }
      },
    ),
    FC_OPTS,
  );
});

test("fuzz: parseReceipt and parseTopologyInput reject arbitrary structured JSON values cleanly", () => {
  fc.assert(
    fc.property(fc.jsonValue(), (val) => {
      const serialized = JSON.stringify(val);
      const r1 = parseReceipt(serialized);
      const r2 = parseTopologyInput(serialized);
      assert.equal(r1.ok, false, "arbitrary JSON value must not pass strict receipt schema");
      assert.equal(r1.error.kind, "SCHEMA_VIOLATION");
      assert.equal(r2.ok, false, "arbitrary JSON value must not pass strict topology-input schema");
      assert.equal(r2.error.kind, "SCHEMA_VIOLATION");
    }),
    FC_OPTS,
  );
});

test("fuzz: parseReceiptJsonl always rejects multi-line non-empty JSONL with JSON_SYNTAX", () => {
  fc.assert(
    fc.property(
      fc.array(
        fc.string({ minLength: 1, maxLength: 40 }).filter((s) => s.trim().length > 0 && !/[\r\n]/.test(s)),
        { minLength: 2, maxLength: 6 },
      ),
      fc.constantFrom("\n", "\r\n"),
      (lines, sep) => {
        const res = parseReceiptJsonl(lines.join(sep));
        assert.equal(res.ok, false);
        assert.equal(res.error.kind, "JSON_SYNTAX");
      },
    ),
    FC_OPTS,
  );
});

// =============================================================================
// 2. Canonical number formatter & scientificToPlain fuzz invariants
// =============================================================================

test("fuzz: formatNumberForEngine is plain-decimal, sign-safe, and idempotent across in-scope doubles", () => {
  const inScopeMag = fc.double({
    min: 1e-11,
    max: 9.999999e6,
    noNaN: true,
    noDefaultInfinity: true,
  });

  fc.assert(
    fc.property(inScopeMag, fc.boolean(), (mag, negative) => {
      const x = negative ? -mag : mag;
      const formatted = formatNumberForEngine(x);
      assert.ok(!/[eE]/.test(formatted), `scientific notation leaked for ${x}: ${formatted}`);
      assert.ok(!/^-0\.0+$/.test(formatted), `negative zero leaked: ${formatted}`);
      const reparsed = parseFloat(formatted);
      assert.ok(Number.isFinite(reparsed), `reparsed non-finite for ${formatted}`);
      assert.strictEqual(formatNumberForEngine(reparsed), formatted);
    }),
    FC_OPTS,
  );
});

test("fuzz: formatNumberForEngine rejects out-of-scope magnitudes with FormatPolicyError and non-finite with Error", () => {
  const outOfScopeFiniteArb = fc.oneof(
    fc.double({ min: 1.000001e7, max: 1e100, noNaN: true, noDefaultInfinity: true }),
    fc.double({ min: -1e100, max: -1.000001e7, noNaN: true, noDefaultInfinity: true }),
    fc.double({ min: 1e-300, max: 1e-14, noNaN: true, noDefaultInfinity: true }),
    fc.double({ min: -1e-14, max: -1e-300, noNaN: true, noDefaultInfinity: true }),
  );

  fc.assert(
    fc.property(outOfScopeFiniteArb, (x) => {
      assert.throws(
        () => formatNumberForEngine(x),
        (err: unknown) => err instanceof FormatPolicyError,
      );
    }),
    FC_OPTS,
  );

  fc.assert(
    fc.property(
      fc.constantFrom(Number.NaN, Number.POSITIVE_INFINITY, Number.NEGATIVE_INFINITY),
      (x) => {
        assert.throws(
          () => formatNumberForEngine(x),
          (err: unknown) => err instanceof Error && /not finite/i.test(err.message),
        );
      },
    ),
    FC_OPTS,
  );
});

test("fuzz: scientificToPlain preserves IEEE-754 value for scientific toPrecision(17) strings", () => {
  fc.assert(
    fc.property(
      fc.double({ min: 1e-11, max: 9.999999e6, noNaN: true, noDefaultInfinity: true }),
      fc.boolean(),
      (mag, neg) => {
        const x = neg ? -mag : mag;
        const sci = x.toPrecision(17);
        if (!/[eE]/.test(sci)) return;
        const plain = scientificToPlain(sci);
        assert.ok(!/[eE]/.test(plain));
        assert.strictEqual(parseFloat(plain), x);
      },
    ),
    FC_OPTS,
  );
});

// =============================================================================
// 3. Softmax simplex & hybrid tolerance invariants
// =============================================================================

test("fuzz: softmaxVector forms a finite probability simplex and is shift-invariant", () => {
  fc.assert(
    fc.property(
      fc.array(
        fc.double({ min: -50, max: 50, noNaN: true, noDefaultInfinity: true }),
        { minLength: 2, maxLength: 16 },
      ),
      fc.double({ min: -100, max: 100, noNaN: true, noDefaultInfinity: true }),
      (logits, shift) => {
        const probs = softmaxVector(logits);
        assert.equal(probs.length, logits.length);
        let sum = 0;
        for (const p of probs) {
          assert.ok(Number.isFinite(p) && p >= 0 && p <= 1, `probability out of [0,1]: ${p}`);
          sum += p;
        }
        assert.ok(Math.abs(sum - 1) <= 1e-12, `softmax sum drifted from 1: ${sum}`);

        const shifted = softmaxVector(logits.map((z) => z + shift));
        for (let i = 0; i < probs.length; i += 1) {
          assert.ok(
            Math.abs(probs[i]! - shifted[i]!) <= 1e-12,
            `shift invariance broken at index ${i}: ${probs[i]} vs ${shifted[i]}`,
          );
        }
      },
    ),
    FC_OPTS,
  );
});

test("fuzz: applyToleranceCheck rejects NaN/Infinity and accepts identical finite doubles", () => {
  const finiteArb = fc.double({ min: -1e6, max: 1e6, noNaN: true, noDefaultInfinity: true });
  const nonFiniteArb = fc.constantFrom(Number.NaN, Number.POSITIVE_INFINITY, Number.NEGATIVE_INFINITY);
  const tolArb = fc.record({
    atol: fc.double({ min: 0, max: 1e-6, noNaN: true, noDefaultInfinity: true }),
    rtol: fc.double({ min: 0, max: 1e-4, noNaN: true, noDefaultInfinity: true }),
  });

  fc.assert(
    fc.property(finiteArb, tolArb, (x, tol) => {
      const same = applyToleranceCheck(x, x, tol);
      assert.equal(same.ok, true);
      assert.equal(same.isFinite, true);
      assert.equal(same.delta, 0);
    }),
    FC_OPTS,
  );

  fc.assert(
    fc.property(nonFiniteArb, finiteArb, tolArb, (bad, good, tol) => {
      const r1 = applyToleranceCheck(bad, good, tol);
      const r2 = applyToleranceCheck(good, bad, tol);
      const r3 = applyToleranceCheck(bad, bad, tol);
      for (const r of [r1, r2, r3]) {
        assert.equal(r.ok, false);
        assert.equal(r.isFinite, false);
      }
    }),
    FC_OPTS,
  );
});

// =============================================================================
// 4. Hash guard + End-to-end Engine -> Emit -> Parse -> Reconcile -> Reproduce
// =============================================================================

test("fuzz: hashReceipt rejects empty and non-JSON raw strings with EmitError(NON_JSON_OUTPUT)", () => {
  const badBytesArb = fc.oneof(
    fc.constant(""),
    fc.constant("   \n\n"),
    fc.string({ minLength: 1, maxLength: 80 }).filter((s) => {
      for (const line of s.split("\n")) {
        if (line.length === 0) continue;
        try {
          JSON.parse(line);
        } catch {
          return true;
        }
      }
      return false;
    }),
  );

  fc.assert(
    fc.property(badBytesArb, (raw) => {
      assert.throws(
        () => hashReceipt(raw),
        (err: unknown) => err instanceof EmitError && err.kind === "NON_JSON_OUTPUT",
      );
    }),
    FC_OPTS,
  );
});

test("fuzz: honest Mazur steps validate, emit, parse, hash, reconcile, and byte-reproduce", () => {
  fc.assert(
    fc.property(mazurInputArb, (input) => {
      const receipt = runMazurStep(input);

      const schemaRes = validateReceiptSchema(receipt);
      assert.equal(schemaRes.ok, true, "generated Mazur receipt must pass schema validation");

      const canonical = emitMazurReceipt(receipt);
      const parsed = parseReceiptJsonl(canonical);
      assert.equal(parsed.ok, true, "emitted canonical JSONL must re-parse cleanly");

      const digestObj = hashReceipt(receipt, "sha256");
      const digestRaw = hashReceipt(canonical, "sha256");
      assert.strictEqual(digestObj, digestRaw);
      assert.match(digestObj, /^[0-9a-f]{64}$/);

      const rec = reconcileReceipt(receipt);
      assert.equal(rec.ok, true, "honest Mazur step must reconcile ok:true");

      const repro = verifyEngineReproduces(receipt);
      assert.equal(repro.matches, true, "engine must byte-reproduce its own receipt");
    }),
    FC_ENGINE_OPTS,
  );
});

test("fuzz: adversarial gradient perturbation always triggers Rule 4 regardless of fixture_status", () => {
  const paramArb = fc.constantFrom("w1", "w2", "w3", "w4", "w5", "w6", "w7", "w8");
  const deltaArb = fc
    .double({ min: 1e-3, max: 1.0, noNaN: true, noDefaultInfinity: true })
    .chain((mag) => fc.boolean().map((neg) => (neg ? -mag : mag)));

  fc.assert(
    fc.property(mazurInputArb, paramArb, deltaArb, (input, param, delta) => {
      const receipt = runMazurStep(input);
      const tampered = structuredClone(receipt);
      const update = tampered.updates.find((u) => u.parameter_id === param);
      assert.ok(update, `missing update for ${param}`);
      update.gradient += delta;
      // Anti-circularity: self-declaring expected failure must NEVER bypass Rule 4.
      tampered.fixture_status = {
        ...tampered.fixture_status,
        authoring_state: "expected_to_fail_reconciliation" as typeof tampered.fixture_status.authoring_state,
      };

      const rec = reconcileReceipt(tampered);
      assert.equal(rec.ok, false, `tampered gradient on ${param} (delta=${delta}) must be rejected`);
      assert.ok(
        rec.failures.some((f) => f.rule === 4),
        `expected Rule 4 failure on tampered ${param}, got rules: ${rec.failures.map((f) => f.rule).join(",")}`,
      );
    }),
    FC_ENGINE_OPTS,
  );
});

test("fuzz: NaN/Infinity poisoning in receipt numeric fields is always rejected by schema and reconciler", () => {
  const poisonArb = fc.constantFrom(Number.NaN, Number.POSITIVE_INFINITY, Number.NEGATIVE_INFINITY);
  const slotArb = fc.constantFrom<"loss" | "gradient" | "param_after">("loss", "gradient", "param_after");

  fc.assert(
    fc.property(mazurInputArb, poisonArb, slotArb, (input, poison, slot) => {
      const tampered = structuredClone(runMazurStep(input));
      if (slot === "loss") {
        tampered.loss.total = poison;
      } else if (slot === "gradient") {
        tampered.updates[0]!.gradient = poison;
      } else {
        tampered.parameters_after.w1 = poison;
      }

      const schemaRes = validateReceiptSchema(tampered);
      assert.equal(schemaRes.ok, false, `non-finite ${slot}=${poison} must fail schema validation`);

      const rec = reconcileReceipt(tampered);
      assert.equal(rec.ok, false, `non-finite ${slot}=${poison} must fail reconciliation`);
    }),
    FC_ENGINE_OPTS,
  );
});
