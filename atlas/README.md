# backprop-trace: how it works

Mapped at 2027-01-02 from commit 19cec92 by Atlas 1.28.0.

## What this is

10 parts, mostly JSON data (242 files); code in TypeScript (153), JavaScript (5), Python (5), CSS (2) and Astro (1). Work enters through 8 doors; ci and Release each reach 3 parts, and ci is followed because a pull request goes through it. It publishes to npm. It deploys a site to GitHub Pages. People run bp. People import @mcptoolshop/backprop-trace.

## What changed since 2026-12-29 (a325512)

- ci now also runs test/import.multi-step-guards.test.ts and test/wave-g15-remediation.test.ts.
- Release now also runs test/import.multi-step-guards.test.ts and test/wave-g15-remediation.test.ts.
- fixtures/external/pytorch.softmax-ce.multi-step-batched.sidecar.jsonl is now also read by test/import.multi-step-guards.test.ts.
- 2 files added and 11 changed content, across 3 parts.

## What comes in

1. **ci.** On a pull request to main; on a push to main except when only **/*.md or LICENSE change; or by hand. Runs test/import-jax-helper.jax-e2e.test.ts, test/import-pytorch-helper.torch-e2e.test.ts, test/activations.test.ts and 106 more; builds src/; checks fixtures/mazur.golden.jsonl and test/.
2. **Release.** When a tag matching `v*` is pushed; or by hand. Runs scripts/pack-install-smoke.mjs, test/activations.test.ts, test/bp.cli.help-version.test.ts and 107 more; builds src/; checks test/.
3. **pack-smoke.** On a pull request to main; on a push to main except when only **/*.md or LICENSE change; or by hand. Runs scripts/pack-install-smoke.mjs; builds src/.
4. **Deploy site to GitHub Pages.** On a pull request to main touching 2 paths; on a push to main touching 2 paths; or by hand. Runs site/astro.config.mjs and site/src/.
5. **codeql.** On a pull request to main; on a push to main except when only **/*.md or LICENSE change; on a schedule (`0 6 * * 1`), Monday at 06:00 UTC; or by hand. Runs no file this map can see.
6. **OpenSSF Scorecard.** On a `branch_protection_rule` event; on a schedule (`29 3 * * 6`), Saturday at 03:29 UTC; or by hand. Runs no file this map can see.
7. **@mcptoolshop/backprop-trace** (the package people import). Loads src/index.ts, src/activations.ts, src/emit.ts and 35 more.
8. **bp** (a command people run). Runs src/bin/bp.ts.

## What happens through ci

1. The workflow runs 109 files in test; it builds src/ in src; it checks fixtures/mazur.golden.jsonl in fixtures and test/ in test.
2. It uploads coverage to Codecov.

## Who reads the results

ci writes nothing this map can see.

## The other doors

**Release** runs scripts/pack-install-smoke.mjs, test/activations.test.ts, test/bp.cli.help-version.test.ts and 107 more, builds src/, checks test/, publishes to npm, and creates a GitHub release.

**pack-smoke** runs scripts/pack-install-smoke.mjs and builds src/.

**Deploy site to GitHub Pages** runs site/astro.config.mjs and site/src/, and deploys the site on a push to main or by hand.

**codeql** runs no file this map can see and scans code with CodeQL.

**OpenSSF Scorecard** runs no file this map can see and uploads a SARIF report to code scanning.

**@mcptoolshop/backprop-trace** (the package people import) loads src/index.ts, src/activations.ts, src/emit.ts and 35 more.

**bp** (a command people run) runs src/bin/bp.ts.

## What breaks what

- **src** is imported by 1 part (scripts), and by 1 more only from tests; it sits on the path of 5 doors.
- **scripts** is imported by 1 part (examples) and sits on the path of 2 doors.
- **test** is imported by no other part and sits on the path of 2 doors.
- **fixtures/bad/** is written by scripts and read by scripts, and by 27 tests; a hand edit reaches every reader.
- **fixtures/external/pytorch.helper-emitted.adamw.sidecar.jsonl** is written by scripts and read by scripts, and by 3 tests; a hand edit reaches every reader.

## What tends to change together

No two source files changed together often enough to name.

Window: 180 days; a pair counts from 3 shared commits, since the window holds fewer than 30 qualifying commits.

## What no test touches

- **examples** is imported by no test.
- **scripts** is imported by no test.

## Written but never read

- **fixtures/bad/*.jsonl** is written by scripts/build-pytorch-helper-fixtures.mjs and read by nothing else in this repository.
- **fixtures/bad/*.meta.json** is written by scripts/build-pytorch-helper-fixtures.mjs and read by nothing else in this repository.
- **fixtures/bad/batch.bad-*.jsonl** is written by scripts/generate-batch-bad-fixtures.ts and read by nothing else in this repository.
- **fixtures/bad/external.bad-*.jsonl** is written by scripts/generate-external-bad-fixtures.ts and read by nothing else in this repository.
- **fixtures/bad/multi-step-external.bad-*.jsonl** is written by scripts/generate-multi-step-external-bad-fixtures.ts and read by nothing else in this repository.
- **fixtures/bad/softmax-ce.bad-*.jsonl** is written by scripts/generate-softmax-ce-bad-fixtures.ts and read by nothing else in this repository.
- **fixtures/external/adam.reddi-2018-pathology.note.json** is written by scripts/generate-pytorch-adam-fixtures.ts and read by nothing else in this repository.
- **fixtures/external/pytorch.adamw.sidecar.jsonl** is written by scripts/generate-pytorch-adam-fixtures.ts and read by nothing else in this repository.

And 4 more places.

## Helpers that look duplicated

No two parts export a helper that looks alike.

## Generated, never hand-edited

- **fixtures/bad/** is written by scripts/generate-adam-bad-fixtures.ts, scripts/generate-momentum-bad-fixtures.ts and scripts/generate-sgd-coupled-l2-fixtures.ts.
- **fixtures/bad/*.jsonl** is written by scripts/build-pytorch-helper-fixtures.mjs.
- **fixtures/bad/*.meta.json** is written by scripts/build-pytorch-helper-fixtures.mjs.
- **fixtures/bad/batch.bad-*.jsonl** is written by scripts/generate-batch-bad-fixtures.ts.
- **fixtures/bad/external.bad-*.jsonl** is written by scripts/generate-external-bad-fixtures.ts.
- **fixtures/bad/jax.bad-pytree-flatten-order.jsonl** is written by scripts/generate-jax-bad-fixtures.ts.
- **fixtures/bad/multi-step-external.bad-*.jsonl** is written by scripts/generate-multi-step-external-bad-fixtures.ts.
- **fixtures/bad/softmax-ce.bad-*.jsonl** is written by scripts/generate-softmax-ce-bad-fixtures.ts.
- **fixtures/bad/tensorflow.bad-variable-list-order.jsonl** is written by scripts/generate-tensorflow-bad-fixtures.ts.
- **fixtures/external/adam.reddi-2018-pathology.note.json** is written by scripts/generate-pytorch-adam-fixtures.ts.
- **fixtures/external/jax.softmax-ce.golden.jsonl** is written by scripts/generate-jax-softmax-ce-fixtures.ts.
- **fixtures/external/jax.softmax-ce.sidecar.jsonl** is written by scripts/generate-jax-softmax-ce-fixtures.ts.
- **fixtures/external/pytorch.adam.golden.jsonl** is written by scripts/generate-pytorch-adam-fixtures.ts.
- **fixtures/external/pytorch.adam.multi-step.golden.jsonl** is written by scripts/generate-pytorch-adam-fixtures.ts.
- **fixtures/external/pytorch.adam.multi-step.sidecar.jsonl** is written by scripts/generate-pytorch-adam-fixtures.ts.
- **fixtures/external/pytorch.adam.sidecar.jsonl** is written by scripts/generate-pytorch-adam-fixtures.ts.
- **fixtures/external/pytorch.adamw.golden.jsonl** is written by scripts/generate-pytorch-adam-fixtures.ts.
- **fixtures/external/pytorch.adamw.sidecar.jsonl** is written by scripts/generate-pytorch-adam-fixtures.ts.
- **fixtures/external/pytorch.helper-emitted.adamw.sidecar.jsonl** is written by scripts/generate-pytorch-helper-goldens.py.
- **fixtures/external/pytorch.helper-emitted.sgd-coupled-l2.sidecar.jsonl** is written by scripts/generate-pytorch-coupled-l2-helper-goldens.py.
- **fixtures/external/pytorch.helper-emitted.sgd-momentum.sidecar.jsonl** is written by scripts/generate-pytorch-helper-goldens.py.
- **fixtures/external/pytorch.helper-emitted.sgd.softmax-ce.sidecar.jsonl** is written by scripts/generate-pytorch-helper-goldens.py.
- **fixtures/external/pytorch.sgd-coupled-l2.golden.jsonl** is written by scripts/emit-coupled-l2-observer-golden.mjs.
- **fixtures/external/pytorch.sgd-momentum.dampening.golden.jsonl** is written by scripts/generate-pytorch-momentum-fixtures.ts.
- **fixtures/external/pytorch.sgd-momentum.dampening.sidecar.jsonl** is written by scripts/generate-pytorch-momentum-fixtures.ts.
- **fixtures/external/pytorch.sgd-momentum.golden.jsonl** is written by scripts/generate-pytorch-momentum-fixtures.ts.
- **fixtures/external/pytorch.sgd-momentum.multi-step.golden.jsonl** is written by scripts/generate-pytorch-momentum-fixtures.ts.
- **fixtures/external/pytorch.sgd-momentum.multi-step.sidecar.jsonl** is written by scripts/generate-pytorch-momentum-fixtures.ts.
- **fixtures/external/pytorch.sgd-momentum.nesterov.golden.jsonl** is written by scripts/generate-pytorch-momentum-fixtures.ts.
- **fixtures/external/pytorch.sgd-momentum.nesterov.multi-step.golden.jsonl** is written by scripts/generate-pytorch-momentum-fixtures.ts.
- **fixtures/external/pytorch.sgd-momentum.nesterov.multi-step.sidecar.jsonl** is written by scripts/generate-pytorch-momentum-fixtures.ts.
- **fixtures/external/pytorch.sgd-momentum.nesterov.sidecar.jsonl** is written by scripts/generate-pytorch-momentum-fixtures.ts.
- **fixtures/external/pytorch.sgd-momentum.sidecar.jsonl** is written by scripts/generate-pytorch-momentum-fixtures.ts.
- **fixtures/external/pytorch.softmax-ce.batched.golden.jsonl** is written by scripts/generate-pytorch-batched-softmax-ce-fixtures.ts.
- **fixtures/external/pytorch.softmax-ce.batched.sidecar.jsonl** is written by scripts/generate-pytorch-batched-softmax-ce-fixtures.ts.
- **fixtures/external/pytorch.softmax-ce.golden.jsonl** is written by scripts/generate-pytorch-softmax-ce-fixtures.ts.
- **fixtures/external/pytorch.softmax-ce.multi-step-batched.golden.jsonl** is written by scripts/generate-pytorch-batched-softmax-ce-fixtures.ts.
- **fixtures/external/pytorch.softmax-ce.multi-step-batched.sidecar.jsonl** is written by scripts/generate-pytorch-batched-softmax-ce-fixtures.ts.
- **fixtures/external/pytorch.softmax-ce.multi-step.golden.jsonl** is written by scripts/generate-pytorch-multi-step-softmax-ce-fixtures.ts.
- **fixtures/external/pytorch.softmax-ce.multi-step.sidecar.jsonl** is written by scripts/generate-pytorch-multi-step-softmax-ce-fixtures.ts.
- **fixtures/external/pytorch.softmax-ce.sidecar.jsonl** is written by scripts/generate-pytorch-softmax-ce-fixtures.ts.
- **fixtures/external/tensorflow.softmax-ce.golden.jsonl** is written by scripts/generate-tensorflow-softmax-ce-fixtures.ts.
- **fixtures/external/tensorflow.softmax-ce.sidecar.jsonl** is written by scripts/generate-tensorflow-softmax-ce-fixtures.ts.
- **fixtures/hero-classifier.golden.jsonl** is written by scripts/generate-hero-classifier-fixtures.ts.
- **fixtures/hero-classifier.multi-step.jsonl** is written by scripts/generate-hero-classifier-fixtures.ts.
- **fixtures/sgd-coupled-l2.golden.jsonl** is written by scripts/generate-sgd-coupled-l2-fixtures.ts.
- **fixtures/sgd-momentum-coupled-l2.golden.jsonl** is written by scripts/generate-sgd-coupled-l2-fixtures.ts.
- **fixtures/sgd-momentum-coupled-l2.multi-step.jsonl** is written by scripts/generate-sgd-coupled-l2-fixtures.ts.
- **fixtures/xor.multi-step.jsonl** is written by scripts/generate-xor-multi-step-golden.ts.

## Hand-authored

People write .github/, docs/, the repository root, schemas/ and site/; 15 writes with paths built at run time may land here.

## Where to start

.github/workflows/ci.yml → src/index.ts → src/reconcile.ts → src/general-engine.ts → src/topology.ts

Read those in order to follow one pull request end to end.

Beside the path, src/reconcile.ts also calls src/receipt-limits.ts and src/emit.ts. Beside the path, src/general-engine.ts also calls src/activations.ts.

## What this map cannot see

- 1 import site names a declared dependency that shares its name with a local module (jax); it is read as the dependency, which is not in this repository.
- 15 writes and 10 reads use paths built at run time and are not named here.
- 15 reads go to a path their caller passes, not to this repository.
- 10 reads go to the directory the command is run in (fixtures/ and scripts/), not to this repository.
- 2 writes and 3 reads go to a temporary directory, not to this repository.
- 21 commands are built at run time and not followed, 20 of them in tests.
- Statistics confidence is low: fewer than 30 qualifying commits in the window, and fewer than 25 source files reach 10 revisions.

Regenerate with `npx --yes @dogfood-lab/atlas map`.
