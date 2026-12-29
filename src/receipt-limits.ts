// Runtime admission policy, independent of the frozen schema revisions.
// Match the sidecar collection budget on sums and their ordering vectors.
const limit = 4096

function record(value: unknown): Record<string, unknown> {
  return value && typeof value === "object" ? value as Record<string, unknown> : {}
}

export function checkReceiptLimits(input: unknown) {
  const backward = record(record(input).backward)
  for (const group of ["hidden_error_signals", "output_error_signals"]) {
    const signals = record(backward[group])
    for (const id of Object.keys(signals)) {
      const unit = record(signals[id])
      const dual = group === "output_error_signals"
      const source = dual ? record(unit.dual_form) : unit
      for (const key of [dual ? "jacobian_terms" : "downstream_contributions", "summation_order"]) {
        const values = source[key]
        if (Array.isArray(values) && values.length > limit) {
          const name = id.replaceAll("~", "~0").replaceAll("/", "~1")
          const instancePath = "/backward/" + group + "/" + name + (dual ? "/dual_form/" : "/") + key
          return { instancePath, schemaPath: "", keyword: "maxItems", params: { limit },
            message: instancePath + " exceeds verifier collection limit of " + limit }
        }
      }
    }
  }
  return undefined
}
