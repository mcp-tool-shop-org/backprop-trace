// Runtime admission policy, independent of the frozen schema revisions.
// Match the sidecar collection budget on sums and their ordering vectors.
const limit = 4096

function record(value: unknown): Record<string, unknown> {
  return value && typeof value === "object" ? value as Record<string, unknown> : {}
}

const TOP_LEVEL_COLLECTION_KEYS = [
  "metadata",
  "inputs",
  "targets",
  "parameters_before",
  "parameters_after",
  "forward",
  "updates",
  "post_update_forward",
] as const

export function checkReceiptLimits(input: unknown) {
  const root = record(input)
  for (const key of TOP_LEVEL_COLLECTION_KEYS) {
    const val = root[key]
    const count = Array.isArray(val)
      ? val.length
      : val && typeof val === "object"
        ? Object.keys(val).length
        : 0
    if (count > limit) {
      const instancePath = "/" + key
      return {
        instancePath,
        schemaPath: "",
        keyword: Array.isArray(val) ? "maxItems" : "maxProperties",
        params: { limit },
        message: instancePath + " exceeds verifier collection limit of " + limit,
      }
    }
  }
  const backward = record(root.backward)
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
