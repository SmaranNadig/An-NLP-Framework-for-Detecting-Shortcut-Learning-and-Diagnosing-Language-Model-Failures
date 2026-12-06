export type Rate = { k: number; n: number; rate: number | null; ci95: [number | null, number | null] };

export type ModelMetrics = {
  original_accuracy: Rate;
  transformed_accuracy: Rate;
  matched_accuracy_drop: { original: number | null; transformed: number | null; mean_diff: number | null; ci95: [number | null, number | null]; n: number };
  invariance_violation_rate: Rate;
  directional_failure_rate: Rate;
  unique_validated_failures: number;
  induced_unique_failures: number;
  target_queries: number;
  failure_discovery_efficiency: number | null;
  by_intervention: Record<string, { attempts: number; generated: number; accepted_evaluated: number; failure: Rate; induced_failure: Rate; unique_failures: number }>;
  discovery_curve: [number, number][];
};

export type Metrics = {
  models: Record<string, ModelMetrics>;
  validation: { states: Record<string, number>; by_intervention: Record<string, Record<string, number>>; top_not_applicable_reasons: [string, number][]; rejection_reasons: Record<string, number> };
  diagnoses: Record<string, Record<string, number>>;
  cost: Record<string, number>;
};

export type Experiment = {
  id: string; name: string; status: string; config: any; progress: any; error: string | null;
  created: string; finished: string | null; manifest?: any;
};

async function j<T>(url: string, init?: RequestInit): Promise<T> {
  const r = await fetch(url, init);
  if (!r.ok) {
    let msg = `${r.status}`;
    try { msg = (await r.json()).detail ?? msg; } catch { /* not json */ }
    throw new Error(typeof msg === "string" ? msg : JSON.stringify(msg));
  }
  return r.json();
}

export const api = {
  datasets: () => j<any[]>("/api/datasets"),
  models: () => j<any[]>("/api/models"),
  interventions: () => j<any[]>("/api/interventions"),
  experiments: () => j<Experiment[]>("/api/experiments"),
  experiment: (id: string) => j<Experiment>(`/api/experiments/${id}`),
  create: (body: any) => j<{ id: string }>("/api/experiments", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }),
  cancel: (id: string) => j(`/api/experiments/${id}/cancel`, { method: "POST" }),
  metrics: (id: string) => j<Metrics>(`/api/experiments/${id}/metrics`),
  examples: (id: string, q: Record<string, string | number | boolean | undefined>) => {
    const p = new URLSearchParams();
    Object.entries(q).forEach(([k, v]) => v !== undefined && v !== "" && p.set(k, String(v)));
    return j<{ total: number; items: any[] }>(`/api/experiments/${id}/examples?${p}`);
  },
  report: (id: string) => j<any>(`/api/experiments/${id}/report`),
  compare: (ids: string[]) => j<Record<string, any>>(`/api/compare?ids=${ids.join(",")}`),
  annotate: (body: any) => j("/api/annotations", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }),
  annotations: (id?: string) => j<any>(`/api/annotations${id ? `?experiment_id=${id}` : ""}`),
  studies: () => j<Record<string, any>>("/api/studies"),
  study: (name: string) => j<any>(`/api/studies/${name}`),
  catalog: () => j<any[]>("/api/models/catalog"),
  playground: (body: { premise: string; hypothesis: string; gold: string; models: string[]; validation: string }) =>
    j<any>("/api/playground", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }),
  explain: (body: { premise: string; hypothesis: string; model: string; label?: string }) =>
    j<any>("/api/explain", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }),
  example: (dataset: string) => j<any>(`/api/playground/example?dataset=${dataset}`),
  robustness: (validation = "full", failureDef = "checklist") =>
    j<any>(`/api/robustness?validation=${encodeURIComponent(validation)}&failure_def=${encodeURIComponent(failureDef)}`),
};

export const pct = (x: number | null | undefined, d = 1) => (x === null || x === undefined ? "—" : `${(x * 100).toFixed(d)}%`);
export const ci = (c?: [number | null, number | null]) => (c && c[0] !== null && c[1] !== null ? `[${pct(c[0])}, ${pct(c[1])}]` : "");
