const API_BASE = "/api";

export interface Session {
  id: string;
  status: string;
  spec: Record<string, unknown>;
  results: ExperimentResult[];
  best_score: number | null;
  best_node_id: string | null;
}

export interface ExperimentResult {
  node_id: string;
  hypothesis: string;
  config_patch: Record<string, unknown>;
  metric_value: number | null;
  caei_score: number;
  p_value: number;
  depth: number;
  parent_id: string | null;
}

export interface CreateSessionRequest {
  framework: string;
  base_model: string;
  dataset_path: string;
  config?: Record<string, unknown>;
  metric_name?: string;
  seeds?: number[];
  max_depth?: number;
  budget_gpu_hours?: number | null;
  dry_run?: boolean;
}

export interface TreeNode extends ExperimentResult {
  children: TreeNode[];
}

export async function createSession(req: CreateSessionRequest): Promise<{ session_id: string }> {
  const res = await fetch(`${API_BASE}/sessions`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(req),
  });
  if (!res.ok) throw new Error(await res.text());
  return res.json();
}

export async function getSession(id: string): Promise<Session> {
  const res = await fetch(`${API_BASE}/sessions/${id}`);
  if (!res.ok) throw new Error("Session not found");
  return res.json();
}

export async function startSession(id: string): Promise<{ status: string }> {
  const res = await fetch(`${API_BASE}/sessions/${id}/start`, { method: "POST" });
  if (!res.ok) throw new Error(await res.text());
  return res.json();
}

export async function stopSession(id: string): Promise<{ status: string }> {
  const res = await fetch(`${API_BASE}/sessions/${id}/stop`, { method: "POST" });
  if (!res.ok) throw new Error(await res.text());
  return res.json();
}

export async function getTree(id: string): Promise<{ tree: TreeNode[]; total_nodes: number }> {
  const res = await fetch(`${API_BASE}/sessions/${id}/tree`);
  if (!res.ok) throw new Error("Failed to load tree");
  return res.json();
}

export async function healthCheck(): Promise<{ status: string; version: string }> {
  const res = await fetch(`${API_BASE}/health`);
  return res.json();
}
