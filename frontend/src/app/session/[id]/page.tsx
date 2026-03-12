"use client";

import { useState, useEffect, useCallback, useMemo } from "react";
import { useParams } from "next/navigation";
import { getSession, getTree } from "@/lib/api";
import type { Session, TreeNode } from "@/lib/api";
import ReactFlow, {
  Node,
  Edge,
  Background,
  Controls,
  MiniMap,
  Position,
} from "reactflow";
import dagre from "dagre";
import "reactflow/dist/style.css";

function buildFlowElements(tree: TreeNode[]): { nodes: Node[]; edges: Edge[] } {
  const nodes: Node[] = [];
  const edges: Edge[] = [];
  const g = new dagre.graphlib.Graph();
  g.setDefaultEdgeLabel(() => ({}));
  g.setGraph({ rankdir: "TB", nodesep: 80, ranksep: 100 });

  function traverse(node: TreeNode) {
    const color =
      node.depth === 0
        ? "#6366f1"
        : node.caei_score > 0.6
          ? "#22c55e"
          : node.caei_score > 0.3
            ? "#eab308"
            : "#ef4444";

    g.setNode(node.node_id, { width: 200, height: 80 });
    nodes.push({
      id: node.node_id,
      data: {
        label: (
          <div className="text-xs">
            <div className="font-bold truncate">{node.hypothesis.slice(0, 30)}</div>
            <div className="text-gray-300 mt-1">
              {node.metric_value?.toFixed(4) ?? "—"} | CAEI: {node.caei_score.toFixed(3)}
            </div>
          </div>
        ),
      },
      position: { x: 0, y: 0 },
      style: {
        background: color,
        color: "white",
        border: "none",
        borderRadius: "8px",
        padding: "8px 12px",
        width: 200,
      },
      sourcePosition: Position.Bottom,
      targetPosition: Position.Top,
    });

    if (node.parent_id) {
      g.setEdge(node.parent_id, node.node_id);
      edges.push({
        id: `${node.parent_id}-${node.node_id}`,
        source: node.parent_id,
        target: node.node_id,
        animated: true,
        style: { stroke: "#6366f1" },
      });
    }

    node.children?.forEach(traverse);
  }

  tree.forEach(traverse);
  dagre.layout(g);

  nodes.forEach((node) => {
    const pos = g.node(node.id);
    if (pos) {
      node.position = { x: pos.x - 100, y: pos.y - 40 };
    }
  });

  return { nodes, edges };
}

export default function SessionDetailPage() {
  const params = useParams();
  const id = params.id as string;
  const [session, setSession] = useState<Session | null>(null);
  const [tree, setTree] = useState<TreeNode[]>([]);
  const [error, setError] = useState("");

  useEffect(() => {
    async function load() {
      try {
        const [s, t] = await Promise.all([getSession(id), getTree(id)]);
        setSession(s);
        setTree(t.tree);
      } catch (e) {
        setError(e instanceof Error ? e.message : "Failed to load");
      }
    }
    load();
    const interval = setInterval(load, 5000);
    return () => clearInterval(interval);
  }, [id]);

  const { nodes, edges } = useMemo(() => buildFlowElements(tree), [tree]);

  if (error) {
    return <div className="text-red-400">{error}</div>;
  }

  if (!session) {
    return <div className="text-gray-400">Loading...</div>;
  }

  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between">
        <h2 className="text-2xl font-bold">Session {id.slice(0, 8)}</h2>
        <span className="bg-gray-800 px-3 py-1 rounded-full text-sm capitalize">
          {session.status}
        </span>
      </div>

      <div className="grid grid-cols-4 gap-4">
        <div className="bg-gray-800 rounded-lg p-4">
          <div className="text-sm text-gray-400">Best Score</div>
          <div className="text-xl font-bold mt-1">
            {session.best_score?.toFixed(4) ?? "—"}
          </div>
        </div>
        <div className="bg-gray-800 rounded-lg p-4">
          <div className="text-sm text-gray-400">Experiments</div>
          <div className="text-xl font-bold mt-1">{session.results.length}</div>
        </div>
        <div className="bg-gray-800 rounded-lg p-4">
          <div className="text-sm text-gray-400">Framework</div>
          <div className="text-xl font-bold mt-1 capitalize">
            {String(session.spec?.framework ?? "—")}
          </div>
        </div>
        <div className="bg-gray-800 rounded-lg p-4">
          <div className="text-sm text-gray-400">Model</div>
          <div className="text-lg font-bold mt-1 truncate">
            {String(session.spec?.base_model ?? "—")}
          </div>
        </div>
      </div>

      {/* React Flow Tree */}
      <div className="bg-gray-800 rounded-lg" style={{ height: 500 }}>
        <ReactFlow
          nodes={nodes}
          edges={edges}
          fitView
          attributionPosition="bottom-left"
        >
          <Background color="#374151" gap={20} />
          <Controls />
          <MiniMap
            nodeColor="#6366f1"
            maskColor="rgba(0,0,0,0.7)"
            style={{ background: "#1f2937" }}
          />
        </ReactFlow>
      </div>

      {/* Results Table */}
      <div className="bg-gray-800 rounded-lg overflow-hidden">
        <table className="w-full text-sm">
          <thead className="bg-gray-700">
            <tr>
              <th className="text-left px-4 py-2">Node</th>
              <th className="text-left px-4 py-2">Hypothesis</th>
              <th className="text-right px-4 py-2">Metric</th>
              <th className="text-right px-4 py-2">CAEI</th>
              <th className="text-right px-4 py-2">P-Value</th>
              <th className="text-right px-4 py-2">Depth</th>
            </tr>
          </thead>
          <tbody>
            {session.results.map((r) => (
              <tr key={r.node_id} className="border-t border-gray-700 hover:bg-gray-750">
                <td className="px-4 py-2 font-mono text-xs">{r.node_id.slice(0, 8)}</td>
                <td className="px-4 py-2">{r.hypothesis}</td>
                <td className="px-4 py-2 text-right">{r.metric_value?.toFixed(4) ?? "—"}</td>
                <td className="px-4 py-2 text-right">{r.caei_score.toFixed(4)}</td>
                <td className="px-4 py-2 text-right">{r.p_value.toFixed(4)}</td>
                <td className="px-4 py-2 text-right">{r.depth}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
