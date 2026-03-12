"use client";

import { useState } from "react";
import { getSession, startSession, stopSession } from "@/lib/api";
import type { Session } from "@/lib/api";

export default function HomePage() {
  const [sessionId, setSessionId] = useState("");
  const [session, setSession] = useState<Session | null>(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);

  async function loadSession() {
    if (!sessionId.trim()) return;
    setLoading(true);
    setError("");
    try {
      const data = await getSession(sessionId);
      setSession(data);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Failed to load session");
      setSession(null);
    } finally {
      setLoading(false);
    }
  }

  async function handleStart() {
    if (!sessionId) return;
    try {
      await startSession(sessionId);
      await loadSession();
    } catch (e) {
      setError(e instanceof Error ? e.message : "Failed to start");
    }
  }

  async function handleStop() {
    if (!sessionId) return;
    try {
      await stopSession(sessionId);
      await loadSession();
    } catch (e) {
      setError(e instanceof Error ? e.message : "Failed to stop");
    }
  }

  return (
    <div>
      <h2 className="text-2xl font-bold mb-6">Sessions</h2>

      <div className="flex gap-3 mb-8">
        <input
          type="text"
          value={sessionId}
          onChange={(e) => setSessionId(e.target.value)}
          placeholder="Enter session ID..."
          className="flex-1 bg-gray-800 border border-gray-700 rounded-lg px-4 py-2 text-white placeholder-gray-500 focus:outline-none focus:border-indigo-500"
        />
        <button
          onClick={loadSession}
          disabled={loading}
          className="bg-indigo-600 hover:bg-indigo-700 px-6 py-2 rounded-lg font-medium disabled:opacity-50"
        >
          {loading ? "Loading..." : "Load"}
        </button>
      </div>

      {error && (
        <div className="bg-red-900/30 border border-red-800 rounded-lg p-4 mb-6 text-red-300">
          {error}
        </div>
      )}

      {session && (
        <div className="space-y-6">
          <div className="grid grid-cols-3 gap-4">
            <div className="bg-gray-800 rounded-lg p-4">
              <div className="text-sm text-gray-400">Status</div>
              <div className="text-lg font-bold mt-1 capitalize">{session.status}</div>
            </div>
            <div className="bg-gray-800 rounded-lg p-4">
              <div className="text-sm text-gray-400">Best Score</div>
              <div className="text-lg font-bold mt-1">
                {session.best_score?.toFixed(4) ?? "—"}
              </div>
            </div>
            <div className="bg-gray-800 rounded-lg p-4">
              <div className="text-sm text-gray-400">Experiments</div>
              <div className="text-lg font-bold mt-1">{session.results.length}</div>
            </div>
          </div>

          <div className="flex gap-3">
            {session.status === "pending" && (
              <button
                onClick={handleStart}
                className="bg-green-600 hover:bg-green-700 px-6 py-2 rounded-lg font-medium"
              >
                Start
              </button>
            )}
            {session.status === "running" && (
              <button
                onClick={handleStop}
                className="bg-red-600 hover:bg-red-700 px-6 py-2 rounded-lg font-medium"
              >
                Stop
              </button>
            )}
            <a
              href={`/session/${sessionId}`}
              className="bg-gray-700 hover:bg-gray-600 px-6 py-2 rounded-lg font-medium"
            >
              View Details
            </a>
          </div>

          {session.results.length > 0 && (
            <div className="bg-gray-800 rounded-lg overflow-hidden">
              <table className="w-full text-sm">
                <thead className="bg-gray-700">
                  <tr>
                    <th className="text-left px-4 py-2">Node</th>
                    <th className="text-left px-4 py-2">Hypothesis</th>
                    <th className="text-right px-4 py-2">Metric</th>
                    <th className="text-right px-4 py-2">CAEI</th>
                    <th className="text-right px-4 py-2">Depth</th>
                  </tr>
                </thead>
                <tbody>
                  {session.results.map((r) => (
                    <tr key={r.node_id} className="border-t border-gray-700">
                      <td className="px-4 py-2 font-mono text-xs">{r.node_id.slice(0, 8)}</td>
                      <td className="px-4 py-2">{r.hypothesis}</td>
                      <td className="px-4 py-2 text-right">{r.metric_value?.toFixed(4) ?? "—"}</td>
                      <td className="px-4 py-2 text-right">{r.caei_score.toFixed(4)}</td>
                      <td className="px-4 py-2 text-right">{r.depth}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
