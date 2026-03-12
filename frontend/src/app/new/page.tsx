"use client";

import { useState } from "react";
import { createSession } from "@/lib/api";
import { useRouter } from "next/navigation";

export default function NewSessionPage() {
  const router = useRouter();
  const [framework, setFramework] = useState("trl");
  const [baseModel, setBaseModel] = useState("meta-llama/Llama-3-8B");
  const [datasetPath, setDatasetPath] = useState("/data/train.jsonl");
  const [metricName, setMetricName] = useState("accuracy");
  const [maxDepth, setMaxDepth] = useState(5);
  const [dryRun, setDryRun] = useState(true);
  const [seeds, setSeeds] = useState("42,43,44");
  const [configJson, setConfigJson] = useState('{"learning_rate": 1e-4}');
  const [error, setError] = useState("");
  const [createdId, setCreatedId] = useState("");

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    setError("");
    try {
      const seedList = seeds.split(",").map((s) => parseInt(s.trim()));
      const config = JSON.parse(configJson);
      const result = await createSession({
        framework,
        base_model: baseModel,
        dataset_path: datasetPath,
        metric_name: metricName,
        max_depth: maxDepth,
        dry_run: dryRun,
        seeds: seedList,
        config,
      });
      setCreatedId(result.session_id);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Failed to create session");
    }
  }

  return (
    <div className="max-w-2xl">
      <h2 className="text-2xl font-bold mb-6">New Experiment Session</h2>

      {createdId && (
        <div className="bg-green-900/30 border border-green-800 rounded-lg p-4 mb-6">
          <p className="text-green-300">
            Session created:{" "}
            <code className="bg-gray-800 px-2 py-1 rounded">{createdId}</code>
          </p>
          <a href="/" className="text-indigo-400 hover:underline text-sm mt-2 inline-block">
            Go to session →
          </a>
        </div>
      )}

      {error && (
        <div className="bg-red-900/30 border border-red-800 rounded-lg p-4 mb-6 text-red-300">
          {error}
        </div>
      )}

      <form onSubmit={handleSubmit} className="space-y-4">
        <div className="grid grid-cols-2 gap-4">
          <div>
            <label className="block text-sm text-gray-400 mb-1">Framework</label>
            <select
              value={framework}
              onChange={(e) => setFramework(e.target.value)}
              className="w-full bg-gray-800 border border-gray-700 rounded-lg px-3 py-2"
            >
              <option value="trl">trl</option>
              <option value="axolotl">Axolotl</option>
              <option value="unsloth">Unsloth</option>
              <option value="llama_factory">LLaMA-Factory</option>
            </select>
          </div>
          <div>
            <label className="block text-sm text-gray-400 mb-1">Target Metric</label>
            <select
              value={metricName}
              onChange={(e) => setMetricName(e.target.value)}
              className="w-full bg-gray-800 border border-gray-700 rounded-lg px-3 py-2"
            >
              <option value="accuracy">Accuracy</option>
              <option value="f1">F1</option>
              <option value="loss">Loss</option>
              <option value="perplexity">Perplexity</option>
            </select>
          </div>
        </div>

        <div>
          <label className="block text-sm text-gray-400 mb-1">Base Model</label>
          <input
            type="text"
            value={baseModel}
            onChange={(e) => setBaseModel(e.target.value)}
            className="w-full bg-gray-800 border border-gray-700 rounded-lg px-3 py-2"
          />
        </div>

        <div>
          <label className="block text-sm text-gray-400 mb-1">Dataset Path</label>
          <input
            type="text"
            value={datasetPath}
            onChange={(e) => setDatasetPath(e.target.value)}
            className="w-full bg-gray-800 border border-gray-700 rounded-lg px-3 py-2"
          />
        </div>

        <div className="grid grid-cols-2 gap-4">
          <div>
            <label className="block text-sm text-gray-400 mb-1">Max Depth</label>
            <input
              type="number"
              value={maxDepth}
              onChange={(e) => setMaxDepth(parseInt(e.target.value))}
              min={1}
              max={10}
              className="w-full bg-gray-800 border border-gray-700 rounded-lg px-3 py-2"
            />
          </div>
          <div>
            <label className="block text-sm text-gray-400 mb-1">Seeds</label>
            <input
              type="text"
              value={seeds}
              onChange={(e) => setSeeds(e.target.value)}
              className="w-full bg-gray-800 border border-gray-700 rounded-lg px-3 py-2"
            />
          </div>
        </div>

        <div>
          <label className="block text-sm text-gray-400 mb-1">Config (JSON)</label>
          <textarea
            value={configJson}
            onChange={(e) => setConfigJson(e.target.value)}
            rows={3}
            className="w-full bg-gray-800 border border-gray-700 rounded-lg px-3 py-2 font-mono text-sm"
          />
        </div>

        <div className="flex items-center gap-2">
          <input
            type="checkbox"
            id="dryRun"
            checked={dryRun}
            onChange={(e) => setDryRun(e.target.checked)}
            className="rounded"
          />
          <label htmlFor="dryRun" className="text-sm text-gray-400">
            Dry Run Mode (simulated evaluation)
          </label>
        </div>

        <button
          type="submit"
          className="bg-indigo-600 hover:bg-indigo-700 px-8 py-3 rounded-lg font-medium w-full"
        >
          Create Session
        </button>
      </form>
    </div>
  );
}
