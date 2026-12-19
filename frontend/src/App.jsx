import React, { useCallback, useEffect, useState } from "react";
import { BarChart3, BookOpen, LayoutDashboard, ShieldCheck, Sparkles } from "lucide-react";
import { fetchHealth } from "./api/client.js";
import AboutPanel from "./components/AboutPanel.jsx";
import DashboardPanel from "./components/DashboardPanel.jsx";
import DetectionPanel from "./components/DetectionPanel.jsx";
import EvaluationPanel from "./components/EvaluationPanel.jsx";

const NAV_ITEMS = [
  { id: "dashboard", label: "Dashboard", icon: LayoutDashboard },
  { id: "detect", label: "Detection", icon: Sparkles },
  { id: "evaluate", label: "Evaluation", icon: BarChart3 },
  { id: "about", label: "About", icon: BookOpen },
];

export default function App() {
  const [activeTab, setActiveTab] = useState("dashboard");
  const [health, setHealth] = useState(null);
  const [healthLoading, setHealthLoading] = useState(true);
  const [healthError, setHealthError] = useState("");
  const [stats, setStats] = useState({
    detectionsCount: 0,
    benchmarkRuns: 0,
    totalSamplesEvaluated: 0,
  });

  const loadHealth = useCallback(async () => {
    setHealthLoading(true);
    try {
      const res = await fetchHealth();
      setHealth(res);
      setHealthError("");
    } catch (err) {
      setHealth(null);
      setHealthError(err.message || "Backend unreachable");
    } finally {
      setHealthLoading(false);
    }
  }, []);

  useEffect(() => {
    loadHealth();
  }, [loadHealth]);

  function handleDetectionComplete() {
    setStats((prev) => ({
      ...prev,
      detectionsCount: prev.detectionsCount + 1,
    }));
    loadHealth();
  }

  function handleEvaluationComplete(evaluatedCount) {
    setStats((prev) => ({
      ...prev,
      benchmarkRuns: prev.benchmarkRuns + 1,
      totalSamplesEvaluated: prev.totalSamplesEvaluated + Number(evaluatedCount || 0),
    }));
    loadHealth();
  }

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900">
      <header className="border-b border-slate-200 bg-white">
        <div className="mx-auto flex max-w-6xl flex-wrap items-center justify-between gap-4 px-4 py-4 sm:px-6">
          <div className="flex items-center gap-3">
            <div className="flex h-10 w-10 items-center justify-center rounded-lg bg-slate-900 text-white">
              <ShieldCheck className="h-5 w-5" />
            </div>
            <div>
              <h1 className="text-lg font-bold tracking-tight text-slate-900">
                LLM Hallucination Detection System
              </h1>
              <p className="text-xs text-slate-500">
                DeBERTa-v3-base MNLI • Gemini LLM Judge • MiniLM Similarity • HaluEval
              </p>
            </div>
          </div>

          <div className="flex items-center gap-2 text-xs">
            {health ? (
              <span className="inline-flex items-center gap-1.5 rounded-full border border-emerald-200 bg-emerald-50 px-3 py-1 font-medium text-emerald-700">
                <span className="h-2 w-2 rounded-full bg-emerald-500" />
                API Connected
              </span>
            ) : (
              <span className="inline-flex items-center gap-1.5 rounded-full border border-amber-200 bg-amber-50 px-3 py-1 font-medium text-amber-800">
                <span className="h-2 w-2 rounded-full bg-amber-500" />
                {healthLoading ? "Checking API..." : "API Offline"}
              </span>
            )}
          </div>
        </div>

        <nav
          aria-label="Primary navigation"
          className="border-t border-slate-100 bg-slate-50/60"
        >
          <div className="mx-auto flex max-w-6xl flex-wrap gap-1 px-4 sm:px-6">
            {NAV_ITEMS.map(({ id, label, icon: Icon }) => {
              const isActive = activeTab === id;
              return (
                <button
                  key={id}
                  type="button"
                  onClick={() => setActiveTab(id)}
                  className={`inline-flex items-center gap-2 border-b-2 px-4 py-3 text-sm font-semibold transition-colors ${
                    isActive
                      ? "border-blue-700 text-blue-700"
                      : "border-transparent text-slate-600 hover:text-slate-900"
                  }`}
                >
                  <Icon className="h-4 w-4" />
                  {label}
                </button>
              );
            })}
          </div>
        </nav>
      </header>

      <main className="mx-auto max-w-6xl px-4 py-8 sm:px-6">
        {activeTab === "dashboard" && (
          <DashboardPanel
            health={health}
            healthLoading={healthLoading}
            healthError={healthError}
            onRefreshHealth={loadHealth}
            onNavigate={setActiveTab}
            stats={stats}
          />
        )}

        {activeTab === "detect" && (
          <DetectionPanel
            geminiConfigured={Boolean(health?.gemini_configured)}
            onDetectionComplete={handleDetectionComplete}
          />
        )}

        {activeTab === "evaluate" && (
          <EvaluationPanel
            geminiConfigured={Boolean(health?.gemini_configured)}
            onEvaluationComplete={handleEvaluationComplete}
          />
        )}

        {activeTab === "about" && <AboutPanel />}
      </main>
    </div>
  );
}
