import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { api } from "../api";
import { Legend, StatCard, StatusBar, TaskRow } from "../components";
import type { Recap, Task } from "../types";

export default function Dashboard() {
  const [tasks, setTasks] = useState<Task[] | null>(null);
  const [error, setError] = useState("");
  // AI Weekly Recap
  const [recap, setRecap] = useState<Recap | null>(null);
  const [recapBusy, setRecapBusy] = useState(false);
  const [recapError, setRecapError] = useState("");

  const getRecap = async () => {
    setRecapBusy(true); setRecapError("");
    try { setRecap(await api.aiRecap()); }
    catch (e) { setRecapError(e instanceof Error ? e.message : "AI request failed."); }
    finally { setRecapBusy(false); }
  };

  useEffect(() => { api.listTasks().then(setTasks).catch((e) => setError(e.message)); }, []);

  if (error) return <div className="error">{error}</div>;
  if (!tasks) return <p className="muted">Loading your tasks…</p>;

  const count = (s: Task["status"]) => tasks.filter((t) => t.status === s).length;
  const pending = count("pending"), progress = count("in_progress"), done = count("completed");
  const total = tasks.length;
  const pct = total ? Math.round((done / total) * 100) : 0;
  const recent = [...tasks].sort((a, b) => b.id - a.id).slice(0, 5); // newest first (ids grow with creation)

  return (
    <>
      <div className="stats">
        <StatCard label="Total Tasks" value={total} hint="Tasks in workspace" icon="☷" />
        <StatCard label="Pending" value={pending} hint="Waiting to be started" icon="◷" />
        <StatCard label="In Progress" value={progress} hint="Currently being worked on" icon="↗" />
        <StatCard label="Completed" value={done} hint="Successfully finished" icon="✓" />
      </div>

      {total > 0 && (
        <section className="panel panel-body" aria-label="Progress">
          <div className="progress-head"><span className="big">{pct}%</span><span className="muted">{done} of {total} tasks completed</span></div>
          <StatusBar pending={pending} in_progress={progress} completed={done} />
          <Legend pending={pending} in_progress={progress} completed={done} />
        </section>
      )}

      {total > 0 && (
        <section className="panel" aria-label="Weekly recap">
          <div className="panel-header">
            <div><h2>✨ Weekly Recap</h2><p>A short AI-written review of your last 7 days.</p></div>
            <button className="btn btn-primary" onClick={getRecap} disabled={recapBusy}>
              {recapBusy ? "Writing…" : recap ? "Refresh" : "Generate recap"}
            </button>
          </div>
          {recapError && <div className="error recap-error" role="alert">{recapError}</div>}
          {recap && (
            <div className="recap">
              <div className="recap-stats">
                <div><b>{recap.stats.added_this_week}</b><span>Added this week</span></div>
                <div><b>{recap.stats.added_this_week_done}</b><span>Of those done</span></div>
                <div className={recap.stats.overdue > 0 ? "warn" : ""}><b>{recap.stats.overdue}</b><span>Overdue</span></div>
                <div><b>{recap.stats.due_next_7_days}</b><span>Due in 7 days</span></div>
              </div>
              <p className="recap-summary">{recap.summary}</p>
              {recap.wins.length > 0 && (
                <div className="recap-block"><h3>Wins</h3>
                  <ul className="recap-list wins">{recap.wins.map((w, i) => <li key={i}>{w}</li>)}</ul></div>
              )}
              {recap.watch_out.length > 0 && (
                <div className="recap-block"><h3>Watch out</h3>
                  <ul className="recap-list watch">{recap.watch_out.map((w, i) => <li key={i}>{w}</li>)}</ul></div>
              )}
              {recap.suggestion && <p className="recap-tip"><strong>Next step:</strong> {recap.suggestion}</p>}
            </div>
          )}
        </section>
      )}

      <section className="panel">
        <div className="panel-header">
          <div><h2>Recent Tasks</h2><p>Your latest tasks at a glance.</p></div>
          <Link className="btn btn-secondary" to="/tasks">View All →</Link>
        </div>
        {recent.length === 0 ? (
          <div className="empty"><h3>No tasks yet</h3><Link to="/tasks?new=1">Add your first task</Link></div>
        ) : (
          <div className="task-list">{recent.map((t) => <TaskRow key={t.id} task={t} />)}</div>
        )}
      </section>
    </>
  );
}
