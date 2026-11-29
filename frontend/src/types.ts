export type Status = "pending" | "in_progress" | "completed";
export type Priority = "low" | "medium" | "high";
export type Role = "user" | "admin";
export interface Task {
  id: number; title: string; description: string | null;
  status: Status; priority: Priority; due_date: string | null; created_at: string;
}
export type TaskInput = Pick<Task, "title" | "description" | "priority" | "due_date"> & { status?: Status };

/** Admin view: one registered user with their task counts per status. */
export interface AdminUser {
  id: number; name: string; email: string; role: Role; created_at: string;
  pending: number; in_progress: number; completed: number; total: number;
}

/** "Weekly Recap": the numbers come from the database, the wording from the AI. */
export interface Recap {
  stats: {
    total: number; pending: number; in_progress: number; completed: number;
    added_this_week: number; added_this_week_done: number;
    overdue: number; due_next_7_days: number; high_priority_open: number;
  };
  summary: string; wins: string[]; watch_out: string[]; suggestion: string;
}
