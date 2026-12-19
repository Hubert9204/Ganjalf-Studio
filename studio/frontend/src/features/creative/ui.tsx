// SPDX-License-Identifier: AGPL-3.0-only
import type { ReactNode } from "react";
import { Button } from "@/components/ui/button";

export function Panel({ title, children, action }: { title: string; children: ReactNode; action?: ReactNode }) {
  return <section className="space-y-3 rounded-xl border bg-card p-4 sm:p-5">
    <div className="flex flex-wrap items-center justify-between gap-2"><h2 className="font-semibold">{title}</h2>{action}</div>
    {children}
  </section>;
}
export function Notice({ children, error = false }: { children: ReactNode; error?: boolean }) {
  return <div role={error ? "alert" : "status"} className={error ? "rounded-lg border border-destructive/40 bg-destructive/5 p-3 text-sm text-destructive" : "rounded-lg bg-muted/60 p-3 text-sm"}>{children}</div>;
}
export function Field({ label, children }: { label: string; children: ReactNode }) {
  return <label className="flex min-w-0 flex-col gap-1.5 text-sm font-medium">{label}{children}</label>;
}
export const inputClass = "w-full rounded-md border bg-background px-3 py-2 text-sm font-normal";
export function Action({ children, onClick, disabled, variant = "outline" }: {
  children: ReactNode; onClick: () => void; disabled?: boolean; variant?: "outline" | "default" | "destructive";
}) {
  return <Button type="button" size="sm" variant={variant} disabled={disabled} onClick={onClick}>{children}</Button>;
}
