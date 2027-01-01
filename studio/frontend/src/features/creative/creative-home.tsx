// SPDX-License-Identifier: AGPL-3.0-only
import { Link } from "@tanstack/react-router";
import { useCallback } from "react";
import { Button } from "@/components/ui/button";
import { useIsAccountOwner } from "@/features/auth";
import { useChatProjects } from "@/features/chat";
import { useLocale } from "@/i18n";
import type { Translate } from "./api";
import { ApplicationsPanel } from "./settings-panels";
import { Notice, Panel } from "./ui";

/** Creative Studio from the sidebar: its applications, and the way into each project. */
export function CreativeHome() {
  const locale = useLocale();
  const tr = useCallback<Translate>((english, italian) => locale === "it" ? italian : english, [locale]);
  const owner = useIsAccountOwner();
  const { projects, hasLoaded, loadFailed } = useChatProjects();
  if (!owner) return <div className="p-6"><Notice error>{tr("Creative Studio is available to the owner account.", "Creative Studio è disponibile per l’account proprietario.")}</Notice></div>;
  return <main className="mx-auto w-full max-w-6xl space-y-5 px-4 py-6 sm:px-7">
    <header>
      <h1 className="text-2xl font-semibold">Creative Studio</h1>
      <p className="text-sm text-muted-foreground">{tr("Films, pictures, sound, 3D parts, firmware and games, made in the chat of a project with these applications.", "Film, immagini, suono, pezzi 3D, firmware e giochi, fatti nella chat di un progetto con queste applicazioni.")}</p>
    </header>
    <Panel title={tr("Projects", "Progetti")}>
      {projects.length > 0 ? <div className="flex flex-wrap gap-2">{projects.map(project => <Button key={project.id} size="sm" variant="outline" className="max-w-full" asChild>
        <Link to="/creative/$projectId" params={{ projectId: project.id }}><span className="truncate">{project.name}</span></Link>
      </Button>)}</div> : <p className="text-sm text-muted-foreground">{loadFailed ? tr("Could not load projects.", "Impossibile caricare i progetti.") : hasLoaded ? tr("No projects yet. Create one from the sidebar, then open it here.", "Ancora nessun progetto. Creane uno dalla barra a sinistra, poi aprilo da qui.") : tr("Loading projects…", "Caricamento progetti…")}</p>}
    </Panel>
    <ApplicationsPanel path="" tr={tr} desktopBridge={false} />
  </main>;
}
