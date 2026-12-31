// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { say } from "@/i18n/say";
import { useNavigate } from "@tanstack/react-router";
import { useEffect, useRef, useState } from "react";

import { Button } from "@/components/ui/button";
import type { NativeDocumentFolderSelection } from "@/features/native-intents";
import {
  type ServerFolderSelection,
  WorkingFolderPicker,
} from "./working-folder-picker";
import {
  Dialog,
  DialogContent,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import {
  linkStagedFolders,
  type StagedFolder,
} from "@/features/rag/components/link-staged-folders";
import { type ChosenPlace, placeProject } from "@/features/devices";
import { ProjectFolderPicker } from "@/features/rag/components/project-folder-picker";
import {
  ProjectSourceDropzone,
  type StagedSource,
  uploadStagedSources,
} from "@/features/rag/components/project-source-dropzone";
import { EXPIRY_GRACE_MS } from "@/features/rag/components/staged-source";
import { toast } from "@/lib/toast";
import { HugeiconsIcon } from "@hugeicons/react";
import { ProjectIcon } from "@/lib/project-icon";

import {
  getChatProject,
  notifyChatProjectsUpdated,
  setChatProjectWorkingFolder,
  setChatProjectWorkingFolderPath,
} from "../api/chat-api";
import { type ProjectLocation, ProjectLocationChoice } from "./project-location";
import { isTauri } from "@/lib/api-base";
import type { WorkingFolder } from "@/lib/working-folder-files";
import { createChatProject } from "../hooks/use-chat-projects";
import { copyIntoProject, pickWorkingFolder } from "../utils/copy-folder";
import { FolderToCopy } from "./folder-to-copy";
import { useChatRuntimeStore } from "../stores/chat-runtime-store";
import { useT } from "@/i18n";
import type { ProjectRecord } from "../types";
import {
  imeOwnsInputKeydown,
  inputImeHandlers,
  newInputImeState,
} from "../utils/composer-preferences";

function currentRoute(): string {
  if (typeof window === "undefined") return "";
  return window.location.pathname + window.location.search;
}

export function NewProjectDialog({
  open,
  onOpenChange,
  title,
  submitLabel,
  onCreated,
}: {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  title?: string;
  submitLabel?: string;
  onCreated?: (
    project: ProjectRecord,
    context: { stayedOnRoute: boolean },
  ) => void | Promise<void>;
}) {
  const t = useT();
  const navigate = useNavigate();
  const [name, setName] = useState("");
  const [staged, setStaged] = useState<StagedSource[]>([]);
  const [folders, setFolders] = useState<StagedFolder[]>([]);
  const [busy, setBusy] = useState(false);
  const [workingFolder, setWorkingFolder] =
    useState<NativeDocumentFolderSelection | null>(null);
  const [serverFolder, setServerFolder] = useState<ServerFolderSelection | null>(
    null,
  );
  const [pickingWorkingFolder, setPickingWorkingFolder] = useState(false);
  const [needsReselect, setNeedsReselect] = useState(false);
  const [location, setLocation] = useState<ProjectLocation>("server");
  const [place, setPlace] = useState<ChosenPlace | null>(null);
  const [placed, setPlaced] = useState(false);
  const [folderToCopy, setFolderToCopy] = useState<WorkingFolder | null>(null);
  const [createdProject, setCreatedProject] = useState<ProjectRecord | null>(
    null,
  );
  // A desktop drop reaches `staged` only once its native registration settles. Creating before
  // then would upload without the files the user just dropped.
  const [stagingDrop, setStagingDrop] = useState(false);
  const [pickingFolder, setPickingFolder] = useState(false);
  const nameImeRef = useRef(newInputImeState());
  const nameImeHandlers = {
    onFocus: () => inputImeHandlers(nameImeRef.current).onFocus(),
    onBlur: () => inputImeHandlers(nameImeRef.current).onBlur(),
    onCompositionStart: () =>
      inputImeHandlers(nameImeRef.current).onCompositionStart(),
    onCompositionEnd: (event: { timeStamp: number }) =>
      inputImeHandlers(nameImeRef.current).onCompositionEnd(event),
  };
  // Uploads outlive this component, so a slow one must not yank the user to the new project after
  // they have navigated away.
  const mounted = useRef(true);
  // One id per draft, so a retried create lands on the same project instead of a second one.
  const projectId = useRef(crypto.randomUUID());
  // Single-use grants plus lost responses: reconcile each submit against what was sent vs confirmed.
  const sentLeases = useRef(new Set<string>());
  const appliedLease = useRef<string | null>(null);
  useEffect(() => {
    // Set on setup too: StrictMode replays setup/cleanup/setup.
    mounted.current = true;
    return () => {
      mounted.current = false;
    };
  }, []);

  // The grant lasts minutes: drop one that lapsed unsent, before a submit could send it dead.
  useEffect(() => {
    const expiresAt = workingFolder?.expiresAtMs;
    if (!workingFolder || !expiresAt) return;
    const { token } = workingFolder;
    const timer = setTimeout(
      () => {
        if (sentLeases.current.has(token)) return;
        setWorkingFolder((current) => (current?.token === token ? null : current));
        toast.info("The chosen working folder expired", {
          description: "Choose it again to use it.",
        });
      },
      Math.max(0, expiresAt - EXPIRY_GRACE_MS - Date.now()),
    );
    return () => clearTimeout(timer);
  }, [workingFolder]);

  function reset() {
    setName("");
    setStaged([]);
    setFolders([]);
    setStagingDrop(false);
    setPickingFolder(false);
    setWorkingFolder(null);
    setServerFolder(null);
    setPickingWorkingFolder(false);
    setNeedsReselect(false);
    setLocation("server");
    setPlace(null);
    setPlaced(false);
    setFolderToCopy(null);
    setCreatedProject(null);
    projectId.current = crypto.randomUUID();
    sentLeases.current = new Set();
    appliedLease.current = null;
  }

  // Every close path routes here: a leftover draft would resurface on the next project.
  function close() {
    if (busy || pickingWorkingFolder) return;
    reset();
    onOpenChange(false);
  }

  async function commitCreate() {
    const trimmed = name.trim();
    if (
      !trimmed ||
      busy ||
      stagingDrop ||
      pickingFolder ||
      pickingWorkingFolder ||
      needsReselect ||
      (location === "device" && !place)
    )
      return;
    setBusy(true);
    const origin = currentRoute();
    let project = createdProject;
    const token = workingFolder?.token ?? null;
    try {
      if (!project) {
        if (token) sentLeases.current.add(token);
        project = await createChatProject(trimmed, token ?? undefined, projectId.current);
        if (token && project.workingFolder) appliedLease.current = token;
        setCreatedProject(project);
      }
      // A backend predating create-time folders ignores the lease, leaving it unspent.
      if (token && appliedLease.current !== token) {
        sentLeases.current.add(token);
        project = await setChatProjectWorkingFolder(project.id, token);
        appliedLease.current = token;
        setCreatedProject(project);
      } else if (!token && project.workingFolder) {
        project = await setChatProjectWorkingFolder(project.id, null);
        appliedLease.current = null;
        setCreatedProject(project);
      }
      if (location === "device" && place && !placed) {
        try {
          await placeProject(project.id, place);
        } catch (placeError) {
          // The project exists now: the next try is for another folder, or without a device.
          setPlace(null);
          throw placeError;
        }
        setPlaced(true);
      }
      if (serverFolder) {
        try {
          project = await setChatProjectWorkingFolderPath(
            project.id,
            serverFolder.serverPath,
          );
        } catch (pathError) {
          // The project exists now, so unlock the picker: a retry would send the rejected path again.
          setNeedsReselect(true);
          throw pathError;
        }
        setCreatedProject(project);
      }
      // Upload before closing so the Sources panel lists them on first fetch.
      // Folders first: their leases expire in minutes, and uploads can be slow.
      await linkStagedFolders(project.id, folders);
      await uploadStagedSources(project.id, staged);
      // Not waited for: a large folder takes minutes through a tunnel, and its notice says how far it is.
      if (location === "server" && !serverFolder && !token && folderToCopy) {
        void copyIntoProject(project.id, folderToCopy.files, {
          fresh: true,
          leftOut: folderToCopy.leftOut,
        });
      }
      if (!mounted.current) return;
      const stayedOnRoute = currentRoute() === origin;
      onOpenChange(false);
      reset();
      if (onCreated) {
        await onCreated(project, { stayedOnRoute });
        return;
      }
      if (!stayedOnRoute) return;
      const runtime = useChatRuntimeStore.getState();
      runtime.setActiveThreadId(null);
      runtime.setActiveProjectId(project.id);
      navigate({ to: "/chat", search: { project: project.id } });
    } catch (err) {
      // A replay 400s on a grant its lost first attempt already spent: re-read what was saved.
      if (token && appliedLease.current !== token) {
        const saved = await getChatProject(projectId.current).catch(() => null);
        if (saved) {
          project = saved;
          setCreatedProject(saved);
          notifyChatProjectsUpdated();
          // With one grant ever sent, a saved folder can only be this one.
          if (saved.workingFolder && sentLeases.current.size === 1) {
            appliedLease.current = token;
          }
        }
        if (appliedLease.current !== token) setNeedsReselect(true);
      }
      toast.error("Failed to create project", {
        description: err instanceof Error ? err.message : undefined,
      });
    } finally {
      setBusy(false);
    }
  }

  return (
    <Dialog
      open={open}
      onOpenChange={(next) => {
        if (next) {
          onOpenChange(true);
          return;
        }
        close();
      }}
    >
      <DialogContent className="corner-squircle dialog-soft-surface grid-cols-[minmax(0,1fr)] gap-5 sm:max-w-xl">
        <DialogHeader>
          <DialogTitle className="text-ui-21">{title ?? t("chatUi.createProject")}</DialogTitle>
        </DialogHeader>
        <div className="flex min-h-14 items-stretch overflow-hidden rounded-full border border-border bg-background transition-colors focus-within:border-ring has-[input:disabled]:opacity-50 dark:border-transparent dark:bg-[rgb(255_255_255_/_calc(0.06*var(--contrast-wash-gain,1)))]">
          <span className="flex shrink-0 items-center pl-5 text-muted-foreground">
            <HugeiconsIcon
              icon={ProjectIcon}
              strokeWidth={1.75}
              className="size-5"
            />
          </span>
          <input
            value={name}
            onChange={(e) => setName(e.target.value)}
            {...nameImeHandlers}
            onKeyDown={(e) => {
              if (
                imeOwnsInputKeydown(e, nameImeRef.current, {
                  modifiedEnterSubmits: true,
                })
              )
                return;
              if (e.key === "Enter") {
                e.preventDefault();
                void commitCreate();
              }
            }}
            autoFocus={true}
            disabled={busy || !!createdProject}
            maxLength={120}
            placeholder={t("chatUi.projectName")}
            aria-label={t("chatUi.projectName")}
            className="min-w-0 flex-1 bg-transparent py-4 pr-4 pl-3.5 text-base outline-none placeholder:text-muted-foreground disabled:cursor-not-allowed"
          />
        </div>
        <ProjectLocationChoice
          value={location}
          onChange={(next) => {
            setLocation(next);
            // A folder of the Ganjalf computer chosen before is not where the files will be.
            setServerFolder(null);
            setWorkingFolder(null);
            setNeedsReselect(false);
          }}
          place={place}
          onPlace={setPlace}
          disabled={busy || placed}
          onLeave={close}
          onCopyInstead={
            isTauri
              ? undefined
              : () =>
                  pickWorkingFolder(false, (folder) => {
                    setLocation("server");
                    setFolderToCopy(folder);
                  })
          }
        />
        {location === "server" ? <WorkingFolderPicker
          value={serverFolder?.serverPath ?? workingFolder?.displayName ?? null}
          detail={serverFolder ? { path: serverFolder.serverPath } : undefined}
          onChange={(value) => {
            const byPath = value && "serverPath" in value ? value : null;
            setServerFolder(byPath);
            setWorkingFolder(byPath ? null : (value as typeof workingFolder));
            setNeedsReselect(false);
          }}
          disabled={busy || (!!createdProject && !needsReselect)}
          needsReselect={needsReselect}
          onPendingChange={setPickingWorkingFolder}
        /> : null}
        {location === "server" && !serverFolder && !workingFolder && !isTauri ? (
          <FolderToCopy value={folderToCopy} onChange={setFolderToCopy} disabled={busy} />
        ) : null}
        <ProjectSourceDropzone
          staged={staged}
          onChange={setStaged}
          disabled={busy}
          onPendingChange={setStagingDrop}
        />
        <ProjectFolderPicker
          folders={folders}
          onChange={setFolders}
          disabled={busy}
          onPendingChange={setPickingFolder}
        />
        <DialogFooter className="flex-wrap gap-2 sm:justify-end">
          <Button
            type="button"
            variant="ghost"
            disabled={busy || pickingWorkingFolder}
            onClick={close}
          >
            {say("Cancel")}
          </Button>
          <Button
            variant="dark"
            type="button"
            onClick={() => void commitCreate()}
            disabled={
              !name.trim() ||
              busy ||
              stagingDrop ||
              pickingFolder ||
              pickingWorkingFolder ||
              needsReselect ||
              (location === "device" && !place)
            }
          >
            {busy
              ? say("Creating…")
              : pickingWorkingFolder
                ? say("Choosing folder…")
                : stagingDrop || pickingFolder
                  ? say("Adding sources…")
                  : (submitLabel ?? t("chatUi.createProject"))}
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}
