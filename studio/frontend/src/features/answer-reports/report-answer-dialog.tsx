// SPDX-License-Identifier: AGPL-3.0-only

import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Textarea } from "@/components/ui/textarea";
import { useT } from "@/i18n";
import { toast } from "@/lib/toast";
import { useId, useState } from "react";
import { REPORT_KINDS, type ReportKind, sendAnswerReport } from "./api";

export interface ReportedAnswer {
  question: string;
  answer: string;
  model: string;
}

/** Sends one answer, and what is wrong with it, to whoever runs this installation. */
export function ReportAnswerDialog({
  reported,
  onClose,
}: { reported: ReportedAnswer; onClose: () => void }) {
  const t = useT();
  const id = useId();
  const [kind, setKind] = useState<ReportKind>("wrong");
  const [note, setNote] = useState("");
  const [expected, setExpected] = useState("");
  const [busy, setBusy] = useState(false);

  const send = async () => {
    setBusy(true);
    try {
      await sendAnswerReport({ ...reported, kind, note, expected });
      toast.success(t("answerReports.sent"));
      onClose();
    } catch (reason) {
      toast.error(t("answerReports.failed"), {
        description: reason instanceof Error ? reason.message : undefined,
      });
      setBusy(false);
    }
  };

  return (
    <Dialog open={true} onOpenChange={(open) => !open && !busy && onClose()}>
      <DialogContent>
        <DialogHeader>
          <DialogTitle>{t("answerReports.menu")}</DialogTitle>
          <DialogDescription>{t("answerReports.description")}</DialogDescription>
        </DialogHeader>
        <div className="flex flex-col gap-3 text-sm">
          <label htmlFor={`${id}-kind`}>{t("answerReports.kindLabel")}</label>
          <Select value={kind} onValueChange={(value) => setKind(value as ReportKind)}>
            <SelectTrigger id={`${id}-kind`} className="w-full">
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              {REPORT_KINDS.map(([value, label]) => (
                <SelectItem key={value} value={value}>
                  {t(label)}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
          <label htmlFor={`${id}-note`}>{t("answerReports.note")}</label>
          <Textarea
            id={`${id}-note`}
            value={note}
            maxLength={4000}
            onChange={(event) => setNote(event.target.value)}
          />
          <label htmlFor={`${id}-expected`}>{t("answerReports.expected")}</label>
          <Textarea
            id={`${id}-expected`}
            value={expected}
            maxLength={4000}
            onChange={(event) => setExpected(event.target.value)}
          />
        </div>
        <DialogFooter>
          <Button variant="outline" disabled={busy} onClick={onClose}>
            {t("common.cancel")}
          </Button>
          <Button variant="dark" disabled={busy} onClick={() => void send()}>
            {t("answerReports.send")}
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}
