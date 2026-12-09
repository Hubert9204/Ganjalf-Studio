// SPDX-License-Identifier: AGPL-3.0-only
// Ganjalf: one choice that narrows a list down. It is not there while there is nothing to choose.

import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { useT } from "@/i18n";

/** A Select item cannot have an empty value. */
export const ALL = "__all__";

export function Filter({
  label,
  value,
  options,
  onChange,
}: {
  label: string;
  value: string;
  options: [id: string, name: string][];
  onChange: (value: string) => void;
}) {
  const t = useT();
  if (options.length < 2 && value === ALL) return null;
  return (
    <Select value={value} onValueChange={onChange}>
      <SelectTrigger size="sm" className="max-w-56" aria-label={label}>
        <span className="text-muted-foreground">{label}:</span>
        <SelectValue />
      </SelectTrigger>
      <SelectContent>
        <SelectItem value={ALL}>{t("agentWork.filter.all")}</SelectItem>
        {options.map(([id, name]) => (
          <SelectItem key={id} value={id}>
            {name}
          </SelectItem>
        ))}
      </SelectContent>
    </Select>
  );
}
