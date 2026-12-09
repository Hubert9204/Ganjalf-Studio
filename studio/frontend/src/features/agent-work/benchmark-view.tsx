// SPDX-License-Identifier: AGPL-3.0-only
// Ganjalf: the agent benchmark as it was measured here. What was not measured is a dash, never a zero.

import { useState } from "react";
import { Button } from "@/components/ui/button";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { useIsAccountOwner } from "@/features/auth";
import { useLocale, useT } from "@/i18n";
import { toast } from "@/lib/toast";
import { getBenchmark, startBenchmark } from "./api";
import { Disclosure, TextBlock } from "./disclosure";
import { useWorkAction } from "./interrupted-notice";
import { useLive } from "./live";
import { Loaded } from "./loaded";
import { formatDuration } from "./plan-steps";
import { StepIcon } from "./step-status";
import { modelName } from "./trace-groups";
import type { Benchmark, EvalSummary } from "./types";

const LEVELS = [1, 2, 3, 4, 5];
const CELL = "px-3 py-2 text-start align-top";

function Comparison({ data }: { data: Benchmark }) {
  const t = useT();
  const locale = useLocale();
  const models = Object.keys(data.comparison);
  const percent = (value: number | null | undefined) =>
    value === null || value === undefined ? "–" : value.toLocaleString(locale, { style: "percent" });
  const rows: [string, (found: EvalSummary) => string][] = [
    [t("agentWork.benchmark.completed"), (found) => percent(found.completion_rate)],
    ...LEVELS.filter((level) => models.some((model) => String(level) in (data.comparison[model].levels ?? {}))).map(
      (level): [string, (found: EvalSummary) => string] => [
        t("agentWork.benchmark.level", { level }),
        (found) => percent(found.levels?.[String(level)]),
      ],
    ),
    [t("agentWork.benchmark.toolErrors"), (found) => percent(found.tool_error_rate)],
    [
      t("agentWork.benchmark.time"),
      (found) => (found.mean_seconds === null ? "–" : formatDuration(found.mean_seconds * 1000)),
    ],
    [
      t("agentWork.benchmark.tokens"),
      (found) => (found.mean_completion_tokens === null ? "–" : found.mean_completion_tokens.toLocaleString(locale)),
    ],
  ];
  return (
    <div className="space-y-2">
      <div className="overflow-x-auto rounded-xl border border-border/60">
        <table className="w-full text-ui-13">
          <thead className="bg-muted/50">
            <tr>
              <th className={CELL} />
              {models.map((model) => (
                <th key={model} scope="col" className={`${CELL} break-all font-semibold`}>
                  {modelName(model)}
                </th>
              ))}
            </tr>
          </thead>
          <tbody className="divide-y divide-border/60">
            {rows.map(([label, show]) => (
              <tr key={label}>
                <th scope="row" className={`${CELL} font-normal text-muted-foreground`}>
                  {label}
                </th>
                {models.map((model) => (
                  <td key={model} className={`${CELL} tabular-nums`}>
                    {show(data.comparison[model])}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="text-ui-12 text-muted-foreground">
        {t("agentWork.benchmark.shared", { count: data.comparison[models[0]].tasks.length })}
      </p>
    </div>
  );
}

function Tasks({ data }: { data: Benchmark }) {
  const t = useT();
  const models = [...new Set(data.results.map((result) => result.model))];
  return (
    <ul className="divide-y divide-border/60">
      {[...data.tasks]
        .sort((a, b) => a.level - b.level)
        .map((task) => {
          const results = data.results.filter((result) => result.task === task.id);
          return (
            <li key={task.id} className="space-y-1.5 py-3 text-ui-13">
              <p className="flex flex-wrap items-center gap-2">
                <span className="rounded-full bg-muted px-2 py-0.5 text-ui-11">
                  {t("agentWork.benchmark.level", { level: task.level })}
                </span>
                <code className="break-all">{task.id}</code>
              </p>
              {models.length === 0 || results.length === 0 ? (
                <p className="text-ui-12 text-muted-foreground">
                  {t("agentWork.benchmark.notRun")}
                  {task.notExecutable ? `: ${task.notExecutable}` : ""}
                </p>
              ) : (
                models.map((model) => {
                  const own = results.filter((result) => result.model === model);
                  const passed = own.filter((result) => result.passed).length;
                  return (
                    <p key={model} className="flex items-center gap-2 text-ui-12">
                      <StepIcon
                        state={own.length === 0 ? "notStarted" : passed === own.length ? "done" : passed ? "warning" : "failed"}
                        className="size-4"
                      />
                      <span className="min-w-0 break-all">{modelName(model)}</span>
                      <span className="text-muted-foreground">
                        {own.length === 0
                          ? t("agentWork.benchmark.notRun")
                          : t("agentWork.benchmark.passed", { passed, runs: own.length })}
                      </span>
                    </p>
                  );
                })
              )}
              <Disclosure label={t("agentWork.instructions")}>
                <TextBlock>{task.prompt}</TextBlock>
              </Disclosure>
            </li>
          );
        })}
    </ul>
  );
}

export default function BenchmarkView() {
  const t = useT();
  const owner = useIsAccountOwner();
  const live = useLive("benchmark", getBenchmark, () => 10_000);
  const { busy, act } = useWorkAction(() => void live.refresh());
  const [level, setLevel] = useState(2);
  return (
    <div className="space-y-5">
      <p className="max-w-2xl text-ui-13 text-muted-foreground">{t("agentWork.benchmark.text")}</p>
      <Loaded live={live}>
        {(data) => (
          <div className="space-y-6">
            {owner ? (
              <div className="flex flex-wrap gap-2">
                <Select value={String(level)} onValueChange={(value) => setLevel(Number(value))}>
                  <SelectTrigger className="w-44" aria-label={t("agentWork.benchmark.easiest", { level })}>
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    {LEVELS.map((value) => (
                      <SelectItem key={value} value={String(value)}>
                        {t("agentWork.benchmark.easiest", { level: value })}
                      </SelectItem>
                    ))}
                  </SelectContent>
                </Select>
                <Button
                  disabled={busy}
                  onClick={() =>
                    void act(async () => {
                      const wanted = data.tasks.filter((task) => task.level <= level).map((task) => task.id);
                      const { model } = await startBenchmark(wanted);
                      toast.success(t("agentWork.benchmark.started", { model: modelName(model) }));
                    })
                  }
                >
                  {t("agentWork.benchmark.start")}
                </Button>
              </div>
            ) : null}
            {Object.keys(data.comparison).length > 0 ? (
              <Comparison data={data} />
            ) : (
              <p className="text-ui-13">{t("agentWork.benchmark.none")}</p>
            )}
            {data.suites.map((suite) => (
              <Disclosure
                key={suite.id}
                label={`${t("agentWork.benchmark.setup")}: ${modelName(suite.model)} (${suite.id})`}
              >
                <TextBlock mono>{JSON.stringify({ ...suite.config, notExecuted: suite.notExecuted }, null, 2)}</TextBlock>
              </Disclosure>
            ))}
            <Tasks data={data} />
          </div>
        )}
      </Loaded>
    </div>
  );
}
