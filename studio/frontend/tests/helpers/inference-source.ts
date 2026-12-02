import { readFileSync } from "node:fs";

/**
 * studio/backend/routes/inference.py as the backend runs it: the module runs its parts
 * (routes/inference_parts/<stem>.py) in place of each `_run_part("<stem>")` line, so tests
 * that look for backend code read them inline here.
 */
export function inferenceSource(): string {
  const routes = new URL("../../../backend/routes/", import.meta.url);
  return readFileSync(new URL("inference.py", routes), "utf8").replace(
    /^_run_part\("(\w+)"\)$/gm,
    (_line, stem: string) =>
      readFileSync(new URL(`inference_parts/${stem}.py`, routes), "utf8"),
  );
}
