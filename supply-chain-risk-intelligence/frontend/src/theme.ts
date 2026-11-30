/* Validated dark categorical palette (OKLab CVD ΔE ≥ 10.1 adjacent, all ≥ 3:1 on #161a21). Fixed order – never cycled. */
export const SERIES = ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23"];
export const STATUS = { good: "#0aac23", warning: "#fbb315", serious: "#f18a59", critical: "#dc3c3d" };
/* Sequential single-hue ramp (blue) for magnitude, light -> dark is reversed on dark surfaces: low = recessive. */
export const SEQ_BLUE: [number, string][] = [[0, "#1d2a3d"], [0.25, "#1757ac"], [0.5, "#257de0"], [0.75, "#6aabf1"], [1, "#cce3fd"]];
/* Risk ramp (sequential, one warm hue) for risk magnitude. */
export const SEQ_RISK: [number, string][] = [[0, "#2a211c"], [0.3, "#7a3a1c"], [0.6, "#c85a24"], [0.85, "#e98a55"], [1, "#ffd2b8"]];
export const INK = { primary: "#efefef", secondary: "#9c9c9c", grid: "#2a2f38", axis: "#474747", surface: "#161a21" };

export function riskStatus(score: number | null | undefined): { label: string; color: string; icon: string } {
  if (score === null || score === undefined) return { label: "No data", color: INK.secondary, icon: "○" };
  if (score >= 70) return { label: "Critical", color: STATUS.critical, icon: "▲" };
  if (score >= 50) return { label: "Elevated", color: STATUS.serious, icon: "◆" };
  if (score >= 30) return { label: "Moderate", color: STATUS.warning, icon: "●" };
  return { label: "Low", color: STATUS.good, icon: "✓" };
}
