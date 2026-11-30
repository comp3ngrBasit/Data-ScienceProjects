import Plotly from "plotly.js-dist-min";
import createPlotlyComponent from "react-plotly.js/factory";
import { INK } from "../theme";
import type { Any } from "../api";

const PlotBase = createPlotlyComponent(Plotly);

const AXIS = { gridcolor: INK.grid, zerolinecolor: INK.axis, linecolor: INK.axis, tickfont: { color: INK.secondary } };

export const baseLayout = (extra: Any = {}): Any => ({
  paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)",
  font: { family: "system-ui, -apple-system, Segoe UI, sans-serif", color: INK.secondary, size: 12 },
  margin: { l: 52, r: 16, t: 12, b: 40 },
  legend: { orientation: "h", y: 1.12, x: 0, font: { color: INK.secondary } },
  hoverlabel: { bgcolor: "#232833", bordercolor: "#3a4150", font: { color: INK.primary } },
  bargap: 0.25,
  ...extra,
  xaxis: { ...AXIS, ...(extra.xaxis ?? {}) },
  yaxis: { ...AXIS, ...(extra.yaxis ?? {}) },
});

export function Plot({ data, layout, height = 300, modebar = false }: { data: Any[]; layout?: Any; height?: number; modebar?: boolean }) {
  return (
    <PlotBase data={data} layout={{ ...baseLayout(layout), height, autosize: true }} useResizeHandler
      style={{ width: "100%", height }} config={{ displaylogo: false, responsive: true, displayModeBar: modebar ? "hover" : false, topojsonURL: "/topojson/",
        modeBarButtonsToRemove: ["lasso2d", "select2d", "autoScale2d"] }} />
  );
}
