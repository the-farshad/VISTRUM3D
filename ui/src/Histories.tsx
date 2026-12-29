import { useEffect, useMemo, useRef, useState } from "react";
import uPlot from "uplot";
import "uplot/dist/uPlot.min.css";
import type { History } from "./api";

interface Props {
  history: History | null;
}

const COLORS = ["#e8b04a", "#5aa9e6", "#e06c75", "#98c379", "#c678dd", "#56b6c2", "#d19a66", "#abb2bf"];

/** Plots of recorded histories (unbalanced-force ratio, displacements, forces). */
export default function Histories({ history }: Props) {
  const host = useRef<HTMLDivElement>(null);
  const columns = history?.columns ?? [];
  const [x, setX] = useState("step");
  const [ys, setYs] = useState<string[]>(["ratio"]);
  const [logY, setLogY] = useState(true);
  const [negate, setNegate] = useState(false);

  useEffect(() => {
    if (!columns.includes(x)) setX(columns.includes("step") ? "step" : columns[0] ?? "");
    const keep = ys.filter((c) => columns.includes(c));
    if (keep.length === 0 && columns.includes("ratio")) setYs(["ratio"]);
    else if (keep.length !== ys.length) setYs(keep);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [columns.join(",")]);

  const data = useMemo(() => {
    if (!history) return null;
    const xi = history.columns.indexOf(x);
    if (xi < 0) return null;
    const xs = history.data[xi];
    const order = xs.map((_, i) => i).sort((a, b) => xs[a] - xs[b]);
    const series = ys.map((c) => history.data[history.columns.indexOf(c)]).filter(Boolean);
    const sgn = negate ? -1 : 1;
    return [order.map((i) => xs[i]), ...series.map((s) => order.map((i) => sgn * s[i]))] as uPlot.AlignedData;
  }, [history, x, ys, negate]);

  useEffect(() => {
    const el = host.current;
    if (!el || !data) return;
    const opts: uPlot.Options = {
      width: el.clientWidth,
      height: Math.max(200, el.clientHeight - 10),
      scales: { x: { time: false }, y: { distr: logY ? 3 : 1 } },
      axes: [
        { stroke: "#9aa7b4", grid: { stroke: "#2a333d" }, label: x },
        { stroke: "#9aa7b4", grid: { stroke: "#2a333d" }, size: 80 },
      ],
      series: [{ label: x }, ...ys.map((c, i) => ({ label: c, stroke: COLORS[i % COLORS.length], width: 1.6 }))],
      legend: { live: true },
    };
    const plot = new uPlot(opts, data, el);
    const ro = new ResizeObserver(() => plot.setSize({ width: el.clientWidth, height: Math.max(200, el.clientHeight - 10) }));
    ro.observe(el);
    return () => {
      ro.disconnect();
      plot.destroy();
    };
  }, [data, logY, x, ys]);

  if (!history) return <div className="empty">Select a run to see its histories.</div>;
  const toggle = (c: string) => setYs(ys.includes(c) ? ys.filter((y) => y !== c) : [...ys, c]);
  return (
    <div className="histories">
      <div className="hist-controls">
        <label>
          x axis{" "}
          <select value={x} onChange={(e) => setX(e.target.value)}>
            {columns.map((c) => (
              <option key={c}>{c}</option>
            ))}
          </select>
        </label>
        <label>
          <input type="checkbox" checked={logY} onChange={(e) => setLogY(e.target.checked)} /> log scale (y)
        </label>
        <label>
          <input type="checkbox" checked={negate} onChange={(e) => setNegate(e.target.checked)} /> negate y
        </label>
        <div className="hist-series">
          {columns
            .filter((c) => c !== x)
            .map((c) => (
              <label key={c} className="chip">
                <input type="checkbox" checked={ys.includes(c)} onChange={() => toggle(c)} />
                {c}
              </label>
            ))}
        </div>
      </div>
      <div className="hist-plot" ref={host} />
    </div>
  );
}
