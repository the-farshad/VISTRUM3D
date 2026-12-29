import { colormap, formatValue } from "./fields";

export function rgb(c: [number, number, number]) {
  return `rgb(${c.map((v) => Math.round(v * 255)).join(",")})`;
}

export function ColorBar({ map, bands, range, unit }: { map: string; bands: number; range: [number, number]; unit?: string }) {
  const steps = 64;
  const stops = Array.from({ length: steps + 1 }, (_, i) => {
    const t = 1 - i / steps;
    return `${rgb(colormap(map, t, bands))} ${(i / steps) * 100}%`;
  });
  const ticks = 5;
  return (
    <div className="colorbar">
      <div className="bar" style={{ background: `linear-gradient(to bottom, ${stops.join(",")})` }} />
      <div className="ticks">
        {Array.from({ length: ticks }, (_, i) => {
          const v = range[1] - (i / (ticks - 1)) * (range[1] - range[0]);
          return <span key={i}>{formatValue(v)}</span>;
        })}
      </div>
      <span className="hidden">{unit}</span>
    </div>
  );
}
