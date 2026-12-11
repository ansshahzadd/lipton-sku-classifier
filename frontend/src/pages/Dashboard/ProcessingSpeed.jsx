// Unified across all 4 tiles: seconds under a minute, minutes under an
// hour, hours beyond that -- so "5.63 s" doesn't sit next to "0.0 h" for
// values that are actually the same order of magnitude apart.
function formatSeconds(totalSeconds) {
  const s = totalSeconds || 0;
  if (s < 60) return `${s.toFixed(1)} s`;
  if (s < 3600) return `${(s / 60).toFixed(1)} min`;
  return `${(s / 3600).toFixed(1)} h`;
}

function Tile({ heading, value, caption }) {
  return (
    <div
      className="card"
      style={{
        padding: 18,
        display: "flex",
        flexDirection: "column",
        justifyContent: "center",
        gap: 4,
      }}
    >
      <span style={{ fontSize: 13, lineHeight: "20px", fontWeight: 600 }}>{heading}</span>
      <span style={{ fontSize: 30, lineHeight: "40px", letterSpacing: "-0.3px", fontWeight: 650, fontVariantNumeric: "tabular-nums" }}>
        {value}
      </span>
      <span style={{ fontSize: 12, lineHeight: "16px", fontWeight: 550, color: "var(--text-subdued)" }}>{caption}</span>
    </div>
  );
}

export default function ProcessingSpeed({ avgSecondsPerImage, maxSecondsPerImage, totalSeconds, timedImages, detected }) {
  const perProduct = detected > 0 ? totalSeconds / detected : 0;

  return (
    <div
      className="card"
      style={{ flex: "1 1 calc(50% - 8px)", minWidth: 320, alignSelf: "stretch", padding: 16, display: "flex", flexDirection: "column", gap: 2 }}
    >
      <span style={{ fontSize: 14, lineHeight: "20px", fontWeight: 600 }}>Processing speed</span>
      <span style={{ fontSize: 12, lineHeight: "16px", fontWeight: 550, color: "var(--text-subdued)", marginBottom: 8 }}>
        How fast shelf images are analyzed
      </span>
      <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 12, flexGrow: 1 }}>
        <Tile heading="Average" value={formatSeconds(avgSecondsPerImage)} caption="per shelf image" />
        <Tile heading="Slowest image processed" value={formatSeconds(maxSecondsPerImage)} caption="slowest shelf image so far" />
        <Tile heading="Time per product" value={formatSeconds(perProduct)} caption="per Lipton product" />
        <Tile heading="Total processing time" value={formatSeconds(totalSeconds)} caption={`across ${timedImages} shelf images`} />
      </div>
    </div>
  );
}
