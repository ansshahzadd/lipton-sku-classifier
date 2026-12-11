import { useState } from "react";
import Badge from "../../components/Badge";
import { prettyClassName } from "../../lib/detections";
import { colorForClass } from "./colors";

const COL_TEMPLATE = "80px 1fr 72px 84px 84px";

function accuracyBadge(found, confirmed) {
  if (found === 0) return { content: "N/A", tone: "neutral" };
  const pct = Math.round((confirmed / found) * 100);
  const tone = pct >= 95 ? "success" : pct >= 85 ? "info" : "warning";
  return { content: `${pct}%`, tone };
}

export default function ProductBreakdown({ skus }) {
  const [expanded, setExpanded] = useState(false);
  const [hoveredCode, setHoveredCode] = useState(null);

  // Highest to lowest share, left to right -- based on confirmed
  // (OCR-verified) counts, not found (raw candidate match volume before
  // verification), so the bar reflects actual confirmed products. A class
  // with 0 confirmed gets no segment and no color until it has one.
  const withShare = skus.filter((s) => s.confirmed > 0).sort((a, b) => b.confirmed - a.confirmed);
  const totalFound = skus.reduce((a, s) => a + s.found, 0);

  // Top 6 by volume (found), then ordered among themselves by confirm
  // rate (accuracy %) highest to lowest.
  const accuracyRate = (s) => (s.found > 0 ? s.confirmed / s.found : -1);
  const collapsedRows = [...skus]
    .sort((a, b) => b.found - a.found)
    .slice(0, 6)
    .sort((a, b) => accuracyRate(b) - accuracyRate(a));
  const expandedRows = [...skus].sort((a, b) => b.confirmed - a.confirmed);
  const rows = expanded ? expandedRows : collapsedRows;

  const totalConfirmed = skus.reduce((a, s) => a + s.confirmed, 0);
  const overallAccuracyPct = totalFound > 0 ? Math.round((totalConfirmed / totalFound) * 100) : 0;

  return (
    <div className="card" style={{ padding: 16, display: "flex", flexDirection: "column" }}>
      <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 12 }}>
        <span style={{ fontSize: 14, lineHeight: "20px", fontWeight: 600 }}>Product Breakdown</span>
        <button
          type="button"
          className="link-button"
          onClick={() => setExpanded((e) => !e)}
          style={{ fontSize: 13, lineHeight: "20px", fontWeight: 550, color: "var(--text-link)" }}
        >
          {expanded ? "Show less" : "Show full analytics"}
        </button>
      </div>
      <span style={{ fontSize: 12, lineHeight: "16px", fontWeight: 550, color: "var(--text-subdued)", marginTop: 2 }}>
        Detected products split across SKUs
      </span>

      <div style={{ display: "flex", height: 20, gap: 2, margin: "4px 0 24px" }}>
        {withShare.map((s, i) => {
          const color = colorForClass(s.name);
          const pct = totalConfirmed > 0 ? Math.round((s.confirmed / totalConfirmed) * 100) : 0;
          const isFirst = i === 0;
          const isLast = i === withShare.length - 1;
          const hovered = hoveredCode === s.code;
          return (
            <div
              key={s.code}
              onMouseEnter={() => setHoveredCode(s.code)}
              onMouseLeave={() => setHoveredCode(null)}
              style={{
                position: "relative",
                flex: `${s.confirmed} 1 0`,
                minWidth: 4,
                background: color,
                borderTopLeftRadius: isFirst ? 6 : 0,
                borderBottomLeftRadius: isFirst ? 6 : 0,
                borderTopRightRadius: isLast ? 6 : 0,
                borderBottomRightRadius: isLast ? 6 : 0,
                opacity: hoveredCode && !hovered ? 0.5 : 1,
                transition: "opacity 120ms ease",
              }}
            >
              {hovered && (
                <div
                  style={{
                    position: "absolute",
                    bottom: "calc(100% + 8px)",
                    left: "50%",
                    transform: "translateX(-50%)",
                    background: "rgba(74,74,74,0.85)",
                    color: "#fff",
                    borderRadius: 8,
                    padding: "6px 10px",
                    whiteSpace: "nowrap",
                    textAlign: "center",
                    zIndex: 1,
                  }}
                >
                  <div style={{ fontSize: 14, lineHeight: "18px", fontWeight: 650 }}>{pct}%</div>
                  <div style={{ fontSize: 12, lineHeight: "16px", fontWeight: 550 }}>{prettyClassName(s.name)}</div>
                </div>
              )}
            </div>
          );
        })}
      </div>

      <div style={{ display: "grid", gridTemplateColumns: COL_TEMPLATE, gap: 12, paddingBottom: 6 }}>
        <span style={{ fontSize: 11, lineHeight: "12px", fontWeight: 600, color: "var(--text-subdued)" }}>SKU</span>
        <span style={{ fontSize: 11, lineHeight: "12px", fontWeight: 600, color: "var(--text-subdued)" }}>Name</span>
        <span style={{ fontSize: 11, lineHeight: "12px", fontWeight: 600, color: "var(--text-subdued)", textAlign: "right" }}>Found</span>
        <span style={{ fontSize: 11, lineHeight: "12px", fontWeight: 600, color: "var(--text-subdued)", textAlign: "right" }}>Confirmed</span>
        <span style={{ fontSize: 11, lineHeight: "12px", fontWeight: 600, color: "var(--text-subdued)", textAlign: "right" }}>Accuracy</span>
      </div>

      {rows.map((s) => {
        const badge = accuracyBadge(s.found, s.confirmed);
        return (
          <div
            key={s.code}
            style={{
              display: "grid",
              gridTemplateColumns: COL_TEMPLATE,
              gap: 12,
              padding: "10px 0",
              borderTop: "1px solid var(--s-border-subdued)",
              alignItems: "center",
            }}
          >
            <span style={{ fontSize: 13, lineHeight: "20px", fontWeight: 600, color: "var(--text-link)" }}>{s.code}</span>
            <div style={{ display: "flex", alignItems: "center", gap: 8, minWidth: 0 }}>
              {s.found > 0 && (
                <div style={{ width: 8, height: 8, borderRadius: "50%", background: colorForClass(s.name), flexShrink: 0 }} />
              )}
              <span style={{ fontSize: 13, lineHeight: "20px", overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
                {prettyClassName(s.name)}
              </span>
            </div>
            <span style={{ fontSize: 13, lineHeight: "20px", textAlign: "right", color: "var(--text-subdued)", fontVariantNumeric: "tabular-nums" }}>
              {s.found}
            </span>
            <span style={{ fontSize: 13, lineHeight: "20px", fontWeight: 600, textAlign: "right", fontVariantNumeric: "tabular-nums" }}>
              {s.confirmed}
            </span>
            <div style={{ display: "flex", justifyContent: "flex-end" }}>
              <Badge tone={badge.tone} content={badge.content} />
            </div>
          </div>
        );
      })}

      <div
        style={{
          display: "grid",
          gridTemplateColumns: COL_TEMPLATE,
          gap: 12,
          paddingTop: 10,
          borderTop: "1px solid var(--s-border-base)",
        }}
      >
        <span style={{ gridColumn: "span 2", fontSize: 13, lineHeight: "20px", fontWeight: 600 }}>Complete Breakdown</span>
        <span style={{ fontSize: 13, lineHeight: "20px", fontWeight: 600, textAlign: "right", fontVariantNumeric: "tabular-nums" }}>
          {totalFound}
        </span>
        <span style={{ fontSize: 13, lineHeight: "20px", fontWeight: 600, textAlign: "right", fontVariantNumeric: "tabular-nums" }}>
          {totalConfirmed}
        </span>
        <span style={{ fontSize: 13, lineHeight: "20px", fontWeight: 600, textAlign: "right", fontVariantNumeric: "tabular-nums" }}>
          {totalFound > 0 ? `${overallAccuracyPct}%` : "N/A"}
        </span>
      </div>
    </div>
  );
}
