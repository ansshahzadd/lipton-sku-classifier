import { useEffect, useState } from "react";
import { useNavigate } from "react-router-dom";
import { getDashboard } from "../../api";
import { useBatchQueue } from "../../context/BatchQueueContext";
import ProductBreakdown from "./ProductBreakdown";
import ReviewTable from "./ReviewTable";
import ProcessingSpeed from "./ProcessingSpeed";
import "./dashboard.css";

function KpiCard({ label, value, note, onClick }) {
  const [hover, setHover] = useState(false);
  return (
    <div
      className="card"
      onClick={onClick}
      onMouseEnter={() => setHover(true)}
      onMouseLeave={() => setHover(false)}
      style={{
        padding: 16,
        display: "flex",
        flexDirection: "column",
        gap: 4,
        cursor: "pointer",
        boxShadow: hover ? "var(--shadow-popover)" : "var(--shadow-card)",
        transition: "box-shadow 120ms ease",
      }}
    >
      <span
        style={{
          fontSize: 13,
          lineHeight: "20px",
          fontWeight: 600,
          whiteSpace: "nowrap",
          overflow: "hidden",
          textOverflow: "ellipsis",
        }}
      >
        {label}
      </span>
      <span style={{ fontSize: 24, lineHeight: "32px", letterSpacing: "-0.3px", fontWeight: 650, fontVariantNumeric: "tabular-nums" }}>
        {value}
      </span>
      <span style={{ fontSize: 12, lineHeight: "16px", fontWeight: 550, color: "var(--text-subdued)" }}>{note}</span>
    </div>
  );
}

export default function Dashboard() {
  const navigate = useNavigate();
  const { version } = useBatchQueue();
  const [data, setData] = useState(null);
  const [error, setError] = useState(null);

  useEffect(() => {
    // No reset to null here: a background refetch (triggered by `version`
    // once an upload finishes) should swap in fresh numbers once they
    // arrive, not blank the dashboard while it's fetching.
    let cancelled = false;
    getDashboard()
      .then((d) => {
        if (!cancelled) {
          setData(d);
          setError(null);
        }
      })
      .catch((e) => {
        if (!cancelled) setError(e.message);
      });
    return () => {
      cancelled = true;
    };
  }, [version]);

  if (error) {
    return (
      <div style={{ maxWidth: 960, margin: "0 auto", padding: "32px 24px" }}>
        <div className="card" style={{ padding: 16, color: "var(--text-critical, #c70a24)" }}>
          Couldn't load the dashboard: {error}
        </div>
      </div>
    );
  }

  if (!data) {
    return (
      <div style={{ maxWidth: 960, margin: "0 auto", padding: "32px 24px" }}>
        <span style={{ fontSize: 13, fontWeight: 550, color: "var(--text-subdued)" }}>Loading…</span>
      </div>
    );
  }

  const detected = data.skus.reduce((a, s) => a + s.found, 0);
  const verified = data.skus.reduce((a, s) => a + s.confirmed, 0);
  const verifiedPct = detected > 0 ? Math.round((verified / detected) * 100) : 0;

  const kpis = [
    {
      label: "Shelf images processed",
      value: data.approvedImages,
      note: "images analyzed",
      onClick: () => navigate("/uploads"),
    },
    {
      label: "Lipton products detected",
      value: detected,
      note: "instances found",
      onClick: () => navigate("/uploads"),
    },
    {
      label: "Lipton products verified",
      value: verified,
      note: `${verifiedPct}% of instances verified`,
      onClick: () => navigate("/uploads"),
    },
    {
      label: "Images rejected",
      value: data.rejectedImages,
      note: "needs to be recaptured",
      onClick: () => navigate("/rejected"),
    },
  ];

  return (
    <div style={{ maxWidth: 960, margin: "0 auto", padding: "32px 24px 64px", display: "flex", flexDirection: "column", gap: 16 }}>
      <div style={{ display: "flex", flexDirection: "column", gap: 2 }}>
        <h1 style={{ margin: 0, fontSize: 24, lineHeight: "32px", letterSpacing: "-0.3px", fontWeight: 650 }}>Dashboard</h1>
        <p style={{ margin: 0, fontSize: 13, lineHeight: "20px", color: "var(--text-subdued)" }}>
          Overview of Lipton products across all analyzed shelf images.
        </p>
      </div>

      <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(160px, 1fr))", gap: 12 }}>
        {kpis.map((kpi) => (
          <KpiCard key={kpi.label} {...kpi} />
        ))}
      </div>

      <ProductBreakdown skus={data.skus} />

      <div style={{ display: "flex", flexWrap: "wrap", gap: 16 }}>
        <ReviewTable cases={data.reviewCases} />
        <ProcessingSpeed
          avgSecondsPerImage={data.avgSecondsPerImage}
          maxSecondsPerImage={data.maxSecondsPerImage}
          totalSeconds={data.totalSeconds}
          timedImages={data.timedImages}
          detected={detected}
        />
      </div>
    </div>
  );
}
