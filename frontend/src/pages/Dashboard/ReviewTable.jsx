import { useLayoutEffect, useRef, useState } from "react";
import { useNavigate } from "react-router-dom";
import Badge from "../../components/Badge";
import { colorForClass } from "./colors";

const COL_TEMPLATE = "1fr 80px 100px";
const MAX_HEIGHT = 268;
const MIN_THUMB = 24;
const CROP_W = 28;
const CROP_H = 40;

// Crops the review case's bbox out of the full shelf photo via a scaled
// CSS background -- no server-side cropping endpoint needed. Returns null
// when any of the pieces needed to do that (added alongside bbox in
// storage.dashboard_data()) are missing, so callers can fall back to a
// flat color swatch instead of a broken image.
function cropBackgroundStyle(c) {
  if (!c.imageUrl || !c.imageWidth || !c.imageHeight || !c.bbox) return null;
  const [x1, y1, x2, y2] = c.bbox;
  const bboxW = Math.max(1, x2 - x1);
  const bboxH = Math.max(1, y2 - y1);
  const scaleX = CROP_W / bboxW;
  const scaleY = CROP_H / bboxH;
  return {
    backgroundImage: `url(${c.imageUrl})`,
    backgroundRepeat: "no-repeat",
    backgroundSize: `${c.imageWidth * scaleX}px ${c.imageHeight * scaleY}px`,
    backgroundPosition: `${-x1 * scaleX}px ${-y1 * scaleY}px`,
  };
}

export default function ReviewTable({ cases }) {
  const navigate = useNavigate();
  const [selectedId, setSelectedId] = useState(null);
  const [thumb, setThumb] = useState({ visible: false, top: 0, height: MIN_THUMB });
  const scrollRef = useRef(null);

  const sorted = [...cases].sort((a, b) => (a.status === b.status ? 0 : a.status === "Open" ? -1 : 1));

  function updateThumb() {
    const el = scrollRef.current;
    if (!el) return;
    const { scrollTop, scrollHeight, clientHeight } = el;
    if (scrollHeight <= clientHeight) {
      setThumb((t) => (t.visible ? { ...t, visible: false } : t));
      return;
    }
    const height = Math.max(MIN_THUMB, (clientHeight / scrollHeight) * clientHeight);
    const top = (scrollTop / (scrollHeight - clientHeight)) * (clientHeight - height);
    setThumb({ visible: true, top, height });
  }

  useLayoutEffect(() => {
    updateThumb();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [cases.length]);

  return (
    <div
      className="card"
      style={{ flex: "0 1 calc(50% - 8px)", minWidth: 320, padding: 16, display: "flex", flexDirection: "column", gap: 8 }}
    >
      <div style={{ display: "flex", alignItems: "flex-start", justifyContent: "space-between", gap: 12 }}>
        <div style={{ display: "flex", flexDirection: "column", gap: 2 }}>
          <span style={{ fontSize: 14, lineHeight: "20px", fontWeight: 600 }}>Products held for manual review</span>
          <span style={{ fontSize: 12, lineHeight: "16px", fontWeight: 550, color: "var(--text-subdued)" }}>
            SKU match not confirmed
          </span>
        </div>
        <Badge tone="info" content={`${cases.length} instances`} />
      </div>

      <div style={{ border: "1px solid var(--s-border-subdued)", borderRadius: 8, overflow: "hidden" }}>
        <div
          style={{
            display: "grid",
            gridTemplateColumns: COL_TEMPLATE,
            padding: "10px 12px",
            background: "rgb(247,247,247)",
            position: "sticky",
            top: 0,
          }}
        >
          <span style={{ fontSize: 11, lineHeight: "12px", fontWeight: 600, color: "var(--text-subdued)" }}>Shelf image</span>
          <span style={{ fontSize: 11, lineHeight: "12px", fontWeight: 600, color: "var(--text-subdued)", textAlign: "center" }}>Crop</span>
          <span style={{ fontSize: 11, lineHeight: "12px", fontWeight: 600, color: "var(--text-subdued)" }}>Status</span>
        </div>

        <div style={{ position: "relative" }}>
          <div
            ref={scrollRef}
            onScroll={updateThumb}
            className="dashboard-hide-scrollbar"
            style={{ maxHeight: MAX_HEIGHT, overflowY: "auto" }}
          >
            {sorted.length === 0 && (
              <div style={{ padding: "16px 12px", fontSize: 13, color: "var(--text-subdued)" }}>
                No products currently need review.
              </div>
            )}
            {sorted.map((c) => {
              const isSelected = selectedId === c.id;
              return (
                <div
                  key={c.id}
                  onClick={() => setSelectedId(c.id)}
                  style={{
                    display: "grid",
                    gridTemplateColumns: COL_TEMPLATE,
                    alignItems: "center",
                    padding: "10px 12px",
                    background: isSelected ? "rgba(0,91,211,0.06)" : "transparent",
                    cursor: "pointer",
                  }}
                  onMouseEnter={(e) => {
                    if (!isSelected) e.currentTarget.style.background = "var(--s-box-subdued)";
                  }}
                  onMouseLeave={(e) => {
                    if (!isSelected) e.currentTarget.style.background = "transparent";
                  }}
                >
                  <button
                    type="button"
                    className="link-button"
                    onClick={(e) => {
                      e.stopPropagation();
                      const base = c.imageStatus === "rejected" ? "rejected" : "uploads";
                      navigate(`/${base}/${c.imageId}?crop=${c.cropIndex}`);
                    }}
                    style={{
                      fontSize: 13,
                      lineHeight: "20px",
                      fontWeight: 600,
                      color: "var(--text-link)",
                      overflow: "hidden",
                      textOverflow: "ellipsis",
                      whiteSpace: "nowrap",
                    }}
                  >
                    {c.imageName.replace(/\.[^.]+$/, "")}
                  </button>
                  <div style={{ display: "flex", justifyContent: "center" }}>
                    <div
                      style={{
                        width: CROP_W,
                        height: CROP_H,
                        borderRadius: 3,
                        overflow: "hidden",
                        backgroundColor: colorForClass(c.suggestedSkuName),
                        ...cropBackgroundStyle(c),
                      }}
                    />
                  </div>
                  <div>
                    <Badge tone={c.status === "Open" ? "warning" : "success"} content={c.status} />
                  </div>
                </div>
              );
            })}
          </div>
          {thumb.visible && (
            <div
              style={{
                position: "absolute",
                top: thumb.top,
                right: 3,
                width: 6,
                borderRadius: 3,
                height: thumb.height,
                background: "rgba(0,0,0,0.22)",
                pointerEvents: "none",
              }}
            />
          )}
        </div>
      </div>
    </div>
  );
}
