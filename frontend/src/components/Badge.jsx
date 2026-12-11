// Recreates the design kit's Badge.jsx tones (base/info/success/critical).
const TONES = {
  neutral: { bg: "var(--s-badge-base)", text: "var(--text-subdued)" },
  info: { bg: "var(--s-badge-info-subdued)", text: "var(--text-info)" },
  success: { bg: "var(--s-badge-success-subdued)", text: "var(--text-success)" },
  critical: { bg: "var(--s-badge-critical-subdued)", text: "var(--text-critical)" },
  // Literal colors (not design tokens, which don't have a warning tone) --
  // added for the Dashboard's accuracy badges only, no other page uses it.
  warning: { bg: "rgb(255,214,164)", text: "rgb(94,66,0)" },
};

export default function Badge({ tone = "neutral", content }) {
  const t = TONES[tone] || TONES.neutral;
  return (
    <span
      style={{
        width: "fit-content",
        borderRadius: "var(--radius-button)",
        background: t.bg,
        display: "inline-flex",
        padding: "2px 8px",
        fontFamily: "var(--font-sans)",
        fontSize: 12,
        lineHeight: "16px",
        fontWeight: 500,
        whiteSpace: "nowrap",
        color: t.text,
      }}
    >
      {content}
    </span>
  );
}
