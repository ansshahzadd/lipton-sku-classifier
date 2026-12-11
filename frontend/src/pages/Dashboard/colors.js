// Fixed, canonical class order -- colors are looked up by each class's
// position in THIS array, never by its position in whatever order the API
// happens to return `skus` in (or whatever order a table gets re-sorted
// into for the collapsed/expanded view). That's what keeps a class's color
// stable across the share bar, the table dots, and the review crop
// thumbnails, regardless of display sorting.
export const CLASS_ORDER = [
  "bbrl-100", "bbrl-400g", "lipton-after-meal", "lipton-anise", "lipton-camomile",
  "lipton-earl-grey-25", "lipton-earl-grey-50", "lipton-english-breakfast-25",
  "lipton-english-breakfast-50", "lipton-extra-strong", "lipton-green-tea-lemon-25",
  "lipton-green-tea-lemon-50", "lipton-green-tea-lemon-100", "lipton-green-tea-mint-25",
  "lipton-green-tea-mint-50", "lipton-green-tea-mint-100", "lipton-green-tea-pure-25",
  "lipton-green-tea-pure-50", "lipton-green-tea-pure-100", "lipton-hibiscus",
  "lipton-lemon-ginger", "lipton-matcha", "lipton-pepermint", "lipton-quiet-moments",
  "lipton-sweet-nights", "lipton-yellow-label-25", "lipton-yellow-label-100",
  "lipton-yellow-label-100g", "lipton-yellow-label-200", "lipton-yellow-label-200g",
  "lipton-yellow-label-400g", "lipton-yellow-label-800g",
];

const BASE_PALETTE = [
  "#007AFF", "#34C759", "#FF9500", "#AF52DE", "#FF2D55", "#5AC8FA",
  "#FFCC00", "#5856D6", "#00C7BE", "#FF3B30", "#30B0C7", "#A2845E",
];

export function colorForClass(name) {
  let i = CLASS_ORDER.indexOf(name);
  if (i === -1) i = CLASS_ORDER.length; // unknown class -- still stable, just past the fixed list
  if (i < BASE_PALETTE.length) return BASE_PALETTE[i];
  return `hsl(${(i * 137.508 + 160) % 360}, 90%, 56%)`;
}
