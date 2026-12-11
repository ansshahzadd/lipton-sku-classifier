"""
Postgres persistence for processed shelf images (bytes + metadata), their
per-crop detections, and the classifier's reference embedding gallery
(pgvector), plus the deterministic per-class color used everywhere the
frontend draws a box or a legend swatch (so a class always renders the same
color across the Uploads/Rejected/Preview/Dashboard views without the
frontend needing its own copy of this logic).
"""

import colorsys
import hashlib
import os
import uuid
from datetime import datetime, timezone

import psycopg2
import psycopg2.extras
import psycopg2.pool
from pgvector.psycopg2 import register_vector

# image_url in every API response is built from this. It must be an
# ABSOLUTE url (not "/api/...") -- the frontend is served from a
# different origin (Vite on :5173) than this API (:8000), and a
# root-relative src in an <img> tag resolves against the PAGE's origin,
# not this server's, so it'd 404 against the frontend dev server instead
# of ever reaching this backend. Override with PUBLIC_BASE_URL if the API
# isn't reachable at localhost:8000 from the browser (e.g. deployed).
PUBLIC_BASE_URL = os.environ.get("PUBLIC_BASE_URL", "http://localhost:8000")

UNKNOWN_COLOR = "#eab308"
EXACT_SKU = "EXACT_SKU"
UNKNOWN = "UNKNOWN"
NEEDS_REVIEW = "NEEDS_REVIEW"

# Numeric SKU codes for the Dashboard's per-class table. There's no
# verified class->code mapping anywhere in this project (not in
# catalog_32class.txt, not in class_keywords.json) -- these are the
# engineering guide PDF's 32 codes (10012, 10014, ..., 10663) applied
# POSITIONALLY against catalog_32class.txt's own order (the order the SKU
# head's output indices actually correspond to), per explicit instruction.
# Unverified against any real inventory system; purely a display label.
_CATALOG_ORDER = (
    "bbrl-100", "bbrl-400g", "lipton-earl-grey-25", "lipton-earl-grey-50",
    "lipton-english-breakfast-25", "lipton-english-breakfast-50",
    "lipton-green-tea-lemon-100", "lipton-green-tea-lemon-25", "lipton-green-tea-lemon-50",
    "lipton-green-tea-mint-100", "lipton-green-tea-mint-25", "lipton-green-tea-mint-50",
    "lipton-green-tea-pure-100", "lipton-green-tea-pure-25", "lipton-green-tea-pure-50",
    "lipton-anise", "lipton-camomile", "lipton-hibiscus", "lipton-lemon-ginger",
    "lipton-pepermint", "lipton-after-meal", "lipton-extra-strong", "lipton-matcha",
    "lipton-quiet-moments", "lipton-sweet-nights", "lipton-yellow-label-100",
    "lipton-yellow-label-100g", "lipton-yellow-label-200", "lipton-yellow-label-200g",
    "lipton-yellow-label-25", "lipton-yellow-label-400g", "lipton-yellow-label-800g",
)
_GUIDE_CODES = (
    "10012", "10014", "10015", "10016", "10017", "10018", "10019", "10020",
    "10021", "10023", "10024", "10025", "10026", "10027", "10028", "10029",
    "10030", "10031", "10032", "10033", "10034", "10035", "10036", "10037",
    "10038", "10040", "10041", "10659", "10660", "10661", "10662", "10663",
)
SKU_CODES = dict(zip(_CATALOG_ORDER, _GUIDE_CODES))

# Dashboard display order (alphabetical-ish, matches how the class list was
# given) -- independent of _CATALOG_ORDER above, which only exists for the
# code mapping. Color stability only needs to come from the frontend's own
# fixed index over this same order, not from this array's position.
CLASS_ORDER = (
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
)

_POOL = psycopg2.pool.ThreadedConnectionPool(
    1,
    10,
    host=os.environ.get("POSTGRES_HOST", "localhost"),
    port=os.environ.get("POSTGRES_PORT", "5433"),
    dbname=os.environ.get("POSTGRES_DB", "lipton-sku-classifier"),
    user=os.environ.get("POSTGRES_USER", "ans.shahzad@vaival.tech"),
    password=os.environ.get("POSTGRES_PASSWORD", ""),
    cursor_factory=psycopg2.extras.RealDictCursor,
)


def _connect():
    conn = _POOL.getconn()
    register_vector(conn)
    return conn


def _release(conn):
    _POOL.putconn(conn)


def init_db():
    conn = _connect()
    cur = conn.cursor()
    cur.execute(
        """
        CREATE EXTENSION IF NOT EXISTS vector;

        CREATE TABLE IF NOT EXISTS images (
            id TEXT PRIMARY KEY,
            filename TEXT NOT NULL,
            status TEXT NOT NULL,
            image_width INTEGER NOT NULL,
            image_height INTEGER NOT NULL,
            verified_count INTEGER NOT NULL,
            unknown_count INTEGER NOT NULL,
            created_at TIMESTAMPTZ NOT NULL
        );
        CREATE INDEX IF NOT EXISTS images_status_idx ON images(status);
        CREATE INDEX IF NOT EXISTS images_created_at_idx ON images(created_at DESC);
        ALTER TABLE images ADD COLUMN IF NOT EXISTS timings JSONB;

        CREATE TABLE IF NOT EXISTS image_files (
            image_id TEXT PRIMARY KEY REFERENCES images(id) ON DELETE CASCADE,
            content_type TEXT NOT NULL,
            data BYTEA NOT NULL
        );

        CREATE TABLE IF NOT EXISTS detections (
            id SERIAL PRIMARY KEY,
            image_id TEXT NOT NULL REFERENCES images(id) ON DELETE CASCADE,
            class_name TEXT,
            decision TEXT NOT NULL,
            score REAL NOT NULL,
            x1 INTEGER NOT NULL,
            y1 INTEGER NOT NULL,
            x2 INTEGER NOT NULL,
            y2 INTEGER NOT NULL
        );
        CREATE INDEX IF NOT EXISTS detections_image_id_idx ON detections(image_id);
        ALTER TABLE detections ADD COLUMN IF NOT EXISTS diagnostics JSONB;

        CREATE TABLE IF NOT EXISTS reference_embeddings (
            id SERIAL PRIMARY KEY,
            class_name TEXT NOT NULL,
            embedding VECTOR(768) NOT NULL
        );
        """
    )
    conn.commit()
    _release(conn)


def class_color(class_name):
    """Deterministic, stable-across-restarts color for a SKU class name.
    Same class name always hashes to the same color, so it stays consistent
    between the list, preview, and dashboard views without a hardcoded
    palette (the real catalog has 32 classes, not the 5 the mock data
    shipped with)."""
    if not class_name:
        return UNKNOWN_COLOR
    digest = hashlib.md5(class_name.encode("utf-8")).hexdigest()
    hue = (int(digest[:8], 16) % 360) / 360.0
    r, g, b = colorsys.hls_to_rgb(hue, 0.40, 0.55)
    return "#{:02x}{:02x}{:02x}".format(int(r * 255), int(g * 255), int(b * 255))


def new_image_id():
    return "img_" + uuid.uuid4().hex[:12]


def save_image_result(image_id, filename, image_bytes, content_type, image_width, image_height, detections):
    """Persists one processed shelf image (bytes + metadata) and its detections.

    Status rule (matches the Uploads/Rejected copy already in the
    frontend): approved when verified (EXACT_SKU) crops are at least as
    numerous as true UNKNOWN crops -- a straight ratio between "confidently
    classified" and "confirmed Lipton product, but no confident SKU match".
    REJECT crops are excluded entirely: REJECT now covers both a degraded
    crop and a confirmed non-target product (see pipeline.classify_crop),
    and neither of those should count against the image -- a shelf full of
    ordinary competitor products shouldn't tip an otherwise-clean image
    into "rejected" just because other brands were on the shelf.
    NEEDS_REVIEW crops are excluded too -- a pending human decision,
    counted only once review_detection() resolves it one way or the other.
    """
    verified_count = sum(1 for d in detections if d["decision"] == EXACT_SKU)
    unknown_count = sum(1 for d in detections if d["decision"] == UNKNOWN)
    status = "approved" if verified_count >= unknown_count else "rejected"
    created_at = datetime.now(timezone.utc)

    conn = _connect()
    cur = conn.cursor()
    cur.execute(
        """INSERT INTO images
           (id, filename, status, image_width, image_height,
            verified_count, unknown_count, created_at)
           VALUES (%s, %s, %s, %s, %s, %s, %s, %s)""",
        (image_id, filename, status, image_width, image_height,
         verified_count, unknown_count, created_at),
    )
    cur.execute(
        """INSERT INTO image_files (image_id, content_type, data)
           VALUES (%s, %s, %s)""",
        (image_id, content_type, psycopg2.Binary(image_bytes)),
    )
    psycopg2.extras.execute_values(
        cur,
        """INSERT INTO detections
           (image_id, class_name, decision, score, x1, y1, x2, y2, diagnostics)
           VALUES %s""",
        [
            (image_id, d["matched_class"], d["decision"], d["score"], *d["bbox"],
             psycopg2.extras.Json(d.get("steps", [])))
            for d in detections
        ],
    )
    conn.commit()
    _release(conn)
    return get_image(image_id)


def save_image_timings(image_id, timings):
    """Persists the whole-image per-stage duration summary (seconds per
    guide stage + total) built in main.py once the request is fully done --
    a separate UPDATE, not part of save_image_result, because the total
    (and the DB-save duration itself) aren't known until after that insert
    already ran. Powers the Preview page's idle-state timing panel, so a
    reopened image shows real processing time, not just right after upload."""
    conn = _connect()
    cur = conn.cursor()
    cur.execute(
        "UPDATE images SET timings = %s WHERE id = %s",
        (psycopg2.extras.Json(timings), image_id),
    )
    conn.commit()
    _release(conn)


def review_detection(detection_id, action):
    """Resolves a NEEDS_REVIEW detection (SKU head said one class, OCR's
    keyword evidence pointed at a different one -- see
    pipeline.classify_crop) by a human's tick/cross choice:

      "accept_sku_head" -> trust the SKU head's original prediction,
                           becomes EXACT_SKU with that class.
      "mark_unknown"    -> neither side is trusted enough, becomes UNKNOWN.

    There's deliberately no third action to accept OCR's suggested class
    instead -- see pipeline.py's NEEDS_REVIEW comment for why.

    Recomputes and persists the parent image's verified/unknown counts and
    approved/rejected status afterward, same formula as save_image_result,
    so the Preview page's tallies and folder placement update immediately
    on the same call rather than needing a separate recompute step.
    """
    if action not in ("accept_sku_head", "mark_unknown"):
        raise ValueError(f"Unknown review action: {action!r}")

    conn = _connect()
    cur = conn.cursor()
    cur.execute(
        "SELECT image_id, decision, diagnostics FROM detections WHERE id = %s",
        (detection_id,),
    )
    row = cur.fetchone()
    if row is None:
        _release(conn)
        return None
    if row["decision"] != NEEDS_REVIEW:
        _release(conn)
        raise ValueError(
            f"Detection {detection_id} is {row['decision']!r}, not NEEDS_REVIEW -- nothing to review."
        )

    if action == "accept_sku_head":
        sku_step = next((s for s in (row["diagnostics"] or []) if s.get("stage") == "sku_head"), None)
        top_class = sku_step["top_class"] if sku_step else None
        if top_class is None:
            _release(conn)
            raise ValueError(f"Detection {detection_id} has no recorded SKU head class to accept.")
        cur.execute(
            "UPDATE detections SET decision = %s, class_name = %s WHERE id = %s",
            (EXACT_SKU, top_class, detection_id),
        )
    else:
        cur.execute(
            "UPDATE detections SET decision = %s, class_name = NULL WHERE id = %s",
            (UNKNOWN, detection_id),
        )

    image_id = row["image_id"]
    cur.execute("SELECT decision FROM detections WHERE image_id = %s", (image_id,))
    decisions = [d["decision"] for d in cur.fetchall()]
    verified_count = sum(1 for d in decisions if d == EXACT_SKU)
    unknown_count = sum(1 for d in decisions if d == UNKNOWN)
    status = "approved" if verified_count >= unknown_count else "rejected"
    cur.execute(
        "UPDATE images SET verified_count = %s, unknown_count = %s, status = %s WHERE id = %s",
        (verified_count, unknown_count, status, image_id),
    )
    conn.commit()
    _release(conn)
    return get_image(image_id)


def _row_to_summary(row):
    return {
        "id": row["id"],
        "name": row["filename"],
        "status": row["status"],
        "captured": row["created_at"].strftime("Uploaded %Y-%m-%d %H:%M"),
        "image_url": f"{PUBLIC_BASE_URL}/api/images/{row['id']}/file",
        "image_width": row["image_width"],
        "image_height": row["image_height"],
        "verified_count": row["verified_count"],
        "unknown_count": row["unknown_count"],
        "created_at": row["created_at"].isoformat(),
        "timings": row["timings"],
    }


def _detections_for(conn, image_id):
    cur = conn.cursor()
    cur.execute(
        "SELECT id, class_name, decision, score, x1, y1, x2, y2, diagnostics FROM detections WHERE image_id = %s ORDER BY id",
        (image_id,),
    )
    rows = cur.fetchall()
    return [
        {
            "id": r["id"],
            "class_name": r["class_name"],
            "decision": r["decision"],
            "score": r["score"],
            "bbox": [r["x1"], r["y1"], r["x2"], r["y2"]],
            "color": class_color(r["class_name"]),
            "steps": r["diagnostics"] or [],
        }
        for r in rows
    ]


def list_images(status=None):
    conn = _connect()
    cur = conn.cursor()
    if status:
        cur.execute(
            "SELECT * FROM images WHERE status = %s ORDER BY created_at DESC", (status,)
        )
    else:
        cur.execute("SELECT * FROM images ORDER BY created_at DESC")
    rows = cur.fetchall()

    out = []
    for row in rows:
        summary = _row_to_summary(row)
        summary["detections"] = _detections_for(conn, row["id"])
        out.append(summary)
    _release(conn)
    return out


def get_image(image_id):
    conn = _connect()
    cur = conn.cursor()
    cur.execute("SELECT * FROM images WHERE id = %s", (image_id,))
    row = cur.fetchone()
    if row is None:
        _release(conn)
        return None
    summary = _row_to_summary(row)
    summary["detections"] = _detections_for(conn, image_id)
    _release(conn)
    return summary


def get_image_file(image_id):
    conn = _connect()
    cur = conn.cursor()
    cur.execute("SELECT content_type, data FROM image_files WHERE image_id = %s", (image_id,))
    row = cur.fetchone()
    _release(conn)
    if row is None:
        return None
    return {"content_type": row["content_type"], "data": bytes(row["data"])}


def dashboard_data():
    """Per-SKU and processing-speed aggregation for the Dashboard page.

    found[class]     -- the SKU head's top_class guess was this class,
                         across every decision it can lead to (EXACT_SKU,
                         UNKNOWN, NEEDS_REVIEW) -- a classification attempt,
                         independent of whether OCR later confirmed it.
    confirmed[class]  -- OCR actually confirmed this as the final class
                         (decision == EXACT_SKU, using the final class_name,
                         which can differ from top_class if OCR resolved a
                         same-family size-variant sibling).
    Both are scoped to approved images only, matching "Shelf images
    processed" meaning "count of approved images" in the KPI row -- a
    rejected image's contents aren't part of the counted pipeline.

    reviewCases -- derived from the stored diagnostics, not a separate
    table: any detection whose OCR step ever set a review_suggestion was,
    at some point, a NEEDS_REVIEW case. Still NEEDS_REVIEW now -> "Open";
    anything else -> "Resolved" (review_detection() overwrites decision/
    class_name but never touches the stored diagnostics, so this stays
    derivable forever). Scans every image regardless of status -- a review
    case is actionable regardless of which folder the image landed in.
    """
    conn = _connect()
    cur = conn.cursor()
    cur.execute("SELECT id, filename, status, timings, image_width, image_height FROM images")
    images = cur.fetchall()
    image_by_id = {r["id"]: r for r in images}
    approved_images = sum(1 for r in images if r["status"] == "approved")
    rejected_images = sum(1 for r in images if r["status"] == "rejected")

    cur.execute(
        "SELECT id, image_id, class_name, decision, diagnostics, x1, y1, x2, y2 "
        "FROM detections ORDER BY image_id, id"
    )
    all_detections = cur.fetchall()
    _release(conn)

    found = {cls: 0 for cls in CLASS_ORDER}
    confirmed = {cls: 0 for cls in CLASS_ORDER}
    review_cases = []
    crop_index = {}

    for d in all_detections:
        image_id = d["image_id"]
        crop_index[image_id] = crop_index.get(image_id, -1) + 1
        idx = crop_index[image_id]

        img_row = image_by_id.get(image_id)
        is_approved = img_row is not None and img_row["status"] == "approved"

        diagnostics = d["diagnostics"] or []
        sku_step = next((s for s in diagnostics if s.get("stage") == "sku_head"), None)
        top_class = sku_step["top_class"] if sku_step else None
        # Rows saved before this session's diagnostic capture existed have
        # no sku_head step at all (top_class is None) even though they're
        # confirmed EXACT_SKU -- without this fallback they'd count toward
        # confirmed but never found, undercounting found and making
        # confirmed/found exceed 100%. The final class_name is the best
        # available stand-in for an EXACT_SKU row missing that diagnostic.
        if top_class is None and d["decision"] == EXACT_SKU:
            top_class = d["class_name"]

        if is_approved and top_class in found:
            found[top_class] += 1
        if is_approved and d["decision"] == EXACT_SKU and d["class_name"] in confirmed:
            confirmed[d["class_name"]] += 1

        ocr_step = next((s for s in diagnostics if s.get("stage") == "ocr"), None)
        review_suggestion = ocr_step.get("review_suggestion") if ocr_step else None
        if review_suggestion:
            review_cases.append({
                "id": str(d["id"]),
                "imageId": image_id,
                "imageName": img_row["filename"] if img_row else image_id,
                "imageStatus": img_row["status"] if img_row else "approved",
                "cropIndex": idx,
                # Lets the review table render the actual cropped product
                # region (CSS background-crop against the full photo)
                # instead of a flat color swatch -- bbox + the full image's
                # dimensions are both needed to compute the crop/scale.
                "bbox": [d["x1"], d["y1"], d["x2"], d["y2"]],
                "imageUrl": f"{PUBLIC_BASE_URL}/api/images/{image_id}/file",
                "imageWidth": img_row["image_width"] if img_row else None,
                "imageHeight": img_row["image_height"] if img_row else None,
                "suggestedSkuCode": SKU_CODES.get(review_suggestion, review_suggestion),
                # Extends the minimum shape: SkuStat already pairs code with
                # name, so a review case doing the same keeps the review
                # table's crop-thumbnail color lookup from needing a
                # fragile code->name reverse lookup of its own.
                "suggestedSkuName": review_suggestion,
                "status": "Open" if d["decision"] == NEEDS_REVIEW else "Resolved",
            })

    # Safety floor: confirmed can still legitimately exceed a class's own
    # found count from a cross-class OCR correction (the BBRL override, by
    # design, can confirm BBRL from a crop whose SKU head top_class was a
    # totally different class -- that correction is intentional, not a
    # bug). Every confirmed instance was "found" in some sense even when
    # our bookkeeping attributed the find elsewhere, so accuracy is never
    # allowed to display above 100%.
    for cls in CLASS_ORDER:
        if confirmed[cls] > found[cls]:
            found[cls] = confirmed[cls]

    skus = [
        {"code": SKU_CODES.get(cls, cls), "name": cls, "found": found[cls], "confirmed": confirmed[cls]}
        for cls in CLASS_ORDER
    ]

    timed = [r["timings"]["total"] for r in images if r.get("timings") and "total" in r["timings"]]
    total_seconds = sum(timed)
    avg_seconds_per_image = (total_seconds / len(timed)) if timed else 0.0
    max_seconds_per_image = max(timed) if timed else 0.0

    return {
        "approvedImages": approved_images,
        "rejectedImages": rejected_images,
        "skus": skus,
        "reviewCases": review_cases,
        "avgSecondsPerImage": avg_seconds_per_image,
        "maxSecondsPerImage": max_seconds_per_image,
        # Extends the minimum shape: the processing-speed tiles need the
        # raw total (and how many images contributed to it) to compute
        # "time per product" and "total processing time" correctly --
        # back-deriving total = avg * approvedImages would be wrong
        # whenever an approved image predates the timings feature (null
        # timings) and so never contributed to the average at all.
        "totalSeconds": total_seconds,
        "timedImages": len(timed),
    }


def get_all_reference_embeddings():
    """Every individual reference row (not aggregated per class) -- used
    once at startup by pipeline.load_reference_gallery to build a resident
    in-process matrix, instead of every crop that reaches the cosine
    fallback (SKU head absent) paying a Postgres round trip. Returns
    [(class_name, embedding_ndarray), ...]; register_vector already
    decodes the VECTOR column into a numpy array on fetch."""
    conn = _connect()
    cur = conn.cursor()
    cur.execute("SELECT class_name, embedding FROM reference_embeddings")
    rows = cur.fetchall()
    _release(conn)
    # register_vector decodes the column into a pgvector Vector wrapper
    # here, not a plain ndarray -- .to_numpy() unwraps it.
    return [(r["class_name"], r["embedding"].to_numpy()) for r in rows]


def bulk_insert_reference_embeddings(rows):
    """rows: iterable of (class_name, embedding_list). Used by the
    one-time backend/scripts/migrate_embeddings.py import; truncates first
    so it's safe to re-run."""
    conn = _connect()
    cur = conn.cursor()
    cur.execute("TRUNCATE reference_embeddings")
    psycopg2.extras.execute_values(
        cur,
        "INSERT INTO reference_embeddings (class_name, embedding) VALUES %s",
        list(rows),
    )
    conn.commit()
    _release(conn)
