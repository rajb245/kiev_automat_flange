"""Incrementally build up the flange SVG piece by piece.

Reads geometry from registered_vectorized_metrics.json and the
pre-computed warped/scan images. Generates:
  - build_flange.svg
  - build_flange_on_scan.png
  - build_flange_on_warped.png
  - build_flange_mask.png

Scores the current build against the scan reference mask.
"""

import json
import math
from pathlib import Path

import cv2
import numpy as np

from vectorize_flange_geometry import (
    clean_mask,
    keep_largest_component,
    render_evenodd,
    score_masks,
    threshold_foreground,
)

HERE = Path(__file__).parent
METRICS = json.loads((HERE / "images/registered/registered_vectorized_metrics.json").read_text())
PRIMS = METRICS["primitives"]
DPI = METRICS["dpi"]
MM_PER_PX = METRICS["mm_per_px"]
CROP_W = METRICS["scan_crop_size_px"]["width"]
CROP_H = METRICS["scan_crop_size_px"]["height"]

OUTER = PRIMS["outer_circle"]
INNER = PRIMS["inner_circle"]
# Common center for all concentric geometry
CX = INNER["cx"]
CY = INNER["cy"]
R_INNER = INNER["r"]  # nominal bore radius (green circle)

PREFIX = HERE / "images" / "build" / "build_flange"

# ---------------------------------------------------------------------------
# Lug wedges: annular sectors that SUBTRACT from the ring
# (bore extends beyond nominal circle in these angular ranges)
# ---------------------------------------------------------------------------
R_LUG = 258.0  # lug-tip circle radius (larger than R_INNER)

LUGS = [
    # Lug at ~7 o'clock (only one for now, will add more)
    {"id": "lug-0", "start_deg": 105.5, "end_deg": 141.0},
    {"id": "lug-1", "start_deg": 225.0, "end_deg": 259.5},
    {"id": "lug-2", "start_deg": 342.0, "end_deg": 23.0},
]

# ---------------------------------------------------------------------------
# Semicircular cutouts: centered on the inner bore circle, cutting outward
# All share the same radius. Angle = position on the bore.
# ---------------------------------------------------------------------------
R_CUTOUT = 17.0  # radius of each semicircular cutout (px)

CUTOUTS = [
    {"id": "cutout-0", "angle_deg": 333.5},  # ~2 o'clock
    {"id": "cutout-1", "angle_deg": 71.5},   # just right of 6 o'clock
    {"id": "cutout-2", "angle_deg": 59.5}
]

# ---------------------------------------------------------------------------
# Bolt-hole circle (BHC): drill centers lie on this circle
# ---------------------------------------------------------------------------
R_BHC = 280.0  # bolt-hole circle radius (tweak this)
R_DRILL = 10.0  # drill hole radius (smaller than cutouts)

# ---------------------------------------------------------------------------
# Slot reference circles: two concentric circles outside the bore define
# the inner/outer edges of the elongated slots. Each slot is the union of
# two wedge shapes between these radii.
# ---------------------------------------------------------------------------
R_SLOT_INNER = 256.0  # inner edge of slots (just outside green line)
R_SLOT_OUTER = 269.0  # outer edge of slots

SLOTS = [
    {   "id": "slot-0",  # ~12 o'clock
        "opening": {"start_deg": 279.0, "end_deg": 283.0},  # R_INNER → R_SLOT_INNER
        "body":    {"start_deg": 269.0, "end_deg": 281.5},  # R_SLOT_INNER → R_SLOT_OUTER
    },
    {   "id": "slot-1",  # ~4:30
        "opening": {"start_deg": 40.0, "end_deg": 44.0},
        "body":    {"start_deg": 31.0, "end_deg": 43.2},
    },
    {   "id": "slot-2",  # ~8:00
        "opening": {"start_deg": 159.0, "end_deg": 163.0},
        "body":    {"start_deg": 149, "end_deg": 162.0},
    },
]

DRILLS = [
    {"id": "drill-0", "angle_deg": 123.25},
    {"id": "drill-1", "angle_deg": 193.0},
    {"id": "drill-2", "angle_deg": 243.0},
    {"id": "drill-3", "angle_deg": 302.8},
    {"id": "drill-3", "angle_deg": 2.8},
    {"id": "drill-3", "angle_deg": 49.8},
]


def circle_svg_path(cx, cy, r):
    """Two-semicircle SVG path for a full circle."""
    return (f"M {cx - r:.3f} {cy:.3f} "
            f"A {r:.3f} {r:.3f} 0 1 0 {cx + r:.3f} {cy:.3f} "
            f"A {r:.3f} {r:.3f} 0 1 0 {cx - r:.3f} {cy:.3f} Z")


def annular_sector_svg_path(cx, cy, r_inner, r_outer, start_deg, end_deg):
    """SVG path for an annular sector (closed wedge between two concentric arcs)."""
    span = (end_deg - start_deg) % 360
    large_arc = 1 if span > 180 else 0
    a1 = math.radians(start_deg)
    a2 = math.radians(start_deg + span)
    # Outer arc: start → end (sweep=1, clockwise in SVG)
    ox1 = cx + r_outer * math.cos(a1)
    oy1 = cy + r_outer * math.sin(a1)
    ox2 = cx + r_outer * math.cos(a2)
    oy2 = cy + r_outer * math.sin(a2)
    # Inner arc: end → start (sweep=0, back)
    ix1 = cx + r_inner * math.cos(a2)
    iy1 = cy + r_inner * math.sin(a2)
    ix2 = cx + r_inner * math.cos(a1)
    iy2 = cy + r_inner * math.sin(a1)
    return (f"M {ox1:.3f} {oy1:.3f} "
            f"A {r_outer:.3f} {r_outer:.3f} 0 {large_arc} 1 {ox2:.3f} {oy2:.3f} "
            f"L {ix1:.3f} {iy1:.3f} "
            f"A {r_inner:.3f} {r_inner:.3f} 0 {large_arc} 0 {ix2:.3f} {iy2:.3f} Z")


def circle_polygon(cx, cy, r, n=360):
    """Circle as polygon for mask rasterization."""
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.column_stack([cx + r * np.cos(angles),
                            cy + r * np.sin(angles)]).astype(np.float32)


def annular_sector_polygon(cx, cy, r_inner, r_outer, start_deg, end_deg,
                           samples_per_degree=2):
    """Annular sector as polygon for mask rasterization."""
    span = (end_deg - start_deg) % 360
    n = max(int(span * samples_per_degree), 4)
    a1 = math.radians(start_deg)
    a_span = math.radians(span)
    # Outer arc forward
    outer_angles = np.linspace(a1, a1 + a_span, n)
    outer_pts = np.column_stack([cx + r_outer * np.cos(outer_angles),
                                 cy + r_outer * np.sin(outer_angles)])
    # Inner arc backward
    inner_angles = np.linspace(a1 + a_span, a1, n)
    inner_pts = np.column_stack([cx + r_inner * np.cos(inner_angles),
                                 cy + r_inner * np.sin(inner_angles)])
    return np.vstack([outer_pts, inner_pts]).astype(np.float32)


OVERLAY_SCALE = 3  # upscale factor for overlay images

def draw_overlay(image_bgr, lugs, cutouts, drills):
    """Draw geometry overlay on an upscaled image (nearest-neighbor base, thin lines)."""
    S = OVERLAY_SCALE
    h, w = image_bgr.shape[:2]
    vis = cv2.resize(image_bgr, (w * S, h * S), interpolation=cv2.INTER_NEAREST)

    def sc(x): return int(round(x * S))
    def spt(x, y): return (sc(x), sc(y))

    # Outer circle (red)
    cv2.circle(vis, spt(OUTER["cx"], OUTER["cy"]), sc(OUTER["r"]), (0, 0, 255), 1)
    # Nominal inner circle (green)
    cv2.circle(vis, spt(CX, CY), sc(R_INNER), (0, 255, 0), 1)
    # Slot reference circles (continuous white)
    for R_SL in [R_SLOT_INNER, R_SLOT_OUTER]:
        cv2.circle(vis, spt(CX, CY), sc(R_SL), (255, 255, 255), 1)
    # Lug wedges (orange)
    for lug in lugs:
        a1 = math.radians(lug["start_deg"])
        span = (lug["end_deg"] - lug["start_deg"]) % 360
        a_span = math.radians(span)
        for a in [a1, a1 + a_span]:
            p1 = spt(CX + R_INNER * math.cos(a), CY + R_INNER * math.sin(a))
            p2 = spt(CX + R_LUG * math.cos(a), CY + R_LUG * math.sin(a))
            cv2.line(vis, p1, p2, (0, 200, 255), 1)
        n_pts = max(int(span * 2), 10)
        arc_angles = np.linspace(a1, a1 + a_span, n_pts)
        arc_pts = np.column_stack([
            (CX + R_LUG * np.cos(arc_angles)) * S,
            (CY + R_LUG * np.sin(arc_angles)) * S,
        ]).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(vis, [arc_pts], False, (0, 200, 255), 1)
    # Cutouts (magenta circles on bore)
    for cut in cutouts:
        a = math.radians(cut["angle_deg"])
        cv2.circle(vis, spt(CX + R_INNER * math.cos(a), CY + R_INNER * math.sin(a)),
                   sc(R_CUTOUT), (255, 0, 200), 1)
    # Drill holes (white circles on BHC)
    for dr in drills:
        a = math.radians(dr["angle_deg"])
        cv2.circle(vis, spt(CX + R_BHC * math.cos(a), CY + R_BHC * math.sin(a)),
                   sc(R_DRILL), (255, 255, 255), 1)
    # Slots (cyan wedges for opening + body)
    for slot in SLOTS:
        for part, r_in, r_out in [("opening", R_INNER, R_SLOT_INNER),
                                   ("body", R_SLOT_INNER, R_SLOT_OUTER)]:
            seg = slot[part]
            a1 = math.radians(seg["start_deg"])
            span = (seg["end_deg"] - seg["start_deg"]) % 360
            a_span = math.radians(span)
            for a in [a1, a1 + a_span]:
                p1 = spt(CX + r_in * math.cos(a), CY + r_in * math.sin(a))
                p2 = spt(CX + r_out * math.cos(a), CY + r_out * math.sin(a))
                cv2.line(vis, p1, p2, (255, 255, 0), 1)
            n_pts = max(int(span * 2), 10)
            for r in [r_in, r_out]:
                arc_angles = np.linspace(a1, a1 + a_span, n_pts)
                arc_pts = np.column_stack([
                    (CX + r * np.cos(arc_angles)) * S,
                    (CY + r * np.sin(arc_angles)) * S,
                ]).astype(np.int32).reshape(-1, 1, 2)
                cv2.polylines(vis, [arc_pts], False, (255, 255, 0), 1)
    return vis


def get_scan_mask():
    """Build the scan reference mask (ground truth)."""
    scan_full = cv2.imread(str(HERE / "images" / "source" / "scan_reference.bmp"), cv2.IMREAD_GRAYSCALE)
    ox = METRICS["scan_crop_origin_px"]["x"]
    oy = METRICS["scan_crop_origin_px"]["y"]
    scan_crop = scan_full[oy:oy+CROP_H, ox:ox+CROP_W]
    scan_thresh = threshold_foreground(scan_crop)
    scan_largest, _ = keep_largest_component(scan_thresh)
    return clean_mask(scan_largest)


def build():
    w_mm = CROP_W * MM_PER_PX
    h_mm = CROP_H * MM_PER_PX

    # --- SVG ---
    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<svg xmlns="http://www.w3.org/2000/svg"',
        f'     width="{w_mm:.3f}mm"',
        f'     height="{h_mm:.3f}mm"',
        f'     viewBox="0 0 {CROP_W} {CROP_H}">',
    ]

    # Annulus: outer minus inner
    ring_path = (circle_svg_path(OUTER["cx"], OUTER["cy"], OUTER["r"]) + " " +
                 circle_svg_path(CX, CY, R_INNER))
    lines.append('  <!-- Flange ring: outer circle minus inner bore -->')
    lines.append(f'  <path id="flange-ring" d="{ring_path}" '
                 f'fill="black" fill-rule="evenodd" stroke="none"/>')

    # Lug wedges: subtract from ring (white = cut away)
    for lug in LUGS:
        seg = annular_sector_svg_path(CX, CY, R_INNER, R_LUG,
                                      lug["start_deg"], lug["end_deg"])
        span = (lug["end_deg"] - lug["start_deg"]) % 360
        lines.append(f'  <!-- {lug["id"]}: {lug["start_deg"]:.1f}-{lug["end_deg"]:.1f} deg '
                     f'(span {span:.1f}), subtract -->')
        lines.append(f'  <path id="{lug["id"]}" d="{seg}" '
                     f'fill="white" stroke="none"/>')

    # Semicircular cutouts: white circles centered on the bore boundary
    for cut in CUTOUTS:
        a = math.radians(cut["angle_deg"])
        ccx = CX + R_INNER * math.cos(a)
        ccy = CY + R_INNER * math.sin(a)
        lines.append(f'  <!-- {cut["id"]}: {cut["angle_deg"]:.1f} deg, r={R_CUTOUT:.1f} -->')
        lines.append(f'  <circle id="{cut["id"]}" cx="{ccx:.3f}" cy="{ccy:.3f}" '
                     f'r="{R_CUTOUT:.3f}" fill="white" stroke="none"/>')

    # Drill holes: white circles centered on the bolt-hole circle
    for dr in DRILLS:
        a = math.radians(dr["angle_deg"])
        dcx = CX + R_BHC * math.cos(a)
        dcy = CY + R_BHC * math.sin(a)
        lines.append(f'  <!-- {dr["id"]}: {dr["angle_deg"]:.1f} deg on BHC, r={R_DRILL:.1f} -->')
        lines.append(f'  <circle id="{dr["id"]}" cx="{dcx:.3f}" cy="{dcy:.3f}" '
                     f'r="{R_DRILL:.3f}" fill="white" stroke="none"/>')

    # Slots: each has an opening (R_INNER→R_SLOT_INNER) and body (R_SLOT_INNER→R_SLOT_OUTER)
    for slot in SLOTS:
        op = slot["opening"]
        seg_op = annular_sector_svg_path(CX, CY, R_INNER, R_SLOT_INNER,
                                         op["start_deg"], op["end_deg"])
        lines.append(f'  <!-- {slot["id"]}-opening: {op["start_deg"]:.1f}-{op["end_deg"]:.1f} deg -->')
        lines.append(f'  <path id="{slot["id"]}-opening" d="{seg_op}" '
                     f'fill="white" stroke="none"/>')
        bd = slot["body"]
        seg_bd = annular_sector_svg_path(CX, CY, R_SLOT_INNER, R_SLOT_OUTER,
                                         bd["start_deg"], bd["end_deg"])
        lines.append(f'  <!-- {slot["id"]}-body: {bd["start_deg"]:.1f}-{bd["end_deg"]:.1f} deg -->')
        lines.append(f'  <path id="{slot["id"]}-body" d="{seg_bd}" '
                     f'fill="white" stroke="none"/>')

    lines.append('</svg>')

    svg_path = PREFIX.with_suffix(".svg")
    svg_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"SVG: {svg_path}")

    # --- Rasterize mask ---
    subpaths = [
        ("primitive", circle_polygon(OUTER["cx"], OUTER["cy"], OUTER["r"])),
        ("primitive", circle_polygon(CX, CY, R_INNER)),
    ]
    candidate_mask = render_evenodd(subpaths, (CROP_H, CROP_W))

    # Paint lug sectors directly onto mask (black = cut away)
    for lug in LUGS:
        poly = annular_sector_polygon(CX, CY, R_INNER - 2, R_LUG + 2,
                                      lug["start_deg"], lug["end_deg"])
        pts = np.round(poly).astype(np.int32).reshape(-1, 1, 2)
        cv2.fillPoly(candidate_mask, [pts], 0)

    # Paint semicircular cutouts (black circles on bore boundary)
    for cut in CUTOUTS:
        a = math.radians(cut["angle_deg"])
        ccx = int(round(CX + R_INNER * math.cos(a)))
        ccy = int(round(CY + R_INNER * math.sin(a)))
        cv2.circle(candidate_mask, (ccx, ccy), int(round(R_CUTOUT)), 0, -1)

    # Paint drill holes (black circles on BHC)
    for dr in DRILLS:
        a = math.radians(dr["angle_deg"])
        dcx = int(round(CX + R_BHC * math.cos(a)))
        dcy = int(round(CY + R_BHC * math.sin(a)))
        cv2.circle(candidate_mask, (dcx, dcy), int(round(R_DRILL)), 0, -1)

    # Paint slots (opening + body as two wedges each)
    for slot in SLOTS:
        op = slot["opening"]
        poly_op = annular_sector_polygon(CX, CY, R_INNER - 2, R_SLOT_INNER + 2,
                                         op["start_deg"], op["end_deg"])
        pts = np.round(poly_op).astype(np.int32).reshape(-1, 1, 2)
        cv2.fillPoly(candidate_mask, [pts], 0)
        bd = slot["body"]
        poly_bd = annular_sector_polygon(CX, CY, R_SLOT_INNER - 2, R_SLOT_OUTER + 2,
                                         bd["start_deg"], bd["end_deg"])
        pts = np.round(poly_bd).astype(np.int32).reshape(-1, 1, 2)
        cv2.fillPoly(candidate_mask, [pts], 0)

    mask_path = PREFIX.with_name(PREFIX.name + "_mask.png")
    cv2.imwrite(str(mask_path), candidate_mask)
    print(f"Mask: {mask_path}")

    # --- Score against scan reference ---
    scan_mask = get_scan_mask()
    metrics = score_masks(scan_mask, candidate_mask, DPI)
    print(f"\n=== Metrics (vs scan reference) ===")
    print(f"  IoU:              {metrics['iou']:.4f}")
    print(f"  Boundary mean:    {metrics['boundary_mean_px']:.3f} px "
          f"({metrics['boundary_mean_mm']:.3f} mm)")
    print(f"  Boundary p95:     {metrics['boundary_p95_px']:.3f} px "
          f"({metrics['boundary_p95_mm']:.3f} mm)")
    print(f"  Boundary hausdorff: {metrics['boundary_hausdorff_px']:.3f} px "
          f"({metrics['boundary_hausdorff_mm']:.3f} mm)")
    print(f"\n  (Production target: IoU=0.9834, mean=0.378px, hausdorff=4.775px)")

    # --- Overlay images ---
    warped = cv2.imread(str(HERE / "images" / "registered" / "registered_vectorized_warped.png"))
    if warped is not None:
        vis = draw_overlay(warped, LUGS, CUTOUTS, DRILLS)
        cv2.imwrite(str(PREFIX.with_name(PREFIX.name + "_on_warped.png")), vis)

    scan_full = cv2.imread(str(HERE / "images" / "source" / "scan_reference.bmp"))
    if scan_full is not None:
        ox = METRICS["scan_crop_origin_px"]["x"]
        oy = METRICS["scan_crop_origin_px"]["y"]
        scan_crop = scan_full[oy:oy+CROP_H, ox:ox+CROP_W].copy()
        vis = draw_overlay(scan_crop, LUGS, CUTOUTS, DRILLS)
        cv2.imwrite(str(PREFIX.with_name(PREFIX.name + "_on_scan.png")), vis)

    print(f"Overlays saved.")


if __name__ == "__main__":
    build()
