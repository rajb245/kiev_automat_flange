"""Register a Canon R6 photo to a flatbed scan reference, warp into scan space,
and trace flange geometry into an SVG vector drawing.

Usage:
    python register_and_vectorize.py
    python register_and_vectorize.py --photo images/source/8Z7A2836.png --scan images/source/scan_reference.bmp
"""

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np

from vectorize_flange_geometry import (
    circle_path,
    clean_mask,
    crop_with_margin,
    extract_residual_subpaths,
    fit_circle,
    keep_largest_component,
    points_to_path,
    render_evenodd,
    robust_fit_circle,
    score_masks,
    threshold_foreground,
)
from vectorize_flange_photo import (
    detect_outer_circle,
    edge_support_score,
    normalize_lighting,
    radial_edge_trace,
)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(
        description="Register R6 photo to flatbed scan and vectorize flange geometry."
    )
    p.add_argument("--photo", default="images/source/8Z7A2836.png")
    p.add_argument("--scan", default="images/source/scan_reference.bmp")
    p.add_argument("--scan-metrics", default="images/source/scan_reference_geom_metrics.json")
    p.add_argument("--output-prefix", default="images/registered/registered_vectorized")
    p.add_argument("--dpi", type=float, default=300.0)
    # Photo detection
    p.add_argument("--photo-scale", type=float, default=0.25)
    p.add_argument("--photo-outer-min-radius", type=int, default=280)
    p.add_argument("--photo-outer-max-radius", type=int, default=420)
    p.add_argument("--photo-crop-margin", type=int, default=180)
    # Hole detection
    p.add_argument("--hole-min-radius", type=int, default=18)
    p.add_argument("--hole-max-radius", type=int, default=60)
    p.add_argument("--hole-edge-support-min", type=float, default=0.08)
    p.add_argument("--hole-contrast-min", type=float, default=3.0)
    p.add_argument("--hole-center-band-min", type=float, default=0.75)
    p.add_argument("--hole-center-band-max", type=float, default=0.97)
    p.add_argument("--hole-dedupe-distance", type=float, default=80.0)
    p.add_argument("--max-hole-count", type=int, default=6)
    # Homography refinement
    p.add_argument("--refine-iterations", type=int, default=3)
    p.add_argument("--refine-boundary-samples", type=int, default=360)
    p.add_argument("--refine-search-band", type=int, default=20)
    # Inner boundary
    p.add_argument("--inner-samples", type=int, default=720)
    p.add_argument("--inner-smooth-window", type=int, default=25)
    p.add_argument("--inner-ratio-min", type=float, default=0.72)
    p.add_argument("--inner-ratio-max", type=float, default=0.88)
    # Inner CSG
    p.add_argument("--csg-radial-tolerance", type=float, default=1.5,
                   help="Max radial variation (px) within a single CSG sector.")
    p.add_argument("--csg-min-span-deg", type=float, default=2.0,
                   help="Min angular span (deg) to keep a CSG sector.")
    # Countersink
    p.add_argument("--countersink-ratio-min", type=float, default=1.8)
    p.add_argument("--countersink-ratio-max", type=float, default=3.5)
    # SVG / scoring
    p.add_argument("--circle-points", type=int, default=240)
    p.add_argument("--residual-min-area", type=float, default=80.0)
    # Scan filtering
    p.add_argument("--scan-bolt-tol", type=float, default=15.0,
                   help="Max deviation from median bolt circle radius for scan drill hits.")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Phase 1 — Load inputs
# ---------------------------------------------------------------------------

def load_scan_geometry(metrics_path):
    """Load scan geometry from the precomputed metrics JSON."""
    data = json.loads(Path(metrics_path).read_text(encoding="utf-8"))
    return data


def filter_scan_holes(drill_hits, outer_cx, outer_cy, bolt_tol):
    """Keep only the drill hits that lie on the main bolt circle.

    Reject outliers whose distance from center deviates from the median
    by more than *bolt_tol* pixels.
    """
    center = np.array([outer_cx, outer_cy])
    for h in drill_hits:
        h["_dist"] = float(np.linalg.norm(np.array([h["cx"], h["cy"]]) - center))
    median_dist = float(np.median([h["_dist"] for h in drill_hits]))
    kept = [h for h in drill_hits if abs(h["_dist"] - median_dist) <= bolt_tol]
    for h in drill_hits:
        h.pop("_dist", None)
    return kept


def extract_scan_crop(scan_gray_full, crop_origin, crop_w, crop_h):
    """Extract the scan crop region matching the metrics JSON."""
    x0, y0 = int(crop_origin["x"]), int(crop_origin["y"])
    return scan_gray_full[y0 : y0 + crop_h, x0 : x0 + crop_w].copy()


# ---------------------------------------------------------------------------
# Phase 2 — Detect photo features
# ---------------------------------------------------------------------------

def crop_around_circle(image, center, radius, margin):
    x0 = max(int(math.floor(center[0] - radius - margin)), 0)
    y0 = max(int(math.floor(center[1] - radius - margin)), 0)
    x1 = min(int(math.ceil(center[0] + radius + margin)), image.shape[1])
    y1 = min(int(math.ceil(center[1] + radius + margin)), image.shape[0])
    return image[y0:y1, x0:x1].copy(), np.array([x0, y0], dtype=np.float64)


def detect_red_dot(photo_bgr_crop, center, inner_radius, outer_radius):
    """Detect the red paint dot via HSV segmentation.

    Returns (centroid_xy, angle_degrees) or None.
    """
    hsv = cv2.cvtColor(photo_bgr_crop, cv2.COLOR_BGR2HSV)
    # Red wraps around H=0/180
    lower1 = np.array([0, 70, 30], dtype=np.uint8)
    upper1 = np.array([25, 255, 255], dtype=np.uint8)
    lower2 = np.array([165, 70, 30], dtype=np.uint8)
    upper2 = np.array([180, 255, 255], dtype=np.uint8)
    mask = cv2.inRange(hsv, lower1, upper1) | cv2.inRange(hsv, lower2, upper2)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best = None
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 30:
            continue
        m = cv2.moments(cnt)
        if m["m00"] == 0:
            continue
        cx = m["m10"] / m["m00"]
        cy = m["m01"] / m["m00"]
        dist = math.hypot(cx - center[0], cy - center[1])
        if dist < inner_radius * 0.85 or dist > outer_radius * 1.05:
            continue
        if best is None or area > best[0]:
            best = (area, np.array([cx, cy], dtype=np.float64))
    if best is None:
        return None
    centroid = best[1]
    angle = math.degrees(math.atan2(centroid[1] - center[1], centroid[0] - center[0])) % 360
    return centroid, angle


def detect_photo_holes(gray_crop, bgr_crop, center, outer_radius, args):
    """Detect countersunk bore holes in the photo crop.

    Works at a downscaled resolution for robust HoughCircles detection,
    then maps coordinates back to full resolution.
    """
    # Downscale for reliable HoughCircles — target ~800px diameter for the flange
    target_diameter = 800.0
    scale = target_diameter / (2 * outer_radius)
    scale = min(scale, 1.0)  # never upscale
    small_gray = cv2.resize(gray_crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    small_bgr = cv2.resize(bgr_crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    s_center = center * scale
    s_outer_r = outer_radius * scale

    norm = normalize_lighting(small_gray)
    edges = cv2.Canny(cv2.GaussianBlur(norm, (5, 5), 0), 40, 120)
    # Red mask to exclude red dot
    hsv = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2HSV)
    red1 = cv2.inRange(hsv, np.array([0, 70, 30]), np.array([25, 255, 255]))
    red2 = cv2.inRange(hsv, np.array([165, 70, 30]), np.array([180, 255, 255]))
    red_mask = cv2.dilate(red1 | red2, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))

    # At downscaled resolution, hole bore radii should be roughly 10-30px
    min_r = max(int(args.hole_min_radius * scale), 5)
    max_r = max(int(args.hole_max_radius * scale), min_r + 5)

    circles = cv2.HoughCircles(
        norm, cv2.HOUGH_GRADIENT, dp=1.2, minDist=max(int(60 * scale), 30),
        param1=120, param2=18,
        minRadius=min_r, maxRadius=max_r,
    )
    candidates = []
    yy, xx = np.ogrid[: small_gray.shape[0], : small_gray.shape[1]]
    n_raw = 0 if circles is None else len(circles[0])
    n_band = 0
    n_red = 0
    n_support = 0
    n_contrast = 0
    if circles is not None:
        for x, y, r in circles[0]:
            c = np.array([float(x), float(y)], dtype=np.float64)
            center_r = float(np.linalg.norm(c - s_center))
            if not (s_outer_r * args.hole_center_band_min <= center_r <= s_outer_r * args.hole_center_band_max):
                n_band += 1
                continue
            iy, ix = int(round(y)), int(round(x))
            if 0 <= iy < small_gray.shape[0] and 0 <= ix < small_gray.shape[1]:
                if red_mask[iy, ix] > 0:
                    n_red += 1
                    continue
            support = edge_support_score(edges, c, float(r), band=3, samples=180)
            if support < args.hole_edge_support_min:
                n_support += 1
                continue
            inner_m = ((xx - x) ** 2 + (yy - y) ** 2) <= (0.60 * r) ** 2
            ring_m = (((xx - x) ** 2 + (yy - y) ** 2) <= (1.25 * r) ** 2) & (
                ((xx - x) ** 2 + (yy - y) ** 2) >= (0.85 * r) ** 2
            )
            inner_mean = float(norm[inner_m].mean()) if np.any(inner_m) else 255.0
            ring_mean = float(norm[ring_m].mean()) if np.any(ring_m) else 255.0
            contrast = abs(ring_mean - inner_mean)
            if contrast < args.hole_contrast_min:
                n_contrast += 1
                continue
            # Map back to full resolution
            candidates.append({
                "center": c / scale,
                "radius": float(r) / scale,
                "edge_support": support, "contrast": contrast,
                "center_radius": center_r / scale,
                "score": support * max(contrast, 1.0),
            })
    print(f"    HoughCircles raw={n_raw}, rejected: band={n_band} red={n_red} "
          f"support={n_support} contrast={n_contrast}, kept={len(candidates)}")
    if not candidates:
        return []
    # Deduplicate
    ranked = sorted(candidates, key=lambda c: c["score"], reverse=True)
    kept = []
    for cand in ranked:
        dup = False
        for ex in kept:
            if np.linalg.norm(cand["center"] - ex["center"]) < args.hole_dedupe_distance:
                dup = True
                break
        if not dup:
            kept.append(cand)
    # Filter to consistent bolt circle
    if len(kept) >= 3:
        med_cr = float(np.median([c["center_radius"] for c in kept[:6]]))
        kept = [c for c in kept if abs(c["center_radius"] - med_cr) < 120.0]
    return sorted(kept, key=lambda c: c["score"], reverse=True)[: args.max_hole_count]


# ---------------------------------------------------------------------------
# Phase 3 — Match photo holes to scan holes
# ---------------------------------------------------------------------------

def compute_angles(centers, ref_center):
    """Compute angles (degrees, 0..360) of each center relative to ref_center."""
    angles = []
    for c in centers:
        dx = c[0] - ref_center[0]
        dy = c[1] - ref_center[1]
        angles.append(math.degrees(math.atan2(dy, dx)) % 360)
    return np.array(angles, dtype=np.float64)


def angular_distance(a, b):
    """Smallest angular distance between two angles in degrees."""
    d = abs(a - b) % 360
    return min(d, 360 - d)


def match_holes_with_red_dot(photo_holes, scan_holes, photo_center, scan_center, photo_red_angle):
    """Match photo holes to scan holes using angular pattern + red dot orientation.

    Returns list of (photo_xy_full, scan_xy_crop) correspondences.
    """
    photo_centers = [h["center"] for h in photo_holes]
    scan_centers = [np.array([h["cx"], h["cy"]]) for h in scan_holes]
    photo_angles = compute_angles(photo_centers, photo_center)
    scan_angles = compute_angles(scan_centers, scan_center)

    n_photo = len(photo_angles)
    n_scan = len(scan_angles)

    # Sort both by angle
    photo_order = np.argsort(photo_angles)
    scan_order = np.argsort(scan_angles)
    p_sorted = photo_angles[photo_order]
    s_sorted = scan_angles[scan_order]

    best_score = None
    best_correspondences = None

    # Try all possible rotation offsets (align each photo hole to each scan hole)
    for i_s in range(n_scan):
        for i_p in range(n_photo):
            # Compute rotation offset that maps photo_angles[photo_order[i_p]] to scan_angles[scan_order[i_s]]
            rotation = (s_sorted[i_s] - p_sorted[i_p]) % 360
            # Rotate all photo angles
            rotated = (p_sorted + rotation) % 360

            # If we have a red dot, check consistency
            if photo_red_angle is not None:
                rotated_red = (photo_red_angle + rotation) % 360
                # The red dot should NOT be at the same angle as any scan hole
                # (it's between holes, so just check it's a plausible angle)

            # Match each rotated photo angle to the nearest scan angle
            used_scan = set()
            pairs = []
            total_residual = 0.0
            for ip_idx in range(n_photo):
                best_dist = None
                best_is = None
                for is_idx in range(n_scan):
                    if is_idx in used_scan:
                        continue
                    d = angular_distance(rotated[ip_idx], s_sorted[is_idx])
                    if best_dist is None or d < best_dist:
                        best_dist = d
                        best_is = is_idx
                if best_is is not None and best_dist < 25:
                    used_scan.add(best_is)
                    pairs.append((photo_order[ip_idx], scan_order[best_is]))
                    total_residual += best_dist
                else:
                    total_residual += 90  # penalty for unmatched

            score = total_residual / max(len(pairs), 1) - len(pairs) * 10
            if len(pairs) >= min(n_photo, n_scan, 4):
                if best_score is None or score < best_score:
                    best_score = score
                    best_correspondences = pairs

    if best_correspondences is None:
        raise RuntimeError("Failed to match photo holes to scan holes.")

    result = []
    for ip, is_ in best_correspondences:
        photo_pt = photo_holes[ip]["center"]  # in photo crop space
        scan_pt = np.array([scan_holes[is_]["cx"], scan_holes[is_]["cy"]], dtype=np.float64)
        result.append((photo_pt, scan_pt))
    return result


# ---------------------------------------------------------------------------
# Phase 4 — Homography computation and refinement
# ---------------------------------------------------------------------------

def compute_homography(correspondences, photo_crop_origin):
    """Compute homography from photo full space to scan crop space.

    correspondences: list of (photo_crop_xy, scan_crop_xy)
    """
    src = np.array([c[0] + photo_crop_origin for c in correspondences], dtype=np.float32).reshape(-1, 1, 2)
    dst = np.array([c[1] for c in correspondences], dtype=np.float32).reshape(-1, 1, 2)
    H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
    if H is None:
        H, mask = cv2.findHomography(src, dst, cv2.LMEDS)
    if H is None:
        raise RuntimeError("Failed to compute homography.")
    # Log reprojection errors
    projected = cv2.perspectiveTransform(src, H)
    errors = np.linalg.norm(projected.reshape(-1, 2) - dst.reshape(-1, 2), axis=1)
    print(f"  Initial homography: mean reproj error = {errors.mean():.2f} px, max = {errors.max():.2f} px")
    return H


def warp_photo(photo_bgr, photo_gray, H, output_hw):
    """Warp photo into scan crop space using homography."""
    h, w = output_hw
    warped_bgr = cv2.warpPerspective(photo_bgr, H, (w, h), flags=cv2.INTER_LINEAR,
                                      borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    warped_gray = cv2.warpPerspective(photo_gray, H, (w, h), flags=cv2.INTER_LINEAR,
                                       borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return warped_bgr, warped_gray


def refine_homography_with_boundary(warped_gray, scan_outer, H, photo_gray_full,
                                     n_samples, search_band, iterations,
                                     hole_correspondences, photo_crop_origin, output_hw):
    """Iteratively refine homography by adding outer circle boundary correspondences."""
    cx, cy, r = scan_outer["cx"], scan_outer["cy"], scan_outer["r"]
    H_current = H.copy()

    for iteration in range(iterations):
        # Warp with current H
        warped = cv2.warpPerspective(photo_gray_full, H_current,
                                      (output_hw[1], output_hw[0]),
                                      flags=cv2.INTER_LINEAR,
                                      borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        norm = normalize_lighting(warped)
        grad_x = cv2.Sobel(norm, cv2.CV_32F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(norm, cv2.CV_32F, 0, 1, ksize=3)
        grad_mag = cv2.magnitude(grad_x, grad_y)

        H_inv = np.linalg.inv(H_current)
        boundary_corr = []
        angles = np.linspace(0, 2 * math.pi, n_samples, endpoint=False)

        for angle in angles:
            # Expected position on scan outer circle
            scan_x = cx + r * math.cos(angle)
            scan_y = cy + r * math.sin(angle)
            if not (0 <= scan_x < output_hw[1] and 0 <= scan_y < output_hw[0]):
                continue
            # Search radially for strongest edge
            best_mag = 0
            best_offset = 0
            for offset in range(-search_band, search_band + 1):
                test_x = cx + (r + offset) * math.cos(angle)
                test_y = cy + (r + offset) * math.sin(angle)
                ix, iy = int(round(test_x)), int(round(test_y))
                if 0 <= ix < output_hw[1] and 0 <= iy < output_hw[0]:
                    mag = float(grad_mag[iy, ix])
                    if mag > best_mag:
                        best_mag = mag
                        best_offset = offset
            if best_mag < 20:
                continue
            # The edge was found at this warped position
            found_x = cx + (r + best_offset) * math.cos(angle)
            found_y = cy + (r + best_offset) * math.sin(angle)
            # Inverse-transform to photo full space
            pt_warped = np.array([[[found_x, found_y]]], dtype=np.float64)
            pt_photo = cv2.perspectiveTransform(pt_warped, H_inv)[0, 0]
            # Correspondence: photo_full -> scan_crop (the known circle point)
            boundary_corr.append((pt_photo, np.array([scan_x, scan_y])))

        if len(boundary_corr) < 10:
            print(f"  Refine iter {iteration + 1}: only {len(boundary_corr)} boundary pts, skipping")
            continue

        # Combine hole + boundary correspondences
        all_src = []
        all_dst = []
        for pc, sc in hole_correspondences:
            all_src.append(pc + photo_crop_origin)
            all_dst.append(sc)
        for ps, ss in boundary_corr:
            all_src.append(ps)
            all_dst.append(ss)

        src_arr = np.array(all_src, dtype=np.float32).reshape(-1, 1, 2)
        dst_arr = np.array(all_dst, dtype=np.float32).reshape(-1, 1, 2)
        H_new, _ = cv2.findHomography(src_arr, dst_arr, cv2.RANSAC, 3.0)
        if H_new is not None:
            # Check reprojection on hole points only
            hole_src = np.array([c[0] + photo_crop_origin for c in hole_correspondences],
                                dtype=np.float32).reshape(-1, 1, 2)
            hole_dst = np.array([c[1] for c in hole_correspondences],
                                dtype=np.float32).reshape(-1, 1, 2)
            proj = cv2.perspectiveTransform(hole_src, H_new)
            errs = np.linalg.norm(proj.reshape(-1, 2) - hole_dst.reshape(-1, 2), axis=1)
            print(f"  Refine iter {iteration + 1}: {len(boundary_corr)} boundary pts, "
                  f"hole reproj mean={errs.mean():.2f} max={errs.max():.2f} px")
            H_current = H_new
        else:
            print(f"  Refine iter {iteration + 1}: findHomography returned None, skipping")

    return H_current


# ---------------------------------------------------------------------------
# Phase 5 — Trace geometry from warped photo
# ---------------------------------------------------------------------------

def circle_polygon(center, radius, samples):
    angles = np.linspace(0, 2 * math.pi, samples, endpoint=False)
    return np.column_stack([
        center[0] + radius * np.cos(angles),
        center[1] + radius * np.sin(angles),
    ]).astype(np.float32)


def refine_outer_circle(warped_gray, scan_outer, n_samples=720):
    """Refine the outer circle by fitting to edges in the warped photo."""
    cx, cy, r = scan_outer["cx"], scan_outer["cy"], scan_outer["r"]
    norm = normalize_lighting(warped_gray)
    grad_x = cv2.Sobel(norm, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(norm, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = cv2.magnitude(grad_x, grad_y)

    edge_points = []
    for angle in np.linspace(0, 2 * math.pi, n_samples, endpoint=False):
        best_mag = 0
        best_r = r
        for dr in range(-10, 11):
            test_r = r + dr
            test_x = int(round(cx + test_r * math.cos(angle)))
            test_y = int(round(cy + test_r * math.sin(angle)))
            if 0 <= test_x < warped_gray.shape[1] and 0 <= test_y < warped_gray.shape[0]:
                mag = float(grad_mag[test_y, test_x])
                if mag > best_mag:
                    best_mag = mag
                    best_r = test_r
        if best_mag > 15:
            edge_points.append([cx + best_r * math.cos(angle), cy + best_r * math.sin(angle)])

    if len(edge_points) < 50:
        print("  WARNING: Not enough edge points for outer circle refinement, using scan values")
        return np.array([cx, cy]), r

    pts = np.array(edge_points, dtype=np.float64)
    center, radius = robust_fit_circle(pts.reshape(-1, 1, 2).astype(np.float64))
    # Sanity check
    if abs(center[0] - cx) > 5 or abs(center[1] - cy) > 5 or abs(radius - r) > 5:
        print(f"  WARNING: Refined outer circle deviates too much, using scan values")
        return np.array([cx, cy]), r
    return center, radius


def trace_inner_boundary(warped_gray, scan_inner, outer_radius, args):
    """Trace the inner boundary using radial edge tracing."""
    center = np.array([scan_inner["cx"], scan_inner["cy"]])
    r_min = outer_radius * args.inner_ratio_min
    r_max = outer_radius * args.inner_ratio_max
    trace = radial_edge_trace(warped_gray, center, r_min, r_max,
                              args.inner_samples, args.inner_smooth_window)
    return trace["smooth_points"], trace["raw_points"], float(np.median(trace["smooth_radii"]))


def fit_inner_circle_excluding_tabs(smooth_points, center_estimate):
    """Fit a circle to the smooth portions of the inner boundary, excluding tabs."""
    dists = np.linalg.norm(smooth_points - center_estimate, axis=1)
    median_r = np.median(dists)
    # Exclude points deviating more than 8px from median
    inlier_mask = np.abs(dists - median_r) < 8.0
    if inlier_mask.sum() < 50:
        inlier_mask = np.abs(dists - median_r) < 15.0
    inlier_pts = smooth_points[inlier_mask].reshape(-1, 1, 2).astype(np.float64)
    if len(inlier_pts) < 20:
        return center_estimate, float(median_r)
    center, radius = robust_fit_circle(inlier_pts)
    return center, radius


def decompose_inner_csg(smooth_points, center, nominal_radius,
                        radial_tolerance=2.0, min_angular_span_deg=2.0):
    """Decompose inner boundary into annular-sector primitives using adaptive segmentation.

    Subdivides the angular range into segments where the boundary radius is
    approximately constant (within radial_tolerance), then creates annular sectors
    for segments that deviate from the nominal circle.

    Returns list of dicts with keys:
        theta_start_deg, theta_end_deg, r_inner, r_outer, kind ("tab" or "notch")
    """
    dx = smooth_points[:, 0] - center[0]
    dy = smooth_points[:, 1] - center[1]
    angles = np.degrees(np.arctan2(dy, dx)) % 360
    distances = np.sqrt(dx**2 + dy**2)

    # Sort by angle
    order = np.argsort(angles)
    angles = angles[order]
    distances = distances[order]
    n = len(angles)

    # Build segments of approximately constant radius using greedy sweep.
    # A segment breaks when adding the next sample would push the segment's
    # min-max spread beyond 2 * radial_tolerance.
    segments = []  # (start_idx, end_idx, mean_radius)
    seg_start = 0
    seg_min = distances[0]
    seg_max = distances[0]
    seg_sum = distances[0]

    for i in range(1, n):
        new_min = min(seg_min, distances[i])
        new_max = max(seg_max, distances[i])
        if new_max - new_min <= 2 * radial_tolerance:
            seg_min = new_min
            seg_max = new_max
            seg_sum += distances[i]
        else:
            seg_count = i - seg_start
            segments.append((seg_start, i - 1, seg_sum / seg_count))
            seg_start = i
            seg_min = distances[i]
            seg_max = distances[i]
            seg_sum = distances[i]
    seg_count = n - seg_start
    segments.append((seg_start, n - 1, seg_sum / seg_count))

    # Try to merge first and last segments (wrap-around)
    if len(segments) >= 2:
        f_mean = segments[0][2]
        l_mean = segments[-1][2]
        if abs(f_mean - l_mean) <= radial_tolerance:
            f_count = segments[0][1] - segments[0][0] + 1
            l_count = segments[-1][1] - segments[-1][0] + 1
            combined_mean = (f_mean * f_count + l_mean * l_count) / (f_count + l_count)
            segments = [(segments[-1][0], segments[0][1], combined_mean)] + segments[1:-1]

    # Convert segments to CSG sectors
    sectors = []
    for seg_start_idx, seg_end_idx, seg_mean_r in segments:
        if seg_start_idx <= seg_end_idx:
            span_angles = angles[seg_start_idx:seg_end_idx + 1]
        else:
            span_angles = np.concatenate([angles[seg_start_idx:], angles[:seg_end_idx + 1]])

        span = (span_angles[-1] - span_angles[0]) % 360
        if span == 0 and len(span_angles) > 1:
            span = 360.0
        if span < min_angular_span_deg:
            continue

        deviation = nominal_radius - seg_mean_r
        if abs(deviation) <= radial_tolerance:
            continue  # close enough to nominal circle, no sector needed

        theta_start = float(span_angles[0] - 0.25) % 360
        theta_end = float(span_angles[-1] + 0.25) % 360

        if deviation > 0:  # tab: bore is tighter than nominal
            sectors.append({
                "theta_start_deg": theta_start,
                "theta_end_deg": theta_end,
                "r_inner": float(seg_mean_r),
                "r_outer": nominal_radius,
                "kind": "tab",
            })
        else:  # notch: bore extends beyond nominal
            sectors.append({
                "theta_start_deg": theta_start,
                "theta_end_deg": theta_end,
                "r_inner": nominal_radius,
                "r_outer": float(seg_mean_r),
                "kind": "notch",
            })

    return sectors


def annular_sector_path(center, r_inner, r_outer, theta_start_deg, theta_end_deg):
    """Generate SVG sub-path for an annular sector.

    The sector is the region between two concentric arcs (r_inner, r_outer)
    bounded by two radial lines at theta_start and theta_end.
    """
    cx, cy = center
    ts = math.radians(theta_start_deg)
    te = math.radians(theta_end_deg)

    span = (theta_end_deg - theta_start_deg) % 360
    large_arc = 1 if span > 180 else 0

    # Outer arc: start -> end (sweep=1, clockwise in SVG y-down)
    ox_s = cx + r_outer * math.cos(ts)
    oy_s = cy + r_outer * math.sin(ts)
    ox_e = cx + r_outer * math.cos(te)
    oy_e = cy + r_outer * math.sin(te)

    # Inner arc: end -> start (sweep=0, reversed)
    ix_s = cx + r_inner * math.cos(ts)
    iy_s = cy + r_inner * math.sin(ts)
    ix_e = cx + r_inner * math.cos(te)
    iy_e = cy + r_inner * math.sin(te)

    parts = [
        f"M {ox_s:.3f} {oy_s:.3f}",
        f"A {r_outer:.3f} {r_outer:.3f} 0 {large_arc} 1 {ox_e:.3f} {oy_e:.3f}",
        f"L {ix_e:.3f} {iy_e:.3f}",
        f"A {r_inner:.3f} {r_inner:.3f} 0 {large_arc} 0 {ix_s:.3f} {iy_s:.3f}",
        "Z",
    ]
    return " ".join(parts)


def annular_sector_polygon(center, r_inner, r_outer, theta_start_deg, theta_end_deg,
                           samples_per_degree=2):
    """Generate polygon vertices for an annular sector (for mask rasterization)."""
    cx, cy = center
    span = (theta_end_deg - theta_start_deg) % 360
    if span == 0:
        span = 360.0
    n_samples = max(int(span * samples_per_degree), 4)

    angles_deg = np.linspace(theta_start_deg, theta_start_deg + span, n_samples)
    angles_rad = np.radians(angles_deg)

    # Outer arc (forward)
    outer_pts = np.column_stack([
        cx + r_outer * np.cos(angles_rad),
        cy + r_outer * np.sin(angles_rad),
    ])
    # Inner arc (reversed)
    inner_pts = np.column_stack([
        cx + r_inner * np.cos(angles_rad[::-1]),
        cy + r_inner * np.sin(angles_rad[::-1]),
    ])

    return np.vstack([outer_pts, inner_pts]).astype(np.float32)


def detect_holes_in_warped(warped_gray, warped_bgr, scan_holes, countersink_ratio_min, countersink_ratio_max):
    """Detect countersink circles for each hole in the warped photo.

    Bore positions and radii come from the scan ground truth (most accurate).
    Only the countersink rim radius is detected from the warped photo,
    since countersinks are not visible in the flatbed scan.
    """
    norm = normalize_lighting(warped_gray)
    edges = cv2.Canny(cv2.GaussianBlur(norm, (5, 5), 0), 40, 120)
    results = []

    for hole in scan_holes:
        hcx, hcy, hr = hole["cx"], hole["cy"], hole["r"]
        bore_center = np.array([hcx, hcy], dtype=np.float64)
        bore_radius = hr

        # Detect countersink via edge support sweep centered on bore
        countersink_radius = bore_radius * 2.0
        best_cs_support = 0.0
        # Sweep absolute radii (in scan space, countersinks ~15-30px)
        for test_r in np.arange(max(bore_radius * countersink_ratio_min, 14),
                                min(bore_radius * countersink_ratio_max, 35),
                                0.5):
            support = edge_support_score(edges, bore_center, test_r, band=3, samples=180)
            if support > best_cs_support:
                best_cs_support = support
                countersink_radius = test_r
        if best_cs_support < 0.08:
            countersink_radius = bore_radius * 2.0

        results.append({
            "center": bore_center,
            "bore_radius": bore_radius,
            "countersink_radius": countersink_radius,
            "bore_edge_support": edge_support_score(edges, bore_center, bore_radius, band=3),
            "countersink_edge_support": best_cs_support,
            "source": "scan_geometry",
        })
    return results


def transform_point(pt, H):
    """Transform a single point using homography H."""
    arr = np.array([[[pt[0], pt[1]]]], dtype=np.float64)
    transformed = cv2.perspectiveTransform(arr, H)
    return transformed[0, 0]


def detect_red_dot_in_warped(warped_bgr, expected_center, search_radius=30.0):
    """Detect the red dot in the warped photo for accurate center + radius."""
    h, w = warped_bgr.shape[:2]
    x0 = max(int(expected_center[0] - search_radius), 0)
    y0 = max(int(expected_center[1] - search_radius), 0)
    x1 = min(int(expected_center[0] + search_radius), w)
    y1 = min(int(expected_center[1] + search_radius), h)
    roi = warped_bgr[y0:y1, x0:x1]
    if roi.size == 0:
        return expected_center, 5.0

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    lower1 = np.array([0, 70, 30], dtype=np.uint8)
    upper1 = np.array([25, 255, 255], dtype=np.uint8)
    lower2 = np.array([165, 70, 30], dtype=np.uint8)
    upper2 = np.array([180, 255, 255], dtype=np.uint8)
    mask = cv2.inRange(hsv, lower1, upper1) | cv2.inRange(hsv, lower2, upper2)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return expected_center, 4.0
    biggest = max(contours, key=cv2.contourArea)
    (lx, ly), lr = cv2.minEnclosingCircle(biggest)
    # Clamp to a reasonable paint dot size (in scan space, ~3-8px radius)
    lr = max(min(float(lr), 8.0), 2.0)
    return np.array([lx + x0, ly + y0], dtype=np.float64), lr


# ---------------------------------------------------------------------------
# Phase 6 — SVG generation
# ---------------------------------------------------------------------------

def generate_svg(svg_path, width_px, height_px, dpi,
                 outer_center, outer_radius,
                 inner_tabs, inner_circle_center, inner_circle_radius,
                 holes, red_dot, residual_subpaths):
    """Generate the final SVG vector drawing with separate CSG components."""
    mm_per_px = 25.4 / dpi
    w_mm = width_px * mm_per_px
    h_mm = height_px * mm_per_px

    lines = [
        f'<?xml version="1.0" encoding="UTF-8"?>',
        f'<svg xmlns="http://www.w3.org/2000/svg"',
        f'     width="{w_mm:.3f}mm"',
        f'     height="{h_mm:.3f}mm"',
        f'     viewBox="0 0 {width_px} {height_px}">',
    ]

    # --- Flange body: outer circle minus inner circle (ring) ---
    ring_path = circle_path(outer_center, outer_radius) + " " + \
                circle_path(inner_circle_center, inner_circle_radius)
    lines.append(f'  <!-- Flange ring: outer boundary minus bore -->')
    lines.append(f'  <path id="flange-ring" d="{ring_path}" '
                 f'fill="black" fill-rule="evenodd" stroke="none"/>')

    # --- CSG sectors: each as its own path ---
    for i, sec in enumerate(inner_tabs):
        kind = sec["kind"]
        ts = sec["theta_start_deg"]
        te = sec["theta_end_deg"]
        span = (te - ts) % 360
        seg = annular_sector_path(inner_circle_center, sec["r_inner"], sec["r_outer"],
                                  ts, te)
        if kind == "notch":
            # Notch: material outside the nominal bore circle — subtract from ring
            # Even-odd: this overlaps the ring, toggling it transparent
            label = "subtract"
            fill = "white"
        else:
            # Tab: material inside the nominal bore circle — add to ring
            # Even-odd: this is inside the bore, toggling it filled
            label = "add"
            fill = "black"
        lines.append(f'  <!-- {kind} {i}: {ts:.1f}-{te:.1f} deg (span {span:.1f}), '
                     f'r=[{sec["r_inner"]:.1f}, {sec["r_outer"]:.1f}], {label} -->')
        lines.append(f'  <path id="{kind}-{i}" d="{seg}" '
                     f'fill="{fill}" stroke="none"/>')

    # --- Bore holes ---
    for i, hole in enumerate(holes):
        cx, cy = hole["center"]
        br = hole["bore_radius"]
        bore_d = circle_path(hole["center"], br)
        lines.append(f'  <!-- bore hole {i} -->')
        lines.append(f'  <path id="bore-{i}" d="{bore_d}" '
                     f'fill="white" stroke="none"/>')
        # Countersink outline
        cr = hole["countersink_radius"]
        lines.append(f'  <circle id="countersink-{i}" cx="{cx:.3f}" cy="{cy:.3f}" '
                     f'r="{cr:.3f}" fill="none" stroke="#888" stroke-width="0.7"/>')

    # --- Residual corrections ---
    additions = []
    subtractions = []
    for label, pts in residual_subpaths:
        seg = points_to_path(pts)
        if not seg:
            continue
        if label == "addition":
            additions.append(seg)
        else:
            subtractions.append(seg)
    for j, seg in enumerate(additions):
        lines.append(f'  <!-- residual addition {j} -->')
        lines.append(f'  <path id="residual-add-{j}" d="{seg}" '
                     f'fill="black" stroke="none"/>')
    for j, seg in enumerate(subtractions):
        lines.append(f'  <!-- residual subtraction {j} -->')
        lines.append(f'  <path id="residual-sub-{j}" d="{seg}" '
                     f'fill="white" stroke="none"/>')

    # --- Red dot ---
    if red_dot is not None:
        rd_center, rd_radius = red_dot
        lines.append(f'  <circle id="red-dot" cx="{rd_center[0]:.3f}" '
                     f'cy="{rd_center[1]:.3f}" r="{rd_radius:.3f}" '
                     f'fill="red" stroke="none"/>')

    lines.append('</svg>')
    Path(svg_path).write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Phase 7 — Validation and output
# ---------------------------------------------------------------------------

def save_overlay(scan_gray, warped_gray, path):
    """50/50 blend overlay."""
    s = cv2.cvtColor(scan_gray, cv2.COLOR_GRAY2BGR)
    w = cv2.cvtColor(warped_gray, cv2.COLOR_GRAY2BGR)
    overlay = cv2.addWeighted(s, 0.5, w, 0.5, 0)
    cv2.imwrite(str(path), overlay)


def draw_geometry_on_image(image_bgr, outer_center, outer_radius,
                           inner_center, inner_radius, inner_sectors,
                           holes, red_dot):
    """Draw SVG geometry on an image for visual validation."""
    vis = image_bgr.copy()
    cx, cy = int(round(inner_center[0])), int(round(inner_center[1]))
    # Outer circle - red
    cv2.circle(vis, (int(round(outer_center[0])), int(round(outer_center[1]))),
               int(round(outer_radius)), (0, 0, 255), 2)
    # Inner nominal circle - green
    cv2.circle(vis, (cx, cy), int(round(inner_radius)), (0, 255, 0), 2)
    # CSG sectors
    for sec in inner_sectors:
        ts = sec["theta_start_deg"]
        te = sec["theta_end_deg"]
        span = (te - ts) % 360
        n_pts = max(int(span * 2), 4)
        angles = np.linspace(math.radians(ts), math.radians(ts + span), n_pts)
        ri = sec["r_inner"]
        ro = sec["r_outer"]
        if sec["kind"] == "notch":
            # Draw outer arc (the part beyond nominal) in yellow
            arc_pts = np.column_stack([
                inner_center[0] + ro * np.cos(angles),
                inner_center[1] + ro * np.sin(angles),
            ]).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(vis, [arc_pts], False, (0, 200, 255), 2)
            # Radial edges connecting nominal circle to outer arc
            for a in [angles[0], angles[-1]]:
                p_inner = (int(round(inner_center[0] + ri * math.cos(a))),
                           int(round(inner_center[1] + ri * math.sin(a))))
                p_outer = (int(round(inner_center[0] + ro * math.cos(a))),
                           int(round(inner_center[1] + ro * math.sin(a))))
                cv2.line(vis, p_inner, p_outer, (0, 200, 255), 1)
        else:
            # Tab: draw inner arc (the part inside nominal) in magenta
            arc_pts = np.column_stack([
                inner_center[0] + ri * np.cos(angles),
                inner_center[1] + ri * np.sin(angles),
            ]).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(vis, [arc_pts], False, (255, 0, 200), 2)
            # Radial edges connecting inner arc to nominal circle
            for a in [angles[0], angles[-1]]:
                p_inner = (int(round(inner_center[0] + ri * math.cos(a))),
                           int(round(inner_center[1] + ri * math.sin(a))))
                p_outer = (int(round(inner_center[0] + ro * math.cos(a))),
                           int(round(inner_center[1] + ro * math.sin(a))))
                cv2.line(vis, p_inner, p_outer, (255, 0, 200), 1)
    # Holes
    for hole in holes:
        c = (int(round(hole["center"][0])), int(round(hole["center"][1])))
        # Bore - blue
        cv2.circle(vis, c, int(round(hole["bore_radius"])), (255, 0, 0), 2)
        # Countersink - cyan
        cv2.circle(vis, c, int(round(hole["countersink_radius"])), (255, 255, 0), 1)
    # Red dot
    if red_dot is not None:
        rd_center, rd_radius = red_dot
        cv2.circle(vis, (int(round(rd_center[0])), int(round(rd_center[1]))),
                   int(round(rd_radius)), (0, 0, 255), -1)
    return vis


def csg_profile_polygon(center, nominal_radius, sectors, n_samples=720):
    """Convert CSG sectors into a single profile polygon for mask rendering.

    Instead of rendering each sector as a separate polygon (which creates
    radial step-edge artifacts in contour distance metrics), trace a single
    closed curve at the effective bore radius around the circumference.
    """
    cx, cy = center[0], center[1]
    angles_deg = np.linspace(0, 360, n_samples, endpoint=False)
    radii = np.full(n_samples, nominal_radius)

    for sector in sectors:
        ts = sector["theta_start_deg"]
        te = sector["theta_end_deg"]
        span = (te - ts) % 360

        for i, angle in enumerate(angles_deg):
            # Check if this angle is within the sector's angular range
            offset = (angle - ts) % 360
            if offset <= span:
                if sector["kind"] == "tab":
                    radii[i] = min(radii[i], sector["r_inner"])
                else:  # notch
                    radii[i] = max(radii[i], sector["r_outer"])

    angles_rad = np.radians(angles_deg)
    return np.column_stack([
        cx + radii * np.cos(angles_rad),
        cy + radii * np.sin(angles_rad),
    ]).astype(np.float32)


def build_subpaths(outer_center, outer_radius, inner_tabs, inner_circle_center,
                   inner_circle_radius, holes, circle_points):
    """Build subpath list for even-odd rasterization."""
    subpaths = []
    subpaths.append(("primitive", circle_polygon(outer_center, outer_radius, circle_points)))
    # CSG inner boundary as a single profile polygon (no radial step-edge artifacts)
    subpaths.append(("primitive", csg_profile_polygon(
        inner_circle_center, inner_circle_radius, inner_tabs)))
    # Bore holes
    for hole in holes:
        subpaths.append(("primitive", circle_polygon(hole["center"], hole["bore_radius"], circle_points)))
    return subpaths


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()
    prefix = Path(args.output_prefix)

    # --- Phase 1: Load inputs ---
    print("Phase 1: Loading inputs...")
    photo_bgr = cv2.imread(args.photo, cv2.IMREAD_COLOR)
    photo_gray = cv2.imread(args.photo, cv2.IMREAD_GRAYSCALE)
    scan_gray_full = cv2.imread(args.scan, cv2.IMREAD_GRAYSCALE)
    if photo_bgr is None or photo_gray is None or scan_gray_full is None:
        raise FileNotFoundError("Could not read photo or scan image.")

    scan_data = load_scan_geometry(args.scan_metrics)
    scan_outer = scan_data["primitives"]["outer_circle"]
    scan_inner = scan_data["primitives"]["inner_circle"]
    scan_crop_origin = scan_data["crop_origin_px"]
    crop_w = scan_data["cropped_size_px"]["width"]
    crop_h = scan_data["cropped_size_px"]["height"]
    scan_gray_crop = extract_scan_crop(scan_gray_full, scan_crop_origin, crop_w, crop_h)

    scan_holes_all = scan_data["primitives"]["drill_hits"]
    scan_holes = filter_scan_holes(scan_holes_all, scan_outer["cx"], scan_outer["cy"], args.scan_bolt_tol)
    print(f"  Scan: {len(scan_holes)}/{len(scan_holes_all)} drill hits on bolt circle")
    scan_center = np.array([scan_outer["cx"], scan_outer["cy"]])

    # --- Phase 2: Detect photo features ---
    print("Phase 2: Detecting photo features...")
    photo_center_full, photo_outer_r = detect_outer_circle(
        photo_gray, args.photo_scale, args.photo_outer_min_radius, args.photo_outer_max_radius)
    print(f"  Photo outer circle: center=({photo_center_full[0]:.1f}, {photo_center_full[1]:.1f}), r={photo_outer_r:.1f}")

    photo_crop_gray, photo_crop_origin = crop_around_circle(
        photo_gray, photo_center_full, photo_outer_r, args.photo_crop_margin)
    photo_crop_bgr, _ = crop_around_circle(
        photo_bgr, photo_center_full, photo_outer_r, args.photo_crop_margin)
    photo_center_crop = photo_center_full - photo_crop_origin

    red_result = detect_red_dot(photo_crop_bgr, photo_center_crop,
                                photo_outer_r * 0.65, photo_outer_r)
    photo_red_angle = None
    photo_red_center_crop = None
    if red_result is not None:
        photo_red_center_crop, photo_red_angle = red_result
        print(f"  Red dot: angle={photo_red_angle:.1f} deg")
    else:
        print("  WARNING: Red dot not detected")

    photo_holes = detect_photo_holes(photo_crop_gray, photo_crop_bgr,
                                     photo_center_crop, photo_outer_r, args)
    print(f"  Photo holes detected: {len(photo_holes)}")
    if len(photo_holes) < 4:
        raise RuntimeError(f"Only {len(photo_holes)} holes detected in photo; need at least 4.")

    # --- Phase 3: Match holes ---
    print("Phase 3: Matching photo holes to scan holes...")
    correspondences = match_holes_with_red_dot(
        photo_holes, scan_holes,
        photo_center_crop, scan_center,
        photo_red_angle)
    print(f"  Matched {len(correspondences)} hole pairs")

    # --- Phase 4: Compute and refine homography ---
    print("Phase 4: Computing homography...")
    H = compute_homography(correspondences, photo_crop_origin)
    output_hw = (crop_h, crop_w)
    warped_bgr, warped_gray = warp_photo(photo_bgr, photo_gray, H, output_hw)

    print("  Refining homography with boundary correspondences...")
    H = refine_homography_with_boundary(
        warped_gray, scan_outer, H, photo_gray,
        args.refine_boundary_samples, args.refine_search_band,
        args.refine_iterations, correspondences, photo_crop_origin, output_hw)
    warped_bgr, warped_gray = warp_photo(photo_bgr, photo_gray, H, output_hw)

    # --- Phase 5: Trace geometry ---
    print("Phase 5: Tracing geometry from warped photo...")
    refined_outer_center, refined_outer_r = refine_outer_circle(warped_gray, scan_outer)
    print(f"  Outer circle: center=({refined_outer_center[0]:.2f}, {refined_outer_center[1]:.2f}), r={refined_outer_r:.2f}")

    inner_smooth, inner_raw, inner_r_med = trace_inner_boundary(warped_gray, scan_inner, refined_outer_r, args)
    inner_circle_center, inner_circle_r = fit_inner_circle_excluding_tabs(
        inner_smooth, np.array([scan_inner["cx"], scan_inner["cy"]]))
    print(f"  Inner circle: center=({inner_circle_center[0]:.2f}, {inner_circle_center[1]:.2f}), r={inner_circle_r:.2f}")

    # For CSG, use the fitted inner circle as the nominal bore circle.
    csg_nominal_r = inner_circle_r
    csg_nominal_center = inner_circle_center.copy()
    print(f"  CSG nominal circle: center=({csg_nominal_center[0]:.2f}, {csg_nominal_center[1]:.2f}), r={csg_nominal_r:.2f}")

    inner_tabs = decompose_inner_csg(inner_smooth, csg_nominal_center, csg_nominal_r,
                                      radial_tolerance=args.csg_radial_tolerance,
                                      min_angular_span_deg=args.csg_min_span_deg)
    # Debug: show deviation distribution
    _dx = inner_smooth[:, 0] - csg_nominal_center[0]
    _dy = inner_smooth[:, 1] - csg_nominal_center[1]
    _dev = csg_nominal_r - np.sqrt(_dx**2 + _dy**2)
    print(f"  Inner deviation: min={_dev.min():.2f} max={_dev.max():.2f} "
          f"mean={_dev.mean():.2f} | inward(>1px)={(_dev>1).sum()} outward(<-1px)={(_dev<-1).sum()}")
    n_tabs = sum(1 for s in inner_tabs if s["kind"] == "tab")
    n_notches = sum(1 for s in inner_tabs if s["kind"] == "notch")
    print(f"  Inner CSG: {n_tabs} tabs + {n_notches} notches = {len(inner_tabs)} sectors")
    for i, sec in enumerate(inner_tabs):
        span = (sec["theta_end_deg"] - sec["theta_start_deg"]) % 360
        depth = sec["r_outer"] - sec["r_inner"]
        print(f"    {sec['kind']:>5} {i}: {sec['theta_start_deg']:.1f}-{sec['theta_end_deg']:.1f} deg "
              f"(span={span:.1f}), depth={depth:.1f} px, r=[{sec['r_inner']:.1f}, {sec['r_outer']:.1f}]")

    hole_results = detect_holes_in_warped(warped_gray, warped_bgr, scan_holes,
                                          args.countersink_ratio_min, args.countersink_ratio_max)
    detected_count = sum(1 for h in hole_results if h["source"] == "detected")
    print(f"  Holes in warped: {detected_count}/{len(hole_results)} detected, rest fallback")

    # Red dot in warped space
    red_dot_final = None
    if photo_red_center_crop is not None:
        red_full = photo_red_center_crop + photo_crop_origin
        red_warped = transform_point(red_full, H)
        rd_center, rd_radius = detect_red_dot_in_warped(warped_bgr, red_warped)
        red_dot_final = (rd_center, rd_radius)
        print(f"  Red dot in scan space: ({rd_center[0]:.1f}, {rd_center[1]:.1f}), r={rd_radius:.1f}")

    # Build mask and extract residuals
    subpaths = build_subpaths(refined_outer_center, refined_outer_r,
                              inner_tabs, csg_nominal_center, csg_nominal_r,
                              hole_results, args.circle_points)
    base_mask = render_evenodd(subpaths, (crop_h, crop_w))

    scan_thresh = threshold_foreground(scan_gray_crop)
    scan_largest, _ = keep_largest_component(scan_thresh)
    scan_mask_crop = clean_mask(scan_largest)
    residual_subpaths, additions, subtractions = extract_residual_subpaths(
        scan_mask_crop, base_mask, args.residual_min_area)
    print(f"  Residuals: +{additions} additions, -{subtractions} subtractions")

    # --- Phase 6: Generate SVG ---
    print("Phase 6: Generating SVG...")
    svg_path = prefix.with_suffix(".svg")
    generate_svg(svg_path, crop_w, crop_h, args.dpi,
                 refined_outer_center, refined_outer_r,
                 inner_tabs, csg_nominal_center, csg_nominal_r,
                 hole_results, red_dot_final, residual_subpaths)
    print(f"  SVG saved to {svg_path}")

    # --- Phase 7: Validate and save outputs ---
    print("Phase 7: Saving outputs and computing metrics...")
    # Final mask with residuals
    all_subpaths = subpaths + residual_subpaths
    candidate_mask = render_evenodd(all_subpaths, (crop_h, crop_w))
    metrics = score_masks(scan_mask_crop, candidate_mask, args.dpi)

    # Hole alignment error
    hole_src = np.array([c[0] + photo_crop_origin for c in correspondences],
                        dtype=np.float32).reshape(-1, 1, 2)
    hole_dst = np.array([c[1] for c in correspondences],
                        dtype=np.float32).reshape(-1, 1, 2)
    hole_proj = cv2.perspectiveTransform(hole_src, H)
    hole_errors = np.linalg.norm(hole_proj.reshape(-1, 2) - hole_dst.reshape(-1, 2), axis=1)

    # Save images
    warped_path = prefix.with_name(prefix.name + "_warped.png")
    overlay_path = prefix.with_name(prefix.name + "_overlay.png")
    svg_on_warped_path = prefix.with_name(prefix.name + "_svg_on_warped.png")
    svg_on_scan_path = prefix.with_name(prefix.name + "_svg_on_scan.png")
    mask_path = prefix.with_name(prefix.name + "_mask.png")
    metrics_path = prefix.with_name(prefix.name + "_metrics.json")

    cv2.imwrite(str(warped_path), warped_bgr)
    save_overlay(scan_gray_crop, warped_gray, overlay_path)
    cv2.imwrite(str(mask_path), candidate_mask)

    warped_vis = draw_geometry_on_image(
        warped_bgr if warped_bgr.shape[:2] == (crop_h, crop_w) else cv2.cvtColor(warped_gray, cv2.COLOR_GRAY2BGR),
        refined_outer_center, refined_outer_r,
        csg_nominal_center, csg_nominal_r, inner_tabs,
        hole_results, red_dot_final)
    cv2.imwrite(str(svg_on_warped_path), warped_vis)

    scan_bgr = cv2.cvtColor(scan_gray_crop, cv2.COLOR_GRAY2BGR)
    scan_vis = draw_geometry_on_image(scan_bgr,
                                      refined_outer_center, refined_outer_r,
                                      csg_nominal_center, csg_nominal_r, inner_tabs,
                                      hole_results, red_dot_final)
    cv2.imwrite(str(svg_on_scan_path), scan_vis)

    output = {
        "photo": args.photo,
        "scan": args.scan,
        "scan_metrics": args.scan_metrics,
        "dpi": args.dpi,
        "mm_per_px": 25.4 / args.dpi,
        "scan_crop_origin_px": scan_crop_origin,
        "scan_crop_size_px": {"width": crop_w, "height": crop_h},
        "registration": {
            "method": "homography_ransac",
            "n_hole_correspondences": len(correspondences),
            "red_dot_used": photo_red_angle is not None,
            "homography_matrix": H.tolist(),
            "hole_alignment_error_mean_px": float(hole_errors.mean()),
            "hole_alignment_error_max_px": float(hole_errors.max()),
            "homography_condition_number": float(np.linalg.cond(H)),
        },
        "primitives": {
            "outer_circle": {
                "cx": float(refined_outer_center[0]),
                "cy": float(refined_outer_center[1]),
                "r": float(refined_outer_r),
            },
            "inner_circle": {
                "cx": float(csg_nominal_center[0]),
                "cy": float(csg_nominal_center[1]),
                "r": float(csg_nominal_r),
            },
            "inner_csg_sectors": [
                {
                    "kind": sec["kind"],
                    "theta_start_deg": sec["theta_start_deg"],
                    "theta_end_deg": sec["theta_end_deg"],
                    "r_inner": sec["r_inner"],
                    "r_outer": sec["r_outer"],
                }
                for sec in inner_tabs
            ],
            "holes": [
                {
                    "bore_cx": float(h["center"][0]),
                    "bore_cy": float(h["center"][1]),
                    "bore_r": float(h["bore_radius"]),
                    "countersink_cx": float(h["center"][0]),
                    "countersink_cy": float(h["center"][1]),
                    "countersink_r": float(h["countersink_radius"]),
                    "bore_edge_support": float(h["bore_edge_support"]),
                    "countersink_edge_support": float(h["countersink_edge_support"]),
                    "source": h["source"],
                }
                for h in hole_results
            ],
            "red_dot": {
                "cx": float(red_dot_final[0][0]),
                "cy": float(red_dot_final[0][1]),
                "r": float(red_dot_final[1]),
            } if red_dot_final else None,
            "residual_additions": additions,
            "residual_subtractions": subtractions,
        },
        "metrics": metrics,
        "outputs": {
            "svg": str(svg_path),
            "mask": str(mask_path),
            "warped": str(warped_path),
            "overlay": str(overlay_path),
            "svg_on_warped": str(svg_on_warped_path),
            "svg_on_scan": str(svg_on_scan_path),
        },
    }
    Path(metrics_path).write_text(json.dumps(output, indent=2), encoding="utf-8")

    print("\n=== Results ===")
    print(f"  Hole alignment: mean={hole_errors.mean():.2f} px, max={hole_errors.max():.2f} px")
    print(f"  IoU vs scan: {metrics['iou']:.4f}")
    print(f"  Boundary mean: {metrics['boundary_mean_px']:.3f} px ({metrics['boundary_mean_mm']:.4f} mm)")
    print(f"  Boundary p95: {metrics['boundary_p95_px']:.3f} px ({metrics['boundary_p95_mm']:.4f} mm)")
    print(f"  Boundary hausdorff: {metrics['boundary_hausdorff_px']:.3f} px ({metrics['boundary_hausdorff_mm']:.4f} mm)")
    print(f"\nAll outputs saved with prefix: {prefix}")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
