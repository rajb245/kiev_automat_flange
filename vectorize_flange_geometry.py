import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(
        description="Geometry-aware flange vectorization using circles plus residual contour detail."
    )
    parser.add_argument(
        "input_image",
        nargs="?",
        default="8Z7A2836.png",
        help="Path to the source image. Defaults to 8Z7A2836.png.",
    )
    parser.add_argument(
        "--output-prefix",
        default="flange_geometry",
        help="Prefix for generated outputs.",
    )
    parser.add_argument("--dpi", type=float, default=300.0)
    parser.add_argument("--threshold", type=int, default=None)
    parser.add_argument("--margin", type=int, default=30)
    parser.add_argument(
        "--circle-points",
        type=int,
        default=180,
        help="Polygon resolution used to rasterize circle primitives for scoring.",
    )
    parser.add_argument(
        "--min-hole-area",
        type=float,
        default=180.0,
        help="Minimum contour area for internal cut features.",
    )
    parser.add_argument(
        "--circle-circularity",
        type=float,
        default=0.68,
        help="Minimum circularity for a small internal contour to be treated as a drill hit.",
    )
    parser.add_argument(
        "--max-hole-radius",
        type=float,
        default=22.0,
        help="Maximum radius in pixels for a small hole to be treated as a drill hit.",
    )
    parser.add_argument(
        "--residual-min-area",
        type=float,
        default=80.0,
        help="Minimum residual contour area kept as corrective detail.",
    )
    return parser.parse_args()


def threshold_foreground(gray, threshold_override=None):
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    if threshold_override is None:
        _, mask = cv2.threshold(
            blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
        )
    else:
        _, mask = cv2.threshold(
            blur, threshold_override, 255, cv2.THRESH_BINARY_INV
        )
    return mask


def keep_largest_component(mask):
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    if num_labels <= 1:
        raise RuntimeError("No foreground component found.")
    largest_label = max(
        range(1, num_labels), key=lambda label: stats[label, cv2.CC_STAT_AREA]
    )
    component_mask = np.zeros_like(mask)
    component_mask[labels == largest_label] = 255
    return component_mask, stats[largest_label]


def clean_mask(mask):
    kernel3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    kernel5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    cleaned = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel5, iterations=2)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, kernel3, iterations=1)
    return cleaned


def crop_with_margin(image, stats, margin):
    left = max(int(stats[cv2.CC_STAT_LEFT]) - margin, 0)
    top = max(int(stats[cv2.CC_STAT_TOP]) - margin, 0)
    right = min(
        int(stats[cv2.CC_STAT_LEFT] + stats[cv2.CC_STAT_WIDTH]) + margin,
        image.shape[1],
    )
    bottom = min(
        int(stats[cv2.CC_STAT_TOP] + stats[cv2.CC_STAT_HEIGHT]) + margin,
        image.shape[0],
    )
    return image[top:bottom, left:right].copy(), (left, top)


def fit_circle(points):
    pts = points.reshape(-1, 2).astype(np.float64)
    x = pts[:, 0]
    y = pts[:, 1]
    a = np.column_stack([x, y, np.ones_like(x)])
    b = -(x * x + y * y)
    coeffs, _, _, _ = np.linalg.lstsq(a, b, rcond=None)
    a_coef, b_coef, c_coef = coeffs
    cx = -0.5 * a_coef
    cy = -0.5 * b_coef
    radius = math.sqrt(max(cx * cx + cy * cy - c_coef, 0.0))
    return np.array([cx, cy], dtype=np.float64), float(radius)


def robust_fit_circle(contour, keep_quantile=0.72, iterations=4):
    points = contour.reshape(-1, 2).astype(np.float64)
    current = points
    center, radius = fit_circle(current)
    for _ in range(iterations):
        distances = np.linalg.norm(current - center, axis=1)
        residuals = np.abs(distances - np.median(distances))
        cutoff = np.quantile(residuals, keep_quantile)
        keep_mask = residuals <= cutoff
        if keep_mask.sum() < 8:
            break
        current = current[keep_mask]
        center, radius = fit_circle(current)
    return center, radius


def contour_circularity(contour):
    area = cv2.contourArea(contour)
    perimeter = cv2.arcLength(contour, True)
    if perimeter == 0:
        return 0.0
    return float(4.0 * math.pi * area / (perimeter * perimeter))


def circle_polygon(center, radius, samples):
    angles = np.linspace(0.0, 2.0 * math.pi, samples, endpoint=False)
    x = center[0] + radius * np.cos(angles)
    y = center[1] + radius * np.sin(angles)
    return np.column_stack([x, y]).astype(np.float32)


def find_contours(mask):
    contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if hierarchy is None:
        raise RuntimeError("No contours were found in the cleaned mask.")
    return contours, hierarchy[0]


def contours_to_subpaths(contours, hierarchy, args):
    outer_index = max(
        (idx for idx, h in enumerate(hierarchy) if h[3] == -1),
        key=lambda idx: cv2.contourArea(contours[idx]),
    )
    child_indices = []
    child_index = hierarchy[outer_index][2]
    while child_index != -1:
        child_indices.append(child_index)
        child_index = hierarchy[child_index][0]

    largest_inner_index = max(child_indices, key=lambda idx: cv2.contourArea(contours[idx]))

    subpaths = []
    primitives = {
        "outer_circle": None,
        "inner_circle": None,
        "drill_hits": [],
        "cutout_contours": 0,
        "residual_additions": 0,
        "residual_subtractions": 0,
    }

    outer_center, outer_radius = robust_fit_circle(contours[outer_index])
    subpaths.append(("primitive", circle_polygon(outer_center, outer_radius, args.circle_points)))
    primitives["outer_circle"] = {
        "cx": float(outer_center[0]),
        "cy": float(outer_center[1]),
        "r": float(outer_radius),
    }

    inner_center, inner_radius = robust_fit_circle(contours[largest_inner_index])
    subpaths.append(("primitive", circle_polygon(inner_center, inner_radius, args.circle_points)))
    primitives["inner_circle"] = {
        "cx": float(inner_center[0]),
        "cy": float(inner_center[1]),
        "r": float(inner_radius),
    }

    for idx in child_indices:
        if idx == largest_inner_index:
            continue
        contour = contours[idx]
        area = cv2.contourArea(contour)
        if area < args.min_hole_area:
            continue
        circularity = contour_circularity(contour)
        center, radius = fit_circle(contour)
        if circularity >= args.circle_circularity and radius <= args.max_hole_radius:
            subpaths.append(("primitive", circle_polygon(center, radius, args.circle_points)))
            primitives["drill_hits"].append(
                {
                    "cx": float(center[0]),
                    "cy": float(center[1]),
                    "r": float(radius),
                    "area": float(area),
                    "circularity": circularity,
                }
            )
        else:
            subpaths.append(("contour", contour[:, 0, :].astype(np.float32)))
            primitives["cutout_contours"] += 1

    return subpaths, primitives


def render_evenodd(subpaths, shape):
    canvas = np.zeros(shape, dtype=np.uint8)
    for _, points in subpaths:
        polygon = np.round(points).astype(np.int32).reshape((-1, 1, 2))
        filled = np.zeros(shape, dtype=np.uint8)
        cv2.fillPoly(filled, [polygon], 255)
        canvas = cv2.bitwise_xor(canvas, filled)
    return canvas


def extract_residual_subpaths(actual_mask, base_mask, min_area):
    residual_add = cv2.bitwise_and(actual_mask, cv2.bitwise_not(base_mask))
    residual_sub = cv2.bitwise_and(base_mask, cv2.bitwise_not(actual_mask))

    residual_subpaths = []
    additions = 0
    subtractions = 0

    for residual_mask, label in ((residual_add, "residual_add"), (residual_sub, "residual_sub")):
        contours, hierarchy = cv2.findContours(
            residual_mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE
        )
        if hierarchy is None:
            continue
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < min_area:
                continue
            residual_subpaths.append((label, contour[:, 0, :].astype(np.float32)))
            if label == "residual_add":
                additions += 1
            else:
                subtractions += 1
    return residual_subpaths, additions, subtractions


def points_to_path(points):
    if len(points) < 3:
        return ""
    start = points[0]
    commands = [f"M {start[0]:.3f} {start[1]:.3f}"]
    for point in points[1:]:
        commands.append(f"L {point[0]:.3f} {point[1]:.3f}")
    commands.append("Z")
    return " ".join(commands)


def circle_path(center, radius):
    cx = center[0]
    cy = center[1]
    r = radius
    return (
        f"M {cx - r:.3f} {cy:.3f} "
        f"A {r:.3f} {r:.3f} 0 1 0 {cx + r:.3f} {cy:.3f} "
        f"A {r:.3f} {r:.3f} 0 1 0 {cx - r:.3f} {cy:.3f} Z"
    )


def write_svg(svg_path, subpaths, primitives, width_px, height_px, dpi):
    mm_per_px = 25.4 / dpi
    width_mm = width_px * mm_per_px
    height_mm = height_px * mm_per_px
    path_segments = []
    outer = primitives["outer_circle"]
    inner = primitives["inner_circle"]
    path_segments.append(circle_path((outer["cx"], outer["cy"]), outer["r"]))
    path_segments.append(circle_path((inner["cx"], inner["cy"]), inner["r"]))
    for hole in primitives["drill_hits"]:
        path_segments.append(circle_path((hole["cx"], hole["cy"]), hole["r"]))
    for label, points in subpaths:
        if label in {"contour", "residual_add", "residual_sub"}:
            path_segments.append(points_to_path(points))
    path_data = " ".join(segment for segment in path_segments if segment)
    svg_text = f"""<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg"
     width="{width_mm:.3f}mm"
     height="{height_mm:.3f}mm"
     viewBox="0 0 {width_px} {height_px}">
  <path d="{path_data}" fill="black" fill-rule="evenodd" stroke="none"/>
</svg>
"""
    svg_path.write_text(svg_text, encoding="utf-8")


def contour_distance_metrics(reference_mask, candidate_mask):
    ref_contours, _ = cv2.findContours(reference_mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    cand_contours, _ = cv2.findContours(candidate_mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if not ref_contours or not cand_contours:
        raise RuntimeError("Contour metrics could not be computed from empty masks.")

    ref_points = np.vstack([c[:, 0, :] for c in ref_contours]).astype(np.int32)
    cand_points = np.vstack([c[:, 0, :] for c in cand_contours]).astype(np.int32)

    ref_boundary = np.zeros_like(reference_mask)
    cand_boundary = np.zeros_like(candidate_mask)
    cv2.drawContours(ref_boundary, ref_contours, -1, 255, 1)
    cv2.drawContours(cand_boundary, cand_contours, -1, 255, 1)

    dt_to_ref = cv2.distanceTransform(255 - ref_boundary, cv2.DIST_L2, 3)
    dt_to_cand = cv2.distanceTransform(255 - cand_boundary, cv2.DIST_L2, 3)

    cand_to_ref = dt_to_ref[cand_points[:, 1], cand_points[:, 0]]
    ref_to_cand = dt_to_cand[ref_points[:, 1], ref_points[:, 0]]
    all_distances = np.concatenate([cand_to_ref, ref_to_cand])

    return {
        "mean_px": float(np.mean(all_distances)),
        "p95_px": float(np.percentile(all_distances, 95)),
        "hausdorff_px": float(np.max(all_distances)),
    }


def score_masks(reference_mask, candidate_mask, dpi):
    reference_bool = reference_mask > 0
    candidate_bool = candidate_mask > 0
    intersection = np.logical_and(reference_bool, candidate_bool).sum()
    union = np.logical_or(reference_bool, candidate_bool).sum()
    iou = float(intersection / union) if union else 0.0
    contour_metrics = contour_distance_metrics(reference_mask, candidate_mask)
    mm_per_px = 25.4 / dpi
    return {
        "iou": iou,
        "boundary_mean_px": contour_metrics["mean_px"],
        "boundary_p95_px": contour_metrics["p95_px"],
        "boundary_hausdorff_px": contour_metrics["hausdorff_px"],
        "boundary_mean_mm": contour_metrics["mean_px"] * mm_per_px,
        "boundary_p95_mm": contour_metrics["p95_px"] * mm_per_px,
        "boundary_hausdorff_mm": contour_metrics["hausdorff_px"] * mm_per_px,
    }


def save_debug_preview(gray, actual_mask, candidate_mask, preview_path):
    preview = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    actual_contours, _ = cv2.findContours(actual_mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    candidate_contours, _ = cv2.findContours(candidate_mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(preview, actual_contours, -1, (0, 255, 0), 2)
    cv2.drawContours(preview, candidate_contours, -1, (0, 0, 255), 1)
    cv2.imwrite(str(preview_path), preview)


def main():
    args = parse_args()
    input_path = Path(args.input_image)
    output_prefix = Path(args.output_prefix)

    gray = cv2.imread(str(input_path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise FileNotFoundError(f"Could not read image: {input_path}")

    thresholded = threshold_foreground(gray, args.threshold)
    largest_mask, stats = keep_largest_component(thresholded)
    cropped_gray, origin = crop_with_margin(gray, stats, args.margin)
    cropped_mask, _ = crop_with_margin(largest_mask, stats, args.margin)
    cleaned_mask = clean_mask(cropped_mask)

    contours, hierarchy = find_contours(cleaned_mask)
    subpaths, primitives = contours_to_subpaths(contours, hierarchy, args)

    base_mask = render_evenodd(subpaths, cleaned_mask.shape)
    residual_subpaths, additions, subtractions = extract_residual_subpaths(
        cleaned_mask, base_mask, args.residual_min_area
    )
    primitives["residual_additions"] = additions
    primitives["residual_subtractions"] = subtractions
    subpaths.extend(residual_subpaths)

    candidate_mask = render_evenodd(subpaths, cleaned_mask.shape)
    metrics = score_masks(cleaned_mask, candidate_mask, args.dpi)

    svg_path = output_prefix.with_suffix(".svg")
    mask_path = output_prefix.with_name(output_prefix.name + "_mask.png")
    preview_path = output_prefix.with_name(output_prefix.name + "_preview.png")
    metrics_path = output_prefix.with_name(output_prefix.name + "_metrics.json")

    write_svg(svg_path, subpaths, primitives, cleaned_mask.shape[1], cleaned_mask.shape[0], args.dpi)
    cv2.imwrite(str(mask_path), candidate_mask)
    save_debug_preview(cropped_gray, cleaned_mask, candidate_mask, preview_path)

    output = {
        "input_image": str(input_path),
        "crop_origin_px": {"x": int(origin[0]), "y": int(origin[1])},
        "cropped_size_px": {
            "width": int(cleaned_mask.shape[1]),
            "height": int(cleaned_mask.shape[0]),
        },
        "dpi": args.dpi,
        "mm_per_px": 25.4 / args.dpi,
        "primitives": primitives,
        "metrics": metrics,
        "outputs": {
            "svg": str(svg_path),
            "mask": str(mask_path),
            "preview": str(preview_path),
        },
    }
    metrics_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
