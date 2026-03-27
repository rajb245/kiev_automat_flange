import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(
        description="Photo-aware flange vectorization using outer-circle localization, radial edge tracing, and drill-hole circle fitting."
    )
    parser.add_argument(
        "input_image",
        nargs="?",
        default="8Z7A2836.png",
        help="Path to the source image. Defaults to 8Z7A2836.png.",
    )
    parser.add_argument("--output-prefix", default="flange_photo")
    parser.add_argument("--photo-scale", type=float, default=0.25)
    parser.add_argument("--crop-margin", type=int, default=180)
    parser.add_argument("--outer-min-radius", type=int, default=280)
    parser.add_argument("--outer-max-radius", type=int, default=420)
    parser.add_argument("--inner-ratio-min", type=float, default=0.62)
    parser.add_argument("--inner-ratio-max", type=float, default=0.90)
    parser.add_argument("--inner-samples", type=int, default=720)
    parser.add_argument("--inner-smooth-window", type=int, default=15)
    parser.add_argument("--hole-min-radius", type=int, default=18)
    parser.add_argument("--hole-max-radius", type=int, default=60)
    parser.add_argument("--hole-edge-support-min", type=float, default=0.18)
    parser.add_argument("--hole-contrast-min", type=float, default=8.0)
    parser.add_argument("--hole-center-band-min", type=float, default=0.75)
    parser.add_argument("--hole-center-band-max", type=float, default=0.97)
    parser.add_argument("--hole-dedupe-distance", type=float, default=80.0)
    parser.add_argument("--hole-radius-tolerance", type=float, default=10.0)
    parser.add_argument("--hole-bolt-radius-tolerance", type=float, default=120.0)
    parser.add_argument("--max-hole-count", type=int, default=6)
    parser.add_argument("--circle-points", type=int, default=240)
    parser.add_argument("--edge-score-band", type=int, default=3)
    return parser.parse_args()


def detect_outer_circle(gray, scale, min_radius, max_radius):
    small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    blur = cv2.GaussianBlur(small, (9, 9), 0)
    circles = cv2.HoughCircles(
        blur,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=300,
        param1=120,
        param2=30,
        minRadius=min_radius,
        maxRadius=max_radius,
    )
    if circles is None:
        raise RuntimeError("Failed to detect the outer flange circle in the photo.")
    circle = circles[0][0]
    return np.array([circle[0] / scale, circle[1] / scale]), float(circle[2] / scale)


def crop_around_circle(image, center, radius, margin):
    x0 = max(int(math.floor(center[0] - radius - margin)), 0)
    y0 = max(int(math.floor(center[1] - radius - margin)), 0)
    x1 = min(int(math.ceil(center[0] + radius + margin)), image.shape[1])
    y1 = min(int(math.ceil(center[1] + radius + margin)), image.shape[0])
    return image[y0:y1, x0:x1].copy(), np.array([x0, y0], dtype=np.float64)


def normalize_lighting(gray):
    blur = cv2.GaussianBlur(gray, (0, 0), 31)
    norm = cv2.divide(gray, blur, scale=255)
    return norm


def moving_average_wrap(values, window):
    if window < 3 or len(values) < window:
        return values
    radius = window // 2
    padded = np.concatenate([values[-radius:], values, values[:radius]])
    kernel = np.ones(window, dtype=np.float64) / window
    smoothed = np.convolve(padded, kernel, mode="valid")
    return smoothed[: len(values)]


def radial_edge_trace(gray, center, radius_min, radius_max, samples, smooth_window):
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    grad_x = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)
    gradient_mag = cv2.magnitude(grad_x, grad_y)

    angles = np.linspace(0.0, 2.0 * math.pi, samples, endpoint=False)
    radii = np.arange(int(radius_min), int(radius_max) + 1, dtype=np.float32)
    selected_radii = np.zeros(samples, dtype=np.float64)
    points = np.zeros((samples, 2), dtype=np.float64)
    scores = np.zeros(samples, dtype=np.float64)

    for idx, angle in enumerate(angles):
        xs = center[0] + radii * math.cos(angle)
        ys = center[1] + radii * math.sin(angle)
        valid = (
            (xs >= 1)
            & (ys >= 1)
            & (xs < gray.shape[1] - 1)
            & (ys < gray.shape[0] - 1)
        )
        xs = xs[valid]
        ys = ys[valid]
        rr = radii[valid]
        if len(rr) == 0:
            selected_radii[idx] = radius_min
            points[idx] = center
            continue

        samples_mag = cv2.remap(
            gradient_mag,
            xs.reshape(1, -1).astype(np.float32),
            ys.reshape(1, -1).astype(np.float32),
            interpolation=cv2.INTER_LINEAR,
        ).reshape(-1)
        best = int(np.argmax(samples_mag))
        selected_radii[idx] = float(rr[best])
        points[idx] = np.array(
            [center[0] + rr[best] * math.cos(angle), center[1] + rr[best] * math.sin(angle)]
        )
        scores[idx] = float(samples_mag[best])

    smoothed_radii = moving_average_wrap(selected_radii, smooth_window)
    smoothed_points = np.column_stack(
        [
            center[0] + smoothed_radii * np.cos(angles),
            center[1] + smoothed_radii * np.sin(angles),
        ]
    )
    return {
        "angles": angles,
        "raw_radii": selected_radii,
        "smooth_radii": smoothed_radii,
        "raw_points": points,
        "smooth_points": smoothed_points,
        "scores": scores,
    }


def edge_support_score(edges, center, radius, band=3, samples=180):
    angles = np.linspace(0.0, 2.0 * math.pi, samples, endpoint=False)
    hit_count = 0
    valid_count = 0
    for delta in range(-band, band + 1):
        r = radius + delta
        xs = np.round(center[0] + r * np.cos(angles)).astype(int)
        ys = np.round(center[1] + r * np.sin(angles)).astype(int)
        valid = (
            (xs >= 0)
            & (xs < edges.shape[1])
            & (ys >= 0)
            & (ys < edges.shape[0])
        )
        if not np.any(valid):
            continue
        valid_count += int(np.sum(valid))
        hit_count += int(np.sum(edges[ys[valid], xs[valid]] > 0))
    return float(hit_count / valid_count) if valid_count else 0.0


def dedupe_circles(circles, distance_threshold):
    kept = []
    for circle in sorted(circles, key=lambda c: (-c["score"], -c["radius"])):
        duplicate = False
        for existing in kept:
            center_delta = np.linalg.norm(circle["center"] - existing["center"])
            radius_delta = abs(circle["radius"] - existing["radius"])
            if center_delta <= distance_threshold and radius_delta <= 10.0:
                duplicate = True
                break
        if not duplicate:
            kept.append(circle)
    return kept


def detect_red_mask(color_bgr):
    hsv = cv2.cvtColor(color_bgr, cv2.COLOR_BGR2HSV)
    lower1 = np.array([0, 90, 20], dtype=np.uint8)
    upper1 = np.array([25, 255, 120], dtype=np.uint8)
    lower2 = np.array([170, 90, 20], dtype=np.uint8)
    upper2 = np.array([180, 255, 120], dtype=np.uint8)
    mask = cv2.inRange(hsv, lower1, upper1) | cv2.inRange(hsv, lower2, upper2)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    return cv2.dilate(mask, kernel, iterations=1)


def detect_holes(gray, color_bgr, center, outer_radius, inner_radius, args):
    norm = normalize_lighting(gray)
    edges = cv2.Canny(cv2.GaussianBlur(norm, (5, 5), 0), 40, 120)
    red_mask = detect_red_mask(color_bgr)
    circles = cv2.HoughCircles(
        norm,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=140,
        param1=120,
        param2=18,
        minRadius=args.hole_min_radius,
        maxRadius=args.hole_max_radius,
    )

    candidates = []
    yy, xx = np.ogrid[:gray.shape[0], :gray.shape[1]]
    if circles is not None:
        for x, y, r in circles[0]:
            c = np.array([float(x), float(y)], dtype=np.float64)
            center_radius = float(np.linalg.norm(c - center))
            if not (outer_radius * args.hole_center_band_min <= center_radius <= outer_radius * args.hole_center_band_max):
                continue
            if center_radius <= inner_radius + r + 20:
                continue
            if red_mask[int(round(y)), int(round(x))] > 0:
                continue
            support = edge_support_score(edges, c, float(r), band=args.edge_score_band)
            if support < args.hole_edge_support_min:
                continue

            inner_mask = ((xx - x) ** 2 + (yy - y) ** 2) <= (0.60 * r) ** 2
            ring_mask = (((xx - x) ** 2 + (yy - y) ** 2) <= (1.25 * r) ** 2) & (
                ((xx - x) ** 2 + (yy - y) ** 2) >= (0.85 * r) ** 2
            )
            inner_mean = float(norm[inner_mask].mean()) if np.any(inner_mask) else 255.0
            ring_mean = float(norm[ring_mask].mean()) if np.any(ring_mask) else 255.0
            contrast = ring_mean - inner_mean
            if contrast < args.hole_contrast_min:
                continue

            candidates.append(
                {
                    "center": c,
                    "radius": float(r),
                    "edge_support": support,
                    "contrast": contrast,
                    "center_radius": center_radius,
                    "score": support * max(contrast, 1.0),
                }
            )

    if not candidates:
        return [], edges

    ranked = sorted(candidates, key=lambda c: c["score"], reverse=True)
    seed = ranked[: min(len(ranked), 12)]
    dominant_radius = float(np.median([c["radius"] for c in seed]))
    dominant_bolt_radius = float(np.median([c["center_radius"] for c in seed]))

    filtered = [
        c
        for c in candidates
        if abs(c["radius"] - dominant_radius) <= args.hole_radius_tolerance
        and abs(c["center_radius"] - dominant_bolt_radius) <= args.hole_bolt_radius_tolerance
    ]
    deduped = dedupe_circles(filtered, args.hole_dedupe_distance)
    selected = sorted(deduped, key=lambda c: c["score"], reverse=True)[: args.max_hole_count]
    return selected, edges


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


def circle_polygon(center, radius, samples):
    angles = np.linspace(0.0, 2.0 * math.pi, samples, endpoint=False)
    return np.column_stack(
        [center[0] + radius * np.cos(angles), center[1] + radius * np.sin(angles)]
    ).astype(np.float32)


def render_evenodd(polygons, shape):
    canvas = np.zeros(shape, dtype=np.uint8)
    for polygon in polygons:
        poly = np.round(polygon).astype(np.int32).reshape((-1, 1, 2))
        filled = np.zeros(shape, dtype=np.uint8)
        cv2.fillPoly(filled, [poly], 255)
        canvas = cv2.bitwise_xor(canvas, filled)
    return canvas


def distance_to_boundary(points, boundary_mask):
    dt = cv2.distanceTransform(255 - boundary_mask, cv2.DIST_L2, 3)
    xs = np.clip(np.round(points[:, 0]).astype(int), 0, boundary_mask.shape[1] - 1)
    ys = np.clip(np.round(points[:, 1]).astype(int), 0, boundary_mask.shape[0] - 1)
    distances = dt[ys, xs]
    return {
        "mean_px": float(np.mean(distances)),
        "p95_px": float(np.percentile(distances, 95)),
        "max_px": float(np.max(distances)),
    }


def render_boundary_mask(outer_center, outer_radius, inner_points, holes, shape):
    boundary = np.zeros(shape, dtype=np.uint8)
    cv2.circle(
        boundary,
        (int(round(outer_center[0])), int(round(outer_center[1]))),
        int(round(outer_radius)),
        255,
        1,
    )
    inner_poly = np.round(inner_points).astype(np.int32).reshape((-1, 1, 2))
    cv2.polylines(boundary, [inner_poly], True, 255, 1)
    for hole in holes:
        cv2.circle(
            boundary,
            (int(round(hole["center"][0])), int(round(hole["center"][1]))),
            int(round(hole["radius"])),
            255,
            1,
        )
    return boundary


def save_preview(gray, outer_center, outer_radius, inner_points, holes, preview_path):
    preview = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    cv2.circle(
        preview,
        (int(round(outer_center[0])), int(round(outer_center[1]))),
        int(round(outer_radius)),
        (0, 0, 255),
        2,
    )
    inner = np.round(inner_points).astype(np.int32).reshape((-1, 1, 2))
    cv2.polylines(preview, [inner], True, (0, 255, 0), 2)
    for hole in holes:
        cv2.circle(
            preview,
            (int(round(hole["center"][0])), int(round(hole["center"][1]))),
            int(round(hole["radius"])),
            (255, 0, 0),
            2,
        )
    cv2.imwrite(str(preview_path), preview)


def write_svg(svg_path, width_px, height_px, outer_center, outer_radius, inner_points, holes):
    path_segments = [circle_path(outer_center, outer_radius), points_to_path(inner_points)]
    path_segments.extend(circle_path(hole["center"], hole["radius"]) for hole in holes)
    path_data = " ".join(path_segments)
    svg_text = f"""<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg"
     viewBox="0 0 {width_px} {height_px}">
  <path d="{path_data}" fill="black" fill-rule="evenodd" stroke="none"/>
</svg>
"""
    svg_path.write_text(svg_text, encoding="utf-8")


def main():
    args = parse_args()
    image_path = Path(args.input_image)
    output_prefix = Path(args.output_prefix)

    color = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if color is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")
    gray = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)

    outer_center_full, outer_radius_full = detect_outer_circle(
        gray,
        args.photo_scale,
        args.outer_min_radius,
        args.outer_max_radius,
    )
    crop_gray, crop_origin = crop_around_circle(gray, outer_center_full, outer_radius_full, args.crop_margin)
    crop_color, _ = crop_around_circle(color, outer_center_full, outer_radius_full, args.crop_margin)
    outer_center = outer_center_full - crop_origin

    inner_trace = radial_edge_trace(
        crop_gray,
        outer_center,
        outer_radius_full * args.inner_ratio_min,
        outer_radius_full * args.inner_ratio_max,
        args.inner_samples,
        args.inner_smooth_window,
    )
    inner_points = inner_trace["smooth_points"]
    inner_radius_est = float(np.median(inner_trace["smooth_radii"]))

    holes, edge_map = detect_holes(crop_gray, crop_color, outer_center, outer_radius_full, inner_radius_est, args)

    polygons = [circle_polygon(outer_center, outer_radius_full, args.circle_points), inner_points.astype(np.float32)]
    polygons.extend(circle_polygon(hole["center"], hole["radius"], args.circle_points) for hole in holes)
    mask = render_evenodd(polygons, crop_gray.shape)

    candidate_boundary = render_boundary_mask(
        outer_center, outer_radius_full, inner_points, holes, crop_gray.shape
    )

    outer_sample_points = np.column_stack(
        [
            outer_center[0] + outer_radius_full * np.cos(inner_trace["angles"]),
            outer_center[1] + outer_radius_full * np.sin(inner_trace["angles"]),
        ]
    )
    outer_metrics = distance_to_boundary(outer_sample_points, candidate_boundary)
    inner_metrics = distance_to_boundary(inner_trace["raw_points"], candidate_boundary)
    observed_points = [outer_sample_points, inner_trace["raw_points"]]
    for hole in holes:
        angles = np.linspace(0.0, 2.0 * math.pi, 180, endpoint=False)
        observed_points.append(
            np.column_stack(
                [
                    hole["center"][0] + hole["radius"] * np.cos(angles),
                    hole["center"][1] + hole["radius"] * np.sin(angles),
                ]
            )
        )
    all_points = np.vstack(observed_points)
    overall_metrics = distance_to_boundary(all_points, candidate_boundary)

    svg_path = output_prefix.with_suffix(".svg")
    preview_path = output_prefix.with_name(output_prefix.name + "_preview.png")
    mask_path = output_prefix.with_name(output_prefix.name + "_mask.png")
    metrics_path = output_prefix.with_name(output_prefix.name + "_metrics.json")
    edges_path = output_prefix.with_name(output_prefix.name + "_edges.png")

    write_svg(svg_path, crop_gray.shape[1], crop_gray.shape[0], outer_center, outer_radius_full, inner_points, holes)
    save_preview(crop_gray, outer_center, outer_radius_full, inner_points, holes, preview_path)
    cv2.imwrite(str(mask_path), mask)
    cv2.imwrite(str(edges_path), edge_map)

    output = {
        "input_image": str(image_path),
        "crop_origin_px": {"x": int(crop_origin[0]), "y": int(crop_origin[1])},
        "cropped_size_px": {"width": int(crop_gray.shape[1]), "height": int(crop_gray.shape[0])},
        "outer_circle": {
            "cx": float(outer_center[0]),
            "cy": float(outer_center[1]),
            "r": float(outer_radius_full),
        },
        "inner_boundary": {
            "radius_median_px": inner_radius_est,
            "samples": args.inner_samples,
            "gradient_score_mean": float(np.mean(inner_trace["scores"])),
        },
        "holes": [
            {
                "cx": float(hole["center"][0]),
                "cy": float(hole["center"][1]),
                "r": float(hole["radius"]),
                "edge_support": float(hole["edge_support"]),
                "contrast": float(hole["contrast"]),
            }
            for hole in holes
        ],
        "metrics": {
            "outer_observed_edge_mean_px": outer_metrics["mean_px"],
            "outer_observed_edge_p95_px": outer_metrics["p95_px"],
            "inner_observed_edge_mean_px": inner_metrics["mean_px"],
            "inner_observed_edge_p95_px": inner_metrics["p95_px"],
            "overall_observed_edge_mean_px": overall_metrics["mean_px"],
            "overall_observed_edge_p95_px": overall_metrics["p95_px"],
            "overall_observed_edge_max_px": overall_metrics["max_px"],
        },
        "outputs": {
            "svg": str(svg_path),
            "preview": str(preview_path),
            "mask": str(mask_path),
            "edges": str(edges_path),
        },
    }
    metrics_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
