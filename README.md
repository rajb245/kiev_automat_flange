# Kiev Automat Flange Vectorization

Vectorize a metal flange from a camera photo and flatbed scan into a parametric SVG drawing.

## Inputs

Place source files in `images/source/`:

- `8Z7A2836.png` -- Canon R6 photo of the flange (converted from CR3 raw)
- `scan_reference.bmp` -- 300 DPI flatbed scan from Brother MFC-J870DW

## Pipeline

### Step 1: Registration

```
python register_and_vectorize.py
```

Registers the photo to the scan coordinate system via homography. The photo provides
higher-contrast edges; the scan provides dimensionally accurate geometry at 300 DPI
(0.085 mm/px).

How it works:
1. Detect the outer circle and bolt holes in both the photo and scan
2. Match holes between the two images using a red orientation dot for disambiguation
3. Compute an initial homography from hole correspondences
4. Refine with 360 boundary correspondences over 3 iterations
5. Warp the photo into scan space
6. Extract geometry: outer circle, inner bore circle, bolt holes, countersinks

Outputs go to `images/registered/`:
- `registered_vectorized_warped.png` -- warped photo aligned to scan coords
- `registered_vectorized_metrics.json` -- extracted geometry (circle centers, radii, etc.)
- `registered_vectorized.svg` -- auto-traced SVG
- `registered_vectorized_mask.png` -- rasterized mask
- `registered_vectorized_overlay.png` -- geometry drawn on the warped photo
- `registered_vectorized_svg_on_scan.png` / `_on_warped.png` -- SVG overlaid on images

### Step 2: Parametric SVG construction

```
python build_svg.py
```

Incrementally builds a parametric SVG of the flange by composing geometric primitives.
Edit the constants at the top of `build_svg.py` to tweak parameters, then re-run.

The flange is modeled as a CSG union/difference of:

- **Annulus** -- outer circle minus inner bore circle
- **3 lug wedges** -- annular sectors where the bore extends past the nominal inner circle
- **3 semicircular cutouts** -- small circles centered on the bore boundary
- **6 drill holes** -- circles on a bolt-hole circle (BHC) between the bore and outer edge
- **3 elongated slots** -- each composed of two annular-sector wedges (a narrow opening from the bore, and a wider body beyond)

Key radii (all concentric):
| Parameter | Description |
|-----------|-------------|
| `R_INNER` | Nominal bore radius (from registration) |
| `R_LUG` | Lug-tip circle |
| `R_SLOT_INNER` | Inner edge of retainer slots |
| `R_SLOT_OUTER` | Outer edge of retainer slots |
| `R_BHC` | Bolt-hole circle |
| `OUTER["r"]` | Outer flange radius (from registration) |

Angle convention: 0° = 3 o'clock, 90° = 6 o'clock (clockwise, y-down image coords).

Outputs go to `images/build/`:
- `build_flange.svg` -- the parametric SVG
- `build_flange_mask.png` -- rasterized binary mask
- `build_flange_on_scan.png` -- 3x overlay on the flatbed scan
- `build_flange_on_warped.png` -- 3x overlay on the warped photo

Each run scores the mask against the scan reference (IoU, boundary mean/p95/hausdorff).

## Supporting modules

- `vectorize_flange_geometry.py` -- mask utilities: thresholding, largest component, even-odd rendering, circle fitting, scoring
- `vectorize_flange_photo.py` -- photo utilities: outer circle detection, edge support scoring, lighting normalization

## Scanner utility

```
powershell -ExecutionPolicy Bypass -File scan_from_brother.ps1
```

Acquires a scan from the Brother MFC-J870DW at its maximum optical resolution (300 DPI) via WIA.

## Directory structure

```
kiev_automat_flange/
  README.md
  register_and_vectorize.py    # step 1: photo-to-scan registration
  build_svg.py                 # step 2: parametric SVG construction
  vectorize_flange_geometry.py # utility library (masks, scoring)
  vectorize_flange_photo.py    # utility library (photo processing)
  scan_from_brother.ps1        # scanner acquisition
  images/
    source/                    # raw inputs
    registered/                # step 1 outputs
    build/                     # step 2 outputs
```
