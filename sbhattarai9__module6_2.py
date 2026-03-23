import cv2
import numpy as np
import matplotlib.pyplot as plt
import json
import csv
import os
from pathlib import Path

# ============================================================
# CONFIG
# ============================================================
IMAGE_PATHS = [
    "view1.jpg",
    "view2.jpg",
    "view3.jpg",
    "view4.jpg",
]

OUT_DIR = "planar_sfm_output"

# Real-world size of the planar object in any unit you want:
# cm is convenient.
OBJECT_WIDTH = 13.5
OBJECT_HEIGHT = 21.5

# Click these four anchors in THIS exact order in every image:
ANCHOR_NAMES = ["top-left", "top-right", "bottom-right", "bottom-left"]

# Number of boundary points to click per image.
# Click them CLOCKWISE around the object boundary.
BOUNDARY_POINTS_PER_VIEW = 20

# Pixels per world-unit for rectified output image
RECTIFIED_SCALE = 30  # 30 px per cm, if width/height are in cm

# Fill this manually for your report submission
CAMERA_METADATA = [
    {
        "image": "view1.jpg",
        "camera_position_label": "front-left",
        "distance_to_object_cm": 50,
        "yaw_deg": -25,
        "pitch_deg": -10,
        "roll_deg": 0,
        "camera_model": "fill_this",
        "focal_length_mm": "fill_this_or_exif",
        "sensor_or_image_notes": "fill_this"
    },
    {
        "image": "view2.jpg",
        "camera_position_label": "front-right",
        "distance_to_object_cm": 50,
        "yaw_deg": 25,
        "pitch_deg": -8,
        "roll_deg": 0,
        "camera_model": "fill_this",
        "focal_length_mm": "fill_this_or_exif",
        "sensor_or_image_notes": "fill_this"
    },
    {
        "image": "view3.jpg",
        "camera_position_label": "top-left",
        "distance_to_object_cm": 55,
        "yaw_deg": -20,
        "pitch_deg": -25,
        "roll_deg": 0,
        "camera_model": "fill_this",
        "focal_length_mm": "fill_this_or_exif",
        "sensor_or_image_notes": "fill_this"
    },
    {
        "image": "view4.jpg",
        "camera_position_label": "top-right",
        "distance_to_object_cm": 55,
        "yaw_deg": 20,
        "pitch_deg": -25,
        "roll_deg": 0,
        "camera_model": "fill_this",
        "focal_length_mm": "fill_this_or_exif",
        "sensor_or_image_notes": "fill_this"
    },
]

# World coordinates of the 4 anchor points on the planar object
# These define the object plane coordinate system.
PLANE_ANCHORS = np.array([
    [0.0, 0.0],
    [OBJECT_WIDTH, 0.0],
    [OBJECT_WIDTH, OBJECT_HEIGHT],
    [0.0, OBJECT_HEIGHT],
], dtype=np.float32)


# ============================================================
# UTILITIES
# ============================================================
def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def load_image(path):
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"Could not open image: {path}")
    return img


def draw_points(image, points, labels=None, color=(0, 255, 0), radius=5, title=None):
    canvas = image.copy()
    for i, (x, y) in enumerate(points):
        x_i, y_i = int(round(x)), int(round(y))
        cv2.circle(canvas, (x_i, y_i), radius, color, -1)
        label = labels[i] if labels is not None and i < len(labels) else str(i)
        cv2.putText(
            canvas, label, (x_i + 5, y_i - 5),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2
        )
    if title:
        cv2.putText(
            canvas, title, (20, 30),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2
        )
    return canvas


def click_points(image, n_points, window_name, labels=None):
    """
    Left click: add point
    Right click: undo last point
    Enter/Space: finish if enough points
    Esc: cancel
    """
    points = []
    display = image.copy()

    def redraw():
        nonlocal display
        display = image.copy()

        # draw existing points
        for i, (x, y) in enumerate(points):
            x_i, y_i = int(round(x)), int(round(y))
            cv2.circle(display, (x_i, y_i), 5, (0, 255, 0), -1)
            label = labels[i] if labels is not None and i < len(labels) else f"P{i}"
            cv2.putText(
                display, label, (x_i + 5, y_i - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2
            )

        # instructions
        next_label = ""
        if len(points) < n_points:
            next_label = labels[len(points)] if labels is not None and len(points) < len(labels) else f"P{len(points)}"

        info1 = f"Left click: add  |  Right click: undo  |  Enter/Space: finish"
        info2 = f"Need {n_points} points. Current: {len(points)}"
        info3 = f"Next point: {next_label}" if len(points) < n_points else "All required points selected."

        cv2.putText(display, info1, (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
        cv2.putText(display, info2, (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
        cv2.putText(display, info3, (20, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)

    def mouse_cb(event, x, y, flags, param):
        nonlocal points
        if event == cv2.EVENT_LBUTTONDOWN:
            if len(points) < n_points:
                points.append((float(x), float(y)))
                redraw()
        elif event == cv2.EVENT_RBUTTONDOWN:
            if len(points) > 0:
                points.pop()
                redraw()

    redraw()
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 1400, 900)
    cv2.setMouseCallback(window_name, mouse_cb)

    while True:
        cv2.imshow(window_name, display)
        key = cv2.waitKey(20) & 0xFF

        if key in (13, 32):  # Enter or Space
            if len(points) == n_points:
                break
        elif key == 27:  # Esc
            cv2.destroyWindow(window_name)
            raise RuntimeError(f"Cancelled point selection in {window_name}")

    cv2.destroyWindow(window_name)
    return np.array(points, dtype=np.float32)


def compute_homography_image_to_plane(img_anchor_points, plane_anchor_points):
    H, mask = cv2.findHomography(img_anchor_points, plane_anchor_points, method=0)
    if H is None:
        raise RuntimeError("Homography estimation failed.")
    return H


def transform_points(points_xy, H):
    pts = np.asarray(points_xy, dtype=np.float32).reshape(-1, 1, 2)
    out = cv2.perspectiveTransform(pts, H).reshape(-1, 2)
    return out


def compute_reprojection_error(img_anchor_points, plane_anchor_points, H):
    projected = transform_points(img_anchor_points, H)
    err = np.linalg.norm(projected - plane_anchor_points, axis=1)
    return projected, err


def rectify_image_to_plane(img, H_img_to_plane, width, height, scale):
    out_w = int(round(width * scale))
    out_h = int(round(height * scale))

    # Scale plane coordinates into pixel coordinates
    S = np.array([
        [scale, 0, 0],
        [0, scale, 0],
        [0, 0, 1]
    ], dtype=np.float64)

    H_img_to_plane_px = S @ H_img_to_plane

    rectified = cv2.warpPerspective(img, H_img_to_plane_px, (out_w, out_h))
    return rectified


def save_csv(path, header, rows):
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def save_homography_txt(path, H):
    with open(path, "w") as f:
        for row in H:
            f.write(" ".join(f"{v:.8f}" for v in row) + "\n")


def plot_reconstruction(all_plane_boundary_points, hull_points, per_view_points, out_path):
    plt.figure(figsize=(8, 10))

    # plot per-view reconstructed boundary points
    colors = ["tab:red", "tab:blue", "tab:green", "tab:orange"]
    for i, pts in enumerate(per_view_points):
        plt.scatter(pts[:, 0], pts[:, 1], s=20, label=f"View {i+1} points", alpha=0.8, color=colors[i % len(colors)])

    # plot fused hull
    if hull_points is not None and len(hull_points) > 0:
        hull_closed = np.vstack([hull_points, hull_points[0]])
        plt.plot(hull_closed[:, 0], hull_closed[:, 1], linewidth=2.5, color="black", label="Estimated boundary (convex hull)")

    # object plane styling
    plt.gca().invert_yaxis()
    plt.xlabel("X on object plane")
    plt.ylabel("Y on object plane")
    plt.title("Planar reconstruction from four viewpoints")
    plt.legend()
    plt.axis("equal")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


# ============================================================
# MAIN PIPELINE
# ============================================================
def main():
    ensure_dir(OUT_DIR)

    # Save camera metadata template for report
    with open(os.path.join(OUT_DIR, "camera_metadata.json"), "w") as f:
        json.dump(CAMERA_METADATA, f, indent=2)

    all_plane_boundary_points = []
    per_view_plane_boundary_points = []

    summary_rows = []
    all_anchor_rows = []
    all_boundary_rows = []

    for idx, image_path in enumerate(IMAGE_PATHS):
        print(f"\nProcessing {image_path} ...")
        img = load_image(image_path)
        h_img, w_img = img.shape[:2]
        image_name = Path(image_path).stem

        view_dir = os.path.join(OUT_DIR, f"view_{idx+1}_{image_name}")
        ensure_dir(view_dir)

        # Save original copy
        cv2.imwrite(os.path.join(view_dir, "original.jpg"), img)

        # 1) Click 4 anchor points in the same order
        print(f"Click 4 anchor points in this order: {ANCHOR_NAMES}")
        img_anchor_points = click_points(
            img,
            n_points=4,
            window_name=f"Anchors - {image_name}",
            labels=ANCHOR_NAMES
        )

        anchors_vis = draw_points(
            img, img_anchor_points, labels=ANCHOR_NAMES,
            color=(0, 255, 0), title="Anchor points"
        )
        cv2.imwrite(os.path.join(view_dir, "anchors_marked.jpg"), anchors_vis)

        # 2) Homography: image -> object plane
        H_img_to_plane = compute_homography_image_to_plane(img_anchor_points, PLANE_ANCHORS)
        save_homography_txt(os.path.join(view_dir, "H_img_to_plane.txt"), H_img_to_plane)

        # 3) Reprojection error for anchor points
        projected_plane_anchors, anchor_errors = compute_reprojection_error(
            img_anchor_points, PLANE_ANCHORS, H_img_to_plane
        )

        # 4) Rectified top-down image
        rectified = rectify_image_to_plane(img, H_img_to_plane, OBJECT_WIDTH, OBJECT_HEIGHT, RECTIFIED_SCALE)
        cv2.imwrite(os.path.join(view_dir, "rectified_to_plane.jpg"), rectified)

        # 5) Click boundary points in clockwise order
        print(
            f"Click {BOUNDARY_POINTS_PER_VIEW} boundary points CLOCKWISE around the object.\n"
            f"Try to spread them around the full outline."
        )
        boundary_labels = [f"B{i}" for i in range(BOUNDARY_POINTS_PER_VIEW)]
        img_boundary_points = click_points(
            img,
            n_points=BOUNDARY_POINTS_PER_VIEW,
            window_name=f"Boundary - {image_name}",
            labels=boundary_labels
        )

        boundary_vis = draw_points(
            img, img_boundary_points, labels=boundary_labels,
            color=(0, 0, 255), title="Boundary sample points"
        )
        cv2.imwrite(os.path.join(view_dir, "boundary_marked.jpg"), boundary_vis)

        # 6) Transform boundary points to common plane
        plane_boundary_points = transform_points(img_boundary_points, H_img_to_plane)

        per_view_plane_boundary_points.append(plane_boundary_points)
        all_plane_boundary_points.append(plane_boundary_points)

        # 7) Save anchor rows
        for i, (img_pt, plane_pt, proj_pt, err) in enumerate(
            zip(img_anchor_points, PLANE_ANCHORS, projected_plane_anchors, anchor_errors)
        ):
            all_anchor_rows.append([
                idx + 1,
                image_path,
                ANCHOR_NAMES[i],
                float(img_pt[0]), float(img_pt[1]),
                float(plane_pt[0]), float(plane_pt[1]),
                float(proj_pt[0]), float(proj_pt[1]),
                float(err)
            ])

        # 8) Save boundary rows
        for i, (img_pt, plane_pt) in enumerate(zip(img_boundary_points, plane_boundary_points)):
            all_boundary_rows.append([
                idx + 1,
                image_path,
                i,
                float(img_pt[0]), float(img_pt[1]),
                float(plane_pt[0]), float(plane_pt[1])
            ])

        # 9) Per-image summary
        summary_rows.append([
            idx + 1,
            image_path,
            w_img,
            h_img,
            float(anchor_errors.mean()),
            float(anchor_errors.max())
        ])

        # 10) Per-view reconstruction plot
        plt.figure(figsize=(6, 8))
        plt.scatter(plane_boundary_points[:, 0], plane_boundary_points[:, 1], s=20)
        ordered = np.vstack([plane_boundary_points, plane_boundary_points[0]])
        plt.plot(ordered[:, 0], ordered[:, 1], linewidth=1)
        plt.gca().invert_yaxis()
        plt.axis("equal")
        plt.grid(True, alpha=0.3)
        plt.title(f"Reconstructed plane points - View {idx+1}")
        plt.xlabel("X on object plane")
        plt.ylabel("Y on object plane")
        plt.tight_layout()
        plt.savefig(os.path.join(view_dir, "plane_points_view.png"), dpi=200)
        plt.close()

    # ========================================================
    # Fuse all views
    # ========================================================
    all_plane_boundary_points = np.vstack(all_plane_boundary_points).astype(np.float32)

    # Estimate boundary with convex hull
    # Works best if the object is convex.
    hull = cv2.convexHull(all_plane_boundary_points.reshape(-1, 1, 2)).reshape(-1, 2)

    # Save fused points and hull
    save_csv(
        os.path.join(OUT_DIR, "summary.csv"),
        ["view_id", "image", "image_width_px", "image_height_px", "anchor_mean_error", "anchor_max_error"],
        summary_rows
    )

    save_csv(
        os.path.join(OUT_DIR, "anchor_points_report.csv"),
        [
            "view_id", "image", "anchor_name",
            "img_x", "img_y",
            "plane_X_true", "plane_Y_true",
            "plane_X_projected", "plane_Y_projected",
            "projection_error"
        ],
        all_anchor_rows
    )

    save_csv(
        os.path.join(OUT_DIR, "boundary_points_report.csv"),
        ["view_id", "image", "boundary_id", "img_x", "img_y", "plane_X", "plane_Y"],
        all_boundary_rows
    )

    hull_rows = [[i, float(p[0]), float(p[1])] for i, p in enumerate(hull)]
    save_csv(
        os.path.join(OUT_DIR, "estimated_boundary_hull.csv"),
        ["hull_id", "plane_X", "plane_Y"],
        hull_rows
    )

    plot_reconstruction(
        all_plane_boundary_points,
        hull,
        per_view_plane_boundary_points,
        os.path.join(OUT_DIR, "final_planar_reconstruction.png")
    )

    print("\nDone.")
    print(f"Outputs saved in: {OUT_DIR}")
    print("Files to include in your submission:")
    print("- original images")
    print("- anchors_marked.jpg and boundary_marked.jpg for each view")
    print("- H_img_to_plane.txt for each view")
    print("- rectified_to_plane.jpg for each view")
    print("- anchor_points_report.csv")
    print("- boundary_points_report.csv")
    print("- estimated_boundary_hull.csv")
    print("- final_planar_reconstruction.png")
    print("- camera_metadata.json")


if __name__ == "__main__":
    main()