import cv2
import numpy as np
import pandas as pd
import os
from pathlib import Path


# ============================================================
# CONFIG
# ============================================================
VIDEO_1 = "VID_20260307_224040564.mp4"
VIDEO_2 = "VID_2_cars.mp4"

OUTPUT_DIR = "output"
FLOW_SECONDS = 30

# You can change these if needed
VALIDATION_FRAME_INDEX = 30   # uses frames 30 and 31 by default
MAX_FEATURES = 10             # choose 5-10 for your report
QUALITY_LEVEL = 0.01
MIN_DISTANCE = 10
BLOCK_SIZE = 7

# Lucas-Kanade params
LK_PARAMS = dict(
    winSize=(21, 21),
    maxLevel=3,
    criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01)
)


# ============================================================
# HELPERS
# ============================================================
def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def load_two_consecutive_frames(video_path, frame_index=30):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")

    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
    ok1, frame1 = cap.read()
    ok2, frame2 = cap.read()
    cap.release()

    if not ok1 or not ok2:
        raise ValueError(
            f"Could not read two consecutive frames from {video_path} at frame index {frame_index}"
        )

    return frame1, frame2


def create_dense_optical_flow_video(video_path, output_path, seconds=30):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 30.0

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames_available = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    total_frames_to_process = min(int(fps * seconds), total_frames_available)

    ok, prev = cap.read()
    if not ok:
        cap.release()
        raise ValueError(f"Could not read first frame from {video_path}")

    prev_gray = cv2.cvtColor(prev, cv2.COLOR_BGR2GRAY)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    mean_magnitudes = []
    frame_counter = 1

    while frame_counter < total_frames_to_process:
        ok, frame = cap.read()
        if not ok:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        flow = cv2.calcOpticalFlowFarneback(
            prev_gray,
            gray,
            None,
            pyr_scale=0.5,
            levels=3,
            winsize=15,
            iterations=3,
            poly_n=5,
            poly_sigma=1.2,
            flags=0
        )

        mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])

        hsv = np.zeros_like(frame)
        hsv[..., 1] = 255
        hsv[..., 0] = ang * 180 / np.pi / 2
        hsv[..., 2] = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX)

        flow_vis = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
        writer.write(flow_vis)

        mean_magnitudes.append(float(np.mean(mag)))

        prev_gray = gray
        frame_counter += 1

    cap.release()
    writer.release()
    return mean_magnitudes


def select_roi(frame, window_name="Select ROI"):
    """
    User draws ROI around moving object.
    Returns (x, y, w, h)
    """
    display = frame.copy()
    roi = cv2.selectROI(window_name, display, showCrosshair=True, fromCenter=False)
    cv2.destroyWindow(window_name)
    return roi


def detect_strong_features_in_roi(frame, roi, max_features=10):
    """
    Detect strong feature points only inside the ROI.
    Returns points in shape (N,1,2) float32
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    x, y, w, h = roi

    if w == 0 or h == 0:
        raise ValueError("ROI was not selected properly.")

    mask = np.zeros_like(gray)
    mask[y:y+h, x:x+w] = 255

    points = cv2.goodFeaturesToTrack(
        gray,
        maxCorners=max_features,
        qualityLevel=QUALITY_LEVEL,
        minDistance=MIN_DISTANCE,
        blockSize=BLOCK_SIZE,
        mask=mask
    )

    if points is None or len(points) == 0:
        raise ValueError("No strong features found in selected ROI.")

    return points.astype(np.float32)


def draw_feature_points(frame, points, roi=None):
    out = frame.copy()

    if roi is not None:
        x, y, w, h = roi
        cv2.rectangle(out, (x, y), (x+w, y+h), (255, 0, 0), 2)

    for i, p in enumerate(points):
        px, py = p.ravel()
        px_i, py_i = int(round(px)), int(round(py))
        cv2.circle(out, (px_i, py_i), 4, (0, 255, 0), -1)
        cv2.putText(
            out, f"{i}", (px_i + 5, py_i - 5),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2
        )

    return out


def track_points_lk(frame1, frame2, points_frame1):
    gray1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)

    points_frame2, status, err = cv2.calcOpticalFlowPyrLK(
        gray1, gray2, points_frame1, None, **LK_PARAMS
    )

    if points_frame2 is None:
        raise ValueError("Tracking failed. No output from calcOpticalFlowPyrLK.")

    status = status.reshape(-1)
    err = err.reshape(-1)

    good_old = points_frame1[status == 1]
    good_new = points_frame2[status == 1]
    good_err = err[status == 1]

    return good_old, good_new, good_err


def draw_tracking(frame2, good_old, good_new):
    out = frame2.copy()

    for i, (old_pt, new_pt) in enumerate(zip(good_old, good_new)):
        x1, y1 = old_pt.ravel()
        x2, y2 = new_pt.ravel()

        pt1 = (int(round(x1)), int(round(y1)))
        pt2 = (int(round(x2)), int(round(y2)))

        cv2.arrowedLine(out, pt1, pt2, (0, 255, 0), 2, tipLength=0.3)
        cv2.circle(out, pt2, 4, (0, 0, 255), -1)
        cv2.putText(
            out, f"{i}", (pt2[0] + 5, pt2[1] - 5),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2
        )

    return out


def build_tracking_dataframe(good_old, good_new, lk_err):
    rows = []
    for i, (old_pt, new_pt, e) in enumerate(zip(good_old, good_new, lk_err)):
        x1, y1 = old_pt.ravel()
        x2, y2 = new_pt.ravel()
        u = x2 - x1
        v = y2 - y1

        rows.append({
            "point_id": i,
            "x_frame1": float(x1),
            "y_frame1": float(y1),
            "x_frame2_pred": float(x2),
            "y_frame2_pred": float(y2),
            "u": float(u),
            "v": float(v),
            "lk_error": float(e)
        })

    return pd.DataFrame(rows)


# ----------------------------
# Manual click validation
# ----------------------------
clicked_points = []


def mouse_callback(event, x, y, flags, param):
    global clicked_points
    image = param["image"]
    base_image = param["base_image"]
    total_needed = param["total_needed"]

    if event == cv2.EVENT_LBUTTONDOWN:
        if len(clicked_points) < total_needed:
            clicked_points.append((x, y))

            redraw = base_image.copy()
            for idx, (cx, cy) in enumerate(clicked_points):
                cv2.circle(redraw, (cx, cy), 4, (255, 0, 255), -1)
                cv2.putText(
                    redraw, f"A{idx}", (cx + 5, cy - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 2
                )
            param["image"][:] = redraw[:]


def collect_actual_points_by_clicking(frame2, predicted_points):
    """
    User clicks actual locations in frame2 in the same order as point ids.
    """
    global clicked_points
    clicked_points = []

    display = frame2.copy()

    # Draw predicted locations as reference
    for i, pt in enumerate(predicted_points):
        x, y = pt.ravel()
        xi, yi = int(round(x)), int(round(y))
        cv2.circle(display, (xi, yi), 4, (0, 255, 255), -1)
        cv2.putText(
            display, f"P{i}", (xi + 5, yi - 5),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2
        )

    base_image = display.copy()

    window_name = "Click ACTUAL points in order: A0, A1, A2, ..."
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    param = {
        "image": display,
        "base_image": base_image,
        "total_needed": len(predicted_points)
    }

    cv2.setMouseCallback(window_name, mouse_callback, param)

    print("\nManual validation:")
    print("Predicted points are labeled P0, P1, P2, ...")
    print("Now click the ACTUAL matching points in the SAME order.")
    print("Press 'q' when done.\n")

    while True:
        cv2.imshow(window_name, display)
        key = cv2.waitKey(20) & 0xFF

        if key == ord('q'):
            break

        if len(clicked_points) >= len(predicted_points):
            break

    cv2.destroyWindow(window_name)

    if len(clicked_points) != len(predicted_points):
        print(
            f"Warning: expected {len(predicted_points)} actual points, "
            f"but got {len(clicked_points)}."
        )

    return clicked_points


def add_actual_points_and_error(df, actual_points):
    actual_x = []
    actual_y = []
    pixel_error = []

    for i in range(len(df)):
        if i < len(actual_points):
            ax, ay = actual_points[i]
            px = df.loc[i, "x_frame2_pred"]
            py = df.loc[i, "y_frame2_pred"]
            err = np.sqrt((px - ax) ** 2 + (py - ay) ** 2)

            actual_x.append(float(ax))
            actual_y.append(float(ay))
            pixel_error.append(float(err))
        else:
            actual_x.append(np.nan)
            actual_y.append(np.nan)
            pixel_error.append(np.nan)

    df["x_frame2_actual"] = actual_x
    df["y_frame2_actual"] = actual_y
    df["pixel_error"] = pixel_error
    return df


def save_summary_text(video_name, output_subdir, mean_magnitudes, df):
    txt_path = os.path.join(output_subdir, f"{video_name}_summary.txt")
    with open(txt_path, "w") as f:
        f.write(f"Video: {video_name}\n")
        f.write(f"Average optical flow magnitude over processed frames: {np.mean(mean_magnitudes):.4f}\n")
        f.write(f"Max optical flow magnitude mean over processed frames: {np.max(mean_magnitudes):.4f}\n")
        f.write(f"Number of tracked points: {len(df)}\n")

        if "pixel_error" in df.columns and df["pixel_error"].notna().any():
            f.write(f"Mean validation pixel error: {df['pixel_error'].mean():.4f}\n")
            f.write(f"Max validation pixel error: {df['pixel_error'].max():.4f}\n")


def process_video(video_path, video_tag, validation_frame_index=30):
    print(f"\n==============================")
    print(f"Processing {video_tag}: {video_path}")
    print(f"==============================")

    output_subdir = os.path.join(OUTPUT_DIR, video_tag)
    ensure_dir(output_subdir)

    # 1) Create 30-second dense optical flow video
    flow_video_path = os.path.join(output_subdir, f"{video_tag}_flow.mp4")
    mean_magnitudes = create_dense_optical_flow_video(
        video_path, flow_video_path, seconds=FLOW_SECONDS
    )
    print(f"Saved dense optical flow video: {flow_video_path}")

    # 2) Extract two consecutive frames
    frame1, frame2 = load_two_consecutive_frames(video_path, validation_frame_index)
    frame1_path = os.path.join(output_subdir, f"{video_tag}_frame_t.png")
    frame2_path = os.path.join(output_subdir, f"{video_tag}_frame_t1.png")
    cv2.imwrite(frame1_path, frame1)
    cv2.imwrite(frame2_path, frame2)
    print(f"Saved validation frames:\n  {frame1_path}\n  {frame2_path}")

    # 3) User selects ROI around moving object
    print("\nSelect ROI around the MOVING OBJECT and press ENTER or SPACE.")
    print("Press C to cancel and redraw.")
    roi = select_roi(frame1, window_name=f"{video_tag} - Select ROI")

    # 4) Detect strong features inside ROI
    points_frame1 = detect_strong_features_in_roi(
        frame1,
        roi,
        max_features=MAX_FEATURES
    )
    print(f"Detected {len(points_frame1)} strong feature points.")

    features_img = draw_feature_points(frame1, points_frame1, roi=roi)
    features_img_path = os.path.join(output_subdir, f"{video_tag}_strong_features.png")
    cv2.imwrite(features_img_path, features_img)
    print(f"Saved strong feature image: {features_img_path}")

    # 5) Track to next frame
    good_old, good_new, lk_err = track_points_lk(frame1, frame2, points_frame1)

    tracking_img = draw_tracking(frame2, good_old, good_new)
    tracking_img_path = os.path.join(output_subdir, f"{video_tag}_tracking.png")
    cv2.imwrite(tracking_img_path, tracking_img)
    print(f"Saved tracking visualization: {tracking_img_path}")

    # 6) Build dataframe of predicted positions
    df = build_tracking_dataframe(good_old, good_new, lk_err)

    pred_csv_path = os.path.join(output_subdir, f"{video_tag}_tracking_points_predicted.csv")
    df.to_csv(pred_csv_path, index=False)
    print(f"Saved predicted tracking CSV: {pred_csv_path}")

    # 7) Manual validation: click actual matching points in frame2
    actual_points = collect_actual_points_by_clicking(frame2, good_new)

    # 8) Add actual points and pixel error
    df = add_actual_points_and_error(df, actual_points)

    full_csv_path = os.path.join(output_subdir, f"{video_tag}_tracking_points_validated.csv")
    df.to_csv(full_csv_path, index=False)
    print(f"Saved validated tracking CSV: {full_csv_path}")

    # 9) Save summary text
    save_summary_text(video_tag, output_subdir, mean_magnitudes, df)

    print("\nTracking result table:")
    print(df.round(2))

    return df


def main():
    ensure_dir(OUTPUT_DIR)

    # Process Video 1
    df1 = process_video(VIDEO_1, "video1", validation_frame_index=VALIDATION_FRAME_INDEX)

    # Process Video 2
    df2 = process_video(VIDEO_2, "video2", validation_frame_index=VALIDATION_FRAME_INDEX)

    print("\nDone. All results saved inside:", OUTPUT_DIR)


if __name__ == "__main__":
    main()