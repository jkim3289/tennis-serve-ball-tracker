import cv2
import numpy as np
import matplotlib.pyplot as plt
import csv
import os

# === Parameters ===
video_path = "serve4.mov"   # your video
min_radius = 3
max_radius = 20
save_csv = True  # set False if you don't need file output
save_plot = True  # save trajectory plot as image

# === Prepare CSV folder and filename ===
if save_csv:
    if not os.path.exists("csv"):
        os.makedirs("csv")

    base_name = os.path.splitext(os.path.basename(video_path))[0]
    csv_filename = f"csv/{base_name}.csv"

    csv_file = open(csv_filename, "w", newline="")
    csv_writer = csv.writer(csv_file)
    csv_writer.writerow(["Frame", "Time (s)", "X (px)", "Y (px)"])
    print(f"Saving CSV to: {csv_filename}")

# === Load Video ===
cap = cv2.VideoCapture(video_path)
if not cap.isOpened():
    print("Error: Could not open video.")
    exit()

width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps    = cap.get(cv2.CAP_PROP_FPS)
print(f"\n🎥 Video Info: {width}x{height} pixels | FPS: {fps:.2f}\n")

positions = []
frame_count = 0

# === Frame-by-frame tracking ===
while True:
    ret, frame = cap.read()
    if not ret:
        break
    frame_count += 1
    time_sec = frame_count / fps

    frame = cv2.resize(frame, (960, 540))
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    lower_yellow = np.array([25, 60, 100])
    upper_yellow = np.array([45, 255, 255])
    mask = cv2.inRange(hsv, lower_yellow, upper_yellow)
    mask = cv2.GaussianBlur(mask, (5, 5), 0)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if contours:
        c = max(contours, key=cv2.contourArea)
        (x, y), radius = cv2.minEnclosingCircle(c)
        if min_radius < radius < max_radius:
            positions.append((x, y))
            print(f"{frame_count:6d} | {time_sec:8.3f} | {int(x):7d} | {int(y):7d}")
            if save_csv:
                csv_writer.writerow([frame_count, f"{time_sec:.3f}", int(x), int(y)])
            cv2.circle(frame, (int(x), int(y)), int(radius), (0, 255, 0), 2)
        else:
            print(f"{frame_count:6d} | {time_sec:8.3f} | {'-':>7} | {'-':>7}")
    else:
        print(f"{frame_count:6d} | {time_sec:8.3f} | {'-':>7} | {'-':>7}")

    cv2.imshow("Ball Tracking", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
if save_csv:
    csv_file.close()

# === Plot Trajectory ===
if positions:
    xs, ys = zip(*positions)
    plt.figure(figsize=(8, 6))
    plt.plot(xs, ys, 'o-', color='lime', markersize=4)
    plt.gca().invert_yaxis()
    plt.title("Tennis Ball Trajectory (pixels)")
    plt.xlabel("X position (pixels)")
    plt.ylabel("Y position (pixels)")
    plt.grid(True)

    # === Save plot ===
    if save_plot:
        if not os.path.exists("plot"):
            os.makedirs("plot")
        plot_filename = f"plot/{base_name}.png"
        plt.savefig(plot_filename)
        print(f"Trajectory plot saved as: {plot_filename}")

    plt.show()
else:
    print("\nNo ball detected — adjust HSV range or lighting.")