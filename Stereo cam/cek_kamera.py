import cv2

COMBOS = [(3840, 1080), (2560, 720), (1280, 480), (1920, 1080), (1280, 720), (3840, 2160)]

for idx in range(5):
    cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap.release()
        continue
    print(f"\n=== indeks {idx} ===")
    saved = False
    for mjpg in (True, False):
        for w, h in COMBOS:
            if mjpg:
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
            frame = None
            for _ in range(6):
                ok, f = cap.read()
                if ok and f is not None:
                    frame = f
            if frame is None:
                continue
            fh, fw = frame.shape[:2]
            print(f"  minta {w}x{h} MJPG={mjpg} -> dapat {fw}x{fh}")
            if not saved:
                cv2.imwrite(f"snap_indeks{idx}.png", cv2.resize(frame, None, fx=0.3, fy=0.3))
                saved = True
    cap.release()
print("\nSelesai. Buka file snap_indeks*.png")