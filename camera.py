# camera.py
import cv2
import threading
import time
import os
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")



class PrecisionCamera:
    """
    Threaded, zero-latency camera stream for real-time rep tracking.
    Captures video in a dedicated background thread so frame processing
    delays never cause skipped reps or lagging motion tracking.
    """
    def __init__(self, camera_idx=0, width=1280, height=720, fps=30):
        self.cap = None
        self.ret = False
        self.frame = None
        self.running = False
        self.lock = threading.Lock()

        # On Windows, try CAP_DSHOW first, then CAP_ANY
        backends = [cv2.CAP_DSHOW, cv2.CAP_ANY] if os.name == 'nt' else [cv2.CAP_ANY]
        indices = [camera_idx]
        for idx in range(3):
            if idx not in indices:
                indices.append(idx)

        camera_found = False
        for idx in indices:
            for b_idx, backend in enumerate(backends):
                cap = cv2.VideoCapture(idx, backend)
                if not cap.isOpened():
                    cap.release()
                    continue

                cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
                cap.set(cv2.CAP_PROP_FPS, fps)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

                # Warmup: try reading frames up to 15 times (~0.75s)
                valid = False
                test_frame = None
                for _ in range(15):
                    r, f = cap.read()
                    if r and f is not None and f.size > 0:
                        valid = True
                        test_frame = f
                        break
                    time.sleep(0.05)

                if valid:
                    self.cap = cap
                    self.ret = True
                    self.frame = test_frame
                    camera_found = True
                    break
                else:
                    cap.release()

            if camera_found:
                break

        if not camera_found or self.cap is None:
            print("⚠️ Warning: No active camera feed could be initialized.")
            return

        self.running = True
        self.thread = threading.Thread(target=self._capture_loop, daemon=True)
        self.thread.start()

    def _capture_loop(self):
        """Continuously pulls newest frame from sensor into RAM."""
        while self.running and self.cap and self.cap.isOpened():
            ret, frame = self.cap.read()
            if ret and frame is not None:
                with self.lock:
                    self.ret = ret
                    self.frame = frame
            else:
                time.sleep(0.005)

    def read(self):
        """Returns the latest captured frame instantly."""
        # Wait up to 1.0s if frame is temporarily None during startup
        start_wait = time.time()
        while self.running and self.frame is None and (time.time() - start_wait) < 1.0:
            time.sleep(0.02)

        with self.lock:
            if self.frame is None or not self.ret:
                return False, None
            return self.ret, self.frame.copy()

    def release(self):
        """Releases hardware cleanly."""
        self.running = False
        if hasattr(self, 'thread') and self.thread and self.thread.is_alive():
            self.thread.join(timeout=1.0)
        if self.cap and self.cap.isOpened():
            self.cap.release()
            self.cap = None


def init_camera(camera_idx=0, width=1280, height=720, fps=30):
    """Factory function matching project architecture."""
    cam = PrecisionCamera(camera_idx=camera_idx, width=width, height=height, fps=fps)
    if cam.cap is not None and cam.running:
        print(f"📷 High-Precision Camera Ready ({width}x{height} @ {fps} FPS)")
    else:
        print("❌ Camera initialization failed. Check device connection or camera permissions.")
    return cam