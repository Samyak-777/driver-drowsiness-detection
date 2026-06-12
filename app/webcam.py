import cv2
import threading
import queue

class WebcamStream:
    """
    Phase 10: Multi-threading logic. Thread 1 -> Camera.
    Avoids buffer lag inherent to standard cv2.VideoCapture blocking loop.
    """
    def __init__(self, src=0):
        self.stream = cv2.VideoCapture(src)
        self.q = queue.Queue(maxsize=3)
        self.stopped = False
        
        # Start capture thread
        self.thread = threading.Thread(target=self.update, daemon=True)
        self.thread.start()

    def update(self):
        while not self.stopped:
            if not self.stream.isOpened():
                continue
                
            ret, frame = self.stream.read()
            if not ret:
                continue

            # Keep queue fresh by tossing old frames
            if self.q.full():
                try: self.q.get_nowait()
                except queue.Empty: pass
                
            self.q.put(frame)

    def read(self):
        try:
            return True, self.q.get(timeout=0.5)
        except queue.Empty:
            return False, None

    def stop(self):
        self.stopped = True
        self.thread.join()
        self.stream.release()
