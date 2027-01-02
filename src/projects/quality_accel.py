"""Optional, single-device CUDA workspace. CPU remains the reference implementation."""

import ctypes
import os
import threading
import time

# CUDA stream, coefficients and workspace are process-wide, including during cancellation.
_workspace = threading.RLock()


class Accelerator:
    def __init__(self, mode):
        self.gpu = None
        self.probe = self.used = 0
        self.deferred = 0
        self.uuid = os.environ.get("QUALITY_GPU_UUID", "").encode()
        self.reason = "CPU" if mode == "cpu" else "未配置"
        if self.uuid and mode != "cpu":
            try:
                lib = ctypes.CDLL("/app/quality-gpu.so")
                lib.available.argtypes = [ctypes.c_char_p]
                lib.thumbnail.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
                lib.release_workspace.restype = None
                self.gpu = lib
                self.reason = ""
            except (OSError, AttributeError):
                self.reason = "组件不可用"

    def close(self):
        with _workspace:
            if self.gpu:
                self.gpu.release_workspace()

    def resize(self, pixels, width, height):
        if not self.gpu or width < 10 or height < 9 or max(width, height) > 16384:
            return None
        if len(pixels) != width * height * 3:
            return None
        with _workspace:
            now = time.monotonic()
            if now >= self.probe:
                if not self.gpu.available(self.uuid):
                    self.close()
                    self.reason = "资源避让"
                    self.probe = now + 10
                else:
                    self.probe = now + 0.5
                    self.reason = ""
            if self.reason:
                self.deferred += 1
                return None
            output = ctypes.create_string_buffer(72)
            if self.gpu.thumbnail(pixels, width, height, output):
                self.used += 1
                return output.raw
            self.reason = "计算回退"
            self.deferred += 1
            self.close()
            self.probe = now + 10
            return None
