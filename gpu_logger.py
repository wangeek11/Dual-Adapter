import csv, time, signal, threading
import pynvml as nv
import os
import torch

class GPU_MemoryLogger:
    """
    用法：
        logger = GPU_MemoryLogger(csv_path='gpu_memory.csv')
        logger.start()   # 开始后台线程记录
        ... 训练代码 ...
        logger.stop()    # 结束并 flush
    """
    def __init__(self, csv_path='gpu_memory.csv', device_id=0, interval=1.0):
        self.csv_path = csv_path
        self.device_id = device_id
        self.interval = interval
        self._stop = threading.Event()
        self._thread = None

        nv.nvmlInit()
        self.handle = nv.nvmlDeviceGetHandleByIndex(device_id)
        self.total = nv.nvmlDeviceGetMemoryInfo(self.handle).total

        # 写表头
        os.makedirs(os.path.dirname(self.csv_path), exist_ok=True)
        with open(self.csv_path, 'w', newline='') as f:
            csv.writer(f).writerow(['timestamp', 'pid', 'pid_used_MB',
                                    'card_used_MB', 'card_total_MB', 'ratio_percent'])

    def _log(self):
        pid = os.getpid()
        while not self._stop.is_set():
            info = nv.nvmlDeviceGetMemoryInfo(self.handle)
            card_used = info.used // 1024**2
            ratio = card_used / (self.total // 1024**2) * 100
            # 当前进程显存（PyTorch 视角）
            pid_used = torch.cuda.memory_allocated() // 1024**2
            with open(self.csv_path, 'a', newline='') as f:
                csv.writer(f).writerow([time.time(), pid, pid_used,
                                        card_used, self.total//1024**2, f'{ratio:.2f}'])
            time.sleep(self.interval)

    def start(self):
        self._thread = threading.Thread(target=self._log, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        self._thread.join()
        nv.nvmlShutdown()