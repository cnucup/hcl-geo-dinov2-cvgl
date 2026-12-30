import os
import sys
import random
import errno
import time
import torch
import numpy as np
from datetime import timedelta

class AverageMeter:
    """
    Computes and stores the average and current value
    """

    def __init__(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val):
        self.val = val
        self.sum += val
        self.count += 1
        self.avg = self.sum / self.count

def setup_system(seed, cudnn_benchmark=True, cudnn_deterministic=True) -> None:
    '''
    Set seeds for for reproducible training
    '''
    # python
    random.seed(seed)
    
    # numpy
    np.random.seed(seed)
    
    # pytorch
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = cudnn_benchmark
        torch.backends.cudnn.deterministic = cudnn_deterministic
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        if hasattr(torch, 'set_float32_matmul_precision'):
            torch.set_float32_matmul_precision('high')
      
        
def mkdir_if_missing(dir_path):
    try:
        os.makedirs(dir_path)
    except OSError as e:
        if e.errno != errno.EEXIST:
            raise

class Logger(object):
    def __init__(self, fpath=None):
        self.console = sys.stdout
        self.file = None
        if fpath is not None:
            mkdir_if_missing(os.path.dirname(fpath))
            self.file = open(fpath, 'a', buffering=1, encoding='utf-8')

    def __del__(self):
        self.close()

    def __enter__(self):
        pass

    def __exit__(self, *args):
        self.close()

    def write(self, msg):
        self.console.write(msg)
        if self.file is not None:
            self.file.write(msg)
        if '\n' in msg:
            self.flush()

    def flush(self):
        try:
            self.console.flush()
        except Exception:
            pass
        if self.file is not None and not self.file.closed:
            try:
                self.file.flush()
                os.fsync(self.file.fileno())
            except Exception:
                pass

    def isatty(self):
        return getattr(self.console, 'isatty', lambda: False)()

    def close(self):
        self.flush()
        if self.file is not None and not self.file.closed:
            self.file.close()


def append_metrics_csv(model_path, row_dict):
    """Append a single epoch's metrics (epoch, train_loss, lr, R@1, etc.) to metrics.csv and flush to Drive immediately."""
    import csv
    csv_path = os.path.join(model_path, 'metrics.csv')
    file_exists = os.path.exists(csv_path) and os.path.getsize(csv_path) > 0
    fieldnames = list(row_dict.keys())
    with open(csv_path, 'a', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row_dict)
        f.flush()
        try:
            os.fsync(f.fileno())
        except Exception:
            pass


def resolve_gps_dict_path(gps_dict_path, data_folder='', model_path=''):
    """Locate gps_dict.pkl automatically if --gps_dict_path was not exported to the shell environment."""
    candidates = []
    if gps_dict_path:
        candidates.append(gps_dict_path)
    if data_folder:
        candidates.append(os.path.join(data_folder, 'gps_dict.pkl'))
        candidates.append(os.path.join(data_folder, 'cvusa_gps_dict.pkl'))
    if model_path:
        parent = os.path.dirname(model_path.rstrip('/\\'))
        candidates.append(os.path.join(model_path, 'gps_dict.pkl'))
        candidates.append(os.path.join(model_path, 'cvusa_gps_dict.pkl'))
        candidates.append(os.path.join(parent, 'gps_dict.pkl'))
        candidates.append(os.path.join(parent, 'cvusa_gps_dict.pkl'))
    candidates.extend([
        '/content/dataset/cvusa/gps_dict.pkl',
        '/content/drive/MyDrive/cmp784_project/HCL_Geo_runs/cvusa_gps_dict.pkl',
        '/content/drive/MyDrive/cmp784_project/HCL_Geo_runs/gps_dict.pkl',
        '/content/drive/MyDrive/HCL_Geo_runs/cvusa_gps_dict.pkl',
        '/content/drive/MyDrive/datasets/cvusa_gps_dict.pkl',
    ])
    for path in candidates:
        if path and os.path.exists(path):
            return path
    return gps_dict_path


def sec_to_min(seconds):
    
    seconds = int(seconds)
    minutes = seconds // 60
    seconds_remaining = seconds % 60
    
    if seconds_remaining < 10:
        seconds_remaining = '0{}'.format(seconds_remaining)
    
    return '{}:{}'.format(minutes, seconds_remaining)

def sec_to_time(seconds):
    return "{:0>8}".format(str(timedelta(seconds=int(seconds))))

def print_time_stats(t_train_start, t_epoch_start, epochs_remaining, steps_per_epoch):
    
    elapsed_time = time.time() - t_train_start
    speed_epoch = time.time() - t_epoch_start 
    speed_batch = speed_epoch / steps_per_epoch
    eta = speed_epoch * epochs_remaining
        
    print("Elapsed {}, {} time/epoch, {:.2f} s/batch, remaining {}".format(
                sec_to_time(elapsed_time), sec_to_time(speed_epoch), speed_batch, sec_to_time(eta)))


def save_checkpoint_atomic(model_path, epoch, model, optimizer, scheduler=None, scaler=None, best_score=0.0, sim_dict=None):
    ckpt_path = os.path.join(model_path, 'last_checkpoint.pth')
    tmp_path = os.path.join(model_path, 'last_checkpoint.tmp.pth')
    model_state = model.module.state_dict() if hasattr(model, 'module') else model.state_dict()
    state = {
        'epoch': epoch,
        'model_state_dict': model_state,
        'optimizer_state_dict': optimizer.state_dict() if optimizer is not None else None,
        'scheduler_state_dict': scheduler.state_dict() if scheduler is not None else None,
        'scaler_state_dict': scaler.state_dict() if scaler is not None else None,
        'best_score': best_score,
        'sim_dict': sim_dict,
    }
    torch.save(state, tmp_path)
    os.replace(tmp_path, ckpt_path)


def load_resume_checkpoint(model_path, model, optimizer, scheduler=None, scaler=None, sim_dict=None, device='cuda', steps_per_epoch=None):
    ckpt_path = os.path.join(model_path, 'last_checkpoint.pth')
    if not os.path.exists(ckpt_path):
        return 0, 0.0, sim_dict
    print(f"\n[Auto-Resume] Found checkpoint at {ckpt_path}. Restoring training state...")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    target_model = model.module if hasattr(model, 'module') else model
    target_model.load_state_dict(ckpt['model_state_dict'], strict=True)
    if optimizer is not None and ckpt.get('optimizer_state_dict') is not None:
        optimizer.load_state_dict(ckpt['optimizer_state_dict'])
    start_epoch = ckpt.get('epoch', 0)
    if scheduler is not None and ckpt.get('scheduler_state_dict') is not None:
        scheduler.load_state_dict(ckpt['scheduler_state_dict'])
        if steps_per_epoch is not None:
            expected_step = start_epoch * steps_per_epoch
            if abs(scheduler.last_epoch - expected_step) > steps_per_epoch:
                print(f"[Auto-Resume] Batch size changed: adjusting scheduler step from {scheduler.last_epoch} to {expected_step}")
                scheduler.last_epoch = expected_step
    if scaler is not None and ckpt.get('scaler_state_dict') is not None:
        scaler.load_state_dict(ckpt['scaler_state_dict'])
    best_score = ckpt.get('best_score', 0.0)
    if ckpt.get('sim_dict') is not None:
        sim_dict = ckpt['sim_dict']
    print(f"[Auto-Resume] Resumed at Epoch {start_epoch} (Best Score so far: {best_score:.4f})")
    return start_epoch, best_score, sim_dict

    
