#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import sys
import io
import tarfile
import shutil
import tempfile
import subprocess
import traceback
import gc
import numpy as np
import torch
from PIL import Image
from zim_encoder import ZIM_Encoder

# ================== CẤU HÌNH MÔI TRƯỜNG ==================
extra_paths = [
    r"C:\Users\lonovo\AppData\Local\Programs\Python\Python311\Lib\site-packages",
    r"C:\Users\lonovo\AppData\Roaming\Python\Python311\site-packages",
    r"C:\PythonLibs"
]
for p in extra_paths:
    if os.path.exists(p) and p not in sys.path:
        sys.path.append(p)

HADOOP_CMD = os.path.join(os.environ.get("HADOOP_HOME", r"C:\hadoop-3.3.0"), "bin", "hadoop.cmd")
HDFS_TAR_DIR = "/hadoop/image_shards"
HDFS_NPZ_OUT_DIR = "/hadoop/zim_results_npz"
ONNX_FILE = "zim_model.onnx"
BATCH_SIZE = 4 # Tăng tốc độ bằng cách xử lý nhiều ảnh cùng lúc

def hadoop_fs(*args):
    return subprocess.check_call([HADOOP_CMD, "fs", *args], shell=True)

def preprocess_image(img_bytes):
    """Tiền xử lý ảnh đơn lẻ trả về numpy array"""
    img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    if img.size != (1024, 1024):
        img = img.resize((1024, 1024))
    return np.transpose(np.asarray(img, dtype=np.float32) / 255.0, (2, 0, 1))

def main():
    if not os.path.exists(ONNX_FILE):
        sys.stderr.write(f"FATAL: Khong tim thay model {ONNX_FILE}\n")
        sys.exit(1)

    # Khởi tạo Encoder một lần duy nhất
    encoder = ZIM_Encoder(onnx_path=ONNX_FILE, use_cuda=torch.cuda.is_available(), verbose=False)
    workdir = tempfile.mkdtemp(prefix="zim_batch_map_")

    try:
        for raw in sys.stdin:
            line = raw.strip()
            if not line: continue
            
            hdfs_tar = line if line.startswith("/") else f"{HDFS_TAR_DIR}/{os.path.basename(line)}"
            shard_id = os.path.splitext(os.path.basename(hdfs_tar))[0]
            local_tar = os.path.join(workdir, f"{shard_id}.tar")
            results_dict = {}

            try:
                hadoop_fs("-get", "-f", hdfs_tar, local_tar)

                with tarfile.open(local_tar, "r:*") as tf:
                    batch_images = []
                    batch_names = []
                    
                    for m in tf:
                        if not m.isfile() or not m.name.lower().endswith(('.jpg', '.png', '.jpeg')):
                            continue
                        
                        f = tf.extractfile(m)
                        if not f: continue
                        
                        try:
                            # 1. Thu thập ảnh vào batch
                            batch_images.append(preprocess_image(f.read()))
                            batch_names.append(m.name)

                            # 2. Xử lý khi batch đầy
                            if len(batch_images) == BATCH_SIZE:
                                input_tensor = torch.from_numpy(np.stack(batch_images))
                                emb, _ = encoder(input_tensor)
                                
                                # Lưu kết quả
                                emb_np = emb.detach().cpu().numpy()
                                for i, name in enumerate(batch_names):
                                    results_dict[name] = emb_np[i]
                                
                                # Giải phóng bộ nhớ ngay lập tức
                                del input_tensor, emb, emb_np
                                batch_images, batch_names = [], []
                                if torch.cuda.is_available(): torch.cuda.empty_cache()

                        except Exception as img_err:
                            sys.stderr.write(f"Warning: Loi anh {m.name}: {str(img_err)}\n")

                    # 3. Xử lý nốt các ảnh dư thừa cuối batch
                    if batch_images:
                        input_tensor = torch.from_numpy(np.stack(batch_images))
                        emb, _ = encoder(input_tensor)
                        emb_np = emb.detach().cpu().numpy()
                        for i, name in enumerate(batch_names):
                            results_dict[name] = emb_np[i]
                        del input_tensor, emb, emb_np

                # BƯỚC 3: Lưu và Upload NPZ
                if results_dict:
                    local_npz = os.path.join(workdir, f"{shard_id}.npz")
                    np.savez_compressed(local_npz, **results_dict)
                    
                    hdfs_npz_path = f"{HDFS_NPZ_OUT_DIR}/{shard_id}.npz"
                    hadoop_fs("-mkdir", "-p", HDFS_NPZ_OUT_DIR)
                    hadoop_fs("-put", "-f", local_npz, hdfs_npz_path)
                    print(f"NPZ_PATH\t{hdfs_npz_path}")

            except Exception:
                sys.stderr.write(f"ERROR: Shard {shard_id} that bai: {traceback.format_exc()}\n")
            finally:
                # Dọn dẹp mạnh mẽ sau mỗi Shard
                if os.path.exists(local_tar): os.remove(local_tar)
                results_dict.clear()
                gc.collect()

    finally:
        shutil.rmtree(workdir, ignore_errors=True)

if __name__ == "__main__":
    main()