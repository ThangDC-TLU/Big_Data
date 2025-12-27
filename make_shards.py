#!/usr/bin/env python3
"""
Tạo tar shards từ thư mục ảnh local.
Usage:
    python3 make_shards.py <local_images_dir> <out_shards_dir> [max_MB]
Example:
    python3 make_shards.py ./images ./shards 128
"""
import os
import sys
import tarfile

def make_shards(src_dir, out_dir, max_bytes=128*1024*1024):
    os.makedirs(out_dir, exist_ok=True)
    files = []
    for root, _, filenames in os.walk(src_dir):
        for fn in filenames:
            if fn.lower().endswith(('.jpg','.jpeg','.png','.bmp','.webp')):
                files.append(os.path.join(root, fn))
    files.sort()
    shard_i = 0
    i = 0
    n = len(files)
    while i < n:
        size = 0
        shard_files = []
        while i < n and (size < max_bytes or not shard_files):
            f = files[i]
            size += os.path.getsize(f)
            shard_files.append(f)
            i += 1
        shard_name = os.path.join(out_dir, f"shard_{shard_i:05d}.tar")
        with tarfile.open(shard_name, "w") as tar:
            for f in shard_files:
                arcname = os.path.relpath(f, src_dir)
                tar.add(f, arcname=arcname)
        print("Wrote", shard_name)
        shard_i += 1

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python3 make_shards.py <local_images_dir> <out_shards_dir> [max_MB]")
        sys.exit(1)
    src = sys.argv[1]
    out = sys.argv[2]
    mb = int(sys.argv[3]) if len(sys.argv) > 3 else 128
    make_shards(src, out, max_bytes=mb * 1024 * 1024)