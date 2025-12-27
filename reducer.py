#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import sys
import os
import io # Đã bổ sung import này
import subprocess
import numpy as np
import tempfile
import shutil
from datetime import datetime

# Ép kiểu stdout và stderr sử dụng UTF-8 để in được tiếng Việt trên Windows/Hadoop
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

# ================== CẤU HÌNH HỆ THỐNG ==================
HADOOP_HOME = os.environ.get("HADOOP_HOME", r"C:\hadoop-3.3.0")
HADOOP_CMD = os.path.join(HADOOP_HOME, "bin", "hadoop.cmd")
HDFS_REPORT_DIR = "/hadoop/reports/zim_evaluation"

def hadoop_fs(*args):
    """Thực thi lệnh shell HDFS"""
    cmd = [HADOOP_CMD, "fs", *args]
    try:
        subprocess.check_call(cmd, shell=True)
    except subprocess.CalledProcessError as e:
        sys.stderr.write(f"Reducer HDFS Error: {e}\n")

def calculate_cosine_similarity(vec_a, vec_b):
    """
    Tính độ tương đồng Cosine giữa hai vector:
    $$\text{Similarity} = \frac{\mathbf{A} \cdot \mathbf{B}}{\|\mathbf{A}\| \|\mathbf{B}\|}$$
    """
    dot_product = np.dot(vec_a, vec_b)
    norm_a = np.linalg.norm(vec_a)
    norm_b = np.linalg.norm(vec_b)
    return dot_product / (norm_a * norm_b + 1e-8)

def main():
    all_embeddings = []
    workdir = tempfile.mkdtemp(prefix="zim_red_final_")

    try:
        # BƯỚC 1: Thu thập toàn bộ dữ liệu từ các file .npz (Mapper gửi sang)
        for line in sys.stdin:
            line = line.strip()
            if not line: continue
            
            try:
                # Phân tách Key-Value từ Shuffle & Sort (NPZ_PATH \t path)
                parts = line.split("\t")
                if len(parts) < 2: continue
                hdfs_npz_path = parts[1]
                
                local_npz = os.path.join(workdir, os.path.basename(hdfs_npz_path))
                hadoop_fs("-get", "-f", hdfs_npz_path, local_npz)

                with np.load(local_npz) as data:
                    for img_name in data.files:
                        all_embeddings.append((img_name, data[img_name].flatten()))
                
                if os.path.exists(local_npz): os.remove(local_npz)
            except Exception as e:
                sys.stderr.write(f"Lỗi khi xử lý file NPZ: {str(e)}\n")

        if not all_embeddings:
            sys.stderr.write("Không tìm thấy dữ liệu để xử lý.\n")
            return

        # BƯỚC 2: Phân tích thống kê & Tính toán Global Centroid
        feature_matrix = np.array([item[1] for item in all_embeddings])
        global_centroid = np.mean(feature_matrix, axis=0)
        
        total_mean = np.mean(feature_matrix)
        total_std = np.std(feature_matrix)
        threshold = 0.7  # Ngưỡng tin cậy đánh giá đặc trưng ViT-B

        # BƯỚC 3: Xây dựng nội dung báo cáo
        report = []
        report.append("="*80)
        report.append(f"HỆ THỐNG ĐÁNH GIÁ ĐỘ TIN CẬY IMAGE ENCODER (ViT-B)")
        report.append(f"Thời gian tạo báo cáo: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report.append("="*80)
        report.append(f"{'IMAGE NAME':<50} | {'RELIABILITY SCORE':<20}")
        report.append("-"*80)

        reliable_count = 0
        for img_name, emb_vector in all_embeddings:
            score = calculate_cosine_similarity(emb_vector, global_centroid)
            status = "OK" if score >= threshold else "LOW_CONFIDENCE"
            if score >= threshold: reliable_count += 1
            report.append(f"{img_name:<50} | {score:.4f} [{status}]")

        summary = [
            "-"*80,
            "TỔNG KẾT THỐNG KÊ:",
            f"- Tổng số lượng ảnh: {len(all_embeddings)}",
            f"- Giá trị trung bình Embedding (Mean): {total_mean:.6f}",
            f"- Độ lệch chuẩn Embedding (Std): {total_std:.6f}",
            f"- Số lượng ảnh đạt chuẩn (>{threshold}): {reliable_count}",
            f"- Tỷ lệ tin cậy toàn hệ thống: {(reliable_count/len(all_embeddings))*100:.2f}%",
            "="*80
        ]
        report.extend(summary)

        # BƯỚC 4: Lưu báo cáo vào HDFS
        final_report_str = "\n".join(report)
        local_report_file = os.path.join(workdir, "zim_reliability_report.txt")
        
        with open(local_report_file, "w", encoding="utf-8") as f:
            f.write(final_report_str)

        hadoop_fs("-mkdir", "-p", HDFS_REPORT_DIR)
        hadoop_fs("-put", "-f", local_report_file, f"{HDFS_REPORT_DIR}/reliability_report.txt")

        # BƯỚC 5: Xuất ra stdout để ghi vào thư mục output của Job
        print(final_report_str)

    finally:
        shutil.rmtree(workdir, ignore_errors=True)

if __name__ == "__main__":
    main()