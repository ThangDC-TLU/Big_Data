#!/usr/bin/env python3
"""
ZIM encoder wrapper for ONNX Runtime.

- Đọc model ONNX của ZIM (image encoder).
- Dùng được trên CPU hoặc CUDA (nếu cài onnxruntime-gpu).
- Thiết kế để import từ mapper/reducer:
    from zim_encoder import ZIM_Encoder

- Model ViT-B: giả định input là (B, 3, 1024, 1024).
"""

from typing import Any, Tuple

import numpy as np
import torch
import onnxruntime


def np2tensor(np_array: np.ndarray, device: torch.device) -> torch.Tensor:
    """Convert numpy array -> torch.Tensor trên device chỉ định."""
    return torch.from_numpy(np_array).to(device)


def tensor2np(torch_tensor: torch.Tensor) -> np.ndarray:
    """Convert torch.Tensor -> numpy array (luôn đưa về CPU trước)."""
    return torch_tensor.detach().cpu().numpy()


class ZIM_Encoder:
    def __init__(
        self,
        onnx_path: str,
        num_threads: int = 8,
        use_cuda: bool = False,
        device_id: int = 0,
        verbose: bool = True,
    ):
        """
        onnx_path: đường dẫn tới file .onnx của image encoder ZIM
        num_threads: số thread cho onnxruntime
        use_cuda: nếu True sẽ cố gắng dùng CUDAExecutionProvider
        device_id: GPU id (nếu dùng CUDA)
        verbose: in thông tin input/output của model
        """
        self.onnx_path = onnx_path

        session_options = onnxruntime.SessionOptions()
        session_options.intra_op_num_threads = num_threads
        session_options.inter_op_num_threads = num_threads

        # Mặc định luôn có CPU provider
        providers = ["CPUExecutionProvider"]
        provider_options = []

        if use_cuda:
            # Thử thêm CUDA provider (nếu đã cài onnxruntime-gpu + có CUDA)
            try:
                providers.insert(0, "CUDAExecutionProvider")
                provider_options.insert(0, {"device_id": device_id})
                if verbose:
                    print(f"[ZIM_Encoder] Trying CUDAExecutionProvider on device {device_id}")
            except Exception as e:
                if verbose:
                    print(f"[ZIM_Encoder] Cannot enable CUDAExecutionProvider, fallback to CPU. Reason: {e}")

        # Khởi tạo session
        self.ort_session = onnxruntime.InferenceSession(
            onnx_path,
            sess_options=session_options,
            providers=providers,
            provider_options=provider_options if provider_options else None,
        )

        # Lưu lại tên input chính (lấy input đầu tiên)
        inputs = self.ort_session.get_inputs()
        if len(inputs) == 0:
            raise RuntimeError("ONNX model has no inputs.")
        self.input_name = inputs[0].name

        if verbose:
            print(f"[ZIM_Encoder] Using input name: {self.input_name}")
            print("[ZIM_Encoder] Model outputs:")
            for i, out in enumerate(self.ort_session.get_outputs()):
                print(f"  #{i}: name={out.name}, shape={out.shape}, type={out.type}")

    def forward(
        self,
        image: torch.Tensor,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """
        image: torch.Tensor shape (B, 3, 1024, 1024) trên CPU hoặc GPU
        returns: (image_embeddings, (feat_D0, feat_D1, feat_D2))

        Lưu ý:
        - Hàm này giả định model ONNX trả về 4 output:
          [0] image_embeddings
          [1] feat_D0
          [2] feat_D1
          [3] feat_D2
        """
        if not isinstance(image, torch.Tensor):
            raise TypeError("image must be a torch.Tensor")

        if image.ndim != 4 or image.shape[1] != 3 or image.shape[2] != 1024 or image.shape[3] != 1024:
            raise ValueError(
                f"Expected image shape (B, 3, 1024, 1024) but got {tuple(image.shape)}. "
                "Hãy chắc chắn đã resize/normalize đúng trước khi gọi encoder."
            )

        device = image.device

        # Chuẩn bị numpy input (luôn về CPU)
        image_np = tensor2np(image)
        ort_inputs = {self.input_name: image_np}

        # Chạy ONNX inference
        outputs = self.ort_session.run(None, ort_inputs)

        if len(outputs) != 4:
            raise RuntimeError(
                f"Expected 4 outputs (image_embeddings, feat_D0, feat_D1, feat_D2) but got {len(outputs)}. "
                "Kiểm tra lại model ONNX hoặc chỉnh lại wrapper cho đúng số output."
            )

        image_embeddings_np, feat_D0_np, feat_D1_np, feat_D2_np = outputs

        # Convert ngược về torch.Tensor trên device ban đầu
        image_embeddings = np2tensor(image_embeddings_np, device)
        feat_D0 = np2tensor(feat_D0_np, device)
        feat_D1 = np2tensor(feat_D1_np, device)
        feat_D2 = np2tensor(feat_D2_np, device)

        return image_embeddings, (feat_D0, feat_D1, feat_D2)

    def __call__(self, *args, **kwargs) -> Any:
        return self.forward(*args, **kwargs)