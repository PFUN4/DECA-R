// CPU-only build of CenterPoint's iou3d_nms op: exposes boxes_iou_bev_cpu, the only function 3DMOTFormer calls.
#include <torch/extension.h>
#include "iou3d_cpu.h"
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("boxes_iou_bev_cpu", &boxes_iou_bev_cpu, "oriented boxes iou"); }
