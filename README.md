# edgetam.cpp

C++14 / ggml inference and interactive labeling assistant for **EdgeTAM** (RepViT + FPN + Spatial Perceiver + SAM2-style visual tracker).

## Structure

- [edgetam.h](edgetam.h), [edgetam.cpp](edgetam.cpp) — Core EdgeTAM library (`libedgetam.a`)
- [examples/edgetam_label.cpp](examples/edgetam_label.cpp) — Interactive YOLO box-labeling GUI (`edgetam_label`)
- [examples/profile_edgetam.cpp](examples/profile_edgetam.cpp) — Per-stage RepViT+FPN latency profiler (`edgetam_profile`)
- [examples/quantize.cpp](examples/quantize.cpp) — Weight quantization tool (`edgetam_quantize`)
- [convert_edgetam_to_ggml.py](convert_edgetam_to_ggml.py), [ggml_writer.py](ggml_writer.py) — Convert EdgeTAM checkpoints to `.ggml`

## Build

```bash
mkdir -p build && cd build
cmake ..
make -j$(nproc)
```

## Run

```bash
./build/examples/edgetam_label --model models/edgetam_q8_0.ggml --images-dir dataset
./build/examples/edgetam_profile --model models/edgetam_q8_0.ggml --image dataset/cuc-lanh_f000001_0.04s.jpg
```
