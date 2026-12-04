# Face-Parsing Model (`models/faceparse/resnet18.onnx`)

- **Architecture**: BiSeNet v1 with ResNet18 backbone (`512x512` RGB input, 19 semantic classes).
- **Source**: [`yakhyo/face-parsing`](https://github.com/yakhyo/face-parsing) / [`yakhyo/uniface-weights`](https://huggingface.co/yakhyo/uniface-weights) (`parsing_resnet18.onnx`, 53.2 MB FP32).
- **Training Dataset**: CelebAMask-HQ (30,000 high-resolution portrait masks, 19 classes including `l_ear`, `r_ear`, `ear_r` earrings, `hair`, `skin`, `neck`, `eyebrows`, `eyes`, `lips`, `glasses`, `hat`).
- **License**: Implementation under **MIT License**; pretrained CelebAMask-HQ weights are for non-commercial / fan-tool / research use in accordance with CelebAMask-HQ terms.
- **Runtime**: Executed via `ai_device.create_session(..., allow_gpu=True)` (~20 ms on DirectML RTX 3060 Ti, ~81 ms on CPU).
