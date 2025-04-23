# SAM2 PyTorch to ONNX Converter

This tool converts SAM2 (Segment Anything Model 2) PyTorch models to ONNX format for deployment.

## Requirements

- PyTorch
- ONNX
- SAM2 package

## About SAM2

The SAM2 implementation in this repository is based on the original [SAM2](https://github.com/facebookresearch/sam2) with modifications to improve ONNX-to-TensorRT export compatibility. The main modification is replacing `torch.repeat_interleave` with `torch.tile` in the mask decoder to ensure proper TensorRT export.

## Supported Models

- sam2.1_hiera_tiny
- sam2.1_hiera_small
- sam2.1_hiera_large
- sam2.1_hiera_base_plus

## Usage

```bash
python export_sam2_onnx.py <model_type> <checkpoint_path> [options]
```

### Simplify onnx model(optional)
```bash
pip install onnxsim
onnxsim encoder.onnx encoder.onnx
onnxsim decoder.onnx decoder.onnx
```

### Required Arguments

- `model_type`: Type of SAM2 model to export
  - Choices: sam2.1_hiera_tiny, sam2.1_hiera_small, sam2.1_hiera_large, sam2.1_hiera_base_plus
- `checkpoint_path`: Path to the PyTorch model checkpoint file

### Optional Arguments

- `--output-dir`: Directory to save exported ONNX models (default: ./output)

### Example

```bash
# Basic usage
python export_sam2_onnx.py sam2.1_hiera_base_plus /path/to/checkpoint.pt

# With custom output directory
python export_sam2_onnx.py sam2.1_hiera_base_plus /path/to/checkpoint.pt --output-dir ./onnx_models
```

## Output Files

The converter will generate two ONNX files in the specified output directory:

- `<model_type>_encoder.onnx`: Encoder model for image feature extraction
- `<model_type>_decoder.onnx`: Decoder model for mask prediction

## Notes

- The converter supports dynamic batch size for both encoder and decoder
- The decoder supports dynamic number of input points
- The output directory will be created automatically if it doesn't exist

