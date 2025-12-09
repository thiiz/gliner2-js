#!/usr/bin/env python3
"""
Export GLiNER2 model to ONNX format for use with the Node.js library.

Usage:
    # First install dependencies:
    pip install torch onnx onnxruntime safetensors transformers gliner gliner2

    # Then run:
    python scripts/export_onnx.py --model fastino/gliner2-base-v1 --output ./gliner2-js/models
"""

import argparse
import json
import os
from pathlib import Path

try:
    import torch
except ImportError:
    print("ERROR: PyTorch not installed. Run:")
    print("  pip install torch onnx onnxruntime safetensors transformers gliner gliner2")
    exit(1)

from gliner2 import GLiNER2


def export_to_onnx(model_name: str, output_dir: str, opset_version: int = 14):
    """
    Export a GLiNER2 model to ONNX format.
    
    Args:
        model_name: HuggingFace model name or local path
        output_dir: Directory to save the ONNX model and tokenizer
        opset_version: ONNX opset version (default: 14)
    """
    print(f"Loading model: {model_name}")
    model = GLiNER2.from_pretrained(model_name)
    model.eval()
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Get the encoder model
    encoder = model.encoder
    encoder.eval()
    
    # Get tokenizer
    tokenizer = model.processor.tokenizer
    
    # Create dummy inputs for tracing
    dummy_text = "This is a test sentence for ONNX export."
    inputs = tokenizer(
        dummy_text,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=512
    )
    
    input_ids = inputs["input_ids"]
    attention_mask = inputs["attention_mask"]
    
    print(f"Input shape: {input_ids.shape}")
    
    # Define dynamic axes for variable sequence length
    dynamic_axes = {
        "input_ids": {0: "batch_size", 1: "sequence_length"},
        "attention_mask": {0: "batch_size", 1: "sequence_length"},
        "last_hidden_state": {0: "batch_size", 1: "sequence_length"},
    }
    
    # Export to ONNX using legacy mode (faster than dynamo-based export)
    onnx_path = output_path / "model.onnx"
    print(f"Exporting to ONNX: {onnx_path}")
    
    with torch.no_grad():
        torch.onnx.export(
            encoder,
            (input_ids, attention_mask),
            str(onnx_path),
            input_names=["input_ids", "attention_mask"],
            output_names=["last_hidden_state"],
            dynamic_axes=dynamic_axes,
            opset_version=opset_version,
            do_constant_folding=True,
            export_params=True,
            dynamo=False,  # Use legacy export for faster conversion
        )
    
    print(f"ONNX model saved to: {onnx_path}")
    
    # Save tokenizer
    tokenizer_path = output_path / "tokenizer.json"
    print(f"Saving tokenizer to: {tokenizer_path}")
    tokenizer.save_pretrained(str(output_path))
    
    # Also save the vocab as a simple JSON for the JS tokenizer
    vocab_path = output_path / "vocab.json"
    if hasattr(tokenizer, "vocab"):
        with open(vocab_path, "w", encoding="utf-8") as f:
            json.dump(tokenizer.vocab, f, ensure_ascii=False, indent=2)
        print(f"Vocab saved to: {vocab_path}")
    
    # Save model config
    config = {
        "model_name": model_name,
        "max_width": model.max_width,
        "hidden_size": encoder.config.hidden_size,
        "vocab_size": len(tokenizer),
        "special_tokens": {
            "pad_token": tokenizer.pad_token,
            "unk_token": tokenizer.unk_token,
            "cls_token": tokenizer.cls_token,
            "sep_token": tokenizer.sep_token,
        }
    }
    
    config_path = output_path / "config.json"
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)
    print(f"Config saved to: {config_path}")
    
    # Verify the ONNX model
    print("\nVerifying ONNX model...")
    import onnx
    import onnxruntime as ort
    
    # Check model validity
    onnx_model = onnx.load(str(onnx_path))
    onnx.checker.check_model(onnx_model)
    print("✓ ONNX model is valid")
    
    # Test inference
    session = ort.InferenceSession(str(onnx_path))
    outputs = session.run(
        None,
        {
            "input_ids": input_ids.numpy(),
            "attention_mask": attention_mask.numpy(),
        }
    )
    
    print(f"✓ ONNX inference successful, output shape: {outputs[0].shape}")
    
    # Compare with PyTorch output
    with torch.no_grad():
        torch_output = encoder(input_ids, attention_mask).last_hidden_state.numpy()
    
    max_diff = abs(outputs[0] - torch_output).max()
    print(f"✓ Max difference from PyTorch: {max_diff:.6f}")
    
    if max_diff < 1e-4:
        print("✓ Outputs match within tolerance")
    else:
        print("⚠ Warning: Outputs have larger than expected difference")
    
    print(f"\n✅ Export complete! Files saved to: {output_path}")
    print("\nTo use in Node.js:")
    print(f"  const extractor = await GLiNER2.fromPretrained('{output_path}');")


def main():
    parser = argparse.ArgumentParser(description="Export GLiNER2 to ONNX")
    parser.add_argument(
        "--model",
        type=str,
        default="fastino/gliner2-base-v1",
        help="HuggingFace model name or local path"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="./gliner2-js/models/gliner2-base",
        help="Output directory for ONNX model"
    )
    parser.add_argument(
        "--opset",
        type=int,
        default=14,
        help="ONNX opset version"
    )
    
    args = parser.parse_args()
    export_to_onnx(args.model, args.output, args.opset)


if __name__ == "__main__":
    main()
