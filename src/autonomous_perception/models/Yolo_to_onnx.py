import sys
import torch
import argparse
from pathlib import Path
import onnx
import onnxruntime

def parse_args():
    parser = argparse.ArgumentParser(description='Convert YOLOv11 PyTorch model to ONNX')
    parser.add_argument('--weights', type=str, default='yolo11n.pt', help='Path to PyTorch model')
    parser.add_argument('--img-size', nargs='+', type=int, default=[640, 640], help='Image size [height, width]')
    parser.add_argument('--batch-size', type=int, default=1, help='Batch size')
    parser.add_argument('--opset', type=int, default=12, help='ONNX opset version')
    parser.add_argument('--simplify', action='store_true', help='Simplify ONNX model')
    parser.add_argument('--dynamic', action='store_true', help='Enable dynamic axes')
    parser.add_argument('--output', type=str, default='', help='Output ONNX filename')
    return parser.parse_args()

def main():
    args = parse_args()
    
    print(f'Loading PyTorch model from {args.weights}...')
    
    # Determine if we're loading from local file or from ultralytics hub
    if args.weights.endswith('.pt'):
        try:
            # First try to load using ultralytics YOLO method if available
            from ultralytics import YOLO
            model = YOLO(args.weights)
            
            # Output filename
            output = args.output if args.output else Path(args.weights).with_suffix('.onnx')
            
            # Export to ONNX using built-in export function
            success = model.export(format='onnx', 
                                   imgsz=args.img_size,
                                   batch=args.batch_size,
                                   opset=args.opset,
                                   simplify=args.simplify,
                                   dynamic=args.dynamic)
            
            if success:
                print(f"Export success! ONNX model saved to {output}")
                return
            
        except (ImportError, Exception) as e:
            print(f"Couldn't use ultralytics YOLO export: {e}")
            print("Falling back to manual export...")
            
            # Fallback to manual export method
            # Load model
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            model = torch.load(args.weights, map_location=device)
            model = model['model'].float().to(device)
            model.eval()
            
            # Create dummy input
            dummy_input = torch.zeros(args.batch_size, 3, args.img_size[0], args.img_size[1]).to(device)
            
            # Output filename
            output = args.output if args.output else Path(args.weights).with_suffix('.onnx')
            
            # Input and output names
            input_names = ['input']
            output_names = ['output']
            
            # Dynamic axes if requested
            dynamic_axes = None
            if args.dynamic:
                dynamic_axes = {'input': {0: 'batch_size', 2: 'height', 3: 'width'},
                               'output': {0: 'batch_size'}}
            
            # Export to ONNX
            print(f'Exporting {args.weights} to {output}...')
            torch.onnx.export(model, 
                            dummy_input, 
                            output, 
                            verbose=False, 
                            opset_version=args.opset,
                            input_names=input_names,
                            output_names=output_names,
                            dynamic_axes=dynamic_axes)
            
            # Simplify model if requested
            if args.simplify:
                try:
                    import onnxsim
                    print(f'Simplifying {output}...')
                    model_onnx, check = onnxsim.simplify(output)
                    assert check, 'Simplified ONNX model could not be validated'
                    onnx.save(model_onnx, output)
                except Exception as e:
                    print(f"Simplification failed: {e}")
            
            print(f"Export complete! ONNX model saved to {output}")
    else:
        print("Error: Only .pt files are supported for conversion")
        return

if __name__ == '__main__':
    main()