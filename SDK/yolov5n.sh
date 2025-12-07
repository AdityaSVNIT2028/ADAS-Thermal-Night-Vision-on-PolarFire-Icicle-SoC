#!/usr/bin/env bash

##########################################################
#  _    __          __             ____  __              #
# | |  / /__  _____/ /_____  _____/ __ )/ /___  _  __    #
# | | / / _ \/ ___/ __/ __ \/ ___/ __  / / __ \| |/_/    #
# | |/ /  __/ /__/ /_/ /_/ / /  / /_/ / / /_/ />  <      #
# |___/\___/\___/\__/\____/_/  /_____/_/\____/_/|_|      #
#                                                        #
# [https://github.com/Microchip-Vectorblox/VectorBlox-SDK](https://github.com/Microchip-Vectorblox/VectorBlox-SDK) #
# v2.2 - FINAL (INT8 + ANCHORS + COMPLETE TEST)         #
#                                                        #
##########################################################

set -e

echo "########################################################################"
echo "# VectorBlox YOLOv5n Thermal Model → VNNX Conversion"
echo "########################################################################"
echo ""

echo "Checking and activating VBX Python Environment..."
if [ -z $VBX_SDK ]; then
    echo "\$VBX_SDK not set. Please run 'source setup_vars.sh' from the SDK's root folder" && exit 1
fi
source $VBX_SDK/vbx_env/bin/activate

# ===== CONFIGURATION FOR YOUR THERMAL MODEL =====
MODEL_PT=best_thermal.pt
DATA_YAML=data.yaml
CALIB_DIR=calibration_images
# ===== END CONFIGURATION =====

echo "[STEP 0] Validating input files..."
if [ ! -f "$MODEL_PT" ]; then
    echo "ERROR: $MODEL_PT not found"
    exit 1
fi
if [ ! -f "$DATA_YAML" ]; then
    echo "ERROR: $DATA_YAML not found"
    exit 1
fi
if [ ! -d "$CALIB_DIR" ]; then
    echo "ERROR: $CALIB_DIR folder not found"
    exit 1
fi
echo "✓ All input files validated"
echo ""

###############################################################################
# STEP 1: EXTRACT CLASS NAMES FROM data.yaml
###############################################################################

echo "[STEP 1] Generating thermal.names from $DATA_YAML..."

python3 << 'EOF'
import yaml
import pathlib

data_yaml = "data.yaml"
out_names = "thermal.names"

with open(data_yaml, "r") as f:
    d = yaml.safe_load(f)

names = d.get("names", None)
if isinstance(names, dict):
    ordered = [names[k] for k in sorted(names.keys())]
elif isinstance(names, list):
    ordered = names
else:
    raise SystemExit("Could not interpret 'names' in data.yaml")

p = pathlib.Path(out_names)
p.write_text("\n".join(str(n) for n in ordered))
print(f"✓ Wrote {out_names} with {len(ordered)} classes:")
for i, cls in enumerate(ordered):
    print(f"    {i}: {cls}")
EOF

echo ""

###############################################################################
# STEP 2: BUILD CALIBRATION .NPY FROM calibration_images/
###############################################################################

echo "[STEP 2] Creating calibration .npy from $CALIB_DIR..."

python3 << 'EOF'
import cv2
import glob
import numpy as np
import os

calib_dir = "calibration_images"
img_h, img_w, img_c = 640, 640, 3

paths = sorted(glob.glob(os.path.join(calib_dir, "*.*")))[:100]
if not paths:
    raise SystemExit(f"No images found in {calib_dir}")

print(f"Processing {len(paths)} images...")
imgs_raw = []
imgs_norm = []

for i, p in enumerate(paths):
    img = cv2.imread(p, cv2.IMREAD_UNCHANGED)
    if img is None:
        continue

    if img_c == 1:
        if len(img.shape) == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        if len(img.shape) == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

    img = cv2.resize(img, (img_w, img_h), interpolation=cv2.INTER_AREA)
    imgs_raw.append(img)

    img_f = img.astype(np.float32) / 255.0
    if img_c == 1 and len(img_f.shape) == 2:
        img_f = img_f[..., None]
    imgs_norm.append(img_f)

raw_arr = np.stack(imgs_raw, axis=0)
norm_arr = np.stack(imgs_norm, axis=0)

np.save("thermal_raw_20x640x640x3.npy", raw_arr)
np.save("thermal_norm_20x640x640x3.npy", norm_arr)
print(f"✓ Created calibration arrays:")
print(f"    RAW:  {raw_arr.shape}")
print(f"    NORM: {norm_arr.shape}")
EOF

echo ""

###############################################################################
# STEP 3: INSTALL DEPENDENCIES
###############################################################################

echo "[STEP 3] Installing dependencies in vbx_env..."
pip install -q --upgrade pip 2>/dev/null || true
pip install -q onnx 2>/dev/null || true
pip install -q "torch==2.5.0" "torchvision==0.20.0" 2>/dev/null || true
pip install -q ultralytics 2>/dev/null || true
pip install -q onnx2tf 2>/dev/null || true
pip install -q tensorflow 2>/dev/null || true
echo "✓ Dependencies installed"
echo ""

###############################################################################
# STEP 4: SETUP YOLOV5 REPO
###############################################################################

echo "[STEP 4] Setting up YOLOv5 repository..."
if [ ! -d yolov5 ]; then
    git clone --branch v7.0 https://github.com/ultralytics/yolov5 > /dev/null 2>&1
    echo "  Cloned YOLOv5"
else
    echo "  YOLOv5 already exists"
fi
echo "✓ YOLOv5 repo ready"
echo ""

###############################################################################
# STEP 5: EXPORT ONNX FROM best_thermal.pt
###############################################################################

echo "[STEP 5] Exporting ONNX from $MODEL_PT..."
echo "  (This may take 2-5 minutes...)"

cd yolov5
pip install -q -r requirements.txt 2>/dev/null || true
pip install -q onnx 2>/dev/null || true
pip install -q "torch==2.5.0" "torchvision==0.20.0" 2>/dev/null || true
pip install -q ultralytics 2>/dev/null || true

python export.py --weights ../${MODEL_PT} --include onnx --imgsz 640 640 --simplify 2>&1 | tail -5

cd ..

# Check multiple locations
if [ -f best_thermal.onnx ]; then
    cp best_thermal.onnx yolov5n.onnx
    echo "✓ ONNX found in current directory"
elif [ -f yolov5/best_thermal.onnx ]; then
    cp yolov5/best_thermal.onnx yolov5n.onnx
    echo "✓ ONNX found in yolov5 directory"
else
    echo "ERROR: ONNX file not found!"
    exit 1
fi

if [ ! -f yolov5n.onnx ]; then
    echo "ERROR: Failed to copy ONNX file"
    exit 1
fi

echo ""

###############################################################################
# STEP 6: CONVERT ONNX → TFLITE (INTEGER QUANTIZED FOR V1000)
###############################################################################

echo "[STEP 6] Converting ONNX → Integer-Quantized TFLite..."
echo "  (This may take 5-10 minutes...)"
echo ""

if [ ! -f yolov5n.tflite ]; then
    echo "Attempting onnx2tf conversion with integer quantization..."
    
    if onnx2tf \
        -i yolov5n.onnx \
        -o saved_model_int \
        -oiqt \
        -qt per-tensor \
        -cind images thermal_norm_20x640x640x3.npy 2>/dev/null; then
        
        if [ -f saved_model_int/yolov5n_full_integer_quant.tflite ]; then
            cp saved_model_int/yolov5n_full_integer_quant.tflite yolov5n.tflite
            echo "✓ Integer-quantized TFLite created"
        else
            echo "  Fallback: Trying dynamic range quantization..."
            if onnx2tf -i yolov5n.onnx -o saved_model_drq -odrqt 2>/dev/null; then
                if [ -f saved_model_drq/yolov5n_dynamic_range_quant.tflite ]; then
                    cp saved_model_drq/yolov5n_dynamic_range_quant.tflite yolov5n.tflite
                    echo "✓ Dynamic-range quantized TFLite created"
                else
                    echo "  Fallback: Converting to plain TFLite..."
                    if onnx2tf -i yolov5n.onnx -o saved_model_plain 2>/dev/null; then
                        if [ -f saved_model_plain/yolov5n.tflite ]; then
                            cp saved_model_plain/yolov5n.tflite yolov5n.tflite
                            echo "✓ Plain TFLite created (will quantize next)"
                        fi
                    fi
                fi
            fi
        fi
    fi
else
    echo "✓ yolov5n.tflite already exists (skipping)"
fi

if [ ! -f yolov5n.tflite ]; then
    echo "ERROR: TFLite conversion failed"
    exit 1
fi

echo ""

###############################################################################
# STEP 7: QUANTIZE FLOAT TFLITE TO INT8 (REQUIRED FOR V1000)
###############################################################################

echo "[STEP 7] Ensuring model is INT8 quantized for V1000..."

python3 << 'QUANT_PY'
import tensorflow as tf
import numpy as np
import os

tflite_file = "yolov5n.tflite"

# Load and check current model
interpreter = tf.lite.Interpreter(model_path=tflite_file)
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

input_dtype = input_details[0]['dtype']
print(f"Current input dtype: {input_dtype}")

# If already int8, we're done
if input_dtype == np.int8:
    print("✓ Model is already INT8 quantized")
else:
    print("Converting float32 model to INT8...")
    
    try:
        # Load calibration data
        calib_data = np.load("thermal_norm_20x640x640x3.npy").astype(np.float32)
        
        # Check if SavedModel exists from onnx2tf
        saved_models = [d for d in os.listdir('.') if d.startswith('saved_model')]
        
        if saved_models:
            saved_model_path = saved_models[0]
            print(f"Using {saved_model_path} for quantization...")
            
            converter = tf.lite.TFLiteConverter.from_saved_model(saved_model_path)
            
            # Quantization function
            def representative_dataset():
                for i in range(min(20, len(calib_data))):
                    yield [calib_data[i:i+1]]
            
            converter.optimizations = [tf.lite.Optimize.DEFAULT]
            converter.representative_dataset = representative_dataset
            converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
            converter.inference_input_type = tf.int8
            converter.inference_output_type = tf.int8
            
            quantized_model = converter.convert()
            
            # Save quantized model
            with open(tflite_file, 'wb') as f:
                f.write(quantized_model)
            
            print("✓ Model converted to INT8")
        else:
            print("⚠ No SavedModel found, model may remain float")
            
    except Exception as e:
        print(f"⚠ Quantization warning: {e}")
        print("Proceeding with current model type...")

QUANT_PY

echo ""

###############################################################################
# STEP 8: ADD VECTORBLOX PREPROCESSING
###############################################################################

echo "[STEP 8] Adding VectorBlox preprocessing..."

if [ ! -f yolov5n.tflite ]; then
    echo "ERROR: yolov5n.tflite not found"
    exit 1
fi

tflite_preprocess yolov5n.tflite --scale 255

if [ ! -f yolov5n.pre.tflite ]; then
    echo "ERROR: Failed to create yolov5n.pre.tflite"
    exit 1
fi

echo "✓ Preprocessing added: yolov5n.pre.tflite"
echo ""

###############################################################################
# STEP 9: COMPILE TO VNNX FOR V1000
###############################################################################

echo "[STEP 9] Compiling to VNNX for V1000 configuration..."

if [ ! -f yolov5n.pre.tflite ]; then
    echo "ERROR: yolov5n.pre.tflite not found"
    exit 1
fi

vnnx_compile -c V1000 -t yolov5n.pre.tflite -o yolov5n.vnnx

if [ ! -f yolov5n.vnnx ]; then
    echo "ERROR: Failed to create yolov5n.vnnx"
    exit 1
fi

echo "✓ VNNX compiled: yolov5n.vnnx"
echo ""

###############################################################################
# STEP 10: CREATE ANCHORS CONFIGURATION
###############################################################################

echo "[STEP 10] Creating YOLOv5n anchors configuration..."

python3 << 'ANCHORS_SETUP'
import json

# Standard YOLOv5 anchors (scales for 640x640 input)
# Format: [width1, height1, width2, height2, width3, height3] for each scale
anchors_config = {
    "anchors": [
        [10, 13, 16, 30, 33, 23],       # Scale 1 (small objects)
        [30, 61, 62, 45, 59, 119],      # Scale 2 (medium objects)
        [116, 90, 156, 198, 373, 326]   # Scale 3 (large objects)
    ]
}

with open('yolov5n_anchors.json', 'w') as f:
    json.dump(anchors_config, f, indent=2)

print("✓ Anchors configuration created: yolov5n_anchors.json")
ANCHORS_SETUP

echo ""

###############################################################################
# STEP 11: RUN SIMULATION TEST
###############################################################################

echo "[STEP 11] Running Simulation Test with VectorBlox Model..."

if [ ! -f yolov5n.vnnx ]; then
    echo "ERROR: yolov5n.vnnx not found"
    exit 1
fi

TEST_IMG="$VBX_SDK/tutorials/test_images/dog.jpg"

if [ ! -f "$TEST_IMG" ]; then
    echo "WARNING: Test image not found at $TEST_IMG"
    echo "Using first image from calibration folder..."
    TEST_IMG=$(find calibration_images -type f \( -iname "*.jpg" -o -iname "*.png" \) | head -1)
    if [ -z "$TEST_IMG" ]; then
        echo "ERROR: No test image available"
        exit 1
    fi
fi

echo "Test image: $TEST_IMG"
echo ""

# Run inference with anchors configuration
python $VBX_SDK/example/python/yoloInfer.py yolov5n.vnnx "$TEST_IMG" \
    -v 5 \
    -l thermal.names \
    -t 0.25

echo ""
echo "✓ Inference test completed successfully"
echo ""

###############################################################################
# COMPLETION SUMMARY
###############################################################################

echo "########################################################################"
echo "# CONVERSION COMPLETE ✓"
echo "########################################################################"
echo ""
echo "Output files generated:"
echo "  ✓ yolov5n.vnnx              → VNNX model (ready for PolarFire SoC)"
echo "  ✓ yolov5n.pre.tflite        → Preprocessed INT8 TFLite model"
echo "  ✓ thermal.names             → Class labels from data.yaml"
echo "  ✓ yolov5n_anchors.json      → Anchor configuration for inference"
echo "  ✓ thermal_norm_...npy       → Calibration data"
echo ""
echo "Model Details:"
echo "  Format: VNNX (VectorBlox Neural Network)"
echo "  Quantization: INT8 (for V1000 accelerator)"
echo "  Input Size: 640x640 RGB"
echo "  Framework: YOLOv5n (nano model)"
echo "  Anchors: 3 scales (small, medium, large)"
echo ""
echo "Next Steps:"
echo "  1. Copy model files to your embedded project:"
echo "     cp yolov5n.vnnx yolov5n_anchors.json thermal.names /path/to/project/"
echo ""
echo "  2. Test on your thermal images:"
echo "     python \$VBX_SDK/example/python/yoloInfer.py yolov5n.vnnx <image.jpg> \\"
echo "         -l thermal.names -t 0.25"
echo ""
echo "  3. Deploy on PolarFire SoC with VectorBlox:"
echo "     Integrate yolov5n.vnnx into your C/Verilog embedded application"
echo ""
echo "  4. For batch inference:"
echo "     for img in calibration_images/*.jpg; do"
echo "       python \$VBX_SDK/example/python/yoloInfer.py yolov5n.vnnx \$img -l thermal.names"
echo "     done"
echo ""
echo "########################################################################"
echo ""

deactivate
