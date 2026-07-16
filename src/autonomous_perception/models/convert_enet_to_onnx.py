import tensorflow as tf
import tf2onnx

# Load the Keras model
model_path = "/media/binhnguyenduc/ndb_data/Ubuntu/vscode/roboriders/binhnguyenduc/ENET_20191227.h5"
keras_model = tf.keras.models.load_model(model_path)

# Convert Keras model to ONNX format
onnx_model, _ = tf2onnx.convert.from_keras(keras_model)

# Save the ONNX model to a file
onnx_file_path = "Enet.onnx"
with open(onnx_file_path, "wb") as f:
    f.write(onnx_model.SerializeToString())

print(f"Model has been successfully converted to ONNX and saved ")
