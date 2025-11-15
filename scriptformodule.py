import os
import numpy as np
import librosa
from datasets import Dataset, ClassLabel
import tensorflow as tf

# Cấu hình
SAMPLE_RATE = 16000
DURATION = 1.0          # 1 giây
N_MFCC = 20             # MFCC dimension
MODEL_DIR = "kws_vi_tflite"

# 1) Load dataset từ folder local
def load_local_dataset(root="data"):
    audio_paths = []
    labels = []

    label_names = sorted([d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d))])
    label2id = {lab: i for i, lab in enumerate(label_names)}

    for lab in label_names:
        path_dir = os.path.join(root, lab)
        for fname in os.listdir(path_dir):
            if fname.lower().endswith(".wav"):
                audio_paths.append(os.path.join(path_dir, fname))
                labels.append(label2id[lab])

    ds_dict = {
        "audio": audio_paths,
        "label": labels
    }
    ds = Dataset.from_dict(ds_dict)
    ds = ds.cast_column("label", ClassLabel(num_classes=len(label_names), names=label_names))
    return ds, label_names

# 2) Hàm load audio + chuẩn hoá 1 giây
def load_audio(file_path):
    wav, sr = librosa.load(file_path, sr=SAMPLE_RATE)
    target_len = int(SAMPLE_RATE * DURATION)
    if len(wav) < target_len:
        pad_width = target_len - len(wav)
        wav = np.pad(wav, (0, pad_width))
    else:
        wav = wav[:target_len]
    return wav

# 3) Tính MFCC
def extract_mfcc(wav):
    mfcc = librosa.feature.mfcc(
        y=wav,
        sr=SAMPLE_RATE,
        n_mfcc=N_MFCC,
        n_fft=512,
        hop_length=160,
        win_length=400
    )
    # Chuẩn hoá
    mfcc_norm = (mfcc - np.mean(mfcc)) / (np.std(mfcc) + 1e-6)
    return mfcc_norm.T  # (time, n_mfcc)

def preprocess_fn(example):
    wav = load_audio(example["audio"])
    mfcc = extract_mfcc(wav)
    example["input"] = mfcc.astype(np.float32)
    return example

def prepare_dataset(ds, batch_size=32, val_split=0.2):
    ds = ds.map(preprocess_fn)

    x = np.stack(ds["input"], axis=0)
    y = np.array(ds["label"], dtype=np.int64)

    # shuffle
    idx = np.random.permutation(len(x))
    x, y = x[idx], y[idx]

    split_idx = int(len(x) * (1 - val_split))
    x_train, y_train = x[:split_idx], y[:split_idx]
    x_val, y_val = x[split_idx:], y[split_idx:]

    # thêm channel dimension cho CNN
    x_train = x_train[..., np.newaxis]
    x_val = x_val[..., np.newaxis]

    train_ds = tf.data.Dataset.from_tensor_slices((x_train, y_train)).shuffle(1000).batch(batch_size)
    val_ds = tf.data.Dataset.from_tensor_slices((x_val, y_val)).batch(batch_size)
    return train_ds, val_ds, x_train.shape[1:], len(np.unique(y))

# 4) DS-CNN model
def build_dscnn(input_shape, num_classes):
    inputs = tf.keras.Input(shape=input_shape)

    x = tf.keras.layers.Conv2D(16, (3,3), padding="same", use_bias=False)(inputs)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.ReLU()(x)

    def dscnn_block(x, filters):
        x = tf.keras.layers.DepthwiseConv2D((3,3), padding="same", use_bias=False)(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.ReLU()(x)
        x = tf.keras.layers.Conv2D(filters, (1,1), padding="same", use_bias=False)(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.ReLU()(x)
        x = tf.keras.layers.MaxPooling2D((2,2))(x)
        return x

    x = dscnn_block(x, 32)
    x = dscnn_block(x, 64)
    x = dscnn_block(x, 64)

    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dense(64, activation="relu")(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(x)

    model = tf.keras.Model(inputs, outputs)
    return model

def main():
    ds, label_names = load_local_dataset("data")
    print("Classes:", label_names)

    train_ds, val_ds, input_shape, num_classes = prepare_dataset(ds)
    print("Input shape:", input_shape, "Num classes:", num_classes)

    model = build_dscnn(input_shape, num_classes)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    model.summary()

    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=20
    )

    os.makedirs(MODEL_DIR, exist_ok=True)
    model.save(os.path.join(MODEL_DIR, "kws_vi_dscnn.h5"))

    # TFLite float32
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    tflite_model = converter.convert()
    with open(os.path.join(MODEL_DIR, "kws_vi_float32.tflite"), "wb") as f:
        f.write(tflite_model)

    # Quantization INT8 để chạy ESP32
    def representative_dataset():
        for batch, _ in train_ds.take(100):
            yield [batch]

    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = representative_dataset
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8

    tflite_int8 = converter.convert()
    with open(os.path.join(MODEL_DIR, "kws_vi_int8.tflite"), "wb") as f:
        f.write(tflite_int8)

    # Lưu label map
    with open(os.path.join(MODEL_DIR, "labels.txt"), "w", encoding="utf-8") as f:
        for lab in label_names:
            f.write(lab + "\n")

    print("Done. Model saved in:", MODEL_DIR)

if __name__ == "__main__":
    main()
