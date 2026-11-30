"""Backbone builders with the correct ImageNet preprocessing for each network.

Fixes from the original pipeline (src/models/backbones.py):
  * DenseNet121 and Xception now get their own ImageNet normalisation.
    Before, they received raw [0, 1] pixels, which does not match the
    statistics their pretrained weights expect.
  * Every backbone gets the SAME classification head
    (GAP -> BatchNorm -> Dropout(0.5) -> Dense(3, softmax)). Before,
    VGG16/ResNet50 had an extra Dense(256)+BatchNorm layer and the other two
    had none.
  * The backbone is built "flat" (input_tensor=...), so phase-2 unfreezing
    and Grad-CAM can reach every layer. The old DenseNet/Xception unfreeze
    functions picked model.layers[0] or [1], which is the input or a padding
    layer, not the backbone.
  * BatchNorm layers stay frozen during fine-tuning, and the model is
    recompiled after unfreezing (needed for the change to take effect).

All models take images scaled to [0, 1]; preprocessing happens inside.
"""
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

import config as C

_CAFFE_MEAN_BGR = [103.939, 116.779, 123.68]
_TORCH_MEAN = [0.485, 0.456, 0.406]
_TORCH_STD = [0.229, 0.224, 0.225]

_MODE = {"vgg16": "caffe", "resnet50": "caffe", "densenet121": "torch", "xception": "tf",
         # Keras EfficientNetV2 and ConvNeXt normalise internally and expect 0-255
         "efficientnetv2s": "raw255", "convnexttiny": "raw255"}

# Last convolutional feature map of each backbone, used for Grad-CAM.
# Backbones not listed here use the feature map that enters global pooling.
LAST_CONV = {
    "vgg16": "block5_conv3",
    "resnet50": "conv5_block3_out",
    "densenet121": "relu",
    "xception": "block14_sepconv2_act",
}


@keras.utils.register_keras_serializable(package="cxr")
class ImageNetPreprocess(layers.Layer):
    """Map [0, 1] RGB input to what a given ImageNet backbone expects."""

    def __init__(self, mode, **kwargs):
        super().__init__(**kwargs)
        self.mode = mode

    def call(self, x):
        if self.mode == "caffe":          # VGG16, ResNet50: BGR, 0-255, mean-subtracted
            x = tf.reverse(x * 255.0, axis=[-1])
            return x - tf.constant(_CAFFE_MEAN_BGR, dtype=x.dtype)
        if self.mode == "torch":          # DenseNet121: [0,1], ImageNet mean/std
            return (x - tf.constant(_TORCH_MEAN, dtype=x.dtype)) / tf.constant(_TORCH_STD, dtype=x.dtype)
        if self.mode == "tf":             # Xception: [-1, 1]
            return x * 2.0 - 1.0
        if self.mode == "raw255":         # EfficientNetV2, ConvNeXt: built-in preprocessing
            return x * 255.0
        raise ValueError(self.mode)

    def get_config(self):
        return {**super().get_config(), "mode": self.mode}


_APPS = {
    "vgg16": keras.applications.VGG16,
    "resnet50": keras.applications.ResNet50,
    "densenet121": keras.applications.DenseNet121,
    "xception": keras.applications.Xception,
    "efficientnetv2s": keras.applications.EfficientNetV2S,
    "convnexttiny": keras.applications.ConvNeXtTiny,
}


def build_model(name):
    """Return (model, backbone). The backbone starts fully frozen (phase 1)."""
    size = C.IMG_SIZE[name]
    inputs = keras.Input(shape=(size, size, 3), name="image")
    x = ImageNetPreprocess(_MODE[name], name="imagenet_preprocess")(inputs)
    backbone = _APPS[name](include_top=False, weights="imagenet", input_tensor=x)
    for layer in backbone.layers:
        layer.trainable = False
    h = layers.GlobalAveragePooling2D(name="gap")(backbone.output)
    # Pooled features of backbones without batch norm (VGG16) are on a scale of
    # tens to hundreds; without normalisation the softmax head trains erratically
    # (VGG16: loss 3.8, accuracy 42% after two epochs). The head BN is trainable.
    h = layers.BatchNormalization(name="head_bn")(h)
    h = layers.Dropout(C.DROPOUT, name="dropout")(h)
    outputs = layers.Dense(C.NUM_CLASSES, activation="softmax", name="predictions")(h)
    model = keras.Model(inputs, outputs, name=f"{name}_classifier")
    return model, backbone


def unfreeze_top(backbone, n_layers):
    """Phase 2: make the last n_layers of the backbone trainable, except BatchNorm."""
    for layer in backbone.layers:
        layer.trainable = False
    for layer in backbone.layers[-n_layers:]:
        if not isinstance(layer, layers.BatchNormalization):
            layer.trainable = True
    names = [l.name for l in backbone.layers if l.trainable]
    print(f"[unfreeze] {len(names)} trainable backbone layers: {names[:3]} ... {names[-3:]}")


def compile_model(model, lr):
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=lr),
                  loss="categorical_crossentropy",
                  metrics=["accuracy"])


def gradcam(model, name, image, class_idx):
    """Grad-CAM map (H', W') in [0, 1] for one image of shape (1, size, size, 3)."""
    if name in LAST_CONV:
        conv_out = model.get_layer(LAST_CONV[name]).output
    else:
        conv_out = model.get_layer("gap").input
    grad_model = keras.Model(model.inputs, [conv_out, model.output])
    with tf.GradientTape() as tape:
        conv, preds = grad_model(image, training=False)
        score = preds[:, class_idx]
    grads = tape.gradient(score, conv)
    weights = tf.reduce_mean(grads, axis=(1, 2))
    cam = tf.nn.relu(tf.reduce_sum(conv * weights[:, None, None, :], axis=-1))[0]
    cam = cam / (tf.reduce_max(cam) + 1e-8)
    return cam.numpy()
