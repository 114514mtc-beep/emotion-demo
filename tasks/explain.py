# -*- coding: utf-8 -*-
"""
模型可解释性工具：Grad-CAM
==========================
Grad-CAM 用目标类别对最后一个卷积层特征图的梯度作为权重，
对特征图加权求和，得到一张与输入同尺寸的“关注热力图”，
从而回答“模型是看哪里做出判断的”。
"""

from __future__ import annotations

import numpy as np
import tensorflow as tf
from tensorflow import keras


def grad_cam(model: keras.Model, image: np.ndarray, layer_name: str,
             class_index: int | None = None):
    """
    参数
    ----
    model : 已训练的 Keras 模型（输入为单张 H×W×C 图像）
    image : 单张图像，形状 H×W×C，已按模型要求归一化
    layer_name : 最后一个卷积层的名字
    class_index : 目标类别下标；None 表示取预测概率最大的类别

    返回
    ----
    cam : 与输入同尺寸的热力图，取值 0-1
    class_index : 实际使用的类别下标
    probs : 该图像的预测概率向量
    """
    grad_model = keras.Model(
        inputs=model.inputs,
        outputs=[model.get_layer(layer_name).output, model.output])

    with tf.GradientTape() as tape:
        # 必须显式指定 training=False：否则模型会以训练模式前向，
        # Dropout 与数据增强层会随机丢弃/扰动，导致注意力图与预测都不稳定
        conv_output, predictions = grad_model(np.expand_dims(image, 0),
                                              training=False)
        if class_index is None:
            class_index = int(tf.argmax(predictions[0]))
        loss = predictions[:, class_index]

    grads = tape.gradient(loss, conv_output)                  # 梯度
    weights = tf.reduce_mean(grads, axis=(0, 1, 2))           # 每个通道一个权重
    cam = tf.reduce_sum(conv_output[0] * weights, axis=-1)    # 加权求和
    cam = tf.maximum(cam, 0)                                  # 只保留正响应
    cam = cam / (tf.reduce_max(cam) + 1e-8)                   # 归一化到 0-1
    cam = tf.image.resize(cam[..., None], image.shape[:2]).numpy()[..., 0]
    return cam, int(class_index), predictions.numpy()[0]
