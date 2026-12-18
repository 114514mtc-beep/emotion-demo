# -*- coding: utf-8 -*-
"""
表情包分类器 · Streamlit 交互界面
==================================
启动方式（在项目根目录执行）：

    streamlit run app.py

功能：
1. 上传表情包/人脸图片，实时输出 7 类表情的概率分布；
2. 展示七类概率与前三名；
3. 展示 Grad-CAM 热力图，解释模型“看哪里”做出判断；
4. 侧边栏显示模型信息与训练曲线。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

# 允许从项目根目录导入 tasks 包
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import tensorflow as tf                     # noqa: E402
from tensorflow import keras                # noqa: E402

from tasks.explain import grad_cam          # noqa: E402

MODEL_PATH = ROOT / "models" / "emotion_cnn.keras"
LAST_CONV = "conv3"
LABELS = ["愤怒", "厌恶", "恐惧", "开心", "悲伤", "惊讶", "平静"]
EMOJI = ["😠", "🤢", "😨", "😄", "😢", "😲", "😐"]
IMG_SIZE = 48

st.set_page_config(page_title="表情包分类器", page_icon="😄", layout="wide")


@st.cache_resource(show_spinner="正在加载模型...")
def load_model():
    """加载训练好的 CNN（带缓存，只加载一次）。"""
    return keras.models.load_model(MODEL_PATH, compile=False)


def preprocess(image: Image.Image) -> np.ndarray:
    """统一转灰度、缩放到 48×48、归一化到 0-1。"""
    img = image.convert("L").resize((IMG_SIZE, IMG_SIZE), Image.LANCZOS)
    arr = np.asarray(img, dtype="float32") / 255.0
    return arr[..., None]


def predict(model, arr: np.ndarray):
    """返回概率向量与预测类别。"""
    proba = model.predict(arr[None, ...], verbose=0)[0]
    return proba, int(proba.argmax())


def main() -> None:
    st.title("😄 表情包分类器")
    st.caption("仅供教学。上传图片会发送到应用服务器，请使用有授权的非敏感图片。结果不代表真实情绪。")
    if not MODEL_PATH.exists():
        st.info("源码演示版未附权重。请按 README 配置本地模型后运行。")
        for name in ["训练过程.png", "混淆矩阵.png"]:
            st.image(str(ROOT / "results" / "task10_表情包分类器" / name))
        st.stop()

    model = load_model()

    with st.sidebar:
        st.header("模型信息")
        st.markdown(
            "- 数据集：FER2013（28 709 张训练图）\n"
            "- 结构：3 个卷积块 + 展平 + 全连接\n"
            "- 输入：48×48 灰度\n"
            f"- 参数量：{model.count_params():,}\n"
            "- 测试集准确率：56.1%（FER2013）")
        st.divider()
        st.subheader("类别")
        st.write("、".join(f"{e}{n}" for e, n in zip(EMOJI, LABELS)))
        st.divider()
        st.caption("提示：真实表情包与 FER2013 存在域差异，"
                   "模型对正脸、光照均匀的图片更可靠。")

    with st.container():
        file = st.file_uploader("选择一张图片（jpg / png）",
                                type=["jpg", "jpeg", "png", "webp"])
        image, arr = None, None
        if file is not None:
            try:
                if file.size > 5 * 1024**2:
                    raise ValueError
                with Image.open(file, formats=("JPEG", "PNG", "WEBP")) as src:
                    if src.width * src.height > 8000000 or getattr(src, "is_animated", False):
                        raise ValueError
                    image = src.convert("RGB")
                    image.info.clear()
                arr = preprocess(image)
            except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
                st.error("请使用有效的 JPG、PNG 或 WebP 静态图，最大 5 MB、800 万像素。")
                st.stop()

        if arr is not None:
            proba, cls = predict(model, arr)
            col1, col2 = st.columns([1, 1.4])
            with col1:
                st.image(image, caption="输入图片", use_container_width=True)
            with col2:
                st.subheader(f"预测：{EMOJI[cls]} {LABELS[cls]}"
                             f"（{proba[cls] * 100:.1f}%）")
                chart = pd.DataFrame({"表情": [f"{e}{n}" for e, n in zip(EMOJI, LABELS)],
                                      "概率": proba})
                st.bar_chart(chart.set_index("表情"), height=300)
                top3 = np.argsort(-proba)[:3]
                st.write("Top-3：" + "　".join(
                    f"{LABELS[i]} {proba[i] * 100:.1f}%" for i in top3))

            with st.expander("🔍 Grad-CAM：模型在看哪里？", expanded=True):
                cam, _, _ = grad_cam(model, arr, LAST_CONV, class_index=cls)
                overlay = np.stack([arr[..., 0]] * 3, -1)
                heat = (cam[..., None] * np.array([1.0, 0.2, 0.0])).clip(0, 1)
                blended = (0.55 * overlay + 0.45 * heat).clip(0, 1)
                c1, c2 = st.columns(2)
                c1.image((arr[..., 0] * 255).astype("uint8"),
                         caption="模型输入（48×48）", clamp=True)
                c2.image((blended * 255).astype("uint8"),
                         caption="关注热力图（越红越关注）", clamp=True)

    # ---------------- 训练结果 ----------------
    with st.expander("📈 训练与评估结果"):
        for name in ["训练过程.png", "混淆矩阵.png"]:
            path = ROOT / "results" / "task10_表情包分类器" / name
            if path.exists():
                st.image(str(path), caption=name)


if __name__ == "__main__":
    main()
