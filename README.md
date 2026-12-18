# 表情包分类器

基于 FER2013 训练的七分类 CNN。上传一张居中的单人正脸图，可查看前三类概率及 Grad-CAM 热力图。测试集 3589 张，准确率 56.14%。表情标签不能用于判断真实心理状态。

## 本地运行

推荐 Python 3.11，在项目根目录执行

```sh
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

入口为 app.py。仓库仅含推理代码与评估图。未附训练集或权重，默认仅展示结果。启用预测需自行提供可信的 models/emotion_cnn.keras，输入为归一化灰度图 (48,48,1)，输出按愤怒、厌恶、恐惧、开心、悲伤、惊讶、平静排序的七类概率，最后卷积层需命名为 conv3。不要加载来源不明的模型。

数据来源为 [FER2013 镜像](https://huggingface.co/datasets/AutumnQiu/fer2013)。在线运行时，图片会发送给应用服务器处理，请勿上传敏感照片。应用代码不主动保存图片。

## 许可

本仓库的原创代码及配套说明采用 [MIT 许可证](LICENSE)。第三方依赖和数据集遵循各自的许可条款。本仓库不分发模型权重或训练数据。

## 实验结果

![训练与验证曲线](results/task10_表情包分类器/训练过程.png)

![七类表情混淆矩阵](results/task10_表情包分类器/混淆矩阵.png)
