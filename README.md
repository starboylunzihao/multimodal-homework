# Project 4: NumPy Image-Text Encoding and Retrieval

本项目使用纯 NumPy 实现了 OpenCLIP ViT-B-32 的图像编码、文本编码、图文相似度与对称对比损失，并支持命令行检索及 FastAPI 网页演示。图像编码器复用已完成的 P1 实现，文本编码与 CLIP 目标函数完成 TODO-07 至 TODO-09。

## 实现内容
- TODO-01 ~ TODO-06：图像编码器（复用已完成的 P1 `image_encoder.py` + `helpers.py`）
- TODO-07：文本编码器，12 层因果 Transformer + EOT 池化 + 投影与单位化
- TODO-08：图文余弦相似度矩阵
- TODO-09：对称 CLIP 对比损失，含温度缩放与数值稳定处理
- 附加：`web_app.py` + `templates/index.html` 图文检索网页演示

## 运行环境
- Python 3.9 或更高版本
- 基础依赖：`numpy`, `Pillow`
- 网页演示额外依赖：`fastapi`, `uvicorn`, `python-multipart`

## 安装依赖
在终端中运行：
```bash
python -m pip install -r requirements.txt
```

## 运行与测试
所有命令均需在当前项目文件夹（project4-multimodal-student）下运行：

运行全部数值与十案例检查，验证实现是否正确。预期输出图像/文本嵌入与教师 FP32 参考一致、对称 CLIP loss 误差约 1e-5，并显示 Passed 10/10 curated examples：

```bash
python -B test.py --check
```

文字搜图：
```bash
python -B test.py --text "a person riding a bicycle"
python -B test.py --text "a basketball player"
```

图片搜文：
```bash
python -B test.py --image "demo_data/images/n24_017ea726-ccc3-5ace-840d-11dac408bbea.jpg"
```

交互式检索，输入 'q' 退出：
```bash
python -B test.py --interactive
```
也可以直接运行：
```bash
python -B test.py
```
将检索结果输出到指定目录：
```bash
python -B test.py --text "a basketball player" --output results
```

## 网页演示

最简单的方式（Windows 双击即可，无需敲命令）：

1. 首次使用：双击 `安装依赖.cmd`（需要联网，只做一次）。
2. 以后每次：双击 `启动网页.cmd`，服务启动后浏览器会自动打开
   <http://127.0.0.1:8765>。想停止时点网页右上角"停止服务"，
   或在该黑色窗口按 Ctrl+C。

也可以手动在终端运行：
```bash
python -B web_app.py
```
然后在浏览器打开：
<http://127.0.0.1:8765>
首次启动会读取 openclip.npz 并计算十条演示图库的图文特征，结果缓存到 web_gallery_cache.npz，之后启动更快。页面支持英文文字检索、上传图片检索、余弦相似度排序结果展示，以及停止服务按钮。

注意：随包仅包含 demo_data/images/ 的十张演示图片，因此页面显示“演示模式：10 张图片”。

## 查看结果
- 命令行检查结果直接输出在终端。
- --output results 会在 results/ 目录生成检索结果。
- 网页检索结果在浏览器页面中按余弦相似度排序显示。
- 网页图库特征缓存保存在 web_gallery_cache.npz。

## 主要文件说明
- image_encoder.py、helpers.py：复用已完成的 P1 图像编码器及数值辅助代码。
- text_encoder.py：TODO-07 文本编码与 EOT 池化。
- clip.py：TODO-08 相似度、TODO-09 对称对比损失。
- openclip.npz：完整图文权重，不能替换为 P1 的仅图像权重。
- demo_data/：十案例运行材料，不可拆走。
- test.py：检查与命令行检索入口。
- web_app.py、templates/index.html：网页演示入口与模板。
- 安装依赖.cmd、启动网页.cmd：双击安装的依赖 / 双击启动网页并自动打开浏览器（Windows）。
