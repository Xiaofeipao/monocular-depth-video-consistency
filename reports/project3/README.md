# 深度估计实验报告

作者：Fei GAO、Jiongxu CHEN。

- [英文PDF](report.pdf)：CVPR双栏格式，8页正文、1页参考文献与1页附录。
- [LaTeX源码](report.tex)：正文、公式、表格；16条参考文献由 `references.bib` 管理。

## 内容组织

1. 引言：图像与视频两条路线，以及独立的尺度与局部修正。
2. 相关工作：几何、米制/视频基础模型和边缘处理。
3. 图像深度：Middlebury几何与覆盖率、NYUv2原生米制基线、协议、三个代表性米制困难案例及原生深度背景虚化应用。
4. 视频深度：70个真实帧上的DA-V2-S/VDA-S比较、连续帧局部对照、固定归一化与时序代理。
5. 轻量修正：B的尺度估计与冻结、整体及逐图收益、泛化边界；C的RAW局部过渡压缩、经典对照和组件消融。
6. 结论：收益、负结果和适用范围。

本文C对应`src/part3_c_v2/`中的局部过渡压缩。六方法为RAW、Gaussian log、RGB guided log、完整C、去压缩与去RGB定位；不组合全局尺度。正文包含10幅图、6张表，附录统一列出图像、视频、双目、C与应用的推理配置、测量范围和成本（2张表），分开说明米制精度、SI、定位/宽度、覆盖与纹理风险。

小型方法图、左右并排的视频时序曲线、尺度分组柱状图、上下排列的C差值柱状图及B的尺度结果表采用单栏；密集综合表和多图视觉对照采用双栏，以保持文字与细节可读。

## 文件说明与编译

`report.tex`为英文报告源码，`report.pdf`为编译成品；`figures/`包含正文引用的10张图片。`cvpr.sty`提供排版样式，保留其原始文件说明。参考文献由 `references.bib` 管理，使用官方 `ieeenat_fullname.bst`，通过 BibTeX 生成。

在本目录使用安装了常规宏包的LaTeX环境执行：

```bash
pdflatex -interaction=nonstopmode -halt-on-error report.tex
bibtex report
pdflatex -interaction=nonstopmode -halt-on-error report.tex
pdflatex -interaction=nonstopmode -halt-on-error report.tex
```

也可使用Tectonic：

```bash
tectonic report.tex
```

编译直接读取已提供的图片，不需要数据集、模型权重、实验输出或制图脚本。`SHA256.txt`只列出本报告发布文件，可在本目录执行`sha256sum -c SHA256.txt`检查文件完整性。
