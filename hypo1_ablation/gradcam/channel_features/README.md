# CNN / Transformer：256 × 100 逐通道加权特征图

本输出保留24条已固定选择的示例（每测试集8条），每条记录有CNN和Transformer各一张256行×100列矩阵。没有重新训练或推理。

每行是原始通道索引1–256，每列是输出patch索引1–100。每格为该通道的Grad-CAM梯度平均权重乘以该位置激活，保留正负值，不做逐格ReLU。对256行求和后再ReLU，才得到此前100位置的标准Grad-CAM。

显示时仅对每张完整矩阵除以最大绝对值；未按行归一化或排序。红色为正、蓝色为负，表示Grad-CAM近似中的有符号项，不是精确因果贡献或logit的完整分解。原始数值保存在results/*.npz。

CNN和Transformer的相同通道编号不保证相同语义。最终Transformer patch图仅涵盖max-pool路径，CLS不在这100列内。旧版19079条记录的相关性是100位置汇总图的相关性，不能解释为本256×100矩阵的相似性。

[样本与图像索引](index.csv)；[验证与输出汇总](summary.json)；[执行日志](run.log)；[逐文件SHA256](manifest.json)。

## 图片

- [figures/test_row000624.png](figures/test_row000624.png)
- [figures/test_row000917.png](figures/test_row000917.png)
- [figures/test_row001096.png](figures/test_row001096.png)
- [figures/test_row001153.png](figures/test_row001153.png)
- [figures/test_row001242.png](figures/test_row001242.png)
- [figures/test_row001342.png](figures/test_row001342.png)
- [figures/test_row001382.png](figures/test_row001382.png)
- [figures/test_row001670.png](figures/test_row001670.png)
- [figures/test_channel_contributions.pdf](figures/test_channel_contributions.pdf)
- [figures/chapman_shaoxing_row001357.png](figures/chapman_shaoxing_row001357.png)
- [figures/chapman_shaoxing_row001998.png](figures/chapman_shaoxing_row001998.png)
- [figures/chapman_shaoxing_row003358.png](figures/chapman_shaoxing_row003358.png)
- [figures/chapman_shaoxing_row004188.png](figures/chapman_shaoxing_row004188.png)
- [figures/chapman_shaoxing_row004394.png](figures/chapman_shaoxing_row004394.png)
- [figures/chapman_shaoxing_row004385.png](figures/chapman_shaoxing_row004385.png)
- [figures/chapman_shaoxing_row005988.png](figures/chapman_shaoxing_row005988.png)
- [figures/chapman_shaoxing_row008627.png](figures/chapman_shaoxing_row008627.png)
- [figures/chapman_shaoxing_channel_contributions.pdf](figures/chapman_shaoxing_channel_contributions.pdf)
- [figures/georgia_row000616.png](figures/georgia_row000616.png)
- [figures/georgia_row001852.png](figures/georgia_row001852.png)
- [figures/georgia_row003436.png](figures/georgia_row003436.png)
- [figures/georgia_row003902.png](figures/georgia_row003902.png)
- [figures/georgia_row003959.png](figures/georgia_row003959.png)
- [figures/georgia_row004392.png](figures/georgia_row004392.png)
- [figures/georgia_row004847.png](figures/georgia_row004847.png)
- [figures/georgia_row005289.png](figures/georgia_row005289.png)
- [figures/georgia_channel_contributions.pdf](figures/georgia_channel_contributions.pdf)
