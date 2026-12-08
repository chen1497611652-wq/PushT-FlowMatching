# Flow Matching Method

令 $o$ 为单帧 PushT 状态，$a$ 为按训练窗 Z-score 归一化后的示教动作块。每个训练样本独立采 $z \sim \mathcal{N}(0,I)$ 和 $t\sim U[0,1)$。

$$
x_t=(1-t)z+ta, \qquad \frac{dx_t}{dt}=a-z.
$$

网络 $v_\theta(o,x_t,t)$ 使用逐元素均方误差回归速度。已冻结的训练窗均有完整动作块，损失在批次、动作时序与动作坐标上直接取平均。

$$
\mathcal{L}(\theta)=\mathbb{E}_{o,a,z,t}\big[\|v_\theta(o,x_t,t)-(a-z)\|_2^2/(2H)\big].
$$

源、目标和插值均在归一化动作空间中。本地 Official 和 E1-8L 将相同 $t$ 作为各自 `s/t` 槽的输入。模型输出为 8×2 的速度。 [共享损失](../src/training.py) · [网络适配器](../src/models.py)

使用 E80 EMA 参数求解动作块。$x_0\sim\mathcal{N}(0,I)$，$K=40$，在每个子步用 $t_k=k/K$ 更新。

$$
x_{k+1}=x_k+v_\theta(o,x_k,t_k)/K.
$$

最终动作块为 $x_K\sigma_a+\mu_a$。预测长度 H=8、执行长度 E=8、Euler 步数 K=40 各自控制网络输出、重规划频率和数值积分精度。执行前裁剪到环境动作空间，新观测触发下一次采样。 [Euler 实现](../src/sampling.py) · [闭环执行](../src/evaluation.py) · [Flow Matching 参考](https://arxiv.org/abs/2210.02747)
