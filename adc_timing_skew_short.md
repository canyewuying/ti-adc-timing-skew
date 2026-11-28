# 双通道交织 ADC 的时偏补偿：什么时候加长 FIR 也没用？

**摘要。** 对两路时偏为 $+\delta$ 和 $-\delta$ 的交织 ADC，以理想均匀样本为基准，衡量有限能量带限输入的最坏相对误差。若把同频失真和带外镜像都计入误差，当通带与镜像带相接时，合并流上单个稳定因果 LTI 的最小误差为 $\sin a$（$a=\Omega\delta$），增加 FIR 阶数或改用稳定因果 IIR 都不能降低这一最优值。允许系数随奇偶样本切换，则有 $O(\log(1/a))$ 阶构造达到二阶误差；对该构造，时偏估计偏差会留下 $|a-\hat a|$ 的一阶项。对于窄正保护带 $g>0$，达到全带误差 $2a^2$ 所需的最小 FIR 阶数为 $\Theta(\log(1/a)/g)$，这一量级可由经典符号逼近界推出。另有理想带内投影时，上述全带下界不适用。本文将 $\sin a$ 用作此受限结构的解析基准，不主张已知校正结构、失配模型或阶数量级为原创。

以零保护带、$a=0.01$ 为例：无论阶数多高，单个 LTI FIR 的最优误差仍约为 **1%**；相同误差指标下，用准确时偏参数的 16 阶奇偶切换构造可证明误差 **低于 0.02%**，网格复核约为 **0.0151%**。这是模型中的结构对照，不是硬件实测或最优抽头数估计。

## 1. 模型与文献关系

设名义采样周期 $T>0$，$f_s=1/T$，$h=\pi/T$。输入 $f\in PW_\Omega$ 是傅里叶变换支撑在 $[-\Omega,\Omega]$ 的有限能量信号，其中 $0<\Omega\le h$。无噪声样本为 $y_n=f(nT+(-1)^n\delta)$，$0\le\delta\le T$。$R_T$ 是名义 sinc 合成，$R_T y=\sum_n y_n\operatorname{sinc}(t/T-n)$，$\operatorname{sinc}(x)=\sin(\pi x)/(\pi x)$。傅里叶级数 Parseval 恒等式给出 $\|R_Ty\|_2^2=T\|y\|_{\ell^2}^2$；均匀样本在此映射下还原原信号。令 $P_\Omega$ 为对输入带宽的理想低通投影。本文比较 $R_Ty-f$ 与 $P_\Omega R_Ty-f$ 的诱导范数，即对所有非零 $f\in PW_\Omega$ 取 $\|\mathrm{error}\|_2/\|f\|_2$ 的上确界，分别记为 $E_2,E_{\mathrm{lp}}$。因系统保持实值、频带对称，实部和虚部的能量相加，实值输入与复值输入给出同一最坏值。

[Vogel 2005 年博士论文](https://theses.eurasip.org/wp-content/uploads/vogel-christian-modeling-identification-and-compensation-of-channel-mismatch-errors-in-time-interleaved-analog-to-digital-converters.pdf) 的式 (4.23)–(4.24) 已给出等价的交织频域矩阵；§5.4.1 用它研究给定输入频谱下的带内误差能量和通道排列，§5.4.2.2 已指出中心镜像在 $f_s/4$ 内不会进入信号带。Aach 与 Führ [1] 对移位交换子已使用逐频矩阵范数和本质上确界；交换子不包含本文残差中的带内对角项。Guichemerre 等 [2] 研究时偏一阶镜像与随机失配统计；[Razavi 的 CICC 论文](https://www.seas.ucla.edu/brweb/papers/Conferences/BRCICC12.pdf) §III-B 对随机输入的导数加权 PSD 积分以估计误差功率。本文不把矩阵、镜像或半带阈值作为创新，考察的是固定时偏和固定名义算子下，所有有限能量带限输入的精确最坏误差。

## 2. 双通道闭式误差

**定理 1。** 令 $b=h\delta$、$u=\cos(b/2)$、$v=\sin(b/2)$、$z_*=\cos((\Omega-h/2)\delta)$。则

$$
E_2=\begin{cases}
2\sin(\Omega\delta/2),&\Omega\le h/2,\\
v+\sqrt{1+u^2-2uz_*},&\Omega>h/2,
\end{cases}\qquad
E_{\mathrm{lp}}=\begin{cases}
1-\cos(\Omega\delta),&\Omega\le h/2,\\
E_2,&\Omega>h/2.
\end{cases}
$$

当 $\delta>0$ 时，$E_2^2$ 在 $\Omega=h/2$ 处的右极限是该点取值的 $1+v$ 倍；$E_{\mathrm{lp}}$ 在该点取 $1-u$，右极限为 $\sqrt{2(1-u)(1+v)}$。这些跳变是对不同带限输入类取上确界的结果，不是同一波形的误差跳变。

**证明。** Fourier 合成区间 $[-h,h)$ 上，按 $\xi$ 和 $\xi-h$ 配对，其中 $0\le\xi<h$。由 $e^{i\xi(-1)^n\delta}=\cos(\xi\delta)+i(-1)^n\sin(\xi\delta)$ 及 $(-1)^n=e^{ihnT}$，设 $t=\xi\delta$、$s=(h-\xi)\delta$，名义重建减输入的频域块为

$$
B=\begin{pmatrix}\cos t-1&-i\sin s\\i\sin t&\cos s-1\end{pmatrix}.
$$

在带外的输入坐标置零。单输入块的列范数为 $2\sin(|\xi_{\rm in}|\delta/2)$，而低通只保留同频误差 $\cos(\xi_{\rm in}\delta)-1$。当 $\Omega\le h/2$ 时几乎处处至多一个输入坐标，取带边极限即得两个第一分支。

两输入同时有正测度的区间为 $h-\Omega<\xi<\Omega$（要求 $\Omega>h/2$）。记 $d=(t-s)/2$、$z=\cos d$。$B^*B$ 的半迹为 $2(1-uz)$，半对角差的绝对值为 $2v|\sin d|$，非对角项的绝对值为 $2v|z-u|$。故最大奇异值为 $v+\sqrt{1+u^2-2uz}$：其平方等于 $2(1-uz+v\sqrt{1+u^2-2uz})$。因 $u\ge0$，最大值在 $z$ 最小的配对区间端点取得单侧极限。端点处至少一列达到 $2\sin(\Omega\delta/2)$，故单输入区间不能给出更大范数。双输入区间内投影不删任何输出，所以低通后的最坏范数相同。逐频奇异值的本质上确界给出全局上界；在靠近端点的窄区间用固定的最大右奇异方向作为输入即可逼近，因块连续且区间有正测度。令 $z_*\to1$ 得右极限。∎

**单频扫测能测到多少？** 定义单频基准 $S_2,S_{\mathrm{lp}}$：每组配对频率中只激励一列，取最大列范数的本质上确界。这等同于用有限能量窄带包逼近孤立谱线的结果；对实信号可同时保留分属不同块的共轭谱线，不把恰好在 $f_s/4$、正负频率落入同一块的无限长单音算作孤立列。由上面的列范数，$S_2=2\sin(\Omega\delta/2)$，且 $S_{\mathrm{lp}}=1-\cos(\Omega\delta)$（$\Omega\le h/2$）或 $S_2$（$\Omega>h/2$）。后一种情形下，可在靠近带边的正宽度区间中使谱线及其镜像都在带内。

双输入块的列范数为 $c_1=2\sin(t/2)$、$c_2=2\sin(s/2)$。由于 $z-u=2\sin(t/2)\sin(s/2)$，两列内积的绝对值恰为 $v c_1c_2$。由 $2AB\le A^2+B^2$，方向 $(x_1,x_2)$ 的误差平方至多为 $(1+v)(c_1^2|x_1|^2+c_2^2|x_2|^2)$。因此 $S_j\le E_j\le\sqrt{1+v}\,S_j$（$j=2,\mathrm{lp}$）。若 $h/2<\Omega<h$、$\delta>0$，最坏块的带边极限满足 $c_1>c_2>0$（按列重排）且 $v>0$。其 Gram 矩阵非对角元非零，故最大特征值严格大于 $c_1^2$。要达到上界 $(1+v)c_1^2$，单位输入必须有 $x_2=0$（否则加权列能量严格小于 $c_1^2$），但此时误差平方仅为 $c_1^2$，故上界也严格。上界系数在 $\Omega\downarrow h/2$ 时逼近等号，因此不能对固定时偏统一缩小。

**如何构造最坏双频输入？** 当 $h/2<\Omega<h$、$\delta>0$ 时，取 $h/2<\xi<\Omega$ 且靠近 $\Omega$。在有符号频率 $(\xi,\xi-h)$ 上，令 $A=v c_1c_2$、$d_0=(c_1^2-c_2^2)/2$。因为 Gram 矩阵的右上元为 $iA$，最大右奇异方向可取 $(1,-i r)/\sqrt{1+r^2}$，其中 $r=A/(d_0+\sqrt{d_0^2+A^2})$。用这一配比激励两段配对窄带谱，再加入共轭谱以得到实信号：低正频率 $h-\xi$ 的谱系数幅值是高频率 $\xi$ 的 $r$ 倍，初相位领先 $90^\circ$（按本文傅里叶符号与偶通道 $+\delta$ 约定）。取窄带极限、再令 $\xi\uparrow\Omega$ 即逼近最坏值。例如 $\Omega/h=0.7$、$\delta/T=0.37$ 时，带边极限 $r\approx0.27536$，单频基准约为 $0.791412$，相干最坏值约为 $0.817217$。此例用于区分误差指标，不代表典型 ADC 的时偏量。

**相同幅度谱也可能有不同误差。** 固定非零的 $|\hat f|$，设 $J=(h-\Omega,\Omega)$（无重叠时取空集）。令 $Q_j$ 为各列误差能量之和除以输入能量，即逐频保留 Gram 矩阵的对角项再积分；单输入区间按全带或低通各自的列范数计算。对任意固定的谱幅度，平方相对误差的精确范围是 $[Q_j-C,Q_j+C]$，其中两种输出共享相位项

$$
C=\frac{2\int_J v c_1c_2\,|\hat f(\xi)|\,|\hat f(\xi-h)|\,d\xi}{\|\hat f\|_2^2}.
$$

这是因为每块的交叉项是 $-2v c_1c_2\operatorname{Im}(\overline{x_1}x_2)$；把相对相位统一设为 $\mp\pi/2$ 可达到两端，连续改变相位可取遍区间。对实信号所需的对称幅度谱，只在 $\xi>h/2$ 的块设置相位，再复制共轭谱即可；镜像块将坐标交换并取共轭，交叉项符号不变。均匀扫相位所得的**平方**误差平均仅为 $Q_j$。因此幅度谱或对角功率项本身不能确定相干输入的误差；这也不是把随机输入的 PSD 或 SNR 公式改写成确定性范数。

**恰好在 $f_s/4$ 的实正弦。** 对 $f(nT)=\cos(\pi n/2+\phi)$，在不做额外低通时，可直接以四个样本的周期均方定义相对 RMS 误差。正负频率互为镜像，故误差平方是 $2(1-u)(1+v\sin(2\phi))$：偶相位样本误差（略去交替符号）为 $(u-1)\cos\phi-v\sin\phi$，奇相位为 $-(u-1)\sin\phi+v\cos\phi$。相位扫测最大值为 $1-u+v$，在 $\phi=\pi/4$ 达到。这是周期 RMS 结果，不是 $\Omega=h/2$ 的有限能量诱导范数；若在精确谱线上另加理想低通，还需明确滤波器在截止点如何取值。

**有限能量右极限示例。** 取 $0<w<d$、$d+w<h/2$。实波包 $\operatorname{sinc}(wt/\pi)[\cos((h/2+d)t)-\sin((h/2-d)t)]$ 的四段矩形频谱互不重叠，频率镜像仍在输入带 $\Omega=h/2+d+w$ 内。两种输出的误差平方比相同，由等幅正交相位的 Gram 二次型在 $[d-w,d+w]$ 上平均，得 $2(1-uv)+2(v-u)\cos(\delta d)\operatorname{sinc}(\delta w/\pi)$。它与右极限平方相差至多 $|u-v|\delta^2(d+w)^2$；取 $w=d/2$，令 $d\downarrow0$，就以有限能量实信号逼近上述周期单音的最坏 RMS 比值，但不改变阈值处有限能量范数。Jamal 等 [10] §V 图 9 已使用双音，其两镜像与输入谱线不重合；此处既不把双音测试当作新方法，也不把旧前向相量的带边叠加当作新公式。

**二次衰减依赖参考时刻。** Jamal 等 [10] 的 §II、附录 III 已将单路时偏下的单音输出分成相移后的基频分量及交织镜像；其 §III 图 4 的简化方案虽然取消一个滤波器，保留的滤波器仍只作用于一个子通道，而不是合并流。对同一物理时差 $2\delta$，若样本时偏为 $(0,2\delta)$ 并以未偏移通道为时间基准，当 $\Omega\le h/2$ 时，同频因子为 $(1+e^{2i\xi\delta})/2$、镜像被理想低通移除。相对原输入的带内残差因子是 $(e^{2i\xi\delta}-1)/2$，故精确范数为 $\sin(\Omega\delta)$。保持实测流及低通不变，若改用 $f(\cdot+\delta)$ 作为比较目标，相对于这个目标的同频增益为 $\cos(\xi\delta)$，故精确误差是 $1-\cos(\Omega\delta)$。因此单说“通道相差 $2\delta$”不足以推出带内误差是二阶。

## 3. 合并样本流上单个因果 FIR 的限制

以下设 $p=\Omega T\le\pi/2$、$a=\Omega\delta$、$g=\pi/2-p$。以 $F(\theta)=\sum_{j=0}^N f_j e^{-ij\theta}$ 处理合并后的样本，$f_j\in\mathbb R$，目标延时为整数 $D\in[0,N]$。令 $H(\theta)=e^{iD\theta}F(\theta)$。比较的是全部奈奎斯特频带上的误差，不再另加投影。对 $p\le\pi/2$，原信号与镜像几乎处处落在不交频带；分别用 $H$ 加权，得到精确误差

$$
E(F,D)=\max_{|\theta|\le p}\left(\left|\cos(a\theta/p)H(\theta)-1\right|^2+\sin^2(a\theta/p)|H(\theta+\pi)|^2\right)^{1/2}.\tag{1}
$$

端点取通带内的单侧极限，角频率按 $2\pi$ 取模。名义 sinc 的相同归一化因子在此相消，故式 (1) 也直接衡量数字样本流的相对 $\ell^2$ 误差。

**逐分量最大误差与总能量误差并不等价。** 若改为取同频残差与镜像残差中较大的幅值，再对输入频率取上确界，便能把两项分别放到通带和镜像带，写成[经典加权 Chebyshev 误差](https://web.ece.ucsb.edu/Faculty/Rabiner/ece259/Reprints/080_FIR_digital_filter_designs.pdf)的标量形式（对线性相位子类）。这个标量目标与式 (1) 相差至多 $\sqrt{2}$，但零保护带下，设 $c=\cos a$、$s=\sin a$、$0<a<\pi/2$，其精确最优值是 $s/(c+s)$，由去延时常增益 $1/(c+s)$ 达到；式 (1) 的最优值则是 $s$，最优常增益是 $c$。因此，经典标量等波纹问题的最优值不能直接当成本文的总能量最优值。

[Yang 等 2019 年的交织 DAC 原文](https://ieeexplore.ieee.org/ielx7/6287639/8600701/08606907.pdf)式 (15) 也是对各加权失真／镜像分量分别取峰值后求最坏值，而不是在同一频率先合计残差能量。采用二阶锥规划并不会使两种目标等价。

**若接收端另做理想带内投影，结论不同。** [Analog Dialogue 图 2](https://www.analog.com/en/resources/analog-dialogue/articles/interleaving-adcs.html) 已说明信号位于 $f_s/4$ 以下时可在数字域滤除镜像。把该投影明确计入输出，在 $p\le\pi/2$ 时只剩式 (1) 的第一项，即使零保护带也如此：带边相接仅发生在零测集。对去延时的常增益 $H=k$，最小带内误差为 $(1-\cos a)/(1+\cos a)$，取 $k=2/(1+\cos a)$ 达到；当 $a\le0.01$ 时，甚至 $H=1$ 也已满足 $2a^2$。所以不能把下文的全带性能下界或阶数律用于另有理想带选滤波的指标；此处不把理想投影算作 FIR 的一部分。

如果不是删掉镜像，而是将镜像幅度在指标中乘固定权重 $0<\lambda\le1$，则在零保护带时最优误差仍为一阶，首项为 $\lambda a$。带边平均给出下界 $\lambda\sin a/\sqrt{\cos^2a+\lambda^2\sin^2a}$，单位增益加延时给出上界 $\sqrt{(1-\cos a)^2+\lambda^2\sin^2a}$。二阶误差要求镜像权重本身随时偏至少降至 $O(a)$；这是度量条件，不是又一种物理补偿结构。

**定理 2。** 当 $p=\pi/2$ 时，对任意允许的 $N,D$，最小 $E(F,D)=\sin a$。当 $p\in[\pi/3,\pi/2)$、$0<a\le0.01$ 且延时可选时，满足 $E(F,D)\le2a^2$ 的最小 FIR 阶数 $N_*$ 满足

$$
\frac{1}{10}\frac{\log(1/a)}{g}\le N_*\le5\frac{\log(1/a)}{g}.
$$

**证明。** 无保护带时，两个端点互为镜像。式 (1) 的两端平方值取平均为 $\sin^2a+\big(|H(p)-\cos a|^2+|H(-p)-\cos a|^2\big)/2$，故得下界。取纯增益和延时 $F(\theta)=\cos(a)e^{-iD\theta}$；被开方项为 $1+\cos^2a-2\cos a\cos(a\theta/p)$，在带边最大，达成下界。这个下界只用到响应连续性；不适用于不连续的理想投影。

有保护带时，假定 $E\le2a^2$。对 $\theta\in[p/2,p]$，记 $t=a\theta/p$。从 $\cos t\ge1-t^2/2\ge1/2$、$\sin t\ge t/2$ 及式 (1) 得 $\big||H(\theta)|-1\big|\le5a^2$ 和 $|H(\theta+\pi)|\le8a$。实 FIR 的幅度平方可写作次数至多 $N$ 的代数多项式 $P(\cos\theta)$，因为其自相关是实偶序列。令 $\gamma=\cos p$、$\beta=\cos(p/2)$、$Q(x)=P(x)-P(-x)=xS(x^2)$。当 $x\in[\gamma,\beta]$ 时，$|P(x)-1|\le11a^2$、$|P(-x)|\le64a^2$，故 $|Q-1|\le75a^2$、$|Q+1|\le3$。于是 $R(s)=1-sS(s)^2$ 次数至多 $N$，$R(0)=1$，而在 $[\gamma^2,\beta^2]$ 上 $|R|\le225a^2$。把该区间仿射变换到 $[-1,1]$。对于该区间上绝对值不超过 1 的次数至多 $N$ 的实多项式，区间外绝对值不超过相应点的 $|T_N|$，而 $|T_N(x)|\le e^{N\operatorname{arcosh}|x|}$。由此得

$$
N\ge\frac{\log(1/(225a^2))}{\operatorname{arcosh}((\beta^2+\gamma^2)/(\beta^2-\gamma^2))}.\tag{2}
$$

令 $r=\gamma/\beta=2\beta-1/\beta$，则 $r\le1/\sqrt3$、$|dr/dp|<2$、$r(\pi/2)=0$，故分母 $2\operatorname{artanh}r\le3r\le6g$。分子在 $a\le0.01$ 时不小于 $0.8\log(1/a)$，即得声称的下界。

上界用 Chebyshev 节点插值。设 $m=\lceil\operatorname{arcosh}(a^{-2})/(2\operatorname{artanh}\gamma)\rceil$，令 $R_m(s)=T_m((1+\gamma^2-2s)/(1-\gamma^2))$，以其 $m$ 个零点插值 $s^{-1/2}$ 得多项式 $J_{m-1}$。对 $t\ge0$，在同一批节点插值 $(s+t)^{-1}$，所得多项式为 $(1-R_m(s)/R_m(-t))/(s+t)$，因为分子在 $s=-t$ 消去。再用 [逆平方根的 Stieltjes 积分表示](https://arxiv.org/abs/2002.01682v3) $s^{-1/2}=\pi^{-1}\int_0^\infty t^{-1/2}/(s+t)\,dt$；积分与插值可交换，因为节点有限且均为正。对 $s\in[\gamma^2,1]$，有 $|R_m(s)|\le1$、$R_m(-t)\ge R_m(0)=\cosh(2m\operatorname{artanh}\gamma)$，所以 $|1-\sqrt{s}J_{m-1}(s)|\le1/R_m(0)\le a^2$。

取 $H(\theta)=(1+\cos\theta\,J_{m-1}(\cos^2\theta))/2$，则通带 $|H-1|\le a^2/2$，镜像带 $|H|\le a^2/2$。式 (1) 的两个误差分量幅值分别不超过 $a^2$ 和 $a^3/2$，故 $E<2a^2$。该响应是次数至多 $2m-1$ 的实偶三角多项式，延时 $D=2m-1$ 即得阶数至多 $4m-2$ 的实因果 FIR。由于 $\operatorname{artanh}(\sin g)\ge g$，故 $4m-2\le 2\operatorname{arcosh}(a^{-2})/g+2\le5\log(1/a)/g$。∎

同一构造的过渡带内也有 $0\le H\le1$：当 $0<s\le\gamma^2$ 时，$0\le1-R_m(s)/R_m(-t)\le1$，对预解式积分可得 $0\le\sqrt{s}J_{m-1}(s)\le1$；$s=0$ 处直接取 $H=1/2$。因此全频带增益 $|F|\le1+a^2/2$，未计入系数量化。

**半带构造不等于 ADC 最优设计。** 上述可行构造的去延时响应满足 $H(\theta+\pi)=1-H(\theta)$，这是[经典半带 FIR 的互补关系](https://authors.library.caltech.edu/records/czbzh-df707)。即使限定在这一实偶子类，式 (1) 的点态平方误差也等于 $(H-\cos t-\sin^2t)^2+\sin^2t(1-\cos t)^2$，其中 $t=a\theta/p$。它并非对常数 1 的等波纹误差。特别地，零保护带时该子类强制 $H(\pi/2)=1/2$，其最优 ADC 误差为 $\sqrt{5/4-\cos a}$（只施加实偶性和互补性时，常响应 $1/2$ 达界）。它不小于一般共享 LTI 的 $\sin a$，在 $0\le a\le\pi/2$ 内仅当 $a=\pi/3$ 时相等。

**延时与阶数不同。** 若另要求全带增益不超过固定的 $M\ge1$，[技术底稿的式 (F6)](./jittered_sampling_note.md) 给出与阶数无关的目标延时下界。证明分别控制圆盘内的 $F(z)$ 与 $F(z)-z^D$：前者在镜像弧很小，后者在通带弧很小，两者之差的模在 $|z|=e^{-g}$ 处为 $e^{-gD}$。Poisson 核给出两弧相对于内点的权重，从而对充分小的 $a$，有 $D\ge [\log(1/(8a))/(6\pi)-\log(2M+1)]/g$。把上述 Chebyshev 响应除以 $1+a^2/2$ 可使增益不超过 1，同时保持 $E<2a^2$，因此该条件下最小目标延时也是 $\Theta(\log(1/a)/g)$。这不是群延时界，也不适用于没有指定全带增益上限的设计。

**为什么必须限制增益。** 有正保护带时，去除全带增益和阶数限制，即使固定 $D=0$，式 (1) 的误差也能任意小。这直接由 Mergelyan 定理得到：在互不相交的通带、镜像闭弧上用同一个实系数因果多项式分别逼近 $\sec(a\theta/p)$ 和零。代价是带外增益；[技术底稿](./jittered_sampling_note.md) 用两弧上的对数均值给出可计算的增益下界。对充分小的 $a$，若仍要求 $E\le2a^2$，则 $\log(1+\|F\|_\infty)$ 至少为 $\log(1/a)/g$ 的常数倍（$0<g\le\pi/6$）。例如 $a=g=0.01$ 时，$\log_{10}(1+\|F\|_\infty)$ 的数值下界从圆心估计的约 $93.9154$ 提高到式 (F7) 的约 $111.4008$。这不是最优增益估计，也不是零延时设计建议。

**与其他有限阶设计的关系。** Jiang 等 [3] 在各子 ADC 上分别滤波；Johansson [4] 构造周期时变 FIR，按相位分别最小化积分平方误差。Johansson 等 [7] §III-A 式 (3)–(5) 让已在目标网格上的偶相位直通；§VI 式 (50)–(54) 给出轻度过采样时、覆盖一段时偏的 minimax 设计，并明确指出两个约束可通过式 (14) 联系。按同一个输入频率对齐，若奇相位重建后的复幅度为 $L$，同频残差和镜像残差就是 $(L-1)/2$ 和 $(1-L)/2$。因此在两带几乎处处不重叠时，联合能量范数是任一支路最大误差的 $\sqrt{2}$ 倍；分别计量与合并计量并非本质区别。真正的区别是可行类：以 [7] 的偶相位为参考，若两相位共用一个 FIR，且要求偶相位在开频带内精确保真，那么对非整数采样周期的相对时偏，唯一可能的共享 FIR 是目标纯延时（证明见[技术底稿的文献对照](./jittered_sampling_note.md)）。这不等同于式 (1) 的平均参考时钟和允许两相都有误差的设计，因而不能直接从 [7] 的优化推出定理 2 的零保护带精确下限。

**正保护带的阶数量级有经典先例。** [Malykhin 与 Ryutin，§1 式 (10)](https://arxiv.org/html/2306.11613v2#S1.E10) 转述 Ivanov 与 Totik 的对称双区间符号函数逼近界：在次数与间隔的乘积超过固定阈值后，最佳误差上下界均指数依赖这个乘积，常数不随小间隔变化。式 (1) 导出的奇多项式 $Q=P(x)-P(-x)$ 在归一化后的两段上以 $O(a^2)$ 误差逼近符号函数，区间半间隔为 $\cos p/\cos(p/2)\asymp g$；反向用有界奇多项式构造半带频响，并加延时即可实现因果 FIR。因此 $\Theta(\log(1/a)/g)$ 的双参数量级可由已有逼近理论推出，不作为原创主张。定理 2 保留的是这一 ADC 指标下的自含推导、可计算的有限参数界和零保护带的精确值。

[Wang 等 2016，§II–III](https://arxiv.org/html/1603.01472v1#S2) 给出了更接近工程用法的阶数估计，但其式 (1) 是均匀采样后乘模拟响应 $Q_c$，式 (3)–(7) 对同一标量响应分别设通带、阻带波纹，式 (10)–(15) 则在 $\Delta_\omega T_s\in[0.05\pi,0.15\pi]$ 内拟合阶数，而不是证明间隔趋零时的必要阶数。对本文自身的两个残差，若总误差目标为 $\eta$，分别限幅到 $\eta/\sqrt{2}$ 就足够，而各自不超过 $\eta$ 仅是必要条件。即使采用这组标量界，镜像权重仍由产生它的**输入频率**决定，并在镜像带中心为零，不能直接把 Wang 等的 $\Delta_\omega$ 和波纹参数代入式 (1)。

**零保护带：稳定因果 IIR 也不能降低最优误差。** 对任意固定非负整数目标延时，在两相位共用一个 $\ell^2$ 有界因果 LTI 的条件下，式 (1) 的最小误差仍为 $\sin a$，其中一般频响按本质上确界取值。证明用解析频响控制带边两侧的加权平均差，再对互为镜像的两条带边使用 Jensen 不等式，不依赖频响连续性；常增益加目标延时达界。见[完整技术底稿 §6.3](./jittered_sampling_note.md#63-用单个因果-fir-代替理想低通保护带与阶数)。若另限制全带增益 $\|F\|_\infty\le M$，因果最小误差为 $[\sin^2a+(\cos a-M)_+^2]^{1/2}$。作为对照，允许不连续的双边 $\ell^2$ 有界 LTI 时，最小误差为 $(1-M\cos a)_+$；当 $0<a<\pi/2$，其精确重建所需最小增益为 $\sec a$。这不意味着双边 BIBO 稳定滤波器能达成同样结果：绝对可和的冲激响应仍有连续频响。该推论不限制周期时变滤波，也不推广正保护带阶数界；**是否已有同模型结论尚待核查**。

**Chan 等的 FIR/IIR 设计与共享频响。** 已核读 Chan、Zhao 与 Lim [24] 正文。图 2(b) 与 §III-A 式 (3)–(5) 允许各支路分别设计 $F_k$。把两路强制设为 $F_0=F_1=F$，只保留对称时偏并对齐单位增益目标与延时，其前向公式就给出式 (1) 的同频和镜像残差；这部分不是新模型。该文虽提到 minimax，显示的式 (6)–(8) 是加权积分平方误差及其 SOCP 形式，式 (12)–(13) 给混叠项单独设峰值约束；§III-C 的 IIR 由 FIR 模型降阶得到。即便限制为同一个纯增益加目标延时，等权积分平方误差的最优增益是 $\sin(a)/a$，零保护带式 (1) 的最优增益却是 $\cos a$。原文所核段落未见在带边相接时对共享因果 LTI 取极小值并得到 $\sin a$，也未见本文的双参数阶数结论；不据此主张首创。

若把 Chan 等的单项限幅条件用在本文模型中，即在零保护带限制整个镜像支路的峰值不超过 $\rho$，同时仍最小化式 (1) 的**总误差**，则对 $s=\sin a>0$、$c=\cos a$，最优值为 $\sqrt{s^2+(c-\rho/s)_+^2}$。因为带边可用的响应落在半径 $\rho/s$ 的圆盘中，原来的带边平方误差下界多出该圆盘到 $c$ 的距离平方，纯增益加延时达到下界。只有当 $\rho<sc$ 时，加紧镜像限幅才会抬高最优总误差；要求镜像恒为零时，最优总误差为 1（零输出）。这是两个目标不等价的例子，不是对原论文优化结果的替代。

沿这一引用链，已核读 [Seo 等 §V-A 式 (7)–(10)](https://web.ece.ucsb.edu/Faculty/rodwell/publications_and_presentations/publications/Seo_MTT_2005_journal.pdf) 和 [Lim 等式 (2)–(4)、(10)–(21)](https://web.pkusz.edu.cn/adsp/files/2015/10/Time-Interleaved-Analog-to-Digital-Converter.pdf)：前者分别设计各通道 FIR，后者也给出按输出相位设计的估计器，两者所核公式使用频率网格上的加权最小二乘。把全速 FIR 拆成偶、奇两相时，两个对角滤波器必须相同，两个交叉滤波器必须只差一个半速采样延时。故「用多相实现」本身不是区别，要看这两条系数约束是否成立。所核公式未给出同时满足该约束和式 (1) 误差指标的两项极限结果。

**恢复整条链的移位不变性，不等于校正器本身必须是 LTI。** [Seo 等的 Asilomar 论文](https://wcsl.ece.ucsb.edu/sites/default/files/publications/blindmismatch_twochannel_munkyo.pdf) §II、图 1(d) 和图 2 用两支路校正，使 ADC 与校正器的串联恢复移位不变；§IV 式 (7) 用循环谱矩阵描述宽平稳性。在本文不重叠频带模型中，串联系统一拍交换子的范数正好是镜像支路增益上确界的两倍，并不约束同频增益是否正确。故该文的盲校准条件不是式 (1) 的确定性总误差目标，也不是对共享校正器的可行类限制。

[Seo 等的 ICASSP 2007 作者稿](https://wcsl.ece.ucsb.edu/sites/default/files/publications/blindmismatch_icassp_munkyo.pdf) §2 先逆转估计的混叠矩阵，再从两支路频响取抽头；§4 优化的是非零循环频率的自相关。更接近本文指标的是 [Nguyen–Do 的 SPIE 2007 作者稿](https://minhdo.ece.illinois.edu/publications/sr_spie.pdf)：其 Problem 1 已以诱导误差范数为最小化目标，式 (8) 给出等价的离散模型匹配形式；不能用「只比较单音或混叠」来区别。其设计变量是半速 $2\times2$ 矩阵 $K$；按式 (12) 的支路约定，共享一个全速滤波器 $F$ 要求 $F_1(z)=F(z),\ F_2(z)=z^{-1}F(z)$，也就是 $K$ 满足上文的跨相位抽头约束。原文设计步骤不施加这两条约束，误差分母也取模拟预滤波前的输入能量。所核公式未给出本文零保护带下的共享因果最优值。

**过采样能降低逐相均衡的复杂度，这一工程结论已有先例。** [Ponnuru–Madhow 的 WCNC 2010 作者稿](https://wcsl.ece.ucsb.edu/sites/default/files/publications/sandeep_wcnc.pdf) §II-B 式 (6)–(7) 的均衡器作用于合并流，但按输出相位切换系数。若加上本文的共享约束 $G_0=\cdots=G_{L-1}=G$，则式 (7) 中的单位根求和使均衡器自身的非零调制支路全部消失，式 (6) 退化为 $Y'=GY$；这不消除 ADC 已产生的镜像。其 §III 的式 (30) 和引理 1 在两倍过采样及行列式无公共零点条件下给出有限长零迫解，依赖可独立选择的支路变量，并非在共享约束下求连续频带最坏总误差。

同样，[Strohmer–Tanner 的 SIAM 期刊原文](https://people.maths.ox.ac.uk/tanner/papers/nonuniform_strohmer_tanner_SIAM.pdf) §4 式 (4.3)、(4.6)–(4.9) 与定理 4.2 给每个均匀子网格配一个重建核，再将各支路相加。其根指数上界控制的是有限样本窗口内的**逐点重建误差**，收敛参数是距窗口边缘的距离；它不是式 (1) 对全部输出样本的相对能量最坏误差，也不是共享 FIR 的最小阶数下界。原文未给出本文约束下的两个极限值。

**只设计一个原型，不等于只用一个共享滤波器。** [Vaidyanathan–Liu 1990 原文](https://authors.library.caltech.edu/records/888k3-07f79) 图 1、图 6 和式 (12)、(16) 用同一个低通原型的多相分量与常数矩阵实现多个综合响应，从**均匀离散网格上保留的整数索引样本**恢复原序列。其例子用原型的过渡带与波纹控制失真和混叠（式 (25) 后），不是对含分数时偏的合并流、在式 (1) 的约束下优化单个频响。不能因两者都出现「一个低通滤波器」就将该文当作零保护带极小值或正保护带最小阶数的等价定理。

同理，一个 FIR 微分器用到合并流的全部样本，也不代表**整个校正器**是共享 LTI。[Centurelli 等的 IMEKO 原文](https://www.imeko.org/publications/iwadc-2011/IMEKO-IWADC-2011-37.pdf) §II 图 1 与式 (4)–(5) 用参考 ADC 的残差做逐相 LMS，合并流卷积只用于估计导数；[Hu 等的预印本](https://arxiv.org/abs/1806.09120v1) §III 式 (13)–(15) 和图 4 则直接在各子 ADC 路径上使用取决于通道参数的 FIR，再重排输出。两个例子都不能用抽头数或校准后的杂散指标推翻式 (1) 对共享滤波器全输出能量误差的限制。

[Lin–Vaidyanathan 1998 原文](https://authors.library.caltech.edu/records/dypaw-eb547) §II 图 6、定理 1 与式 (6)–(7) 已给出两路周期非均匀带通采样在平均奈奎斯特率的精确重建：两路采样各用一个综合响应，响应为分段常数，允许理想砖墙滤波。这里的「平均奈奎斯特率」不是本稿的「输入带与时偏镜像刚接触」；即使采样时刻可以用同一种双相参数化，允许的综合算子和所求量仍不同。因此这项精确重建不与式 (1) 的零保护带误差下界冲突。

[Hu 与 Yi 2022 年的欠采样校准论文](https://doi.org/10.3390/app122111029) §3.2 式 (15)–(19) 从参考 ADC 生成逐通道目标，并用有限记录的最小二乘分别估计校正 FIR。其 §4.1 使用带通分数延时来生成高奈奎斯特区的参考，因此文中的「突破子 ADC 第一奈奎斯特区」不是让低通输入的保护带趋零。表 4 比较的是特定校准实验的抽头与性能，不是共享因果 FIR 的必要阶数。

[Sung–Choi 2025 作者稿](https://arxiv.org/html/2503.10022v3#S3.SS3.SSS2) 式 (14)–(19) 则按通道选用分数延时抽头，遇到导频替换造成的缺样再切换至高通抽头，并用迭代求解恢复信号。统一增加实现延时不会消除这种按样本位置选择抽头的依赖。其重建 NMSE 和通信 BER 不是式 (1) 对无缺样、固定交替时偏及单一共享 FIR 的连续频带最坏误差。

[Liu 等 2017 年机构库作者稿](https://researchrepository.ucd.ie/server/api/core/bitstreams/e31229eb-f8b5-4ef2-9cbc-a878bdc79cbb/content) §2 式 (6)–(8)、图 2 已直接给出合并流微分后乘 $(-1)^n(r_0-r_1)/2$ 再相减的固定拓扑。对称时偏时，该系数的幅度就是本稿周期二示例使用的实际时偏与采样周期之比。即使把估计系数冻结，$(-1)^n$ 仍保留通道相位，因此这是周期时变补偿的先例，不是式 (1) 所限的共享 LTI；§3 的测试音估计也不属于式 (1) 的优化问题。

**已有有限块最坏误差与单音校准结果。** [Sandeep–Madhow 的 OFDM 作者稿](https://wcsl.ece.ucsb.edu/sites/default/files/publications/scalable_san.pdf) §III 对有限块算子 $A$ 的两模态近似 $A_2$ 取最坏相对误差 $\sup_x\|(A-A_2)x\|/\|Ax\|$，用广义奇异值计算；§IV 以块 FFT 和矩阵逆处理接收符号，并非设计统一因果 FIR。若 $A$ 等距，换分母不改变范数，因此不能只把归一化不同当作差异；真正的区别还包括残差算子与可行滤波器。另据 [Chan 等 2025 预印本](https://arxiv.org/html/2511.20763v1#S3) §III 式 (13)、(18)–(24)，单音镜像相量的通道 DFT 及反演可用于估计失配参数；这不是给定时偏后在共享 FIR 类上最小化全带误差。两者均不支持把最坏误差评价或失配相量分解本身当作贡献。

**可以逐路调延时，不等于可以跨路重建。** [Yi 等的 ATS 2013 原文](https://kobaweb.ei.st.gunma-u.ac.jp/news/pdf/2013/taiwan-wu_minghui2013.pdf) §III 图 3 以跨通道相关估计方向，并在两个低速支路上分别选择延时滤波器。若各相位只用本相位样本，零保护带下最优误差取决于目标延时的奇偶性：偶数拍为 $\sin a$，奇数拍为 $\cos a$（各支路须容许实现相应整数延时的抽头）。通带两端映射到同一个半速频点，最优滤波器用最接近理想分数延时的整数延时及适当增益达界。这是[经典分数延时响应](https://ccrma.stanford.edu/~jos/pasp/Fractional_Delay_Filters.html)的端点推论，并非 Yi 等给出的界，也不限制允许跨相位取样的校正器。推导见[技术底稿](./jittered_sampling_note.md)。

**有限网格与连续最坏误差。** 在零保护带，若 FIR 阶数和增益均不预先限制，对任意有限对称的带内网格，可在同频节点插值得到目标响应、在镜像节点严格置零，使网格误差为零；同一个 FIR 的连续频带误差仍至少为 $\sin a$。若使用两带边的单侧极限作为测试点，两点便足以恢复这一精确下界。这个对照不否定固定阶数下的网格优化；[技术底稿](./jittered_sampling_note.md) 给出了按抽头和网格间距计算的连续误差上界。

**与微分校正的直接重合。** Tertinek 与 Vogel [9] §IV–V（式 (24)–(27)）已给出单级微分器加时变乘法及二阶重建残差对应的单音 SNR 尺度；[20] §IV–V 及附录 A 把它扩展到多级，并分析单级二阶残差的来源。[Wang 等 2022 年正文](https://doi.org/10.1109/TSP.2022.3174407) §III-B 图 5 及式 (27)–(33) 的平均参考时钟单支路方案，在统一乘法符号和时偏单位后，就是本文用的奇偶切换结构；其式 (28)–(29) 同时给出基频和镜像传递项。该文的三阶镜像结论不是三阶总波形误差。把其乘数改为估计值即可读出一阶偏差项，把理想微分器代入其同频项也可得到精确校准时的带边二阶项（技术底稿给出对照）。因此，结构、二阶总误差机制、线性失准机制和理想带边系数不单列为候选贡献；式 (5)–(7) 中待比较的是指定有限抽头选阶规则下的全带精确极限、固定乘数的最坏区间及截断修正。另据 [Wang 等 2023 年原文 §2](https://link.springer.com/article/10.1007/s00034-023-02442-y#Sec4)，微分器自身的加权频响误差也不是式 (1) 的合并流总误差。

[Divi 与 Wornell 原文](https://sia.mit.edu/wp-content/uploads/2015/04/2009-divi-wornell-stsp.pdf) 式 (14)、(24)–(30) 和附录 I 表明：即使作用于合并流，微分后若按相位使用不同乘数，整体仍是时变的。[Nakamura 与 Oshima 原文](https://www.jstage.jst.go.jp/article/transfun/E109.A/5/E109.A_2025GCP0005/_pdf) §3 式 (8)–(10)、图 7 则用参考 ADC 分阶估计校准参数，再级联补偿；固定已收敛的参数并不等于所有相位共用同一频响。用 $S$ 表示一拍移位，这一区别可量化：零保护带时，若有界因果双周期校正器 $L$ 将相同的总误差降到 $E<\sin a$，则 $\|LS-SL\|\ge 2(\sin a-E)$。这是定理 2 的推论，而非新校正方法；见[技术底稿](./jittered_sampling_note.md)。

[Pillai 与 Johansson 2012 年正文](https://doi.org/10.1007/BF03549555) §3.1 式 (17) 在极端时偏下选固定对称子滤波器；§4–5 式 (35)、(53) 在频率与时偏区间上积分平方残差，并允许乘数按给定时偏更新。Johansson 与 Löwenborg [18] §IV–V 使用过采样与分数延迟综合滤波器组，§VI-C 式 (77)–(81) 已给出时偏测量失准引起的传递函数误差界。故跨时偏区间设计与测量误差分析都有先例；本文的区间计算要求整段共用同一个乘数，对真实时偏和所有有限能量输入取最坏值，不是区间积分或允许使用每个真实参数的设计。相邻的两篇会议论文 [15]–[16] 和多通道期刊文 [17] 仍只核对了引文或摘要，不作为正文证据。

Johansson 与 Löwenborg 的 2006 年期刊摘要 [21] 讨论利用轻度过采样设计时变 FIR，并在周期情形下分别约束失真与混叠传递函数；其引文表回指 [18] 和 Prendergast 等 [22]。[22] 的摘要讨论用多速率分析、综合滤波器组把周期非均匀样本恢复为均匀序列。两篇均未取得正文：这里仅用来定位已有的重建设计，不用来排除定理 1 或定理 2 的等价先例。

[Lesellier 等的双通道 HFB ADC 作者稿](https://hal.science/hal-00766542/document) §II 式 (1)–(2) 分别给出同频与混叠传递函数，允许两路综合滤波器独立设计，并用两个独立峰值规格验收；§III-B 图 2 通过迭代调整支路 IIR 阶数和参数达到规格。原文的保护带是相对输入奈奎斯特率的过采样余量，不能直接代入本文输入与时偏镜像之间的间隙 $g$。它为滤波器长度与性能的设计取舍提供实例，不是式 (1) 在共享因果 LTI 类上的精确最优值或必要阶数。

[Liu 与 Zhao 的 HFB ADC 原文](https://www.jstage.jst.go.jp/article/elex/15/8/15_15.20180007/_pdf/-char/en) 已明确讨论理想综合响应的跳变及用过采样缓解逼近困难。其 §2–3 根据逐支路完全重建方程求综合响应，§4 式 (7) 在过采样带修改的是**设计模型中的模拟分析响应相位**，§5 表 I 比较四路综合 FIR 的长度和 SFDR。跳变机制有明确先例；该例的设计变量和指标不是固定交替时偏下共享一个因果滤波器的联合能量最坏误差，表 I 也不是最低阶的必要性证明。

[Lelandais-Perrault 等的 HAL 作者稿](https://hal.science/hal-00424380/document) §II-D 式 (25)–(27) 已在每个频率计算同频与混叠的联合残差能量，但随后对频率**积分**，并允许各支路的综合 FIR 独立设计。其图 4 是每路固定 128 个系数下的过采样比较；这不能替代式 (1) 所求的共享滤波器连续最坏误差，也不提供最低阶的必要性证明。

[Oliaei 1998 年会议原文](http://congres.cran.univ-lorraine.fr/1998/ICASSP_98/pdf/author/ic981589.pdf) §II 图 1–2、式 (3) 的渐近完全重建来自提高**模拟分析滤波器对数字原型的逼近阶数**，并保留各路数字综合响应。§IV 用 Padé 逼近讨论模拟滤波器稳定性。这不是在模拟时偏固定时提高合并流上单个数字 FIR 的阶数，因此该渐近结论不与零保护带的误差下界矛盾，也不是正保护带的数字最小阶数定理。

[Satarzadeh、Levy 与 Hurst 的 ISCAS 2007 作者报告](https://www.ece.ucdavis.edu/~levy/iscas07-pres.pdf) 第 11–17 页式 (9)–(13) 只校正第二通道，使它匹配第一通道的采样保持响应。第 19、22 页的抽头数实验近似的是该方案的校正频响；作者把最大杂散约 43 dB 的衰减上限归因于一阶矩阵逆近似。这是**固定近似方法的上限**，不是对所有合并流共享 LTI 滤波器的最优误差下界。作者使用“一只 FIR”也不意味着两路交织后共用一个频响。

Jamal 等 [10] 更直接地讨论了**时偏校正的抽头数与频带边缘**：§III 式 (11)–(16) 分别要求同频保真与镜像消除，图 4(c) 保留的是交织前的子通道校正；印刷页 136 的图 11 和表 I 比较抽头数与 SNDR，其中图 11 使用 10 位 ADC 和总奈奎斯特频率 90% 处的单音；印刷页 137 的图 12 再用固定 29 抽头扫描单音输入频率。图 11 的测试频率对应全速归一化角频率 $0.9\pi$，已高于本文的镜像接触点 $\pi/2$，不是从 $p<\pi/2$ 令 $g\downarrow0$ 的实验。该文是带边校正困难和抽头数取舍的直接先例，但其仿真没有求解式 (1) 的全带联合最坏误差，也不是共享 FIR 阶数的必要界。

**与混合滤波器组的区别。** Wang 与 Zhang [5] §2.1 图 2、式 (1) 的指标是从模拟预滤波器 $H_0$ 前的连续驱动 $v(t)$ 到数字误差序列 $e(k)=y(k-d)-\hat y(k)$ 的诱导范数，分母为 $\|v\|_{L^2}$；其 §2.2 假设各 ADC 同步采样，再用 LMI 设计各路数字综合 FIR。沿其参考文献 [2] 核读的 Nguyen 与 Do [19] 作者稿已把通道分数延迟纳入同类最坏误差设计：模型含连续 $L^2$ 驱动、模拟 fractional-delay 通道、数字合成 FIR，并讨论延迟估计误差的鲁棒性。该文 §VI 图 14 的 sinc 基线是**逐路按延迟匹配、截断为 23 抽头再交织**，不是定理 1 中直接交织后用名义 sinc 的重建。定理 1 的分母是带限信号自身的能量范数；定理 2 只允许合并流上的单个 LTI FIR。两种范数可经本文的能量保持映射对应，故不能仅凭数字/连续输出形式或“是否用诱导范数”主张新颖。最坏误差框架和分数延迟设计已有先例；这些模型区别也不能排除文献中已有等价特例。

**与单音 SNDR 的精确对应。** Ghosh 与 Sahoo [6] §IV 从单音与名义交织出发，§V 式 (47) 比较输出基频功率与混叠、量化噪声功率。取两通道偏移为 $+\delta,-\delta$，其式 (56) 就给出同频系数 $\alpha=\cos(\xi\delta)$ 与镜像系数 $\beta_1=i\sin(\xi\delta)$；把它应用到一对频率并减去理想输出，即得到定理 1 的块 $B$。不计量化噪声时，孤立频率的平方相对残差是 $|\alpha-1|^2+|\beta_1|^2$，不是式 (47) 的 SNDR；低通排除镜像时只剩 $|\alpha-1|^2$。因此，本文的孤立频率结果及定理 1 在半带宽及以下的两个分支都直接来自已知系数。进一步的对照是：两输入频率共享输出坐标时，定理 1 保留相干交叉项，对所有有限能量带限输入求诱导范数，并给出带内投影下的半带宽右极限。在已核对的 §§IV–VI 中未见这些极值闭式，也未见定理 2 对合并流单 LTI FIR 的必要阶数结论。这只界定与 [6] 的关系，不证明其他文献没有等价结果。

**结构对照：允许周期时变时，零保护带也能达到二次误差。** 设 $p=\pi/2$、$0<a\le0.01$、$\epsilon=a/p$。令 $M y$ 表示序列 $((-1)^n y_n)_n$。构造一个中心化 FIR $D_m$，频响为 $i d_m(\theta)$，其中 $d_m(\theta)=\sin\theta\sum_{k=0}^{m-1}c_k\sin^{2k}(\theta/2)$，$c_k$ 为 $\arcsin\sqrt{x}/(\sqrt{x}\sqrt{1-x})$ 的幂级数系数。输出取 $y-\epsilon M D_m y$ 后统一延时 $m$，即阶数至多 $2m$ 的实系数因果周期 2 FIR，比较对象仍是名义均匀样本延时 $m$，不加理想投影。

系数 $c_k$ 非负且不超过 1：将 $\arcsin\sqrt{x}/\sqrt{x}$ 的系数逐项放大为 $(1-x)^{-1/2}$ 的系数，再与 $(1-x)^{-1/2}$ 相乘，所得上界为 $(1-x)^{-1}$ 的系数。对 $|\theta|<\pi$，未截断的 $d_m$ 级数等于 $\theta$，故 $|d_m(\theta)|\le|\theta|$；在 $|\theta|\le p$，截断误差至多 $2^{1-m}$。取 $m=\lceil\log_2(4/(pa))\rceil$，使其不超过 $pa/2$。

对通带输入频率 $\theta$，令 $t=\epsilon\theta$。校正后减去目标的原频率和镜像残差分别为 $\cos t-1+\epsilon d_m(\theta+\pi)\sin t$ 与 $i(\sin t-\epsilon d_m(\theta)\cos t)$。频率按 $2\pi$ 取模，利用 $|\theta|(\pi-|\theta|)\le p^2$，第一项绝对值至多 $3a^2/2$；第二项用 $|\sin t-t\cos t|\le |t|^3/3$（积分 $t\sin t$）和截断界，得至多 $a^2/2+a^3/3$。两频带几乎处处不交，故二者平方和开根后的上确界小于 $2a^2$。这给出零保护带下 $O(\log(1/a))$ 阶的构造：它不受单 LTI 的 $\sin a$ 下界限制。这里用它验证定理 2 的适用范围，不主张周期时变校正本身新颖，也不主张该构造阶数最优。

**时偏估计不准时。** 固定 $0<A\le0.01$，实际时偏满足 $0\le a\le A$，估计量满足 $|\hat a|\le2A$；只用已知设计上限 $A$ 选 $m=\lceil\log_2(4/(pA))\rceil$。把校正乘数换为 $\hat a/p$，仍以相同延时的理想均匀样本为目标。记此时的最坏相对误差为 $E_{\mathrm{per}}$，则

$$
\left|E_{\mathrm{per}}-|a-\hat a|\right|\le 3A^2.\tag{3}
$$

证明只需在上述两个残差中把乘在 $d_m$ 前的 $\epsilon$ 换成 $\hat a/p$，而 $t=a\theta/p$ 保持不变。原频率残差绝对值不超过 $A^2/2+2A^2$。镜像残差除以 $i$ 后，减去 $(a-\hat a)\theta/p$，由 $|\sin t-t|\le|t|^3/6$、$1-\cos t\le t^2/2$、$|d_m(\theta)|\le|\theta|$ 及 $|d_m(\theta)-\theta|\le pA/2$，得到余项绝对值不超过 $A^2+7A^3/6$。两个余项的欧氏范数小于 $3A^2$；取范数的本质上确界并用反三角不等式即得式 (3)。因此在设计上限与实际时偏同量级（$A=O(a)$）时，**这一构造**保持二阶误差当且仅当 $|a-\hat a|=O(a^2)$。这不是所有校准器的精度下界，也不保证使用估计值时仍满足具体常数 $2a^2$。

**给定参数的连续频率误差界。** 记 $b=\hat a$、$d_*=d_m(p)$。对生成函数 $C(x)=\arcsin\sqrt{x}/\sqrt{x(1-x)}$ 求导得 $2x(1-x)C'(x)+(1-2x)C(x)=1$，所以 $c_0=1$、$c_k=2k c_{k-1}/(2k+1)$。系数递减，因而 $|d_m(\theta)-\theta|\le r_m:=2^{1-m}c_m$（$|\theta|\le p$），且 $d_*=\sum_{k=0}^{m-1}c_k2^{-k}$。令 $L_m,U_m$ 为下列两个欧氏范数，则 $L_m\le E_{\mathrm{per}}\le U_m$：

$$
\begin{aligned}
L_m &= \left\|\left(\cos a-1-\tfrac b p d_*\sin a,\ \sin a-\tfrac b p d_*\cos a\right)\right\|_2,\\
U_m &= \left\|\left(\tfrac12 a^2+|b|a,\ |a-b|+\tfrac{|b|}{p}r_m+\tfrac16 a^3+\tfrac12|b|a^2\right)\right\|_2.\tag{4}
\end{aligned}
$$

下界是从通带内部趋近 $\theta=p$ 的残差范数：此时 $d_m(\theta+\pi)\to-d_*$，无需在带边放置无限长单音。上界用 $|\theta|(\pi-|\theta|)\le p^2$ 控制原频率残差，用 $|d_m(\theta)-\theta|\le r_m$ 控制镜像残差，其余三角函数余项与式 (3) 相同。它允许直接判定部分参数是否达到指定误差目标，无需把频率网格最大值当作连续上界。

**小偏差的精确二阶常数。** 若 $a\downarrow0$、$a\le A=O(a)$，且 $(b-a)/a^2\to\lambda\in\mathbb R$，则对上述固定抽头选阶规则，

$$
\lim_{a\downarrow0}\frac{E_{\mathrm{per}}}{a^2}=\sqrt{\frac94+\lambda^2}.\tag{5}
$$

事实上，$m\to\infty$，且 $c_m=\prod_{k=1}^m(1-1/(2k+1))\to0$，因为 $\sum_k 1/(2k+1)$ 发散。由选阶规则，$2^{1-m}\le pA/2$，故 $r_m=o(a)$、$d_*=p+o(a)$。式 (4) 的上界向量除以 $a^2$ 后趋于 $(3/2,|\lambda|)$；下界向量同样归一化后趋于 $(-3/2,-\lambda)$，由夹逼得式 (5)。例如目标为 $2a^2$ 时，若 $|\lambda|<\sqrt7/2$，充分小的 $a$ 保证达标；若 $|\lambda|>\sqrt7/2$，则充分小的 $a$ 必不达标。等号不由此极限判定。准确估计时仍有 $3/2$ 的二阶常数，这是本构造的残差，不是周期时变 FIR 的普遍下界。

**同一组抽头面对整段校准不确定性。** 设校准只给出 $a\in I_c=[c-\kappa c^2,c+\kappa c^2]$，其中 $c\downarrow0$，$\kappa\ge0$ 固定。令 $A=c+\kappa c^2$ 选阶，在整个区间共用这组抽头和乘数 $b=c+\lambda c^2$。则

$$
\lim_{c\downarrow0}\frac{\sup_{a\in I_c} E_{\mathrm{per}}(a,b;m)}{c^2}
=\sqrt{\frac94+(\kappa+|\lambda|)^2}.\tag{6}
$$

取 $a=c+s c^2$，则 $|s|\le\kappa$、$a/c\to1$、$b/c\to1$，且 $(b-a)/c^2=\lambda-s$。由于 $r_m=o(c)$，式 (4) 的两端除以 $c^2$ 后都趋于 $\sqrt{9/4+(\lambda-s)^2}$，且在有界的 $s,\lambda$ 上一致。取 $s$ 的上确界即得式 (6)。对于有限的 $c$，一个连续区间证书是：下界取两端点的 $L_m$ 中较大者，上界在 $U_m$ 中把 $a$ 换成 $A$、把 $|a-b|$ 换成两端点与 $b$ 的最大距离。

在同一抽头构造中，即使允许每个 $c$ 重新选乘数，$\inf_{|b|\le2A}\sup_{a\in I_c}E_{\mathrm{per}}/c^2$ 仍趋于 $\sqrt{9/4+\kappa^2}$。取 $b=c$ 得上界；而按式 (3)，任何误差为 $O(c^2)$ 的近最优乘数都满足 $|b-c|=O(c^2)$（在 $a=c$ 处应用），故可用上述一致极限作下界。中点乘数因此在主阶上最优，不意味着对有限 $c$ 它也是精确最优。因 $a/c\to1$ 一致，同一主阶也适用于以实际时偏平方归一化的目标。下面的细化判定临界等号。

**临界等号。** 令 $h_m=1-d_m(p)/p$，仅在本段表示相对截断余量。对固定 $\kappa>0$，记 $J_c=\inf_{|b|\le2A}\sup_{a\in I_c} E_{\mathrm{per}}(a,b;m)/a^2$，则

$$
J_c=\sqrt{9/4+\kappa^2}
 +\frac{\kappa}{2\sqrt{9/4+\kappa^2}}\frac{h_m}{c}
 +o(h_m/c).\tag{7}
$$

因此 $\kappa<\sqrt7/2$ 时，$b=c$ 对充分小的 $c$ 保证 $E_{\mathrm{per}}\le2a^2$；**$\kappa\ge\sqrt7/2$ 时，这个选阶规则下没有满足 $|b|\le2A$ 的常数乘数能保证整个区间达标**（同样对充分小的 $c$）。当 $\kappa>0$ 时，乘数达到式 (7) 的次阶精度，当且仅当 $b=c+c h_m/2+o(c h_m)$；中点只在主阶上最优。等号处的超标量来自微分器截断，更换抽头或选阶规则不在这个下界的适用范围内。证明及截断量级见[技术底稿](./jittered_sampling_note.md)。

## 4. 复核与适用范围

在本稿与复核脚本所在目录运行 `python jittered_sampling_verify.py`（环境需有 NumPy，且不要用 `python -O`，脚本以断言检查结果）。脚本不需下载数据；以下离散复核与连续模型的解析证明分开解读。

复核脚本 [`jittered_sampling_verify.py`](./jittered_sampling_verify.py) 需要 Python 和 NumPy。它用有限周期 Fourier 基直接构造偏移采样矩阵，并将其列范数、奇异值与单频公式、连续范数的网格界对照；另用四点周期实正弦复核 $f_s/4$ 的相位效应。对式 (1) 做 30 组直接采样加时域周期卷积，最大奇异值差约 $8.44\times10^{-15}$；单独复核三组 Chebyshev 插值构造的抽头，最大差约 $4.50\times10^{-15}$。例如 $\delta/T=0.01$ 时，定理 1 的带内误差在 $\Omega=h/2$ 为约 $0.01234\%$，从上方趋于该带边的右极限为约 $1.58307\%$。取 $a=0.01$、$g=0.01$，目标为 $2a^2=0.0002$ 时，[技术底稿的细化下界 (F3)](./jittered_sampling_note.md) 给出 $241\le N_*$，Chebyshev 构造给出 $N_*\le1982$，优于同一误差目标下 Legendre 的 2762 阶上界。两界并未确定最优阶数，不宜直接作为硬件抽头数估算。

在零保护带、$a=A=0.01$ 时，周期 2 构造为 16 阶。取 $r_8<0.002341$、$p>1.57$ 代入式 (4)：若 $|b-a|\le0.0001$（相对估计偏差不超过 1%），则 $U_8<1.91\times10^{-4}$；若 $b=0.011$（高估 10%），利用 $d_*\ge p-r_8$、$\sin a\le a$ 和 $\cos a\ge1-a^2/2$，仅由镜像分量即可得 $L_8>9.8\times10^{-4}$。因此前一范围内保证达到目标 $2\times10^{-4}$，后一例必不达标。这不是通用精度标准。取 $b=0.0100,0.0101,0.0110$，网格结果分别约为 $1.506\times10^{-4},1.733\times10^{-4},9.969\times10^{-4}$，仅作数值对照。24 组复核覆盖零实际时偏、反号估计、低估和高估，直接采样加时域卷积所得奇异值与分频公式相差不超过 $1.21\times10^{-14}$。两条达标判据另以有理数复核，不依赖网格或浮点舍入。

取 $c=0.0099$、$\kappa=1$、$b=c$，区间为 $[0.00980199,0.00999801]$，共用 16 阶构造。将 $r_8<0.002341$、$p>1.57$ 代入式 (6) 后的有限区间上界，得到对整个区间严格成立的 $E_{\mathrm{per}}<1.873\times10^{-4}<2(0.00980199)^2\le 2a^2$，脚本用有理数核对该不等式。另做了 30 组单点和 54 组区间配置的数值复核；区间内部的抽查只用于回归测试，整段保证来自解析上界。

对式 (7)，脚本还在 $\kappa=\sqrt7/2$ 时用两个频率检验乘数约束：一个用区间上端和带边极限，另一个用区间下端和 $p-\log(m)/(2m)$。在归一化坐标 $(b-c)/c^2$ 中，两条约束的下限减上限在 $m=128,512,1024$ 时分别约为 $-0.00625,0.00290,0.00363$。正值表明这两条约束在该数值检查中不相容；负值不代表整个输入带可行。这里使用保留截断尾项的缩放计算，省略低于浮点精度的 $O(c)$ 余项，不据此给出有限参数的严格失效证书；临界等号的结论由式 (7) 的证明给出。

双频配比另用 16 组实余弦与正弦的直接采样复核。最优相位下的周期 RMS 比值与所在频率块的闭式最大奇异值相差不超过 $5.69\times10^{-14}$；把低频的初相位从领先 $90^\circ$ 改为落后 $90^\circ$，各组误差均降到对应高频单音基准以下。固定幅度谱公式另用包含一对配对频率和一个独立频率的周期实信号复核，共 72 个配置与相位组合，分别直接计算全带和低通误差。周期 RMS 测试不替代有限能量证明。

在 $a=g=0.01$ 的例中，若全带增益不超过 1，式 (F6) 给出目标延时至少 49 个样本；归一化后的 Chebyshev 构造需要 991 个样本，网格误差约 $1.118\times10^{-4}$。这两个数分别是必要条件与可行构造，不是最优延时的估计。

另取较宽的保护带（$p=\pi/6$，$a=0.01$），脚本拟合出一个 24 阶零目标延时 FIR。计入解析的网格插值余量后，误差上界数值约为 $1.2441\times10^{-4}$，低于 $2\times10^{-4}$；其全带峰值增益约束在 $177.78$ 至 $178.33$ 之间（单点下界与抽头绝对值和上界，均以浮点计算）。这与上段的窄保护带不是同一组参数，也不检验其最优增益。

本文不涉及硬件测试、有限窗或量化误差。定理 2 不约束逐通道补偿：例如 Wu 与 Johansson [11] §II–IV 以刻意非均匀的采样网格为目标，用辅助微分路径恢复带通输入的复包络；Wahab 与 Levy [12] 的摘要讨论多通道带通采样及复包络滤波器反演。Mafi 等 [13]–[14] 的摘要涉及源分离校正；期刊摘要所说的分量正交不能与本文残差等同。本文的精确残差 $e=R_TA_\delta f-f$ 在 $0<\Omega\le h/2$ 且 $0<\delta\le T$ 时满足 $\operatorname{Re}\langle f,e\rangle=(2\pi)^{-1}\int(\cos(\xi\delta)-1)|\widehat f(\xi)|^2\,d\xi<0$（非零 $f$）；这不判断 [13]–[14] 的分量定义。

**文献对照后的定位。** 正保护带阶数量级是经典符号逼近在本文约束下的应用；有限参数上下界给出可复核的计算方法，不当作最优常数。零保护带也有直接的经典理论来源：将式 (1) 的同频与镜像残差投影为标量后，可用 $H^\infty+C$ 逼近问题的半跳变界给出 $E\ge\sin a$。见 [Peller §5](https://library.slmath.org/books/Book33/files/peller.pdf) 及 [Fedele §1.1 式 (1.3)–(1.5)](https://arxiv.org/html/1903.11572v1#S1.SS1) 所述 Power 结论；归约详见[技术底稿](./jittered_sampling_note.md)。因此本文把精确值定位为经典理论在该 ADC 模型下可达的结构基准，不主张下界机制创新；这也不表示上述数学文献已直接写出同一 ADC 公式。定理 1 的候选增量仅为半带宽以上的相干最坏误差闭式及其右极限，不是半带宽阈值本身。式 (5)–(7) 是对已知补偿结构的特定有限阶、固定校准参数分析，不作为新的校正算法。[6]、[7]、[9]、[18]、[20] 及上文链接的 Wang 2022、Pillai–Johansson 2012 均已核对相关正文；这些对照不是穷尽性查新。此稿为候选技术短稿，未投稿。

## 参考文献

1. Aach, T., & Führ, H. (2009). On Bounds of Shift Variance in Two-Channel Multirate Filter Banks. IEEE Transactions on Signal Processing. https://doi.org/10.1109/TSP.2009.2025981
2. Guichemerre, J., Reutemann, R., Burger, T., & Studer, C. (2026). Spectral Impact of Mismatches in Interleaved ADCs. 2026 IEEE International Symposium on Circuits and Systems (ISCAS). https://doi.org/10.1109/ISCAS66217.2026.11562519
3. Jiang, Z., Zhao, L., Gao, X., Dong, R., Liu, J., & An, Q. (2018). Mismatch error correction for time interleaved analog-to-digital converter over a wide frequency range. Review of Scientific Instruments 89, 084709 (2018). https://doi.org/10.1063/1.5030782
4. Johansson, H. (2025). Reconstruction of Complex Baseband Signals via $M$-Periodic Nonuniform Bandpass Sampling and Least-Squares Optimal Time-Varying FIR Filters. 2025 25th International Conference on Digital Signal Processing (DSP). https://doi.org/10.1109/DSP65409.2025.11074795
5. Wang, W., & Zhang, Z. (2013). Design of hybrid filter banks using norm performance measures. IET Signal Processing, 7(7), 598–605. https://doi.org/10.1049/iet-spr.2012.0136
6. Ghosh, S., & Sahoo, B. D. (2021). Closed-Form Expression for the Combined Effect of Offset, Gain, Timing, and Bandwidth Mismatch in Time-Interleaved ADCs Using Generalized Sampling. IEEE Transactions on Instrumentation and Measurement, 70, 1–12. https://doi.org/10.1109/TIM.2021.3124042
7. Johansson, H., Löwenborg, P., & Vengattaramane, K. (2007). Least-Squares and Minimax Design of Polynomial Impulse Response FIR Filters for Reconstruction of Two-Periodic Nonuniformly Sampled Signals. IEEE Transactions on Circuits and Systems I: Regular Papers, 54(4), 877–888. https://doi.org/10.1109/TCSI.2006.888765
8. Johansson, H., Löwenborg, P., & Vengattaramane, K. (2006). Reconstruction of M-periodic nonuniformly sampled signals using multivariate polynomial impulse response time-varying FIR filters. 2006 14th European Signal Processing Conference. https://doi.org/10.5281/ZENODO.52999
9. Tertinek, S., & Vogel, C. (2007). Reconstruction of Two-Periodic Nonuniformly Sampled Band-Limited Signals Using a Discrete-Time Differentiator and a Time-Varying Multiplier. IEEE Transactions on Circuits and Systems II: Express Briefs. https://doi.org/10.1109/TCSII.2007.896801
10. Jamal, S. M., Fu, D., Singh, M. P., Hurst, P., & Lewis, S. (2004). Calibration of sample-time error in a two-channel time-interleaved analog-to-digital converter. IEEE Transactions on Circuits and Systems I: Regular Papers. https://doi.org/10.1109/TCSI.2003.821302
11. Wu, J., & Johansson, H. (2026). Digital Compensation of Timing Mismatches for Complex Baseband Signal Reconstruction in Nonuniform Bandpass Sampling. EUSIPCO 2026, paper TMTSP-P3.10. https://www.eurasip.org/Proceedings/Eusipco/Eusipco2026/pdfs/0002641.pdf
12. Wahab, M., & Levy, B. (2022). Direct Complex Envelope Sampling of Bandpass Signals With M-Channel Time-Interleaved ADCs. IEEE Transactions on Signal Processing, 70, 4804–4819. https://doi.org/10.1109/TSP.2022.3210721
13. Mafi, H., Ben-Hamida, N., Aouini, S., & Savaria, Y. (2024). Digital Compensation of Timing-Skew Mismatches in TI-ADCs by Modulation and Source Separation. 2024 22nd IEEE Interregional NEWCAS Conference (NEWCAS), 104–108. https://doi.org/10.1109/NewCAS58973.2024.10666356
14. Mafi, H., Ben-Hamida, N., Aouini, S., & Savaria, Y. (2024). Digital Compensation of Timing Skew Mismatches in Time-Interleaved ADCs by Source Separation. IEEE Transactions on Instrumentation and Measurement, 73, 1–12. https://doi.org/10.1109/TIM.2024.3376008
15. Pillai, A., & Johansson, H. (2012). Efficient signal reconstruction scheme for time-interleaved ADCs. 10th IEEE International NEWCAS Conference, 357–360. https://doi.org/10.1109/NEWCAS.2012.6329030
16. Pillai, A., & Johansson, H. (2012). Time-skew error correction in two-channel time-interleaved ADCs based on a two-rate approach and polynomial impulse responses. 2012 IEEE 55th International Midwest Symposium on Circuits and Systems (MWSCAS), 1136–1139. https://doi.org/10.1109/MWSCAS.2012.6292225
17. Pillai, A. K. M., & Johansson, H. (2013). Efficient signal reconstruction scheme for M-channel time-interleaved ADCs. Analog Integrated Circuits and Signal Processing, 77(2), 113–122. https://doi.org/10.1007/s10470-013-0115-x
18. Johansson, H., & Löwenborg, P. (2002). Reconstruction of nonuniformly sampled bandlimited signals by means of digital fractional delay filters. IEEE Transactions on Signal Processing, 50(11), 2757–2767. https://doi.org/10.1109/TSP.2002.804089
19. Nguyen, H. T., & Do, M. N. (2008). Hybrid filter banks with fractional delays: Minimax design and application to multichannel sampling. IEEE Transactions on Signal Processing, 56(7 II), 3180–3190. https://doi.org/10.1109/TSP.2008.920489
20. Tertinek, S., & Vogel, C. (2008). Reconstruction of Nonuniformly Sampled Bandlimited Signals Using a Differentiator–Multiplier Cascade. IEEE Transactions on Circuits and Systems I: Regular Papers. https://doi.org/10.1109/TCSI.2008.918267
21. Johansson, H., & Löwenborg, P. (2006). Reconstruction of Nonuniformly Sampled Bandlimited Signals by Means of Time-Varying Discrete-Time FIR Filters. EURASIP Journal on Advances in Signal Processing. https://doi.org/10.1155/ASP/2006/64185
22. Prendergast, R. S., Levy, B., & Hurst, P. (2004). Reconstruction of band-limited periodic nonuniformly sampled signals through multirate filter banks. IEEE Transactions on Circuits and Systems I: Regular Papers. https://doi.org/10.1109/TCSI.2004.832781
23. Malykhin, Y., & Ryutin, K. (2023). Polynomial approximation on disjoint segments and amplification of approximation. arXiv preprint arXiv:2306.11613. https://arxiv.org/pdf/2306.11613
24. Chan, S. C., Zhao, S. H., & Lim, Y. C. (2007). A new method for designing FIR/IIR digital correction filters for time-interleaved analog-to-digital converter using second order cone programming. 2007 50th Midwest Symposium on Circuits and Systems, 1030-1033. https://doi.org/10.1109/mwscas.2007.4488738

本表是工作书目，仍有缺卷页或刊名缩写，提交前须按目标格式统一。[4] 列正式出版记录，核读版本是 [arXiv v1](https://arxiv.org/abs/2503.04514v1)；[8] 核读的是 [EURASIP 会议原文](https://www.eurasip.org/Proceedings/Eusipco/Eusipco2006/papers/1568981874.pdf)。[11] 据 EUSIPCO 官方议程及原文题名著录，[12]–[17] 的卷页据 Crossref 核对，[19] 的出版信息据 Illinois Experts 核对。[20] 的引文工具输出省略卷页；[Crossref 出版记录](https://api.crossref.org/works/10.1109/TCSI.2008.918267)与 ETH 一致，均为 55(8), 2273–2286。[23] 使用学术引用工具生成的 arXiv 条目；[24] 的 APA 条目由 reference_checker 核验，Crossref 确认页码 1030–1033，正文已核对。Vogel 学位论文与 Wang 等 2016 年会议论文按正文原文链接定位。
