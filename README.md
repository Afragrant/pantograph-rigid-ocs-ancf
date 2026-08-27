# 基于绝对节点坐标法的刚性接触网–受电弓动力学耦合模型

罚函数接触的刚性接触网与三自由度受电弓耦合仿真。

坐标系：$x$沿线路，$y$竖直向上，$z$横向（拉出值）。重力沿$-y$。

## 依赖与运行

环境由`pixi.toml`管理（Python 3.14，`numpy`/`scipy`/`matplotlib`/`tqdm`）。

```bash
pixi install
pixi run sim
```

| 参数              | 含义                                       | 默认       |
| ----------------- | ------------------------------------------ | ---------- |
| `--ocr`           | 接触网预设 `1/2/3`                         | `2`        |
| `--pan`           | 受电弓：`1` DSA380，`2` DSA250，`3` TSG18F | `3`        |
| `--speed`         | 运行速度 (km/h)                            | `120`      |
| `--dt`            | 时间步长 (s)                               | `1e-4`     |
| `--kc`            | 罚刚度 (N/m)                               | `82300`    |
| `--method`        | `fast` 或 `standard`                       | `fast`     |
| `--spans`         | 跨数（覆盖预设）                           | 预设值     |
| `--elem-per-span` | 每跨单元数                                 | 预设值     |
| `--lift`          | 静态抬升力 (N)                             | 受电弓预设 |
| `--stagger`       | `sine` / `polyline` / `none`               | 预设值     |
| `--out`           | 输出目录                                   | `results`  |

输出：`results/penalty_sim.png` 与 `results/penalty_sim.npz`（含全段与稳定段的$t,x,F$及滤波后接触力、弓头/导线高度）。

## 代码结构

```
procs/ancf.py      # ANCF梁：形函数、质量/弯曲/轴向内力与切线
procs/model.py     # 网格、吊弦、受电弓、TCUD找形、罚函数接触
procs/solvers.py   # Newmark标准求解与线性叠加快速求解
procs/run.py       # 命令行入口、统计与作图
```

---

## 1. ANCF接触线单元

每个节点6个坐标：位置$\mathbf{r}$与轴向斜率$\mathbf{r}_{,\chi}$。两节点单元广义坐标$\mathbf{e}\in\mathbb{R}^{12}$。这是**梯度缺失**单元：不含截面方向梯度。

### 1.1 三次Hermite形函数

单元参考坐标$\chi\in[0,L]$，无量纲局部坐标$\xi=\chi/L\in[0,1]$：

$$
\begin{aligned}
s_1 &= 1-3\xi^2+2\xi^3, &
s_2 &= L(\xi-2\xi^2+\xi^3), \\
s_3 &= 3\xi^2-2\xi^3, &
s_4 &= L(\xi^3-\xi^2).
\end{aligned}
$$

对参考坐标$\chi$的一、二阶导数：

$$
\begin{aligned}
\frac{\mathrm{d}s_1}{\mathrm{d}\chi} &= \frac{-6\xi+6\xi^2}{L}, &
\frac{\mathrm{d}s_2}{\mathrm{d}\chi} &= 1-4\xi+3\xi^2, \\
\frac{\mathrm{d}s_3}{\mathrm{d}\chi} &= \frac{6\xi-6\xi^2}{L}, &
\frac{\mathrm{d}s_4}{\mathrm{d}\chi} &= 3\xi^2-2\xi,
\end{aligned}
$$

$$
\begin{aligned}
\frac{\mathrm{d}^2 s_1}{\mathrm{d}\chi^2} &= \frac{-6+12\xi}{L^2}, &
\frac{\mathrm{d}^2 s_2}{\mathrm{d}\chi^2} &= \frac{-4+6\xi}{L}, \\
\frac{\mathrm{d}^2 s_3}{\mathrm{d}\chi^2} &= \frac{6-12\xi}{L^2}, &
\frac{\mathrm{d}^2 s_4}{\mathrm{d}\chi^2} &= \frac{6\xi-2}{L}.
\end{aligned}
$$

三维形函数$\mathbf{S}(\xi)\in\mathbb{R}^{3\times 12}$满足$\mathbf{r}=\mathbf{S}\mathbf{e}$，且

$$
\mathbf{S} = \bigl[s_1\mathbf{I}_3,\ s_2\mathbf{I}_3,\ s_3\mathbf{I}_3,\ s_4\mathbf{I}_3\bigr].
$$

$\mathbf{S}_{,\chi}$、$\mathbf{S}_{,\chi\chi}$由上式把$s_i$换成相应导数得到。

### 1.2 轴向应变与广义内力

Green–Lagrange型轴向应变（$\mathbf{r}_{,\chi}=\mathbf{S}_{,\chi}\mathbf{e}$）：

$$
\varepsilon=\frac12\bigl(\mathbf{r}_{,\chi}\cdot\mathbf{r}_{,\chi}-1\bigr).
$$

令$\mathbf{D}_e=\mathbf{S}_{,\chi}^{\mathsf T}\mathbf{r}_{,\chi}$，$\mathbf{D}=\mathbf{S}_{,\chi}^{\mathsf T}\mathbf{S}_{,\chi}$。轴向广义力与切线为：

$$
\mathbf{Q}_a=\int_0^L EA\,\varepsilon\,\mathbf{D}_e\,\mathrm{d}\chi,
\qquad
\mathbf{J}_a=\int_0^L EA\bigl(\mathbf{D}_e\mathbf{D}_e^{\mathsf T}+\varepsilon\mathbf{D}\bigr)\,\mathrm{d}\chi.
$$

### 1.3 弯曲、质量、重力

小应变弯曲刚度、一致质量与重力载荷（$\mathbf{g}_{\mathrm{vec}}=(0,-g\rho A,0)^{\mathsf T}$）：

$$
\mathbf{K}_b=\int_0^L EI\,\mathbf{S}_{,\chi\chi}^{\mathsf T}\mathbf{S}_{,\chi\chi}\,\mathrm{d}\chi,
\qquad
\mathbf{Q}_b=\mathbf{K}_b\mathbf{e},
$$

$$
\mathbf{M}_e=\int_0^L \rho A\,\mathbf{S}^{\mathsf T}\mathbf{S}\,\mathrm{d}\chi,
\qquad
\mathbf{P}_g^{(e)}=\int_0^L \mathbf{S}^{\mathsf T}\mathbf{g}_{\mathrm{vec}}\,\mathrm{d}\chi.
$$

单元总弹性内力$\mathbf{Q}_e=\mathbf{Q}_a+\mathbf{Q}_b$，切线$\mathbf{J}_e=\mathbf{J}_a+\mathbf{K}_b$。积分用**5 点 Gauss–Legendre**，区间从$[-1,1]$映射到$[0,L]$：

$$
\chi=\frac L2(\eta+1),\qquad w=\frac L2\,w_\eta.
$$

接触点竖向坐标只取$y$分量：

$$
y_{\mathrm{cw}}=s_1 e_2+s_2 e_5+s_3 e_8+s_4 e_{11}
$$

---

## 2. 接触网装配

跨数$n_{\mathrm{span}}$，每跨$n_{\mathrm{el}}$个单元，节点数$n_{\mathrm{node}}=n_{\mathrm{span}}n_{\mathrm{el}}+1$，接触线自由度$n_{\mathrm{cw}}=6n_{\mathrm{node}}$。单元参考长度取设计几何在$x$–$z$平面的弦长$L=\sqrt{(\Delta x)^2+(\Delta z)^2}$。

### 2.1 拉出值

波长$\lambda=$`stagger_wave`，幅值$A=$`stagger_amp`。

- `sine`：$z=A\sin(2\pi x/\lambda)$，$z'=A(2\pi/\lambda)\cos(2\pi x/\lambda)$
- `polyline`：$z=A\cdot(2/\pi)\arcsin(\sin(2\pi x/\lambda))$（三角波），$z'$用`np.gradient`
- `none`或$A=0$：$z=0$

设计构型：节点位置$(x,0,z)$，斜率取$x$–$z$平面单位切线

$$
\mathbf{r}_{,\chi}=\Bigl(\frac{1}{s'},\ 0,\ \frac{z'}{s'}\Bigr),\qquad
z'=\frac{\mathrm{d}z}{\mathrm{d}x},\quad s'=\frac{\mathrm{d}s}{\mathrm{d}x}=\sqrt{1+(z')^2}.
$$

接触点局部坐标$\xi$**按$x$线性插值**：$\xi=(x_p-x_i)/(x_{i+1}-x_i)$。

### 2.2 吊弦与接头

支撑点节点`support_nodes`上：

- 集中质量`m_hanger`加到该点 $\mathbf{r}$的三个平动自由度；
- 弹簧力$k_h(\mathbf{r}_s-\mathbf{L}_s)$，其中$\mathbf{L}_s$为找形得到的弹簧原长位置。

中间接头：沿线路每隔 `joint_spacing` 吸附到最近节点，集中质量 `joint_mass`（不含线路终点）。

---

## 3. 受电弓（3 自由度）

质量编号：1 弓头，2 上框架，3 下框架。

$$
\mathbf{M}_p=\mathrm{diag}(m_1,m_2,m_3),
$$

$$
\mathbf{K}_p=
\begin{bmatrix}
k_1 & -k_1 & 0 \\
-k_1 & k_1+k_2 & -k_2 \\
0 & -k_2 & k_2+k_3
\end{bmatrix},
\qquad
\mathbf{C}_p=
\begin{bmatrix}
c_1 & -c_1 & 0 \\
-c_1 & c_1+c_2 & -c_2 \\
0 & -c_2 & c_2+c_3
\end{bmatrix}.
$$

受电弓坐标$\mathbf{e}_p$是相对静平衡的位移。弓头绝对高度

$$
y_p=e_{\mathrm{ip}}+y_{\mathrm{ref}},\qquad y_{\mathrm{ref}}=y_{\mathrm{cw}}(x_0)+\frac{F_l}{k_c}.
$$

整体外力在弓头自由度上施加静态抬升力$F_l$，接触力以$-F$作用在弓头。小振动形式与代码注释一致：

$$
\mathbf{M}_p\ddot{\mathbf{y}}+\mathbf{C}_p\dot{\mathbf{y}}+\mathbf{K}_p\mathbf{y}=\bigl(-(F-F_l),\ 0,\ 0\bigr)^{\mathsf T}.
$$

这样接触力均值约等于$F_l$。

---

## 4. TCUD 找形

吊弦原长未知，定位点$\mathbf{r}$固定在设计位置。在全部接触线自由度上建立平衡方程：

$$
\mathbf{P}_g-\mathbf{Q}(\mathbf{e},\mathbf{L}_s)=\mathbf{0}.
$$

自由坐标增量$\Delta\mathbf{e}_{\mathrm{free}}$与原长增量$\Delta\mathbf{L}_s$联立：

$$
\bigl[\mathbf{J}_{:,\mathrm{free}}\ \big|\ \mathbf{J}_L\bigr]
\begin{bmatrix}\Delta\mathbf{e}_{\mathrm{free}}\\ \Delta\mathbf{L}_s\end{bmatrix}
=\mathbf{P}_g-\mathbf{Q},
$$

其中$\mathbf{J}_L$在定位点平动自由度上为$-k_h$。收敛容差`1e-8`，最多40次 Newton迭代。

---

## 5. 罚函数接触

间隙（压缩为正）

$$
g=y_p-y_{\mathrm{cw}}=\mathbf{t}\cdot\mathbf{e}+y_{\mathrm{ref}}.
$$

$$
F=
\begin{cases}
k_c\,g & g\ge 0,\\
0 & g<0.
\end{cases}
$$

单位接触力模式 $\mathbf{h}$ 与间隙梯度 $\mathbf{t}$（代码 `contact_vectors`）：接触线自由度上 $\mathbf{h}$ 取 $\mathbf{S}_y$、$\mathbf{t}$ 取 $-\mathbf{S}_y$；弓头上 $h_{\mathrm{ip}}=-1$、$t_{\mathrm{ip}}=1$。因此 $\mathbf{t}=-\mathbf{h}$。

接触对广义外力的贡献为 $F\mathbf{h}$（导线受 $+y$，弓头受 $-y$）。在接触时

$$
\frac{\partial(F\mathbf{h})}{\partial\mathbf{e}}=k_c\,\mathbf{h}\mathbf{t}^{\mathsf T}.
$$

$\mathbf{h}$、$\mathbf{t}$ 由当前 $x_p$ 在设计网格 $x$ 坐标上线性定位单元与 $\xi$，再用该处 Hermite 形函数组成；不随导线变形或 Newton 迭代更新。间隙本身仍用当前 $\mathbf{e}$ 插值 $y_{\mathrm{cw}}$。

---

## 6. 整体运动方程

$$
\mathbf{M}\ddot{\mathbf{e}}+\mathbf{C}\dot{\mathbf{e}}+\mathbf{Q}(\mathbf{e})=\mathbf{P}_g+F\mathbf{h}.
$$

$\mathbf{Q}$ 含 ANCF 轴向+弯曲、吊弦弹簧、以及 $\mathbf{K}_p(\mathbf{e}_p-\mathbf{e}_{p0})$。

接触线 Rayleigh 阻尼在平衡切线 $\mathbf{J}_0$ 上形成，再**整块替换**受电弓阻尼为表 2-2 的 $\mathbf{C}_p$：

$$
\mathbf{C}_R=\alpha\mathbf{M}+\beta\mathbf{J}_0,
\qquad
\mathbf{C}=\begin{bmatrix}(\mathbf{C}_R)_{cc}&\mathbf{0}\\\mathbf{0}&\mathbf{C}_p\end{bmatrix},
\qquad \alpha=0.0125,\quad \beta=10^{-4}.
$$

---

## 7. Newmark-β 标准求解（`--method standard`）

$\beta=1/4$，$\gamma=1/2$（平均加速度，无条件稳定）。记当前步为 $(\mathbf{e}_n,\mathbf{v}_n,\mathbf{a}_n)$，

$$
\begin{aligned}
\mathbf{A}_1&=\frac{\mathbf{M}}{\beta\Delta t^2}+\mathbf{C}\frac{\gamma}{\beta\Delta t},\\
\mathbf{A}_2&=\frac{\mathbf{M}}{\beta\Delta t}+\mathbf{C}\Bigl(\frac{\gamma}{\beta}-1\Bigr),\\
\mathbf{A}_3&=\mathbf{M}\Bigl(\frac{1}{2\beta}-1\Bigr)+\mathbf{C}\Bigl(\frac{\gamma}{2\beta}-1\Bigr)\Delta t.
\end{aligned}
$$

预测量

$$
\mathbf{r}_0=\mathbf{A}_1\mathbf{e}_n+\mathbf{A}_2\mathbf{v}_n+\mathbf{A}_3\mathbf{a}_n.
$$

每一时间步对 $\mathbf{e}_{n+1}$ 做 Newton（切线每步更新，Chen §2.3.2），残差

$$
\mathbf{R}=\mathbf{P}_g+F\mathbf{h}-\mathbf{Q}(\mathbf{e}_{n+1})-\mathbf{A}_1\mathbf{e}_{n+1}+\mathbf{r}_0.
$$

切线（接触时减去 $\partial(F\mathbf{h})/\partial\mathbf{e}$）

$$
\mathbf{A}=\mathbf{J}(\mathbf{e}_{n+1})+\mathbf{A}_1-k_c\mathbf{h}\mathbf{t}^{\mathsf T}\quad(F>0).
$$

位移收敛后由 Newmark 更新速度、加速度：

$$
\begin{aligned}
\mathbf{a}_{n+1}&=\frac{\mathbf{e}_{n+1}-\mathbf{e}_n}{\beta\Delta t^2}-\frac{\mathbf{v}_n}{\beta\Delta t}-\Bigl(\frac{1}{2\beta}-1\Bigr)\mathbf{a}_n,\\
\mathbf{v}_{n+1}&=\mathbf{v}_n+\Delta t\bigl[(1-\gamma)\mathbf{a}_n+\gamma\mathbf{a}_{n+1}\bigr].
\end{aligned}
$$

Newton 容差 `1e-7`，每步最多 15 次。受电弓速度 $v$ 由 km/h 换算：$v=v_{\mathrm{km/h}}/3.6$。

---

## 8. 线性叠加快速求解（`--method fast`，默认）

Chen §3.2：把弹性切线冻在找形平衡 $\mathbf{e}_0$，$\mathbf{Q}(\mathbf{e})\approx\mathbf{Q}_0+\mathbf{J}_0(\mathbf{e}-\mathbf{e}_0)$。令 $\hat{\mathbf{J}}=\mathbf{J}_0+\mathbf{A}_1$，一次 LU 分解后

$$
\mathbf{e}_{n+1}=\mathbf{C}_1+\mathbf{C}_2+F\mathbf{E},
$$

$$
\mathbf{C}_1=\hat{\mathbf{J}}^{-1}\mathbf{r}_0,
\quad
\mathbf{C}_2=\hat{\mathbf{J}}^{-1}(\mathbf{P}_g+\mathbf{J}_0\mathbf{e}_0-\mathbf{Q}_0),
\quad
\mathbf{E}=\hat{\mathbf{J}}^{-1}\mathbf{h}.
$$

$\mathbf{C}_2$ 全程不变。无接触试探间隙 $g_{\mathrm{free}}=\mathbf{t}\cdot(\mathbf{C}_1+\mathbf{C}_2)+y_{\mathrm{ref}}$。若保持接触，由 $F=k_c(\mathbf{t}\cdot\mathbf{e}+y_{\mathrm{ref}})$ 得闭式（代码注释 (3-3)）

$$
F=\frac{k_c\,g_{\mathrm{free}}}{1-k_c\,(\mathbf{t}\cdot\mathbf{E})}.
$$

若 $F<0$ 则离线：$F=0$，$\mathbf{e}_{n+1}=\mathbf{C}_1+\mathbf{C}_2$。

---

## 9. 接触力统计

对$F(t)$做**6阶 Butterworth 20Hz低通滤波**。

稳定段：去掉两端各8个跨距，即$x\in[8\ell,\ (n_{\mathrm{span}}-8)\ell]$（$\ell$ 为跨距）。若窗口为空则退回全段。打印全段/稳定段、原始/滤波后的均值、样本标准差（`ddof=1`）、最大、最小。

---

## 10. 预设参数

未列出的量与`OCRParams`/`PantographParams`默认值相同。$g=9.80\,\mathrm{m/s^2}$。

### 接触网 `OCRParams`

| 量                | 默认                | 单位 |
| ----------------- | ------------------- | ---- |
| `n_span`          | 30                  | —    |
| `span`            | 8.0                 | m    |
| `n_elem_per_span` | 4                   | —    |
| `EA`              | $1.68\times 10^{8}$ | N    |
| `EI`              | $2.69\times 10^{5}$ | N·m² |
| `rhoA`            | 7.25                | kg/m |
| `k_hanger`        | $6.0\times 10^{4}$  | N/m  |
| `m_hanger`        | 7.0                 | kg   |
| `stagger_amp`     | 0.25                | m    |
| `stagger_wave`    | 224.0               | m    |
| `stagger`         | `sine`              | —    |
| `joint_mass`      | 2.84                | kg   |
| `joint_spacing`   | 12.0                | m    |

| `--ocr` | 覆盖项                                                |
| ------- | ----------------------------------------------------- |
| 1       | `EI=1.75e5`，`rhoA=8.1`，`k_hanger=6.7e7`             |
| 2       | `span=8.5`，`EI=2.70e5`，`rhoA=7.1`，`k_hanger=6.0e5` |
| 3       | 全部默认                                              |

### 受电弓 `PantographParams`

| `--pan` | 名称   | $m$ (kg)           | $k$ (N/m)                | $c$ (N·s/m)       | $F_l$ (N) |
| ------- | ------ | ------------------ | ------------------------ | ----------------- | --------- |
| 1       | DSA380 | 7.12, 6.00, 5.80   | 9430, 14100, 0.1         | 0, 0, 70          | 120       |
| 2       | DSA250 | 7.51, 5.855, 4.645 | 8380, 6200, 80           | 0, 0, 70          | 120       |
| 3       | TSG18F | 10.31, 6.15, 15.30 | 53415.8, 6754.2, 40687.0 | 29.60, 0.20, 1.14 | 110       |

---

## 仿真结果

![](./docs/penalty_sim.png)

## 参考文献

1. 关金发. 受电弓与刚性接触网动力相互作用研究[D]. 西南交通大学, 2018.
2. 陈龙. 高速刚性接触网-受电弓系统仿真及动态性能研究[D]. 西南交通大学, 2024.
3. Hu Z, Chen L, Song Y, et al. A deep learning-based surrogate model for dynamic interaction assessment of high-speed overhead conductor rail system[J]. Engineering Structures, 2025, 343: 121221.

---

## License

MIT
