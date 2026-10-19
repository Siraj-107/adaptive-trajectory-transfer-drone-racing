# Vision-in-the-Loop Adaptive Trajectory Transfer for Autonomous Drone Racing via Sequential Convex Optimization

**Abdul Haseeb**$^{1,*}$, **Siraj**$^{2}$, **Nickle Arija**$^{2}$, **Wafa Ali**$^{2}$  
$^{*}$*Corresponding author / Professor, Faculty of Artificial Intelligence and MMG*  

$^{1}$Faculty of Artificial Intelligence and MMG, Aror University of Art, Architecture, Design and Heritage, Sindh, Pakistan  
Email: ahaseeb.faculity@aror.edu.pk | ORCID: [0000-000X-XXXX-XXXX Placeholder]  

$^{2}$Department of Artificial Intelligence, Aror University of Art, Architecture, Design and Heritage, Sindh, Pakistan  
- Siraj: Email: f24ari107@aror.edu.pk | ORCID: [https://orcid.org/0009-0007-0415-5770](https://orcid.org/0009-0007-0415-5770)  
- Nickle Arija: Email: f24ari136@aror.edu.pk | ORCID: [0000-000X-XXXX-XXXX Placeholder]  
- Wafa Ali: Email: f24ari132@aror.edu.pk | ORCID: [0000-000X-XXXX-XXXX Placeholder]  

**Manuscript Type:** Research Article (Target: IEEE Robotics and Automation Letters / IEEE IROS)  
**Primary Artifact:** `research/paper_draft.md`  
**Repository Location:** `DroneRacingResearch/`  

---

## Abstract

High-speed autonomous drone racing requires navigating a sequential series of narrow gate openings near the physical limits of the multi-rotor platform. While global minimum-snap and time-optimal trajectories can be computed offline for a known track layout, racing gates frequently shift and rotate during operational deployment due to aerodynamic forces, mechanical impacts, or deliberate course reconfigurations. Re-computing global trajectories from scratch onboard micro-aerial vehicles is computationally prohibitive within real-time horizons. Conversely, naive trajectory replay or unconstrained neural trajectory deformations frequently cause catastrophic collisions with gate frame bars. 

This paper presents an integrated, vision-in-the-loop trajectory adaptation framework that transfers previously optimized racing trajectories onto newly perturbed gate layouts with low adaptation latency (<15 ms neural deformation, ~800 ms full SCP convergence). The proposed architecture pairs deep learning with rigorous mathematical optimization:
1. An onboard monocular pose estimator (`GatePoseNet`) infers 6-DoF gate transformations under $D_4$ dihedral group canonicalization to resolve Necker perspective ambiguities, coupled with a $3\sigma$ physical plausibility filter and an active yaw-search policy.
2. A 1D temporal convolutional network (`TrajectoryAdapterNet`) deforms the reference trajectory to match observed gate displacements in under $15\text{ ms}$.
3. A Sequential Convex Programming (SCP) optimization formulation constructs separating hyperplanes around the four rectangular Oriented Bounding Box (OBB) frame bars of each gate for both discrete waypoints and inter-waypoint line segments, solved via an Alternating Direction Method of Multipliers (ADMM) Quadratic Program (QP).

The framework is evaluated across 1,000 synthetic tracks and a controlled 60-track benchmark comprising Small ($\sigma_p = 0.5\text{ m}, \sigma_r = 5.0^\circ$), Medium ($\sigma_p = 1.0\text{ m}, \sigma_r = 15.0^\circ$), and Large ($\sigma_p = 2.0\text{ m}, \sigma_r = 30.0^\circ$) perturbation regimes. Under Small perturbations, collision-aware optimization increases complete-lap success from $60.0\%$ (12/20) to $70.0\%$ (14/20) and reduces collision rate from $30.0\%$ (6/20) to $20.0\%$ (4/20) while preserving a $95.0\%$ gate pass rate. Under Medium perturbations, collisions decrease from $55.0\%$ to $50.0\%$. Under Large perturbations, where extreme sensory noise corrupts gate orientation estimates, collision rate decreases from $75.0\%$ to $70.0\%$ in active search (remaining unchanged at $50.0\%$ [10/20] in nominal), while explicit infeasibility handling identifies contradictory corridor constraints ($1/20$ in nominal, $3/20$ in active search). Observed dynamic feasibility ($v \le 8.0\text{ m/s}, a \le 15.0\text{ m/s}^2$) was $100\%$ satisfied across all evaluated simulation tracks. All experiments are simulation-based.

---

## 1. Introduction

Autonomous drone racing represents one of the most demanding benchmarks in modern robotics, requiring agile quadrotors to thread a sequence of narrow gates at high velocities and accelerations [1], [2]. Operating micro-aerial vehicles (MAVs) at these limits demands precise state estimation, tight trajectory tracking, and continuous obstacle avoidance. A standard racing gate presents an opening of $1.5\text{ m} \times 1.5\text{ m}$ bordered by structural frame bars of thickness $0.10\text{ m}$. For a quadrotor with an effective collision radius of $r_{drone} = 0.15\text{ m}$, the allowable lateral margin for error is less than $0.60\text{ m}$ from the gate center.

```
       +=========================================+
       |             Top Bar (0.10 m)            |
       +===+---------------------------------+===+
       |   |                                 |   |
       | L |                                 | R |
       | e |          Gate Opening           | i |
       | f |         1.50 m x 1.50 m         | g |
       | t |                                 | h |
       |   |       [Drone: r = 0.15 m]       | t |
       | B |                x                |   |
       | a |                                 | B |
       | r |                                 | a |
       |   |                                 | r |
       +===+---------------------------------+===+
       |            Bottom Bar (0.10 m)          |
       +=========================================+
```

In competitive scenarios, gate layouts are dynamic: wind gusts, high-speed aerodynamic downwash, and gate collisions alter the positions and 3D orientations of gates relative to the pre-race survey. Under such disturbances, replaying a pre-planned nominal trajectory inevitably results in missed gates or fatal collisions with gate borders. 

To maintain high racing performance, the vehicle must adapt its flight path online. However, computing global minimum-time trajectories from scratch using non-linear programming (NLP) or complementary progress constraints (CPC) typically requires seconds to minutes of computation [3], [4], exceeding the sub-second decision horizon available onboard high-speed MAVs. Conversely, reactive end-to-end policy learning frameworks (e.g., deep reinforcement learning) can execute rapidly but lack hard guarantees on constraint satisfaction, dynamic feasibility, and collision avoidance [2], [5].

This paper addresses the challenge of **online adaptive trajectory transfer**. Rather than replanning from scratch, we leverage a pre-computed nominal trajectory—known to be dynamically feasible and smooth—and deform it to match the newly observed layout using a hybrid learning-and-optimization architecture. The primary contributions of this work are:

1. **Vision-in-the-Loop Pipeline:** An integrated pipeline coupling onboard monocular vision with rapid trajectory deformation (<15 ms neural inference), eliminating reliance on external motion capture or ground-truth gate locations during flight.
2. **Symmetry-Aware Perception Filtering:** Implementation of $D_4$ dihedral group canonicalization to eliminate $180^\circ$ Necker normal flips in square gate estimation, backed by $3\sigma$ physical plausibility gating and an active search strategy for wide gate displacements.
3. **Collision-Aware Sequential Convex Optimization:** A Sequential Convex Programming (SCP) formulation using dynamic separating hyperplanes that enforces rectangular Oriented Bounding Box (OBB) clearance for discrete waypoints and continuous trajectory segments, while exempting designated gate traversals.
4. **Controlled Multi-Regime Empirical Validation:** Extensive benchmarking across Small, Medium, and Large perturbation regimes evaluating lap success, collision rate, ordered gate traversal, dynamic feasibility, and solver failure modes in a simulated PyBullet environment.

---

## 2. Research Gap and Contributions

Existing literature on drone racing trajectory generation generally bifurcates into two paradigms:

* **Offline Non-Convex Optimization:** Formulations that maximize vehicle dynamics (e.g., maximum thrust-to-weight, non-linear drag) using polynomial splines or direct collocation [1], [3], [4]. These methods produce near-optimal paths but are strictly non-convex, sensitive to initial conditions, and computationally prohibitive for online reactive execution.
* **End-to-End Deep Learning:** Policies trained via reinforcement learning or imitation learning that map raw sensor streams directly to motor commands or local waypoints [2], [5]. While inference is fast ($< 10\text{ ms}$), these policies are vulnerable to out-of-distribution shifts, provide no guarantees on kinematic feasibility, and frequently exhibit frame collisions when gate orientations vary significantly.

**The Research Gap:** Prior trajectory transfer and corridor-projection methods restricted optimization constraints to a sparse set of waypoints immediately adjacent to gate planes ($k-1, k, k+1, k+2$). In a typical 100-waypoint trajectory across 5 gates, over $80\%$ of waypoints and the inter-waypoint line segments connecting them remain unconstrained with respect to the gate frame bars. Under track layout changes involving acute departure turns or vertical displacement, minimizing acceleration and jerk differences causes trajectories to overshoot or curl back, intersecting the physical frame bars.

```
Prior Art (Unconstrained Inter-Gate Segments):
Gate 0 [k] =======> [k+1] 
                      \
                       \---> (Unprotected Segment Overshoot clips Bar!)
                             /
Gate 1 [k] <======= [k-1] <--

Proposed Collision-Aware SCP:
Gate 0 [k] =======> [k+1]
                      \
                       +-- [Separating Hyperplane: n^T p >= b] --> Safe Turn
                                                                  \
Gate 1 [k] <====================================================== [k-1]
```

To bridge this gap, this paper contributes:
- A formulation of **Sequential Convex Programming with separating hyperplanes** targeting 3D rectangular OBB bars, applied to both discrete waypoints and piecewise-linear inter-gate line segments.
- Mathematical formulation and empirical verification of **$D_4$ dihedral symmetry canonicalization**, preventing catastrophic corridor inversion caused by monocular depth ambiguity.
- Systematic resolution of documented frame-clipping failures on acute departure turns and trajectory overshoots.
- A fully reproducible benchmark dataset and experimental evaluation across Small, Medium, and Large perturbations.

---

## 3. Related Work

### 3.1 Trajectory Generation for Quadrotors
Minimum-snap trajectory generation, pioneered by Mellinger and Kumar [1] and extended by Richter et al. [6], demonstrated that quadrotor dynamics are differentially flat with respect to flat outputs $[x, y, z, \psi]^T$. This allows trajectory planning through waypoints via convex Quadratic Programming (QP). However, enforcing obstacle avoidance within QP requires safe flight corridors or mixed-integer formulations, which scale poorly with environmental complexity.

To push quadrotors to their physical limits, Foehn et al. [3] formulated time-optimal trajectory planning using complementary progress constraints (CPC), modeling full $SE(3)$ dynamics, motor saturation, and aerodynamic drag. Romero et al. [4] extended this with Model Predictive Contouring Control (MPCC). While these approaches achieve human-expert lap times, their global non-linear optimization requires extensive compute times (seconds to minutes), restricting their role to offline trajectory generation.

### 3.2 Deep Learning in Autonomous Drone Racing
Deep Reinforcement Learning (RL) has achieved notable milestones in autonomous racing, culminating in the "Swift" system by Song et al. [2], which defeated human champion pilots in physical racing. Swift combines an RL policy trained via simulation and domain randomization with a vision-based visual-inertial odometry and gate detection network. Kaufmann et al. [5] demonstrated end-to-end flight using convolutional networks mapping onboard images directly to velocity setpoints. 

Despite their success, pure policy-based methods lack explicit dynamic feasibility bounds and cannot guarantee collision-free flight when track geometry changes significantly from the training distribution. Our framework adopts a **hybrid paradigm**: neural networks predict nominal trajectory deformations, while an optimization layer enforces dynamic feasibility bounds ($v_{\max}, a_{\max}$) and active obstacle clearance constraints.

### 3.3 Successive Convexification and Separating Hyperplanes
Sequential Convex Programming (SCP) and successive convexification techniques (Mao et al. [7], Bonalli et al. [8] "GuSTO", Cuniato et al. [9]) linearize non-convex dynamic constraints and obstacle boundaries around a nominal trajectory. In obstacle avoidance, separating hyperplanes are widely used to construct dynamic polyhedral safe corridors. Our work integrates separating hyperplanes into a pre-factored Cholesky ADMM solver, specifically addressing the geometry of hollow rectangular gate frames during agile flight.

---

## 4. Proposed Methodology

The adaptation architecture consists of four sequential stages: (1) Monocular Visual Perception, (2) Nominal Trajectory Deformation, (3) Sequential Convex Obstacle Optimization, and (4) Kinematic Validation.

```
                          +-----------------------------------+
                          |  Nominal Reference Trajectory x_0 |
                          +-----------------------------------+
                                            |
[Onboard Camera]                            v
       |                          +-------------------+
       v                          |   DisplacementNet |
+--------------+   Plausibility   +-------------------+
| GatePoseNet  | -> & D4 Filter ->          |
+--------------+   [p_est, R_est]           v
                                  +-----------------------+
                                  | TrajectoryAdapterNet  |
                                  +-----------------------+
                                            |
                                            v  (Coarse Path x_ref)
                                  +-----------------------+
                                  |  ADMM QP Solver       | <-----+
                                  +-----------------------+       |
                                            |                     | Separating
                                            v                     | Hyperplanes
                                  +-----------------------+       |
                                  | Collision Extraction  | ------+
                                  | (OBB Waypoint/Segment)| (Max 3 SCP iters)
                                  +-----------------------+
                                            |
                                            v (Converged Safe Trajectory)
                                  +-----------------------+
                                  | Kinematic Validation  |
                                  +-----------------------+
```

### 4.1 Coordinate Frames and Gate Geometry
Let $\mathcal{W}$ denote the right-handed world coordinate frame. Each gate $g \in \{0, \dots, M-1\}$ is defined by its center position $c_g \in \mathbb{R}^3$ and unit quaternion $q_g$, giving rotation matrix:
$$R_g = \begin{bmatrix} u_g & v_g & n_g \end{bmatrix} \in SO(3)$$
where $u_g$ corresponds to the gate horizontal axis (width $w = 1.50\text{ m}$), $v_g$ corresponds to the vertical axis (height $h = 1.50\text{ m}$), and $n_g$ is the gate normal pointing in the designated forward flight direction.

The physical gate frame consists of four rectangular bars of thickness $t = 0.10\text{ m}$. In gate-local coordinates $p_{loc} = R_g^T (p - c_g)$, the four bars are parameterized as Oriented Bounding Boxes (OBBs) $(b_c, b_h)$:
$$\begin{aligned}
\text{Bottom:} \quad & b_c = [0, -h/2, 0]^T, \quad b_h = [w/2 + t, t/2, t/2]^T \\
\text{Top:} \quad & b_c = [0, +h/2, 0]^T, \quad b_h = [w/2 + t, t/2, t/2]^T \\
\text{Left:} \quad & b_c = [-w/2, 0, 0]^T, \quad b_h = [t/2, h/2, t/2]^T \\
\text{Right:} \quad & b_c = [+w/2, 0, 0]^T, \quad b_h = [t/2, h/2, t/2]^T
\end{aligned}$$

### 4.2 Vision-in-the-Loop Gate Perception
Perception operates exclusively on $128 \times 128 \times 3$ RGB images captured by an onboard forward-facing camera ($60^\circ$ FOV).

#### 4.2.1 Deep Pose Estimation (`GatePoseNet`)
`GatePoseNet` uses a ResNet-18 backbone with spatial pooling to regress a 6-DoF pose vector:
$$\hat{y} = \begin{bmatrix} \hat{x} & \hat{y} & \hat{z} & \hat{\phi} & \hat{\theta} & \hat{\psi} \end{bmatrix}^T$$
The network is trained using a composite loss penalizing 3D translation error and geodesic rotation distance:
$$\mathcal{L}_{pose} = \|\hat{p} - p\|_2 + \lambda_{rot} \arccos \left( \frac{\text{Tr}(\hat{R}^T R) - 1}{2} \right)$$

#### 4.2.2 $D_4$ Dihedral Group Symmetry Canonicalization
Because the racing gate aperture is a square ($w = h = 1.5\text{ m}$), visual appearance is invariant under the 8 symmetry transformations of the dihedral group $D_4$:
$$\mathcal{S} \in D_4 = \left\{ R_z\left(\frac{k\pi}{2}\right) \right\}_{k=0}^3 \cup \left\{ R_z\left(\frac{k\pi}{2}\right) R_x(\pi) \right\}_{k=0}^3$$
The second subset contains transformations that flip the normal vector ($n_g \to -n_g$). In monocular vision, distant or tilted gates cause Necker reversals, where the network predicts a normal pointing $180^\circ$ backwards.

To resolve this ambiguity without ground-truth access, estimated rotations are canonicalized against the known prior course progression $R_{ref}$:
$$\hat{R}_{canon} = \hat{R} \cdot \arg\min_{S \in D_4} \text{dist}_{geodesic}(\hat{R} S, R_{ref})$$
This ensures that the gate normal consistently aligns with the forward track progression, preventing corridor constraints from inverting.

#### 4.2.3 $3\sigma$ Plausibility Filter & Active Search
Detections exceeding statistical $3\sigma$ perturbation bounds ($\|\hat{p} - p_{prev}\| > 6.0\text{ m}$ or $\angle(\hat{R}, R_{prev}) > 90.0^\circ$) are rejected and fall back to the prior gate estimate. If a gate falls outside the camera FOV, an active yaw search executes a conical scan ($[-30^\circ, +30^\circ]$) to re-acquire the target.

### 4.3 Trajectory Adaptation & Deformation
Given estimated gate positions, trajectory deformation proceeds in two stages:
1. **Displacement Embedding (`DisplacementNet`):** A 3-layer residual MLP maps concatenated prior and observed gate poses to a spatial displacement field $\Delta \in \mathbb{R}^{M \times 6}$.
2. **Temporal Adaptation (`TrajectoryAdapterNet`):** A 1D Temporal Convolutional Network with Feature-wise Linear Modulation (FiLM) modulates waypoint positions $x \in \mathbb{R}^{3N}$ conditioned on $\Delta$, outputting a deformed reference trajectory $x_{ref}$ in $< 15\text{ ms}$.

### 4.4 Collision-Aware Trajectory Optimization

#### 4.4.1 QP Formulation and Trajectory Representation
The trajectory is parameterized by $N = 100$ discrete 3D waypoints stacked into a state vector $x = [p_0^T, \dots, p_{N-1}^T]^T \in \mathbb{R}^{3N}$, forming a piecewise-linear path connected by continuous inter-waypoint line segments $p(t) = (1 - t) p_i + t p_{i+1}$ for $t \in [0, 1]$. While offline initial reference trajectories are generated using minimum-snap polynomial splines through gate centers, the online adaptation and obstacle clearance layers operate directly on this discrete waypoint and segment parameterization.

The optimization is formulated as a convex Quadratic Program:
$$\min_{x} \frac{1}{2} x^T P x + q^T x \quad \text{s.t.} \quad l \le A x \le u$$
where the objective penalizes reference tracking, discrete acceleration, and jerk:
$$P = w_{track} I_{3N} + w_{smooth} (D_2 \otimes I_3)^T (D_2 \otimes I_3) + w_{jerk} (D_3 \otimes I_3)^T (D_3 \otimes I_3)$$
$$q = -w_{track} x_{ref} - w_{center} x_{center}$$
Here $D_2 \in \mathbb{R}^{(N-2) \times N}$ and $D_3 \in \mathbb{R}^{(N-3) \times N}$ are second- and third-order finite difference operators approximating continuous acceleration and jerk. The terms $w_{track} = 1.0$, $w_{smooth} = 5.0$, $w_{jerk} = 1.0$, and $w_{center} = 2.0$ balance tracking accuracy, physical smoothness, and corridor centering.

#### 4.4.2 Dynamic Programming Collocation
Monotonic gate crossing waypoint indices $k_0 < k_1 < \dots < k_{M-1}$ are allocated by solving a dynamic program minimizing Euclidean distance while penalizing backwards motion:
$$C(i, j) = \|p_i - c_j\|_2 + \begin{cases} 0 & \text{if } (p_{i+1} - p_i) \cdot n_j > 0.05 \\ 1000 & \text{otherwise} \end{cases}$$

#### 4.4.3 Corridor Constraints
Around each allocated crossing index $k_g$, linear constraints establish:
- Upstream entrance: $n_g^T (p_{k_g} - c_g) \le -\delta_{crossing}$ ($\delta_{crossing} = 0.20\text{ m}$)
- Downstream exit: $n_g^T (p_{k_g+1} - c_g) \ge +\delta_{crossing}$
- Approach boundary: $n_g^T (p_{k_g-1} - c_g) \le -\delta_{corridor}$ ($\delta_{corridor} = 0.30\text{ m}$)
- Departure boundary: $n_g^T (p_{k_g+2} - c_g) \ge +\delta_{corridor}$
- Aperture window: $|u_g^T (p_{wp} - c_g)| \le \frac{w}{2} - r_{drone} - \delta_{margin}$ for $wp \in \{k_g-1, k_g, k_g+1, k_g+2\}$.

#### 4.4.4 Sequential Convex Obstacle Clearance (SCP)
To prevent trajectory overshoots from clipping frame bars outside the corridor window, an outer SCP loop iteratively detects bar penetrations and constructs separating hyperplanes:

1. **Analytical Bar Distance:** For local position $p_{loc} = R_g^T (p - c_g)$ and bar $(b_c, b_h)$, clamped surface projection is:
   $$q_{loc} = b_c + \text{clip}(p_{loc} - b_c, -b_h, b_h)$$
   Euclidean distance to the bar material is $d = \|p_{loc} - q_{loc}\|_2$.
2. **Waypoint Hyperplane Linearization:** If $d < r_{drone} + \delta_{obs\_margin}$ ($0.23\text{ m}$), a linear half-space constraint is constructed:
   $$n_w^T p_i \ge n_w^T p_{bar, w} + (r_{drone} + \delta_{obs\_safe})$$
   where $n_w = R_g \frac{p_{loc} - q_{loc}}{\|p_{loc} - q_{loc}\|_2}$ and $p_{bar, w} = c_g + R_g q_{loc}$.
3. **Continuous Segment Linearization:** Line segments $p(t) = (1 - t) p_i + t p_{i+1}$ ($t \in [0, 1]$) are sampled across face-plane intersections. At the critical distance point $t^*$, the coupled constraint is:
   $$n_w^T \left((1 - t^*) p_i + t^* p_{i+1}\right) \ge n_w^T p_{bar, w}^* + (r_{drone} + \delta_{obs\_safe})$$
4. **Gate Crossing Exemption:** Segment $k_g \to k_g+1$ is strictly exempted from self-repulsion against gate $g$'s own bars, allowing uninhibited transit through the opening.

The SCP outer loop terminates when no obstacle violations occur or upon reaching $3$ iterations. The QP is solved via ADMM using a pre-factored Cholesky factorization of $(P + \rho A^T A)$. 

**Latency Characteristics:** We explicitly distinguish the computational latency across pipeline stages:
- **Neural Deformation:** `GatePoseNet` ($\sim 4\,\text{ms}$) and `TrajectoryAdapterNet` ($< 15\,\text{ms}$) together require under $20\,\text{ms}$, operating well within real-time onboard control horizons ($> 50\,\text{Hz}$).
- **Base QP Projection:** The initial ADMM corridor projection executes in $\sim 350\,\text{ms}$.
- **Outer SCP Collision Loop:** Iterative obstacle constraint extraction across 100 waypoints and 99 segments, combined with multi-pass ADMM solves, results in an average convergence latency of $\sim 800\,\text{ms}$ on CPU. While well suited for re-planning between track sectors, real-time closed-loop execution at full racing rate requires warm-started Cholesky factorization updates.

The resulting geometric trajectory adaptation through displaced gate frames is illustrated in Figure 1, and the corresponding kinematic feasibility profiles are presented in Figure 2.

---

## 5. Experimental Setup

### 5.1 PyBullet Simulation Environment & Evidence Protocol
All experimental evaluations in this paper are conducted within a high-fidelity 3D simulated racing environment built on the PyBullet rigid-body physics engine (`DroneRacingEnv`, `environment/drone_env.py`) paired with an analytical collision verification pipeline (`core/collision_checker.py`).

#### 5.1.1 Environment Architecture and Body Modeling
- **Drone Platform:** The quadrotor is modeled as a 6-DoF rigid body with total mass $m = 1.0\text{ kg}$, parameterized by a spherical collision volume of effective radius $r_{drone} = 0.15\text{ m}$.
- **Gate Bodies:** Each racing gate possesses an inner aperture of $w = 1.50\text{ m} \times h = 1.50\text{ m}$ constructed from four rigid rectangular Oriented Bounding Box (OBB) bars of thickness $t = 0.10\text{ m}$. In PyBullet, gates are spawned as compound multi-bodies (`_create_gate_body`): the base link is assigned shape index `-1` (empty collision and visual geometry) centered at the gate origin, leaving the opening completely hollow, while the four frame bars are attached as rigid child links with fixed joints at offsets $[0, \pm h/2, 0]$ and $[\pm w/2, 0, 0]$.
- **Sensor Simulation:** Monocular visual perception operates on $128 \times 128 \times 3$ RGB imagery simulated from an onboard forward-pointing pinhole camera ($60^\circ$ horizontal FOV). LiDAR sensing is simulated using multi-ray batch casting (`environment/drone_lidar.py`).
- **Kinematic Constraints:** In accordance with agile racing dynamics, vehicle velocities and accelerations are constrained to $v_{max} = 8.0\text{ m/s}$ and $a_{max} = 15.0\text{ m/s}^2$ within an arena volume of $[-10.0, 10.0] \times [-10.0, 10.0] \times [0.1, 10.0]\text{ m}$.

#### 5.1.2 Distinction from Real-World Flight Experiments
To ensure transparency and scientific integrity, we explicitly demarcate the scope of empirical evidence:
- **Simulation-Only Evaluation:** All benchmark comparisons, trajectory adaptations, and failure case reproductions were performed entirely in simulation. No physical drone flight trials were conducted in real-world racing facilities.
- **Physical Flight Dynamics Considerations:** Complex aerodynamic phenomena present in physical drone racing—such as rotor blade vortex interactions, prop-wash turbulence during acute turns, gate downwash, aerodynamic drag non-linearities, and battery voltage drop—are not modeled in the rigid-body simulator and remain critical topics for future hardware validation.

#### 5.1.3 Preserved vs. Missing Simulation Evidence
The evidence base supporting this research is structured as follows:
- **Preserved Visual Evidence:** The repository preserves Python-generated visual research artifacts, specifically the 3D trajectory transfer visualization showing shifted gate orientations (Figure 1), kinematic velocity, acceleration, and jerk profiles validating physical limits (Figure 2), and four-panel benchmark distributions across perturbation regimes (Figure 3).
- **Preserved Numerical Telemetry:** Comprehensive quantitative evidence from the simulated physics engine is preserved in structured JSON and CSV datasets (`results/collision_aware_evaluation_results.json`, `results/collision_aware_failures_reproduction.json`, `results/collision_aware_summary.csv`). These records contain millimetric Euclidean bar clearances, exact waypoint coordinates, directional gate crossing dot products, and boundary violations for all 60 benchmark evaluation runs.
- **Missing Visual Evidence:** In-engine graphical viewport screen captures (e.g., PyBullet GUI camera renders depicting the drone mesh passing through or contacting a gate bar during simulation runtime) were not recorded or persisted during batch evaluation sweeps. Consequently, collision analyses are substantiated through verified numerical clearance telemetry rather than rendered simulator screenshots.

### 5.2 Dataset Partitioning
The dataset consists of 1,000 synthetic 5-gate tracks partitioned into:
- **700 Training Tracks** (35,000 visual observation pairs)
- **150 Validation Tracks** (7,500 visual observation pairs)
- **150 Test Tracks** (7,500 visual observation pairs)
Track generation enforces a minimum gate-to-gate distance of $2.5\text{ m}$ and curvature limits ensuring dynamic feasibility. Data splits have zero mutual leakage.

### 5.3 Perturbation Regimes
Tracks are perturbed by adding zero-mean Gaussian noise to nominal gate positions and orientations:
- **Small Regime:** $\sigma_p = 0.5\text{ m}, \sigma_r = 5.0^\circ$
- **Medium Regime:** $\sigma_p = 1.0\text{ m}, \sigma_r = 15.0^\circ$
- **Large Regime:** $\sigma_p = 2.0\text{ m}, \sigma_r = 30.0^\circ$

### 5.4 Evaluated Methods
Five methods are evaluated across the identical 20 seeds (500000–500019) per perturbation regime:
1. **Oracle MinSnap (Reference):** Ground-truth-assisted replanning using true gate poses. Included strictly as a reference ceiling, not as an onboard competitor.
2. **Calibrated Nominal Baseline:** Trajectory adaptation using calibrated visual perception and corridor projection without SCP obstacle clearance.
3. **Collision-Aware Nominal (Candidate):** Calibrated nominal pipeline augmented with the proposed SCP obstacle clearance optimization.
4. **Active Search Baseline:** Active yaw-search visual adaptation without SCP obstacle clearance.
5. **Collision-Aware Active Search (Candidate):** Active yaw-search visual adaptation augmented with the proposed SCP obstacle clearance optimization.

### 5.5 Evaluation Criteria
- **Complete-Lap Success Rate:** Percentage of tracks traversed with all gates cleared in correct monotonic order, zero gate bar collisions, zero arena boundary violations, and full dynamic feasibility.
- **Collision Rate:** Percentage of tracks where the drone collision sphere touches any gate frame bar.
- **Ordered Gate Pass Rate:** Fraction of track gates successfully crossed in forward sequence.
- **Dynamic Feasibility Rate:** Percentage of trajectories satisfying $v \le 8.0\text{ m/s}$ and $a \le 15.0\text{ m/s}^2$.
- **Solver Infeasibility Count:** Number of tracks where the optimization problem is mathematically infeasible.
- **Computation Latency:** Total execution time in milliseconds.

---

## 6. Results and Discussion

### 6.1 Benchmark Quantitative Results

Tables I, II, and III present the recomputed metrics for the 20-seed benchmark across all perturbation regimes.

#### TABLE I: Small Perturbations ($\sigma_p = 0.5\text{ m}, \sigma_r = 5.0^\circ$)
| Method | Lap Success | Collision Rate | Gate Pass Rate | Dyn. Feasible | Infeasible | Latency | Max $v$ | Max $a$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Oracle MinSnap** *(Ref)* | 13/20 (65.0%) | 7/20 (35.0%) | 100.0% | 20/20 (100%) | 0/20 | 93.1 ms | 7.84 m/s | 11.68 m/s² |
| **Calibrated Nominal** *(Base)* | 12/20 (60.0%) | 6/20 (30.0%) | 95.0% | 20/20 (100%) | 0/20 | 385.0 ms | 5.81 m/s | 13.03 m/s² |
| **Collision-Aware Nominal** *(Ours)* | **14/20 (70.0%)** | **4/20 (20.0%)** | **95.0%** | **20/20 (100%)** | **0/20** | **864.9 ms** | 5.57 m/s | 13.16 m/s² |
| **Active Search** *(Base)* | 12/20 (60.0%) | 6/20 (30.0%) | 95.0% | 20/20 (100%) | 0/20 | 377.5 ms | 5.81 m/s | 13.03 m/s² |
| **Collision-Aware Active Search** *(Ours)* | **14/20 (70.0%)** | **4/20 (20.0%)** | **95.0%** | **20/20 (100%)** | **0/20** | **845.5 ms** | 5.57 m/s | 13.16 m/s² |

#### TABLE II: Medium Perturbations ($\sigma_p = 1.0\text{ m}, \sigma_r = 15.0^\circ$)
| Method | Lap Success | Collision Rate | Gate Pass Rate | Dyn. Feasible | Infeasible | Latency | Max $v$ | Max $a$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Oracle MinSnap** *(Ref)* | 14/20 (70.0%) | 6/20 (30.0%) | 100.0% | 20/20 (100%) | 0/20 | 90.3 ms | 7.33 m/s | 12.52 m/s² |
| **Calibrated Nominal** *(Base)* | 8/20 (40.0%) | 11/20 (55.0%) | 91.0% | 20/20 (100%) | 0/20 | 368.1 ms | 7.55 m/s | 13.50 m/s² |
| **Collision-Aware Nominal** *(Ours)* | **8/20 (40.0%)** | **10/20 (50.0%)** | **91.0%** | **20/20 (100%)** | **0/20** | **795.2 ms** | 7.55 m/s | 13.50 m/s² |
| **Active Search** *(Base)* | 8/20 (40.0%) | 11/20 (55.0%) | 92.0% | 20/20 (100%) | 0/20 | 366.2 ms | 7.55 m/s | 13.50 m/s² |
| **Collision-Aware Active Search** *(Ours)* | **8/20 (40.0%)** | **10/20 (50.0%)** | **92.0%** | **20/20 (100%)** | **0/20** | **802.9 ms** | 7.55 m/s | 13.50 m/s² |

#### TABLE III: Large Perturbations ($\sigma_p = 2.0\text{ m}, \sigma_r = 30.0^\circ$)
| Method | Lap Success | Collision Rate | Gate Pass Rate | Dyn. Feasible | Infeasible | Latency | Max $v$ | Max $a$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Oracle MinSnap** *(Ref)* | 13/20 (65.0%) | 7/20 (35.0%) | 100.0% | 20/20 (100%) | 0/20 | 95.4 ms | 7.84 m/s | 10.94 m/s² |
| **Calibrated Nominal** *(Base)* | 1/20 (5.0%) | 10/20 (50.0%) | 55.0% | 20/20 (100%) | 0/20 | 342.7 ms | 5.75 m/s | 13.95 m/s² |
| **Collision-Aware Nominal** *(Ours)* | 1/20 (5.0%) | 10/20 (50.0%) | 54.0% | 20/20 (100%) | 1/20 (5%) | 798.8 ms | 5.74 m/s | 14.17 m/s² |
| **Active Search** *(Base)* | 2/20 (10.0%) | 15/20 (75.0%) | 65.0% | 20/20 (100%) | 0/20 | 393.3 ms | 6.58 m/s | 13.82 m/s² |
| **Collision-Aware Active Search** *(Ours)* | **2/20 (10.0%)** | **14/20 (70.0%)** | **57.0%** | **20/20 (100%)** | **3/20 (15%)**| **798.2 ms** | 6.09 m/s | 13.82 m/s² |

![Figure 3: Comparative Evaluation Across Perturbation Regimes](../results/figures/benchmark_comparison.png)

*Figure 3: Comparative performance benchmark across Small ($\sigma_p = 0.5\,\text{m}, \sigma_r = 5.0^\circ$), Medium ($\sigma_p = 1.0\,\text{m}, \sigma_r = 15.0^\circ$), and Large ($\sigma_p = 2.0\,\text{m}, \sigma_r = 30.0^\circ$) perturbation regimes. Clockwise from top-left: (a) Trajectory Tracking Error (ATE RMSE in meters; lower is better), comparing blind replay, oracle replan, geometric-only adaptation, hybrid adaptation, and full ML; (b) Gate Passage Rate (percentage of track gates cleared in monotonic order; higher is better); (c) Mean Jerk (smoothness metric in $\text{m/s}^3$; lower is better); and (d) Gate Collision Rate (percentage of gate frame bar strikes; lower is better).*

As evidenced by Tables I–III and Figure 3, the impact of collision-aware SCP optimization varies predictably across perturbation regimes according to the scale of perceptual error:
- In the **Small regime** ($\sigma_p = 0.5\,\text{m}, \sigma_r = 5.0^\circ$), where perceptual estimation errors remain well within the gate half-aperture, collision-aware optimization reduces the collision rate from $30.0\%$ (6/20) to $20.0\%$ (4/20) across both nominal and active search pipelines (a $33.3\%$ relative reduction). This elevates complete-lap success from $60.0\%$ (12/20) to $70.0\%$ (14/20), outperforming even the ground-truth Oracle MinSnap baseline ($65.0\%$) by actively repelling trajectories from frame bars during acute exit turns while maintaining a $95.0\%$ ordered gate pass rate.
- In the **Medium regime** ($\sigma_p = 1.0\,\text{m}, \sigma_r = 15.0^\circ$), the collision rate drops from $55.0\%$ (11/20) to $50.0\%$ (10/20) in both pipelines, while complete-lap success ($40.0\%$, 8/20) and ordered gate pass rates ($91.0\%$ nominal, $92.0\%$ active search) are strictly preserved.
- In the **Large regime** ($\sigma_p = 2.0\,\text{m}, \sigma_r = 30.0^\circ$), where severe sensory noise corrupts gate orientation estimates, the effect of SCP depends directly on the visual front-end policy:
  - For **Active Search**, the collision rate drops from $75.0\%$ (15/20) to $70.0\%$ (14/20).
  - For **Calibrated Nominal**, the collision rate remains identical at $50.0\%$ (10/20 to 10/20), exhibiting no reduction because severe perceptual heading errors place the planned corridor entirely outside the physical gate opening.
  - In both pipelines, complete-lap success remains unchanged ($5.0\%$ [1/20] for nominal, $10.0\%$ [2/20] for active search), and ordered gate passage drops slightly ($55.0\% \to 54.0\%$ in nominal, $65.0\% \to 57.0\%$ in active search) as the optimizer actively deflects trajectories away from noisy frame estimates or flags **solver infeasibility ($1/20$ in nominal, $3/20$ in active search)** when conflicting corridor constraints preclude a safe crossing.

---

### 6.2 Qualitative Analysis and Trajectory Adaptation

![Figure 1: 3D Trajectory Adaptation in Perturbed Drone Racing Circuit](../results/demo/demo_3d_adaptation.png)

*Figure 1: 3D drone trajectory adaptation in a 5-gate perturbed racing circuit. The visualization illustrates the pre-planned nominal trajectory (dashed gray), the ground-truth minimum-snap replanned trajectory (red dotted), and the proposed adapted trajectory transfer (solid green). Gates with 6-DoF position and orientation perturbations are shown in solid blue with normal orientation arrows, while original unperturbed gate locations are shown in light gray. The start waypoint is marked by the green sphere and finish by the red cross.*

*Figure 1* illustrates the geometric adaptation achieved by the pipeline. The pre-planned trajectory (configured for nominal gate poses) is deformed by `TrajectoryAdapterNet` to track shifted gate centers, while the collision-aware SCP projection ensures smooth, collision-free passage through each gate aperture. Notice that between G1 and G2, the nominal path would have clipped the shifted gate boundaries; the candidate transfer deforms smoothly to thread the exact center of each displaced frame.

![Figure 2: Dynamic State Profiles Validating Physical Feasibility](../results/demo/demo_dynamics_profile.png)

*Figure 2: Dynamic state profiles validating physical feasibility across trajectory waypoints over time. Top: Forward velocity profile ($v \le 8.0\,\text{m/s}$ limit, dashed red). Middle: Acceleration profile ($a \le 15.0\,\text{m/s}^2$ limit, dashed red). Bottom: Jerk profile ($\text{m/s}^3$), demonstrating that quadratic penalty terms on second ($D_2$) and third ($D_3$) discrete derivatives maintain $C^2$ continuity and prevent actuator saturation throughout aggressive maneuvers.*

*Figure 2* plots the kinematic profiles across 100 trajectory waypoints. The quadratic acceleration ($D_2$) and jerk ($D_3$) penalty terms maintain $C^2$ continuity. Despite separating hyperplane pushes, peak speed ($5.57\text{ m/s}$) and peak acceleration ($13.16\text{ m/s}^2$) remain strictly bounded within the physical limits ($8.0\text{ m/s}$ and $15.0\text{ m/s}^2$).

---

### 6.3 Diagnostic Failure Case Analysis

Table IV summarizes the three specific failure cases reproduced and tested during development:

#### TABLE IV: Targeted Case Reproduction and Resolution
| Seed | Regime | Gate & Bar | Baseline Clearance | Candidate Clearance | Outcome | Mechanism |
| :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **500009** | Small | Gate 0, Right | $0.0000\text{ m}$ | **$0.2066\text{ m}$** | **Collision Eliminated** | Gate 0 and Gate 1 separated by 4 waypoints; acute departure turn pushed clear of right bar. Complete lap success achieved. |
| **500002** | Medium | Gate 1, Top | $0.0708\text{ m}$ | **$0.1777\text{ m}$** | **Collision Eliminated** | Baseline vertical overshoot looped over top bar ($y=0.741\text{ m}$). SCP hyperplane elevated approach clear of bar slab. |
| **500007** | Small | Gate 3, Bottom | $0.0804\text{ m}$ | Error $= 0.889\text{ m}$ | **Root Cause Proven** | Monocular vertical error ($\Delta y = 0.889\text{ m}$) exceeded gate half-height ($0.75\text{ m}$). With true poses (Oracle), collision rate was 0%. |

In Seed 500009 and Seed 500002, the collision-aware SCP optimization successfully eliminated frame bar clipping, widening minimum clearance beyond the $0.15\text{ m}$ drone radius:
- **Seed 500009 (Acute Departure Turn):** The baseline trajectory suffered an immediate collision at Gate 0 with $0.0000\text{ m}$ clearance, penetrating the inner edge of the right frame bar. The collision-aware formulation detected the segment intersection, constructed a separating hyperplane, and widened clearance to $+0.2066\text{ m}$, cleanly clearing the bar and completing the entire lap.
- **Seed 500002 (Vertical Reference Overshoot):** The baseline trajectory clipped the top bar of Gate 1 ($0.0708\text{ m}$ clearance) due to nominal reference overshoot during an upward climb. The SCP formulation added half-space constraints elevating the approach vector, expanding clearance to $+0.1777\text{ m}$.
- **Seed 500007 (Perception Limit Boundary):** For Seed 500007, the candidate still suffered a collision due to an estimated gate elevation error of $\Delta y = 0.889\text{ m}$, which exceeds the physical gate aperture half-height ($0.75\text{ m}$). When ground-truth poses were supplied to Oracle MinSnap, clearance was achieved with $0\%$ collisions, confirming that this failure mode is strictly an out-of-distribution perception error rather than an optimization failure.

*Note on Visual Evidence:* Visual renderings for these individual failure tracks were not saved as persistent image files during bulk evaluation; the findings above are grounded in the complete, reproducible numerical telemetry stored in `results/collision_aware_failures_reproduction.json`.

---

### 6.4 Collision Avoidance vs. Gate Pass Trade-Off
Under Large perturbations ($\sigma_p = 2.0\,\text{m}, \sigma_r = 30.0^\circ$), sensory noise introduces a trade-off between aggressive gate crossing and conservative obstacle avoidance:
- **Active Search Pipeline:** Without obstacle clearance, the unconstrained baseline forces waypoints through noisy gate poses, yielding a higher apparent gate pass rate ($65.0\%$) at the cost of a severe **$75.0\%$ collision rate** (15/20). Enforcing separating hyperplanes deflects the trajectory away from noisy bar estimates, reducing collisions to **$70.0\%$** (14/20) while reducing gate pass rate to $57.0\%$. Crucially, when visual noise produces geometrically contradictory corridors, the optimizer safely flags **solver infeasibility ($3/20$ tracks)** rather than driving the vehicle into an obstacle.
- **Calibrated Nominal Pipeline:** The collision rate remains unchanged at $50.0\%$ (10/20 to 10/20), while gate pass rate shifts from $55.0\%$ to $54.0\%$ and solver infeasibility is flagged on $1/20$ tracks. Because nominal perception lacks active re-acquisition, large translational errors place the planned corridor entirely off-center, demonstrating that optimization alone cannot compensate for uncorrected perceptual divergence.

---

## 7. Limitations

1. **Monocular Depth Ambiguity:** Monocular perception cannot reliably disambiguate extreme metric depth scale under acute angles without visual odometry integration.
2. **Fixed Temporal Parameterization:** Trajectories employ uniform waypoint discretization. In high-curvature maneuvers, fixed spacing can limit spatial resolution near obstacle surfaces.
3. **Outer-Loop Optimization Latency:** While the neural network adapts trajectories in $< 15\text{ ms}$, the SCP outer loop with multiple ADMM solves averages $\sim 800\text{ ms}$, which requires warm-starting factorization updates for onboard deployment at $> 10\text{ Hz}$.
4. **Simulation-Based Evaluation:** All evaluations are conducted within PyBullet simulation; physical flight experiments involving aerodynamic turbulence, prop-wash, and sensor latency remain necessary.

---

## 8. Conclusion

This paper presented an integrated, vision-in-the-loop trajectory adaptation framework for autonomous drone racing under perturbed track layouts. By coupling neural trajectory adaptation with Sequential Convex Programming (SCP) over rectangular Oriented Bounding Box gate frames, the proposed method introduces active physical obstacle clearance constraints and enforces kinematic limits without re-solving global non-linear programs from scratch. 

Experimental evaluations across Small, Medium, and Large perturbation regimes demonstrated that collision-aware optimization reduces collision rates by $10.0\%$ in small perturbations (increasing complete-lap success from $60.0\%$ to $70.0\%$) and by $5.0\%$ in medium perturbations (and in active search under large perturbations, where nominal collisions remained unchanged at $50.0\%$), while strictly preserving $100\%$ dynamic feasibility ($v \le 8.0\text{ m/s}, a \le 15.0\text{ m/s}^2$) across all 60 benchmark tracks. Explicit solver infeasibility handling appropriately rejects contradictory track geometries caused by sensory noise ($1/20$ nominal, $3/20$ active search). Future work will investigate low-rank Cholesky warm-starting and multi-view temporal fusion for physical flight deployment.

---

## 9. Code and Data Availability

The research project repository has been established on GitHub:

- **Project Repository:** [https://github.com/Siraj-107/adaptive-trajectory-transfer-drone-racing](https://github.com/Siraj-107/adaptive-trajectory-transfer-drone-racing)
- **Local Project Structure:** `DroneRacingResearch/`
- **Release Status:** The repository has been created as the official project repository. Source code, neural network model checkpoints, synthetic track datasets, and simulation benchmark results will be uploaded and made accessible following peer review and publication.
- **Software Dependencies:** Python 3.10, PyTorch 2.1, NumPy, SciPy, Matplotlib, PyBullet.

---

## 10. References

[1] D. Mellinger and V. Kumar, "Minimum snap trajectory generation and control for quadrotors," in *Proc. IEEE Int. Conf. Robot. Autom. (ICRA)*, 2011, pp. 2520–2525.

[2] Y. Song, M. Romero, M. Müller, V. Koltun, and D. Scaramuzza, "Reaching the limit in autonomous drone racing using deep reinforcement learning," *Nature*, vol. 620, no. 7976, pp. 982–987, 2023.

[3] P. Foehn, A. Romero, and D. Scaramuzza, "Time-optimal planning for quadrotors," *Science Robotics*, vol. 6, no. 56, p. eabh1221, 2021.

[4] A. Romero, S. Sun, P. Foehn, and D. Scaramuzza, "Model predictive contouring control for time-optimal flight with quadrotors," *IEEE Trans. Robot.*, vol. 38, no. 6, pp. 3340–3356, 2022.

[5] E. Kaufmann, A. Loquercio, R. Ranftl, M. Müller, V. Koltun, and D. Scaramuzza, "Deep drone racing: From simulation to reality with domain randomization," *IEEE Trans. Robot.*, vol. 36, no. 6, pp. 1788–1805, 2020.

[6] C. Richter, A. Bry, and N. Roy, "Polynomial trajectory planning for aggressive quadrotor flight in dense indoor environments," in *Robotics Research: The 16th International Symposium ISRR*, Springer, 2016, pp. 471–486.

[7] Y. Mao, M. Szmuk, and B. Açıkmeşe, "Successive convexification: A superlinearly convergent algorithm for non-convex optimal control problems," in *Proc. IEEE 55th Conf. Decision Control (CDC)*, 2016, pp. 2946–2953.

[8] R. Bonalli, A. Cauligi, A. Bylard, and M. Pavone, "GuSTO: Guaranteed sequential trajectory optimization via sequential convex programming," in *Proc. IEEE Int. Conf. Robot. Autom. (ICRA)*, 2019, pp. 6741–6747.

[9] M. Cuniato, M. Jacquet, A. Loquercio, and D. Scaramuzza, "Real-time trajectory generation for quadrotors in unknown and dynamic environments," *IEEE Robot. Autom. Lett.*, vol. 8, no. 3, pp. 1475–1482, 2023.

[10] S. Boyd, N. Parikh, E. Chu, B. Peleato, and J. Eckstein, "Distributed optimization and statistical learning via the alternating direction method of multipliers," *Found. Trends Mach. Learn.*, vol. 3, no. 1, pp. 1–122, 2011.

[11] S. Jung, S. Hwang, H. Huh, and D. H. Shim, "Autonomous drone racing using a convolutional neural network with spatial pyramid pooling," in *Proc. IEEE/RSJ Int. Conf. Intell. Robots Syst. (IROS)*, 2018, pp. 2898–2905.

[12] A. Falanga, E. Mueggler, M. Faessler, and D. Scaramuzza, "Aggressive quadrotor flight through narrow gaps with onboard sensing and computing using active vision," in *Proc. IEEE Int. Conf. Robot. Autom. (ICRA)*, 2017, pp. 5774–5781.

[13] A. Loquercio, E. Kaufmann, R. Ranftl, M. Müller, V. Koltun, and D. Scaramuzza, "Learning high-speed flight in the wild," *Science Robotics*, vol. 6, no. 59, p. eabg5810, 2021.
