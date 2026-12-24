# 🧠 Thumb-AI

### Compute-Aware Training Continuation Intelligence for ML, DL & LLM Training

> **"Should I continue training, stop, or change my learning rate?"**

Thumb-AI is a compute-aware training continuation intelligence engine that analyzes model training trajectories in real time. It predicts whether additional training will produce enough performance improvement to justify its computational expense, thermal load, and carbon footprint.

Instead of answering the static question:
> **"How many epochs should I train?"**

Thumb-AI answers the practical, economic question:
> **"Is additional training worth it, where is the optimal stopping frontier, and what will it cost?"**

---

## ⚡ What's New in v0.3.0

- 🧭 **Online Regime & CUSUM Change-Point Detection**: Automatically segments noisy runs into `WARMUP`, `SCALING`, `COOLDOWN`, `PLATEAU`, `OVERFITTING`, or `UNSTABLE`.
- ⚖️ **Counterfactual Strategy Simulator**: Quantifies and ranks **Continue Training As-Is**, **Trigger LR Cooldown Now**, and **Stop & Deploy Best Checkpoint** by Gain, USD Cost, and $\text{CO}_2$.
- 💰 **Compute Economics & Break-Even Analysis**: Tracks marginal cost per `0.01` ΔLoss (`$/0.01 ΔLoss`), cost escalation vs. early training, and analytical break-even steps.
- 💼 **Fleet Capital Allocator**: Evaluates concurrent training runs and reallocates GPU budget from overfitting/unstable runs to high-ROI scaling runs (`thumb-ai allocate`).
- 🤖 **Gemini AI Training Co-Pilot**: Optional `gemini-3.5-flash-lite` integration (`GEMINI_API_KEY` in `.env`) with role-tailored modes for **Students, Teachers, Researchers, ML Engineers, and Developers** (see [docs/USER_GUIDE_ROLES.md](docs/USER_GUIDE_ROLES.md) and [docs/API_REFERENCE.md](docs/API_REFERENCE.md)).
- 📊 **Real-Data Stopping Benchmark**: Achieves **48.2% average compute saved** across real Hugging Face (`ViT CIFAR-10`, `DistilBERT CoNLL-03`) and UCI (`Breast Cancer`, `Digits`) training runs.
- 🔔 **Live Watch & Webhook Alerts**: Stream-monitor training logs (`thumb-ai watch`) with Slack/Discord webhooks and JSON audit receipts.

---

## 🖥️ Studio Screenshots

### Landing Page & Workspace Sign-In
![Thumb-AI Landing Page and Workspace Sign-In](docs/screenshots/landing-and-auth.png)

### Overview Studio (Real Hugging Face ViT CIFAR-10 Log)
![Thumb-AI Overview Studio](docs/screenshots/studio-overview.png)

### System Pipeline & Decision Flowchart
![Thumb-AI System Pipeline and Decision Flowchart](docs/screenshots/architecture-flowchart.png)

---

## ⚡ Key Highlights

- 📈 **Asymptotic Neural Scaling Models**: Fits multi-parametric neural scaling laws (Asymptotic Power Law with irreducible loss floor $L_\infty$, Exponential Decay, and classic Kaplan/Chinchilla power laws) selected via AIC/BIC.
- 🎯 **Pareto Optimal Stopping Frontier ($H^*$)**: Identifies the exact checkpoint where marginal loss reduction drops below your economic threshold, calculating **Return on Compute Investment (ROCI)**.
- 🔮 **95% Confidence Prediction Intervals**: Quantifies statistical uncertainty on future trajectory bounds and calculates the empirical probability of improvement.
- 🖥️ **Interactive Web Studio**: Built-in zero-dependency web dashboard (`thumb-ai dashboard`) with responsive loss curves, interactive GPU cost/hardware sliders, scenario sandboxes, and exportable JSON reports.
- ⚡ **Hardware & Carbon Intelligence**: Built-in specs for NVIDIA H100 SXM5, A100, L40S, RTX 4090, Google TPU v5e/v5p, and Apple Silicon, with regional grid carbon intensity tracking ($kg CO_2eq$, PUE, and energy in $kWh$).
- 🩺 **Training Instability Diagnostics**: Automatically detects loss spikes, gradient explosions, generalization gaps/overfitting, and learning rate plateaus, recommending safe rollback checkpoints.
- 🔌 **Seamless Framework Integrations**: Drop-in callbacks for Hugging Face `Trainer` (`ThumbAICallback`), native PyTorch training loops (`ThumbAITracker`), and parsers for WandB and TensorBoard logs.

---

## 📐 Mathematical Formulation

### 1. Training Continuation Value (TCV)
\[
TCV = \frac{\mathbb{E}[\Delta \text{Performance}]}{\mathbb{E}[\Delta \text{Compute Cost}]}
\]

Where:
- $\mathbb{E}[\Delta \text{Performance}]$: Expected improvement derived from the best-fit asymptotic neural scaling law over horizon $H$.
- $\mathbb{E}[\Delta \text{Compute Cost}]$: Expected monetary cost ($USD) based on hardware accelerator TDP, GPU cluster size, and cloud pricing.

### 2. Asymptotic Scaling Law with Irreducible Loss
Real loss trajectories approach an irreducible entropy floor rather than zero:
\[
L(t) = L_\infty + \alpha \cdot t^{-\beta}
\]
Thumb-AI estimates $L_\infty \ge 0$, scale $\alpha$, and decay exponent $\beta$ using regularized non-linear least squares, preventing unphysical negative loss extrapolations.

### 3. Pareto Optimal Stopping Frontier ($t^*$)
Continues training until the marginal rate of return reaches the economic threshold $\lambda$:
\[
\frac{d L(t)}{d C(t)} = \frac{\alpha \beta t^{-(\beta+1)}}{\text{Cost per Step}} < \lambda
\]

---

## 🚀 Quickstart

### 1. Installation

```bash
git clone https://github.com/ggthedeveloper/Thumb-AI.git
cd Thumb-AI
pip install -e .
```

### 2. Launch Interactive Web Studio

Launch the zero-dependency interactive dashboard:

```bash
thumb-ai dashboard --port 8501
```
Open [http://localhost:8501](http://localhost:8501) in your browser to interactively test scenarios, adjust GPU counts, tweak horizon sliders, inspect 95% confidence intervals, and upload training logs.

---

## 💻 Command Line Interface

```bash
# 1. Analyze training logs with optimal stopping frontier and carbon tracking
thumb-ai analyze examples/llama3_pretrain_7b.csv --horizon 2000 --gpu-cost 3.65 --hardware "NVIDIA H100 SXM5 80GB"

# 2. Render ASCII trajectory curve directly in your terminal
thumb-ai plot examples/llama3_pretrain_7b.csv --horizon 1000

# 3. Diagnose training pathologies (loss spikes, overfitting, plateaus)
thumb-ai diagnose examples/loss_spike_destabilization.csv

# 4. Compare multiple training runs side-by-side
thumb-ai compare examples/sample_training.csv examples/llama3_pretrain_7b.csv examples/loss_spike_destabilization.csv

# 5. Inspect hardware accelerator profiles and cloud costs
thumb-ai hardware

# 6. Compare counterfactual strategies & regime phase
thumb-ai strategies examples/hf_vit_cifar10.json

# 7. Reallocate shared GPU budget across concurrent runs
thumb-ai allocate examples/hf_vit_cifar10.json examples/real_mlp_digits_overfit.csv --budget 120

# 8. Run reproducible stopping benchmark on real datasets
thumb-ai benchmark

# 9. Stream-monitor a live log with Slack/Discord webhook alerts
thumb-ai watch examples/real_mlp_digits_overfit.csv --once --receipt audit_receipt.json

# 10. Run synthetic simulations across different training dynamics
thumb-ai simulate --scenario converging
thumb-ai simulate --scenario overfitting
thumb-ai simulate --scenario plateau
```

---

## 🔌 Framework Integrations

### Hugging Face Transformers

Integrate directly into any Hugging Face `Trainer` run with automated continuation monitoring:

```python
from transformers import Trainer, TrainingArguments
from thumb_ai.integrations import ThumbAICallback

thumb_callback = ThumbAICallback(
    horizon_steps=500,
    gpu_cost_per_hour=3.65,       # NVIDIA H100
    num_gpus=8,                   # Distributed cluster
    auto_stop=True,               # Automatically halt if returns diminish or loss diverges
    check_interval_steps=100,
    save_report_path="reports/training_continuation.json"
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=dataset,
    callbacks=[thumb_callback]
)
trainer.train()
```

### Native PyTorch Training Loops

```python
from thumb_ai.integrations import ThumbAITracker

tracker = ThumbAITracker(
    horizon_steps=500,
    gpu_cost_per_hour=2.50,
    auto_stop=True
)

for step, batch in enumerate(train_dataloader):
    loss = model(batch)
    loss.backward()
    optimizer.step()

    if step % 50 == 0:
        res = tracker.log(step=step, train_loss=loss.item(), val_loss=val_loss)
        if res and res.should_stop:
            print(f"Thumb-AI halted training: {res.recommendation.headline}")
            break
```

---

## 🐍 Python API Reference

```python
from thumb_ai import (
    Trajectory,
    ComputeProfile,
    TCVCalculator,
    RecommendationEngine,
    FrontierAnalyzer,
    CarbonTracker,
    TrajectoryDiagnostics,
)

# 1. Load trajectory
traj = Trajectory.from_csv("examples/llama3_pretrain_7b.csv")

# 2. Compute profile & TCV evaluation
profile = ComputeProfile(hardware_name="NVIDIA H100 SXM5 80GB", cost_per_gpu_hour=3.65, num_gpus=8)
calc = TCVCalculator(profile)
engine = RecommendationEngine(calculator=calc)
rec = engine.evaluate(traj, horizon_steps=1000)

print(f"Decision:     {rec.action.value} ({rec.confidence * 100:.1f}%)")
print(f"Expected Gain: {rec.tcv.expected_delta_performance:.4f}")
print(f"Projected Cost: ${rec.tcv.expected_delta_compute_cost:.2f}")

# 3. Optimal stopping frontier
analyzer = FrontierAnalyzer()
cost_per_step = calc._estimate_cost_per_step(traj)
frontier = analyzer.analyze_frontier(traj, cost_per_step=cost_per_step)
print(f"Optimal Stopping Checkpoint: Step {frontier.optimal_stop_step} (ROCI: {frontier.return_on_compute_investment:.4f})")

# 4. Carbon tracking
tracker = CarbonTracker(hardware_name="NVIDIA H100 SXM5 80GB", num_devices=8, region="us-west-oregon")
impact = tracker.compute_impact(duration_hours=frontier.recommended_horizon * (0.8 / 3600.0))
print(f"Carbon Emissions: {impact.carbon_emissions_kg:.2f} kg CO2eq")

# 5. Pathology diagnostics
diagnostics = TrajectoryDiagnostics()
health = diagnostics.analyze(traj)
print(f"Trajectory Health: {health.overall_health}")
```

---

## 🧪 Testing

Thumb-AI is rigorously tested with zero external tracking:

```bash
pytest -v
```

---

### Developed by
**Gaurav Gautam** ([@ggthedeveloper](https://github.com/ggthedeveloper))
