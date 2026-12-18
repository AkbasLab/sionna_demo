# PhD Research & Testbed Roadmap: AI-RAN for Space-Air-Ground Integrated Networks (SAGIN)

A structured **20-phase execution plan** for building a continuous, open-source AI-RAN simulation and hardware-in-the-loop testbed combining **CARLA-Air**, **NVIDIA Sionna / OpenNTN**, **`ns3-ntn-toolkit`**, **OpenAirInterface (OAI)**, **Free5GC**, and **O-RAN / NVIDIA Aerial-inspired dApps & xApps** across a multi-workstation + Jetson cluster.

---

## 1. Lab Cluster Hardware Allocation

To avoid CPU, RAM, and VRAM bottlenecks—and to respect real-time vs. offline time scales—distribute workloads across your 5 compute nodes over a dedicated Gigabit/10GbE LAN:

| Node ID | Hardware Specification | Assigned Role | Core Software Stack |
| :--- | :--- | :--- | :--- |
| **Tower A** | Dell Precision Tower (500 GB RAM + GTX/RTX 1070 8 GB) | **Core Network & System Simulator** | `ns3-ntn-toolkit`, OpenAirInterface (`RFSimulator`), Free5GC, NFS Dataset Server |
| **Tower B** | Dell Precision Tower | **3D Physics & Channel Generator** | CARLA-Air, NVIDIA Sionna / Sionna RT, OpenNTN |
| **Tower C** | Dell Precision Tower | **AI Training & Experiment Orchestrator** | PyTorch / TensorFlow, RLlib / Stable-Baselines3, MLflow / Weights & Biases |
| **Node 4** | NVIDIA Jetson Orin | **Airborne Edge / AI-RAN Controller** | JetPack, TensorRT, FlexRIC (Near-RT RIC), E2 xApps & E3-style dApps |
| **Node 5** | NVIDIA Jetson Orin | **UAV / IoT Payload Endpoint** | Lightweight Linux, Python Telemetry/Video Streamer, Simulated UE Client |

---

## 2. Two-Tier System Architecture Diagram

```mermaid
flowchart TB
    subgraph Tier1["Tier 1: Offline Digital Twin & Dataset Generation (Towers B & C)"]
        direction LR
        CARLA["<b>CARLA-Air (Tower B)</b><br/>3D Urban/Rural World &<br/>Multi-UAV Trajectories"]
        SGP4["<b>SGP4 Orbit Engine</b><br/>LEO Constellation Ephemeris"]
        SIONNA["<b>Sionna + OpenNTN (Tower B)</b><br/>3GPP TR 38.811 Channels,<br/>CIRs & Doppler Shifts"]
        TRAIN["<b>AI Training Pipeline (Tower C)</b><br/>Transformers, GNNs & MARL<br/>(PyTorch / TensorRT Export)"]
        
        CARLA -->|"UAV Pose & Obstacles"| SIONNA
        SGP4 -->|"Satellite Position & Velocity"| SIONNA
        SIONNA -->|"Time-Varying CIR Traces"| TRAIN
    end

    subgraph Tier2["Tier 2: Real-Time RAN Emulation & Edge AI Control (Tower A + Jetsons)"]
        direction LR
        ORIN["<b>Jetson Orin (Node 5)</b><br/>UAV Sensor / Video<br/>Payload Traffic"]
        NS3["<b>ns3-ntn-toolkit (Tower A)</b><br/>Packet-Level SAGIN<br/>& Slicing Simulation"]
        OAI["<b>OpenAirInterface + Free5GC (Tower A)</b><br/>5G NTN gNB (RFSimulator)<br/>& Core Network"]
        ORIN["<b>Jetson Orin (Node 4)</b><br/>FlexRIC Near-RT RIC +<br/>TensorRT E2 xApps / E3 dApps"]

        ORIN <-->|"User Plane (UDP/IP)"| OAI
        OAI <-->|"E2 KPM / Control (<100 ms)"| ORIN
        OAI <-->|"E3-Style Telemetry / Inference (<10 ms)"| ORIN
        NS3 <-->|"E2 / MARL Interface"| ORIN
    end

    SIONNA ==>|"Pre-Computed CIR & Doppler Tables"| NS3
    SIONNA ==>|"Channel Replay Buffer"| OAI
    TRAIN ==>|"Compiled TensorRT Engines (.engine)"| ORIN
```

---

## 3. Master 20-Phase Execution Tracker

### Stage I: Infrastructure & Baseline Deployment (Phases 1–4)

| Phase | Title | Target Node(s) | Key Tasks & Deliverables |
| :--- | :--- | :--- | :--- |
| **Phase 1** | **Cluster Networking & Containerization** | All Nodes | Configure static IPs, passwordless SSH, Docker + NVIDIA Container Toolkit, NTP time sync, and a shared NFS/SMB storage mount on Tower A (500 GB RAM) for datasets. |
| **Phase 2** | **System-Level NTN Baseline (`ns3-ntn-toolkit`)** | Tower A | Build `ns3-ntn-toolkit` (ns-3.49), run `ntn-constellation`, `ntn-cho`, and `ntn-sagin` examples, and verify automated CSV/JSON KPI logging. |
| **Phase 3** | **5G NTN Software RAN & Core (OAI + Free5GC)** | Tower A | Deploy Free5GC containers and OpenAirInterface (3GPP Rel-17 NTN branch in `RFSimulator` mode); verify end-to-end UE registration, ping, and iPerf3 throughput. |
| **Phase 4** | **Edge Node & Payload Bring-Up** | Jetson Orin, Jetson Orin | Flash JetPack + TensorRT on Jetson Orin; configure Jetson Orin as a traffic generator streaming real telemetry/video packets across the OAI + Free5GC tunnel. |

---

### Stage II: 3D Mobility & Channel Modeling Pipeline (Phases 5–8)

| Phase | Title | Target Node(s) | Key Tasks & Deliverables |
| :--- | :--- | :--- | :--- |
| **Phase 5** | **CARLA-Air UAV Simulation** | Tower B | Deploy CARLA-Air, configure urban/suburban 3D maps, and script multi-UAV trajectories featuring altitude changes, banking angles, and building occlusion. |
| **Phase 6** | **Sionna & OpenNTN Link-Level Setup** | Tower B | Install NVIDIA Sionna and OpenNTN; validate 3GPP TR 38.811 LEO channel models (propagation delay, Rician K-factor, atmospheric attenuation, and kHz Doppler). |
| **Phase 7** | **Trajectory-to-Channel Data Bridge** | Tower A, Tower B | Write a Python pipeline exporting CARLA-Air UAV coordinates and `ns3-ntn-toolkit` SGP4 satellite orbits into Sionna to compute time-varying Channel Impulse Responses (CIRs). |
| **Phase 8** | **Channel Replay into OAI & `ns3`** | Tower A, Tower B | Inject pre-computed Sionna/OpenNTN CIR and Doppler traces into `ns3-ntn-toolkit` (`ntn-sionna`) and OAI `RFSimulator` so packet drops and latency mirror 3D kinematics. |

---

### Stage III: Closed-Loop Control & AI Integration (Phases 9–12)

| Phase | Title | Target Node(s) | Key Tasks & Deliverables |
| :--- | :--- | :--- | :--- |
| **Phase 9** | **Near-RT RIC & E2 Interface Integration** | Tower A, Jetson Orin | Deploy FlexRIC on Jetson Orin and connect it via O-RAN E2 to OAI (Tower A) and `oran-ntn` (`ns-3`) to stream live KPMs (RSRP, SINR, PRB usage, BLER). |
| **Phase 10** | **High-Rate Telemetry & E3-Style dApp Bridge** | Tower A, Jetson Orin | Build a low-latency ZeroMQ / shared-memory telemetry stream on Tower A to Jetson Orin (emulating NVIDIA Aerial's E3 interface) exposing slot-level L1/L2 metrics at sub-10 ms intervals. |
| **Phase 11** | **Large-Scale Synthetic Dataset Generation** | Tower A, Tower B | Run automated parameter sweeps across LEO elevation angles, UAV speeds, traffic loads, and link blockages to publish a curated multi-modal SAGIN dataset. |
| **Phase 12** | **Offline AI Model Training** | Tower C | Train baseline neural architectures on Tower C—including Transformers/LSTMs for Doppler/SINR forecasting and MARL agents for handover and spectrum slicing. |

---

### Stage IV: Domain-Specific AI-RAN Algorithms (Phases 13–16)

| Phase | Title | Target Node(s) | Key Tasks & Deliverables |
| :--- | :--- | :--- | :--- |
| **Phase 13** | **AI-Driven Doppler & Link Adaptation (dApp)** | Tower C, Jetson Orin | Compile a TensorRT Doppler/channel predictor onto Jetson Orin that proactively adjusts Modulation and Coding Schemes (MCS) before rapid LEO/UAV Doppler shifts cause BLER spikes. |
| **Phase 14** | **Predictive Conditional Handover (xApp)** | Tower C, Jetson Orin | Deploy a Graph Neural Network (GNN) or MARL xApp on FlexRIC combining UAV flight trajectories and SGP4 ephemeris to trigger proactive `ntn-cho` handovers. |
| **Phase 15** | **Joint Compute-Communication Scheduling** | Tower A, Jetson Orin | Design a resource-aware AI scheduler balancing Jetson Orin GPU/CPU compute budgets (acting as an airborne O-DU/relay) with radio PRB allocation under latency and power caps. |
| **Phase 16** | **Sim-to-Real Adaptation & Online Fine-Tuning** | Tower A, Tower C, Jetson Orin | Inject unmodeled channel impairments (phase noise, rain fade, wind gusts) into OAI/CARLA-Air and implement lightweight online/continual adaptation on Jetson Orin. |

---

### Stage V: Scaling, Validation & Dissertation Delivery (Phases 17–20)

| Phase | Title | Target Node(s) | Key Tasks & Deliverables |
| :--- | :--- | :--- | :--- |
| **Phase 17** | **Cloud NVIDIA Aerial `cuPHY` Validation** | Cloud GPU (Optional) | Port your containerized E3 dApp to an NVIDIA Aerial-compatible cloud GPU (e.g., L40S/A100/GH200) to benchmark true sub-millisecond `cuPHY` inference latency. |
| **Phase 18** | **End-to-End Stress Testing & Ablation Studies** | All Nodes | Benchmark your AI-RAN SAGIN stack against standard 3GPP Rel-17/18 baselines across goodput, handover interruption time, packet loss, and Jetson Orin power draw. |
| **Phase 19** | **Open-Source Release & Reproducibility** | GitHub / Zenodo | Clean, document, and containerize the CARLA-Air → Sionna → `ns-3`/OAI → Jetson Orin pipeline and release open datasets under CC BY 4.0. |
| **Phase 20** | **Dissertation Synthesis & Publications** | — | Consolidate benchmarks and architectural insights into top-tier papers (IEEE JSAC, TMC, INFOCOM, GLOBECOM) and complete your PhD dissertation defense. |

---

## 4. Recommended First-Month Action Checklist (Phases 1–3)

1. **Standardize OS & CUDA:** Install Ubuntu 22.04 LTS across Towers A, B, and C so Docker images, Python environments, and GCC/CMake toolchains remain identical.
2. **Isolate Python Environments:** Use separate Conda/venv environments for **Sionna** (TensorFlow/PyTorch), **CARLA-Air** (specific Python 3.8/3.10 client wheel requirements), and **`ns3-ai-ntn`**.
3. **Establish Data Contracts Early:** Define standard JSON/Parquet schemas for:
   * `trajectory.parquet` (`timestamp`, `uav_id`, `lat`, `lon`, `alt`, `vx`, `vy`, `vz`, `los_flag`)
   * `channel_trace.npz` (`timestamp`, `link_id`, `delay_ns`, `doppler_hz`, `path_gain_db`, `cir_matrix`)
   * `ran_kpm.jsonl` (`slot`, `ue_id`, `rsrp`, `sinr`, `mcs`, `bler`, `throughput_mbps`)


# AI Integration in 5G/6G RAN Components

AI-RAN requires integrating AI algorithms into the RAN components responsible for the targeted functions. The implementation location depends on the protocol layer, timing requirements and functional split. The component names below follow established 5G and O-RAN architectures; their use in 6G remains subject to evolving specifications.

| Component | Relevant functions | Potential AI integration |
|---|---|---|
| **Distributed Unit (DU)** | PHY processing, MAC scheduling and link adaptation | Channel estimation and prediction, modulation and coding selection, resource allocation |
| **Radio Unit (RU)** | Radio-frequency processing and lower-PHY functions | Beamforming and interference suppression, depending on the functional split |
| **Centralized Unit (CU)** | RRC, PDCP and connection management | Mobility optimization, measurement configuration and traffic steering |
| **Near-real-time RIC (O-RAN)** | Optimization through supported RAN interfaces | xApps for interference coordination, resource policies and mobility optimization |
| **Non-real-time RIC / SMO (O-RAN)** | Longer-term optimization, policy and model management | rApps, model training, deployment and energy optimization |

For **channel estimation, link adaptation and beamforming**, the primary implementation targets are the **DU and RU**:

- **Channel estimation:** typically integrated into receiver PHY processing in the DU; implementation can differ with the functional split.
- **Link adaptation:** typically integrated into the DU's MAC scheduling logic.
- **Beamforming:** implemented across the DU and RU according to where beam weights are calculated and applied.

RIC applications can support optimization through exposed interfaces. Fast PHY and MAC decisions generally require integration directly into the corresponding RAN processing software.
