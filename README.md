# sionna_demo
# NVIDIA Aerial CUDA-Accelerated RAN (ACAR) Interfaces

An architectural overview of the **E3 interface** and other core interfaces within the **NVIDIA Aerial CUDA-Accelerated RAN (ACAR)** framework.

---

## 1. High-Level Architecture & Interface Map

The ACAR framework accelerates Layer 1 (`cuPHY`) and compute-intensive Layer 2 scheduling (`cuMAC`) on NVIDIA GPUs while connecting to external RAN components, radio units, management planes, and real-time AI/ML applications (`dApps`).

```mermaid
flowchart TB
    subgraph External_Upper["Upper Layers & Management"]
        O_DU_HIGH["O-DU High (L2 MAC / RLC / PDCP)"]
        SMO["SMO / OAM System"]
        DB["Aerial Data Lake (ClickHouse)"]
    end

    subgraph AI_Apps["Real-Time & Offline AI / Developer Layer"]
        DAPPS["Real-Time dApps (AI/ML Inference & Control)"]
        PYAERIAL["pyAerial (Python / PyTorch / Numba)"]
    end

    subgraph ACAR["NVIDIA Aerial CUDA-Accelerated RAN (O-DU Low)"]
        E3_AGENT["E3 Agent"]
        NVIPC["NVIPC (Zero-Copy Shared Memory)"]
        CUMAC["cuMAC (GPU L2 Scheduler)"]
        CUPHY["cuPHY (GPU L1 Physical Layer)"]
        FH_DRV["Aerial Fronthaul Driver (GPUDirect RDMA)"]
    end

    subgraph Radio["Radio Unit"]
        O_RU["O-RU (Open Radio Unit)"]
    end

    O_DU_HIGH <-->|"SCF 5G FAPI over NVIPC"| NVIPC
    O_DU_HIGH <-->|"cuMAC-CP API"| CUMAC
    NVIPC <--> CUPHY
    NVIPC <--> CUMAC
    DAPPS <-->|"E3 Interface (E3AP + Shared Memory)"| E3_AGENT
    E3_AGENT <--> CUPHY
    E3_AGENT <--> CUMAC
    SMO <-->|"OAM / O1 / NETCONF / YANG"| ACAR
    CUPHY -->|"Data Lake Interface"| DB
    PYAERIAL <-->|"pyAerial Python API (CuPy / CUDA Array)"| CUPHY
    FH_DRV <-->|"Open Fronthaul (O-RAN 7.2x / eCPRI)"| O_RU
    CUPHY <--> FH_DRV
```

---

## 2. The E3 Interface (Real-Time dApp Framework)

The **E3 interface** is a real-time interface that connects RAN software (`DU-Low`) to real-time distributed applications (**dApps**). It allows dApps to access low-layer RAN telemetry and return low-latency inference or control commands directly into the data path for AI-RAN workloads.

### E3 Data & Control Flow

```mermaid
sequenceDiagram
    autonumber
    participant RAN as ACAR DU-Low (cuPHY / cuMAC)
    participant Agent as E3 Agent
    participant SHM as Zero-Copy Shared Memory
    participant dApp as Real-Time dApp

    dApp->>Agent: E3 Setup Request
    Agent-->>dApp: E3 Setup Response
    dApp->>Agent: E3 Subscription Request (Telemetry & Triggers)
    Agent-->>dApp: E3 Subscription Response

    loop Every Slot / Sub-Millisecond Cycle
        RAN->>SHM: Write Large Payloads (I/Q Samples, Channel Estimates)
        RAN->>Agent: Trigger Telemetry Event
        Agent->>dApp: E3 Indication (Small Metrics + SHM Pointer Metadata)
        dApp->>SHM: Read I/Q / Channel Data (Zero-Copy)
        dApp->>dApp: Run Real-Time AI/ML Inference
        dApp->>Agent: E3 Control Message (Precoding, Spectrum, Scheduling)
        Agent->>RAN: Apply Control / Inference Output
    end
```

### Key Characteristics of E3
* **E3 Agent in DU-Low:** Runs alongside the real-time data path and manages E3 Application Protocol (**E3AP**) procedures (Setup, Subscription, Indication, Control).
* **Hybrid Data Transport:** Sends lightweight metrics directly inside E3 indication messages while passing shared-memory pointers for high-bandwidth datasets (such as I/Q samples or channel state matrices).
* **Sub-Millisecond to Sub-10ms Closed Loop:** Designed for user-plane and physical-layer tight loops, distinguishing it from O-RAN **E2** (near-RT RIC, ~10ms–1s) and **A1** (non-RT RIC, >1s).
* **Primary Use Cases:** Integrated Sensing and Communications (ISAC), AI-based channel estimation and precoding, dynamic spectrum sharing, interference detection, and network-based positioning.

---

## 3. Summary of Core ACAR Interfaces

| Interface | Connects ACAR To | Protocol / Transport | Primary Role |
| :--- | :--- | :--- | :--- |
| **E3 Interface** | **Real-Time dApps** | E3AP + Shared Memory Pointers | Exposes L1/L2 telemetry and I/Q data to co-located dApps and injects real-time AI control back into the RAN. |
| **Open Fronthaul (FH)** | **O-RU** (Open Radio Unit) | O-RAN 7.2x split (eCPRI, C/U/S/M-planes) over NVIDIA NICs with GPUDirect RDMA | Transfers time/frequency-domain I/Q samples, beamforming weights, and IEEE 1588/SyncE timing between O-DU and O-RU. |
| **L1–L2 Interface (FAPI)** | **O-DU High** (MAC & upper layers) | Small Cell Forum (SCF) 5G FAPI over **NVIPC** | Exchanges slot-level scheduling commands, control messages, and transport blocks between L2 (MAC) and L1 (`cuPHY`) via zero-copy shared memory. |
| **cuMAC-CP API** | **L2 / MAC Host Stack** | C/C++ API over NVIPC / Shared Memory | Offloads compute-heavy MAC scheduling tasks (UE scheduling, PRB allocation, link adaptation, MU-MIMO pairing) from CPU to GPU (`cuMAC`). |
| **OAM Interface** | **Operations, Administration, & Maintenance** | O-RAN O1 / NETCONF / YANG & platform telemetry APIs | Handles system configuration management, runtime status, logging, and platform or channel metrics collection. |

---

## 4. Developer & Offline Data Interfaces

In addition to real-time production interfaces, ACAR includes interfaces tailored for AI model training, simulation, and debugging:

```mermaid
flowchart LR
    CUPHY["cuPHY (GPU L1 Kernels)"]
    PY["pyAerial (NumPy / CuPy / PyTorch)"]
    LAKE["Aerial Data Lake (ClickHouse DB)"]
    TRAIN["Offline AI Training & Digital Twin"]

    CUPHY <-->|"CUDA Array Interface"| PY
    CUPHY -->|"Uplink I/Q & FAPI Metadata Stream"| LAKE
    LAKE --> TRAIN
    PY --> TRAIN
```

* **pyAerial Python API:** Exposes bit-accurate `cuPHY` CUDA kernels to Python using NumPy and CuPy arrays, supporting CUDA Array Interface interoperability with PyTorch and Numba for AI/ML training and link-level simulation.
* **Aerial Data Lake Interface:** Streams real-time uplink I/Q samples and FAPI metadata from the O-DU into a database (such as ClickHouse) for offline debugging, KPI analysis, and dataset generation.
<img width="1836" height="1130" alt="6g-ecosystem" src="https://github.com/user-attachments/assets/81c5ce0b-f460-4e11-97db-b178d84d985d" />

