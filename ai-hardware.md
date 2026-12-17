# AI Hardware and Infrastructure

A companion to the main guide ([ai.md](ai.md)). The main guide explains how models and agents work; this file explains the physical world underneath them: chips, memory, networks, factories, data centers and power, how those industries depend on each other, and how AI is changing the industries that use it.

Last updated: 2026-12-15

**Read this first:**
- Company names are examples to make the map concrete, not a complete list and not investment advice.
- Hardware and market figures are a dated snapshot (late 2026) from the sources linked in each section. They change quickly; check the source before relying on a number.
- Where an idea is explained in the main guide, this file links to it instead of repeating it (for example the KV cache and mixture of experts).

---

## What is in this file

Five blocks, from the chip up to the industry around it. Parts A and B are the technical story, Part C is a map of the companies and industries, and Part D shows where AI is used. If you only want to run a model at home, go straight to [section 4](#4-running-models-on-your-own-computer).

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 520}}}%%
flowchart TB
  A["PART A: WHY HARDWARE MATTERS (1 to 4)<br/>Why compute is the limit. GPUs and accelerators.<br/>How chips are made. Running models on your own computer."]
  B["PART B: RUNNING AI INFRASTRUCTURE (5 to 8)<br/>Training and serving across many machines.<br/>Storage and data. Operating a GPU fleet. What compute costs."]
  C["PART C: HOW THE INDUSTRY FITS TOGETHER (9 to 22)<br/>Chips and memory, equipment, networking, foundries.<br/>Hyperscalers and neoclouds. Power, nuclear and the grid.<br/>Edge AI, robots, software and security, defense and space."]
  D["PART D: AI ACROSS INDUSTRIES (23)<br/>Where AI is used, adoption and jobs data."]
  R["REFERENCE (24 and 25)<br/>Hardware glossary. Sources."]
  A --> B --> C --> D --> R
  classDef a fill:#e8f0fe,stroke:#4a6fa5,color:#1a1a1a
  classDef b fill:#e6f4ea,stroke:#4a8a5b,color:#1a1a1a
  classDef c fill:#fef7e0,stroke:#b58900,color:#1a1a1a
  classDef d fill:#fce8e6,stroke:#b3544c,color:#1a1a1a
  classDef r fill:#f1f3f4,stroke:#80868b,color:#1a1a1a
  class A a
  class B b
  class C c
  class D d
  class R r
```

## Contents

**Part A: Why hardware matters**
1. [Why hardware and infrastructure matter](#1-why-hardware-and-infrastructure-matter)
2. [GPUs and accelerators](#2-gpus-and-accelerators)
3. [From sand to server: how chips are made](#3-from-sand-to-server-how-chips-are-made)
4. [Running models on your own computer](#4-running-models-on-your-own-computer)

**Part B: Running AI infrastructure**

5. [Distributed training and serving at scale](#5-distributed-training-and-serving-at-scale)
6. [Storage and data pipelines](#6-storage-and-data-pipelines)
7. [Operating and monitoring a GPU fleet](#7-operating-and-monitoring-a-gpu-fleet)
8. [Economics: what compute costs and where to run](#8-economics-what-compute-costs-and-where-to-run)

**Part C: How the AI industry fits together**

9. [The map](#9-the-map)
10. [Core AI compute and HBM](#10-core-ai-compute-and-hbm)
11. [Equipment, materials, packaging and EDA](#11-equipment-materials-packaging-and-eda)
12. [Connectivity and photonics](#12-connectivity-and-photonics)
13. [Foundries and specialty fabs](#13-foundries-and-specialty-fabs)
14. [Hyperscalers, AI models and servers](#14-hyperscalers-ai-models-and-servers)
15. [Neoclouds and HPC](#15-neoclouds-and-hpc)
16. [Data center power and buildout](#16-data-center-power-and-buildout)
17. [Nuclear, grid and generation](#17-nuclear-grid-and-generation)
18. [Edge AI and physical AI silicon](#18-edge-ai-and-physical-ai-silicon)
19. [Robotics and autonomous driving](#19-robotics-and-autonomous-driving)
20. [AI software and security](#20-ai-software-and-security)
21. [Drones, defense and space](#21-drones-defense-and-space)
22. [How it all works together](#22-how-it-all-works-together)

**Part D: AI across industries**

23. [AI across industries](#23-ai-across-industries)

**Reference**

24. [Hardware glossary](#24-hardware-glossary)
25. [Sources](#25-sources)

---

# Part A: Why hardware matters

## 1. Why hardware and infrastructure matter

**In short:** an AI model is math on enormous grids of numbers. How fast, how cheaply and how reliably you can do that math is set by hardware: how much arithmetic the chips can do, how much memory they have and how fast it is, how quickly chips can talk to each other, and how much electricity and cooling you can supply.

**The five limits every AI system runs into**

| Limit | What it decides | Where you meet it |
|---|---|---|
| **Compute** (arithmetic per second) | How fast a model trains, and how fast it reads a long prompt | Training runs; long prompts; time to first token |
| **Memory capacity** | Whether the model (and its KV cache) fits at all | "Out of memory"; how many users one GPU can serve |
| **Memory bandwidth** | How fast each new token is generated | Tokens per second; local models (section 4) |
| **Networking** | How well thousands of chips work as one | Training clusters; serving very large models across GPUs |
| **Power and cooling** | How many chips you can run, and where | Data center sites, grid connections, electricity bills (sections 16 and 17) |

**Training versus inference need different things**

```mermaid
flowchart LR
  subgraph TR["Training: build the model once"]
    direction TB
    T1["Thousands to 100,000+ GPUs<br/>for weeks or months"] --> T2["Needs: raw compute,<br/>very fast networking,<br/>huge power in one place"]
  end
  subgraph INF["Inference: use the model, every request"]
    direction TB
    I1["Millions of requests a day,<br/>spread across many servers"] --> I2["Needs: memory capacity and<br/>bandwidth, low latency,<br/>low cost per token"]
  end
  TR -- "trained weights" --> INF
```

- **Training** is a giant, synchronized job: if one GPU in 100,000 is slow, everyone waits. Networking and power in a single site dominate.
- **Inference** is many small jobs. Memory (to hold weights and KV caches) and cost per token dominate (see the main guide, [section 7](ai.md#7-running-models-in-production)). As AI use grows, inference is becoming the larger share of all AI computing.

**Why this matters even if you only build agents**

You probably rent models through an API and never touch a GPU, but hardware still shows up in your work:
- **Cost:** an agent that makes 30 model calls with long contexts costs 30 times a single answer. Prices per token reflect the hardware behind them (output tokens cost more because generation is memory-bound; cached input is cheaper because the KV cache is reused).
- **Latency:** time to first token and tokens per second decide whether an agent feels interactive. Long tool results and big contexts slow every step.
- **Model choice:** a small or MoE model on cheaper hardware may be good enough for routing or extraction steps, saving the large model for hard steps.
- **Limits and availability:** rate limits and regional capacity exist because GPUs, memory and power are scarce.
- **Running locally:** for privacy or offline use, hardware decides which models you can run at all (section 4).

---

## 2. GPUs and accelerators

**In short:** a CPU has a few very capable cores built for varied, step-by-step work. A GPU has thousands of simpler cores that do the same operation on lots of numbers at once, which is exactly what neural networks need (matrix multiplication, main guide [section 2](ai.md#2-neural-networks)).

```mermaid
flowchart LR
  subgraph CPU["CPU: a few strong cores"]
    direction TB
    C1["Core"] ~~~ C2["Core"] ~~~ C3["Core"] ~~~ C4["Core"]
  end
  subgraph GPU["GPU: thousands of simple cores + tensor cores"]
    direction TB
    G["Many small cores working in parallel<br/>on the same operation"] ~~~ TC["Tensor cores<br/>special units for matrix math"]
  end
  CPU ~~~ CN["CPU is good at: branching logic,<br/>operating systems, databases"]
  GPU ~~~ GN["GPU is good at: multiplying<br/>huge grids of numbers"]
```

**The kinds of AI chips**

| Type | Examples | Strength | Trade-off |
|---|---|---|---|
| GPU (general-purpose accelerator) | NVIDIA (Blackwell, Rubin), AMD Instinct | Runs anything; mature software (CUDA for NVIDIA, ROCm for AMD) | Expensive; power-hungry |
| Custom ASIC (built for one company's AI work) | Google TPU, Amazon Trainium, Microsoft Maia, Meta MTIA | Cheaper per token for the owner's own workloads | Less flexible; mostly available only on that company's cloud |
| Inference-specialized chips | Groq LPU, Cerebras wafer-scale chips, others | Very fast token generation for some models | Narrower use; smaller ecosystems |
| NPU (neural processing unit) in phones and laptops | Apple Neural Engine, Qualcomm Hexagon, Intel/AMD NPUs | Low power, on-device AI | Small models only |

**The numbers on a GPU spec sheet, and what they mean**

| Spec | Meaning | Why it matters |
|---|---|---|
| FLOPS at FP16 / FP8 / FP4 | Arithmetic per second at different number precisions (16-bit, 8-bit, 4-bit). Lower precision runs faster | Training speed, prompt reading (prefill) |
| HBM capacity | Memory stacked right next to the chip | Model and KV cache size per GPU |
| Memory bandwidth | Bytes per second the GPU can read from HBM | Token generation speed (decode) |
| Interconnect (NVLink, Infinity Fabric) | Chip-to-chip links inside a server or rack | Splitting one model across many GPUs |
| Power (watts) | Electricity per chip, often 1,000 W or more now | Cooling, rack design, data center power |

A current example: NVIDIA's Rubin GPU (shipping in volume since the second half of 2026) carries 288 GB of HBM4 memory, with shipping memory bandwidth of about 19 to 22 TB/s depending on the source and revision. That is about 30 times the memory bandwidth of a top-end Mac Studio (M5 Max, about 614 GB/s), which is why one data center GPU can serve many users at once.

**The memory hierarchy and the "memory wall"**

A GPU can only compute on numbers that are close to it. Memory comes in tiers: the closer to the compute, the faster, smaller and more expensive per byte.

| Tier | Typical size | Speed | Role in AI |
|---|---|---|---|
| Registers and on-chip SRAM (caches, shared memory) | Tens to a few hundred MB per chip | Fastest | Working space for the current calculation |
| HBM (next to the GPU, same package) | About 100-300 GB per GPU | Several to 20+ TB/s | Model weights, KV cache, activations |
| CPU memory (DDR or LPDDR), plus CXL memory expansion | Hundreds of GB to a few TB per server | Hundreds of GB/s | Overflow for KV cache, data loading, the operating system |
| Local NVMe SSD | Several to tens of TB per server | Several GB/s per drive | Model files, cached datasets, KV-cache offload |
| Network storage | Petabytes | Shared across the cluster | Training data, checkpoints (section 6) |

- **The memory wall:** over each generation, GPU arithmetic has grown much faster than memory bandwidth. A Rubin GPU can do about 50 petaFLOPS of FP4 math but read only about 20 TB/s from HBM, so it must do roughly 2,000-2,500 operations for every byte it reads to stay busy.
- Work that reuses each byte many times (training, reading long prompts) can keep the GPU busy. Work that reads every weight to produce one token for each user (decode, main guide [section 7](ai.md#7-running-models-in-production)) cannot: it is **memory-bound**, and the GPU's math units sit partly idle.
- **How the industry fights the memory wall:** more and faster HBM; **batching** many users so each weight read is reused; smaller numbers (quantization to 8 or 4 bits); **FlashAttention**-style software that keeps work in on-chip SRAM instead of going back to HBM; mixture-of-experts models that read fewer weights per token; and some chips (for example Groq and Cerebras) built around very large amounts of on-chip SRAM.

**The supporting chips in an AI server**

GPUs get the attention, but an AI server needs several other chips. NVIDIA's Rubin platform, for example, is built from six chip types: the Rubin GPU, the Vera CPU, the NVLink 6 switch, the ConnectX-9 SuperNIC, the BlueField-4 DPU and the Spectrum-6 Ethernet switch.

| Chip | What it does |
|---|---|
| **CPU** (NVIDIA Grace/Vera on Arm, or x86 AMD EPYC and Intel Xeon) | Runs the operating system and the program around the model: feeding data to the GPUs, tokenizing text, scheduling requests, and holding overflow memory |
| **NVLink switch** | Connects the GPUs in a rack so they act as one (scale-up, section 12) |
| **SuperNIC / network card** | Sends data between servers at very high speed (scale-out) |
| **DPU** (data processing unit, for example BlueField) | Takes networking, storage and security work off the CPU, and isolates tenants from each other in shared clouds |
| **Network switch** (Ethernet or InfiniBand) | Connects racks into a cluster |
| **Retimers, power and management chips** | Keep high-speed signals clean, convert and regulate power, and let operators monitor and control each server remotely |

**From one GPU to a supercomputer**

```mermaid
flowchart TB
  G["GPU<br/>1 chip + HBM"] --> S["Server / tray<br/>2-8 GPUs + CPUs"]
  S --> R["Rack (for example NVL72)<br/>72 GPUs joined by NVLink:<br/>scale-up, acts like one giant GPU"]
  R --> P["Pod / cluster<br/>many racks joined by InfiniBand or Ethernet:<br/>scale-out"]
  P --> D["Data center campus<br/>tens of thousands to 100,000s of GPUs,<br/>hundreds of MW to GW of power"]
```

- **Scale-up** (inside a rack): very fast copper links so GPUs can share one model's work tightly. Limited to short distances.
- **Scale-out** (between racks): network switches and optical cables link racks into clusters. Training runs need both (section 12).

**Software is part of the hardware**

NVIDIA's lead is as much **CUDA** (its programming platform and libraries, built since 2007) as silicon: almost all AI software runs on CUDA first. Competitors invest heavily in alternatives (AMD ROCm, Google's JAX/XLA for TPUs, AWS Neuron for Trainium), and frameworks like PyTorch and serving engines like vLLM increasingly hide the differences.

**What this means when you build models versus agents**

| You are... | Hardware you touch | What to care about |
|---|---|---|
| Training a frontier model | Tens of thousands of GPUs or TPUs | Networking, reliability (chips fail daily at this scale), power, utilization |
| Fine-tuning (LoRA) | 1 to 8 GPUs, rented | GPU memory (model + optimizer must fit) |
| Serving a model to many users | A GPU fleet, or a provider's | Throughput, KV cache memory, batching (main guide [section 7](ai.md#7-running-models-in-production)) |
| Building agents on APIs | None directly | Cost per task, latency per step, rate limits, model choice |
| Running models privately | A workstation or unified-memory machine | Memory capacity and bandwidth (section 4) |

---

## 3. From sand to server: how chips are made

**In short:** chips start as sand, become ultra-pure silicon wafers, get patterned with billions of transistors in a fab, are cut, packaged and tested, and are then built into boards, servers, racks and data centers. Each step is dominated by a handful of specialized companies, which is why the supply chain has bottlenecks.

```mermaid
flowchart TB
  subgraph DESIGN["Design"]
    direction LR
    A1["Chip architects<br/>NVIDIA, AMD, Apple, Google..."] --> A2["EDA software<br/>Synopsys, Cadence, Siemens"] --> A3["Licensed building blocks (IP)<br/>Arm cores, interfaces"]
  end
  subgraph FRONT["Front end: wafer fabrication"]
    direction LR
    B1["Sand to pure silicon<br/>to round wafers"] --> B2["Lithography<br/>print patterns with light (ASML)"] --> B3["Deposit, etch, implant, polish<br/>repeated hundreds of times"] --> B4["Inspect and measure<br/>every step"]
  end
  subgraph BACK["Back end"]
    direction LR
    C1["Test and cut wafer<br/>into dies"] --> C2["Advanced packaging<br/>GPU dies + HBM stacks<br/>on one package (CoWoS)"] --> C3["Final test"]
  end
  subgraph SYS["Systems"]
    direction LR
    D1["Boards and servers"] --> D2["Racks with networking,<br/>power and liquid cooling"] --> D3["Data center"]
  end
  DESIGN --> FRONT --> BACK --> SYS
```

**Step by step**

1. **Silicon and wafers.** Quartz sand is refined into silicon that is 99.9999999% or more pure, grown into a large single crystal (an ingot), and sliced into polished wafers, usually 300 mm (12 inches) across. A few companies (for example Shin-Etsu, SUMCO, GlobalWafers, Siltronic) make most of the world's wafers.
2. **Design.** Engineers describe the chip in code, then **EDA** (electronic design automation) software turns that into a physical layout of billions of transistors and checks that it will work. A leading AI chip costs hundreds of millions of dollars to design. Many chips license standard building blocks (**IP**), such as Arm CPU cores.
3. **Masks.** The layout is split into dozens of layers; each becomes a **photomask**, a stencil for one layer.
4. **Lithography.** A scanner shines light through the mask to print that layer's pattern onto a light-sensitive coating on the wafer. The smallest features need **EUV** (extreme ultraviolet) light; ASML in the Netherlands is the only company that makes EUV scanners.
5. **Deposit, etch, implant, polish.** Machines add thin films of material, etch away what the pattern exposes, implant atoms to change electrical properties, and polish the surface flat. This cycle repeats for every layer, hundreds of process steps over about 2 to 4 months per wafer. Main equipment makers: Applied Materials, Lam Research, Tokyo Electron; inspection and measurement: KLA.
6. **Transistors and "nodes".** Each generation packs transistors closer. Names like "3nm", "2nm" or "18A" are marketing labels for a generation, not a literal size. The newest nodes use **gate-all-around** (GAA) transistors, where the gate wraps the channel on all sides to control leakage.
7. **Test, cut, package.** Wafers are tested, cut into individual chips (**dies**), and packaged: connected to the outside world and protected. For AI chips this is **advanced packaging**: one or more GPU dies and several HBM memory stacks placed side by side on a silicon base (an interposer) so they can exchange data very fast. TSMC's **CoWoS** is the main technology, and its capacity has been one of AI's tightest bottlenecks (section 11).
8. **Memory is made separately.** DRAM makers (SK hynix, Samsung, Micron, plus China's CXMT) make memory chips; for **HBM** they stack 8 to 16 DRAM dies on top of each other, wired through the silicon with tiny vertical connections (**TSVs**) (section 10).
9. **Boards, servers, racks.** Contract manufacturers (Foxconn, Quanta, Wistron and others) and server brands (Dell, HPE, Supermicro, Lenovo) build GPUs into servers and complete racks with networking, power and liquid cooling, ready to install (section 14).

**How CPUs and GPUs differ in this chain:** they go through the same factories and steps. The difference is in the design (a few big cores versus thousands of small ones and tensor cores) and the packaging (AI GPUs need HBM and advanced packaging; most CPUs use ordinary memory and simpler packages).

**Who does what: business models**

```mermaid
flowchart LR
  F["Fabless designers<br/>design only<br/>NVIDIA, AMD, Apple, Qualcomm,<br/>Broadcom, Marvell, MediaTek"] -- "send designs" --> FD["Foundries<br/>manufacture for others<br/>TSMC, Samsung Foundry,<br/>Intel Foundry, GlobalFoundries, SMIC"]
  FD -- "finished wafers" --> O["Packaging and test (OSATs)<br/>ASE, Amkor, plus TSMC's own<br/>advanced packaging"]
  I["IDMs: design and make their own<br/>Intel, Samsung (memory),<br/>SK hynix, Micron, Texas Instruments"]
  EQ["Equipment, materials, EDA<br/>ASML, Applied, Lam, TEL, KLA,<br/>Synopsys, Cadence"] -. "supply everyone" .-> FD
  EQ -. "supply everyone" .-> I
```

- **Fabless** companies design chips and pay a foundry to make them. Most AI chips are fabless designs.
- **Foundries** make chips for others. TSMC makes almost all leading AI chips, including NVIDIA's GPUs and most hyperscaler custom chips.
- **IDMs** (integrated device manufacturers) design and make their own chips. Memory makers are IDMs.
- A leading-edge fab costs $20 billion or more, so only a few companies can build them; that concentration is both an efficiency and a risk (geography, export controls, natural disasters).

---

## 4. Running models on your own computer

**In short:** you can run open-weight models (main guide, [section 4, "Popular models"](ai.md#popular-models-snapshot-december-2026)) privately on a Mac, Linux or Windows machine. Two numbers decide what works: **memory capacity** (does the model fit?) and **memory bandwidth** (how fast can it generate?). Machines with large **unified memory** are popular for this because they hold big models cheaply.

**Why run locally:** privacy (nothing leaves the machine), works offline, no per-token bill, and full control for experiments. **Trade-offs:** local models are smaller and slower than the best closed models, and you do the setup and updates yourself.

**Discrete GPU versus unified memory**

```mermaid
flowchart LR
  subgraph PC["Typical PC with a graphics card"]
    direction TB
    CPU1["CPU"] --- RAM["System RAM<br/>e.g. 64 GB, slower"]
    CPU1 <-->|"PCIe link: slow for weights"| GPU1["GPU"]
    GPU1 --- VRAM["GPU memory (VRAM)<br/>e.g. 24-32 GB, very fast"]
  end
  subgraph UM["Unified memory machine"]
    direction TB
    CPU2["CPU"] --- POOL["One shared memory pool<br/>e.g. 128-512 GB"]
    GPU2["GPU"] --- POOL
  end
```

- On a PC, the model must fit in the graphics card's own memory (VRAM) to run fast. A 32 GB card cannot hold a 65 GB model; spilling the rest into system RAM makes it far slower.
- On a unified-memory machine, the CPU and GPU share one large pool, so the GPU can use most of it for the model. Apple Silicon Macs work this way, as do AMD's Ryzen AI Max ("Strix Halo") machines and NVIDIA's DGX Spark.

**Will it fit? (capacity)**

Memory for the weights = parameters x bytes per weight, plus room for the KV cache (main guide, [section 7, "KV cache in depth"](ai.md#kv-cache-in-depth)) and the operating system.

| Precision | Bytes per weight | 8B model | 70B model | 117B model (gpt-oss-120b) |
|---|---|---|---|---|
| 16-bit (original) | 2 | ~16 GB | ~140 GB | ~234 GB |
| 8-bit | 1 | ~8 GB | ~70 GB | ~117 GB |
| ~4-bit (most popular locally) | ~0.5 to 0.6 | ~5 GB | ~40 GB | ~65 GB (as shipped) |

- 4-bit versions are usually good enough for chat and coding; use 8-bit when precision matters. Quantization levels in file names look like `Q4_K_M` or `Q8_0`.
- Leave headroom: a long conversation's KV cache can need several GB more. On a Mac, macOS by default lets the GPU use only about three quarters of memory (adjustable), so a 128 GB Mac gives the model roughly 96 GB.

**How fast will it be? (bandwidth)**

Generating each token means reading the active weights from memory once (main guide, [section 7](ai.md#the-two-stages-of-every-request)), so a rough upper limit is:

```
tokens per second  <=  memory bandwidth  /  bytes of active weights read per token
```

| Example on a 273 GB/s machine | Bytes read per token (4-bit) | Speed ceiling |
|---|---|---|
| Dense 70B | ~40 GB | ~7 tokens/s |
| gpt-oss-120b (MoE, 5.1B active) | ~3 GB | ~90 tokens/s |

This is why **MoE models are the sweet spot for unified memory** (main guide, [section 3, "Mixture of experts"](ai.md#mixture-of-experts-moe-explained)): you need the capacity for all experts, but each token reads only the small active part. Real speeds are lower than these ceilings and depend on the model and software, so benchmarks of your exact setup matter. Reading the prompt (prefill) depends more on raw GPU compute, where NVIDIA hardware is usually stronger.

**Hardware options (late 2026)**

| Machine | Memory | Bandwidth (approx.) | Operating system and software | Good for |
|---|---|---|---|---|
| Apple Mac Studio, M5 Max | Up to 128 GB unified | ~614 GB/s | macOS; MLX, llama.cpp, Ollama, LM Studio | Fast generation on models up to ~100B, quiet desktop |
| Apple Mac Studio, M5 Ultra | Up to 512 GB unified | ~1.2 TB/s | macOS | The largest models that fit in one box (400B-class at 4-bit) |
| MacBook Pro / Mac mini (M-series) | Typically 16 to 128 GB | Lower than Max/Ultra | macOS | Small and mid-size models on the go |
| AMD Ryzen AI Max+ 395 ("Strix Halo") mini PCs and laptops | Up to 128 GB unified | ~256 GB/s | Windows or Linux; llama.cpp (Vulkan/ROCm), Ollama, LM Studio | Lower-cost 128 GB option |
| NVIDIA DGX Spark (GB10) and partner versions | 128 GB unified | ~273 GB/s | Linux (DGX OS); CUDA, vLLM, TensorRT-LLM, Ollama | Same software as cloud NVIDIA GPUs; fine-tuning and prototyping |
| PC with a high-end graphics card (for example RTX 5090) | 32 GB VRAM | Very high | Windows or Linux; CUDA; everything | Very fast on models that fit in 32 GB |
| Any recent computer, CPU only | System RAM | Low | Any | Small models (1B to 8B), slowly |

Figures are approximate and from public specifications and reviews as of late 2026 (for example https://llmhardware.io/guides/dgx-spark-vs-mac-studio-vs-strix-halo). Prices and models change often.

**Software: what to install on each system**

| Tool | macOS | Linux | Windows | What it is |
|---|---|---|---|---|
| **Ollama** | Yes | Yes | Yes | Easiest start: one command to download and run a model; serves a local API |
| **LM Studio** | Yes | Yes | Yes | Desktop app with a model browser, chat window and local API server |
| **llama.cpp** | Yes (Metal) | Yes (CUDA, ROCm, Vulkan, CPU) | Yes | The engine under many tools; runs GGUF files; `llama-server` gives an API |
| **MLX / mlx-lm** | Yes | No | No | Apple's own framework, often the fastest option on Apple Silicon |
| **vLLM / SGLang** | Limited | Yes (best on NVIDIA) | Through WSL2 | Production-style serving engines (main guide, [section 7](ai.md#7-running-models-in-production)) for many users at once |
| **Open WebUI** | Yes | Yes | Yes | Optional ChatGPT-like web interface on top of a local model |

Model files come in a few formats: **GGUF** (one file, used by llama.cpp, Ollama and LM Studio), **MLX** (Apple's format), and **safetensors** (the original weights, used by vLLM). Download from the model maker's official page or well-known uploaders, and check the licence.

**How the pieces connect**

```mermaid
flowchart LR
  APP["Your app, agent<br/>or chat UI"] -->|"OpenAI-style API<br/>on localhost"| RT["Runtime<br/>Ollama, LM Studio,<br/>llama.cpp, MLX or vLLM"]
  RT --> F[("Model file<br/>GGUF, MLX or safetensors")]
  RT --> HW["GPU + memory<br/>unified or VRAM"]
```

Most local runtimes offer the same style of API as the big providers, so code written for a cloud model usually works against your local one by changing the address and model name. This is also how a local model plugs into the agent loop from the main guide, [section 6](ai.md#6-agents).

**Quick start (works on macOS, Linux and Windows)**

```bash
# 1. Install Ollama from https://ollama.com, then:
ollama pull gpt-oss:20b          # ~14 GB download; fits a 16-24 GB machine
ollama run gpt-oss:20b "Explain the KV cache in two sentences."

# 2. Call it from code through the local OpenAI-compatible API
curl http://localhost:11434/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "gpt-oss:20b", "messages": [{"role": "user", "content": "Hello"}]}'
```

- **macOS:** Ollama or LM Studio to start; try MLX (`pip install mlx-lm`, then `mlx_lm.generate --model <model-repo> --prompt "Hello"`) for extra speed.
- **Linux:** Ollama or llama.cpp for one user; vLLM when you want to serve several users or match a cloud setup (DGX Spark ships with it).
- **Windows:** Ollama or LM Studio run natively and use NVIDIA or AMD GPUs; for vLLM, use WSL2 (Linux inside Windows) with an NVIDIA card.

**Practical tips**
- Start small (8B to 20B), confirm everything works, then move up.
- Prefer MoE models on unified-memory machines, dense models on a single fast graphics card.
- Keep the local API bound to `localhost`. Exposing it to your network lets anyone on it use your model and machine.
- Local models still hallucinate and can still be prompt-injected (main guide, [section 9](ai.md#9-safety-and-risks)); the same guardrails apply.

---

# Part B: Running AI infrastructure

## 5. Distributed training and serving at scale

**In short:** the largest models do not fit on one GPU, and training them on one would take centuries. So the work is split across thousands of GPUs that must stay in step, which makes large-scale AI one of the hardest distributed-systems problems in computing.

**Why one GPU is not enough**
- **Memory:** training needs far more than the weights. With the common Adam optimizer and mixed precision, each parameter needs roughly 16 bytes (weights, gradients and optimizer state), so a 1-trillion-parameter model needs about 16 TB just for that state, versus under 300 GB of HBM on one GPU.
- **Compute:** a frontier model is trained on tens of trillions of tokens; one GPU would take centuries, and 100,000 GPUs take weeks to months.

**The ways to split the work (parallelism)**

| Method | What is split | Communication it needs | Where it runs |
|---|---|---|---|
| **Data parallelism** | Each GPU group gets a different slice of the training data, with a full copy of the model | After each step, average the gradients across all copies (**all-reduce**) | Across the whole cluster |
| **Sharded data parallelism** (FSDP, ZeRO) | Like data parallelism, but weights and optimizer state are spread across GPUs instead of copied | Gather the pieces just before they are needed | Across the cluster |
| **Tensor parallelism** | Each layer's big matrices are cut across GPUs | Constant, very fast exchanges inside every layer | Inside a server or rack (NVLink) |
| **Pipeline parallelism** | Groups of layers (stages) go on different GPUs; batches flow through like an assembly line | Pass activations from stage to stage | Across servers |
| **Expert parallelism** | Different MoE experts (main guide [section 3](ai.md#mixture-of-experts-moe-explained)) live on different GPUs | Send each token to wherever its experts are (**all-to-all**) | Across servers |
| **Sequence / context parallelism** | A very long input is split across GPUs | Exchange attention information between the pieces | Inside or across servers |

Large runs combine several at once:

```mermaid
flowchart TB
  subgraph DP["Data parallel: copies of the whole pipeline, each on different data"]
    direction LR
    subgraph C1["Copy 1"]
      direction LR
      S1["Stage 1: layers 1-20<br/>tensor-parallel across 8 GPUs"] --> S2["Stage 2: layers 21-40<br/>8 GPUs"] --> S3["Stage 3: layers 41-60<br/>8 GPUs"]
    end
    subgraph C2["Copy 2 ... Copy N"]
      direction LR
      T1["Stage 1"] --> T2["Stage 2"] --> T3["Stage 3"]
    end
  end
  C1 <-. "average gradients<br/>each step (all-reduce)" .-> C2
```

**Collective communication**
- GPUs exchange data through a small set of group operations called **collectives**: all-reduce (everyone ends with the sum or average), all-gather (everyone ends with everyone's pieces), reduce-scatter, and all-to-all. Libraries such as NVIDIA's **NCCL** (and AMD's RCCL) implement them over NVLink and the network.
- Training is mostly **synchronous**: every step waits for the slowest GPU. One slow GPU, a flaky cable or a congested switch (a **straggler**) slows the whole job, which is why network design (section 12) matters so much.

**Failures are normal at this scale**
- With tens of thousands of GPUs, something breaks every few hours. Meta reported 419 unexpected interruptions during 54 days of training Llama 3 on 16,384 GPUs, most of them traced to hardware such as GPUs and their HBM.
- So jobs **checkpoint**: they save the full training state regularly to storage (section 6) and, after a failure, restart from the last checkpoint on healthy machines. Teams track **goodput**: the share of time the cluster makes real progress, after failures, restarts and waiting.
- **Silent data corruption** is a nasty case: a faulty chip returns wrong math without reporting an error, which is caught only by checks such as comparing results or watching for loss spikes.

**Serving at scale**
- Large models are split across several GPUs for inference too (usually tensor parallelism within a server, plus expert parallelism for MoE models).
- Serving systems add the problems of any large web service: load balancing, autoscaling, queuing, and routing each request to a server that already holds the right **KV cache** (main guide [section 7](ai.md#kv-cache-in-depth)). Some deployments run prefill and decode on separate GPU pools.

**If you know distributed systems, you already know much of this**

| Distributed systems idea | AI infrastructure equivalent |
|---|---|
| Sharding and replication | Sharded data parallelism; model copies for serving |
| Barriers and synchronous replication | Synchronous training steps waiting on all-reduce |
| Tail latency and stragglers | One slow GPU or link slowing the whole job |
| Checkpointing and crash recovery | Training checkpoints and automatic restarts |
| Backpressure and queues | Request queues, batching and admission control in serving |
| Cache locality | Routing requests to where their KV cache already lives |
| Observability across many nodes | GPU fleet telemetry and per-job traces (section 7) |

---

## 6. Storage and data pipelines

**In short:** GPUs are expensive, so they must never wait for data. AI systems need storage that can feed training data fast, absorb huge checkpoint writes, load model weights quickly, and hold the documents and vectors that RAG searches.

```mermaid
flowchart TB
  subgraph TRAINING["Training"]
    direction LR
    RAW[("Raw data<br/>object storage")] --> PREP["Prepare on CPU clusters<br/>filter, deduplicate, tokenize"] --> DS[("Tokenized datasets<br/>sharded files")]
    DS -- "streamed fast" --> TRAIN["Training cluster<br/>(GPUs)"]
    TRAIN <-- "save regularly /<br/>restart after failure" --> CK[("Checkpoints<br/>fast shared storage")]
  end
  subgraph SERVING["Serving"]
    direction LR
    REG[("Model registry<br/>final weights")] -- "load at startup" --> SERVE["Serving GPUs"]
    SERVE <-- "offload / reload" --> KV[("KV cache tiers<br/>CPU memory, SSD")]
    SERVE <-- "retrieval" --> VDB[("Vector database and<br/>document store (RAG)")]
  end
  TRAINING -- "final weights" --> SERVING
```

**For training**
- **Data preparation** happens on ordinary CPU clusters (tools such as Spark or Ray): collect, filter, deduplicate and tokenize, then store the result as many sharded files.
- **Feeding the GPUs:** data loaders stream those shards to thousands of GPUs at once. If storage or the loaders fall behind, expensive GPUs sit idle.
- **Checkpoints:** a large model's full training state can be many terabytes (section 5), written in bursts by every GPU at the same moment. This needs very fast **parallel file systems** (for example Lustre, IBM Storage Scale, WEKA, VAST Data, DDN) or fast object storage, and techniques such as asynchronous checkpointing (write in the background while training continues) and GPUDirect Storage (data moves between storage and GPU without passing through the CPU).

**For serving**
- **Loading weights:** a large model's files can be hundreds of gigabytes; loading them quickly matters when scaling up new servers ("cold start").
- **KV-cache tiers:** caches that do not fit in HBM can be moved to CPU memory or local SSD and brought back when a conversation continues, instead of being recomputed (main guide [section 7](ai.md#kv-cache-in-depth)).
- **RAG storage:** document stores and vector databases (main guide [section 6](ai.md#6-agents)) sit next to the serving system and must answer in milliseconds.
- **Logs and traces:** every model call and tool call produces records for evals and observability; at scale this is a large data pipeline of its own.

---

## 7. Operating and monitoring a GPU fleet

**In short:** a GPU fleet is a large, expensive, failure-prone distributed system. Operators watch the hardware, the network and every job, because an idle or misbehaving GPU wastes money every minute and one bad part can stall thousands of others.

**What to watch**

| Layer | Signals | What they reveal |
|---|---|---|
| GPU health | Temperature, power draw, clock throttling, memory (ECC) errors, NVIDIA driver error codes (XID), NVLink errors | Failing or overheating parts, before they crash a job |
| GPU usage | Utilization (is the GPU busy?), **MFU** (model FLOPs utilization: how much of its peak math is really used), memory used, memory bandwidth | Waste: a GPU can look "100% busy" while doing a fraction of the math it could |
| Network | Link errors and flaps, congestion, collective (NCCL) timeouts and hangs | Stragglers and stuck training steps |
| Training job | Step time, tokens per second, loss curve (spikes), checkpoint duration, goodput | Whether the job is progressing efficiently |
| Serving | Time to first token, tokens per second, queue length, batch size, KV cache usage, error rate, cost per million tokens | User experience and capacity (main guide [section 7](ai.md#what-to-measure)) |
| Facility | Rack power, coolant temperature and flow, power events | Problems that will hit many servers at once |

- **MFU in practice:** large training runs often reach only about 35-45%. Meta reported about 38-43% for Llama 3. Raising it, through better parallelism, faster networks and fewer stalls, is like getting extra GPUs for free.

**The usual tools**
- **NVIDIA DCGM** (Data Center GPU Manager) and `nvidia-smi` read GPU health and usage; the DCGM exporter publishes them to Prometheus, viewed in Grafana dashboards.
- **Schedulers:** Slurm (common for training) and Kubernetes with the NVIDIA GPU Operator (common for serving and mixed use). They need gang scheduling (start all of a job's GPUs together) and topology awareness (place a job's GPUs close together on the network).
- **Application traces:** OpenTelemetry and LLM-specific tools record each model call and tool call (main guide [section 6](ai.md#6-agents), "Evals and observability").

```mermaid
flowchart LR
  G["GPUs, NICs,<br/>switches, PDUs"] --> EX["DCGM exporter,<br/>node and network agents"]
  J["Training jobs and<br/>serving engines"] --> APP["Job metrics and<br/>OpenTelemetry traces"]
  EX --> TS[("Metrics and traces store<br/>(e.g. Prometheus)")]
  APP --> TS
  TS --> DASH["Dashboards"]
  TS --> AL["Alerts and automated actions<br/>drain node, restart from checkpoint"]
```

**Common failure patterns**
- **A failing GPU or HBM stack:** rising memory errors, then a crash. Drain the node and let the job restart from its checkpoint.
- **A straggler:** one GPU, link or switch is slower, so every step slows; find it by comparing per-GPU and per-link timings.
- **A hung collective:** a training job stops making progress without crashing; needs timeouts and automated restarts.
- **Thermal throttling:** hot spots in a rack reduce clock speeds; often a cooling or airflow issue.
- **Driver and firmware mismatches** after updates; roll out changes gradually and keep versions consistent across a job.
- **Silent data corruption:** results are wrong but no error appears; run periodic test workloads that check answers against known results.

---

## 8. Economics: what compute costs and where to run

**In short:** AI compute is sold by the GPU-hour (renting hardware) or by the token (calling a model's API). Which is cheaper depends almost entirely on how steadily you can keep the hardware busy.

**Prices are falling fast, and demand is growing faster**
- Stanford's AI Index 2025 reported that the cost of using a model as capable as the original GPT-3.5 fell more than 280-fold between November 2022 and October 2024. Each new hardware generation, plus better software, quantization and MoE models, keeps pushing cost per token down.
- But total spending still rises, because people use far more tokens (agents, long contexts, reasoning) as each one gets cheaper.

**What renting a GPU costs (snapshot)**
- Published on-demand prices from neoclouds in August 2026 included about $3.85 per GPU-hour for an H100 (Nebius), $4.29 for an H200 (Crusoe) and $6.69 for a B200 (Lambda). Reserved, multi-year contracts are cheaper per hour; big-cloud list prices are often higher. Prices move quickly.

**From GPU-hours to cost per token (illustrative)**

```
A GPU rented at $4 per hour, serving many users at once (batching),
produces about 3,000 output tokens per second in total:

  3,000 tokens/s x 3,600 s = 10.8 million tokens per hour
  $4 / 10.8 million tokens  = about $0.37 per million tokens

At 30% average load (quiet nights, spiky traffic):
  about $1.23 per million tokens, more than three times as much
```

That is the core of AI infrastructure economics: **utilization**. A rented or owned GPU costs the same whether it is busy or idle; an API charges only for tokens used.

**Owning hardware: total cost of ownership (TCO)**
- Purchase price of GPUs, servers and networking, usually written off over about 4-6 years.
- Data center space, power and cooling (section 16), staff, spare parts and software.
- Lost value as newer, much faster generations arrive every year or two.
- Owning beats renting only with large, steady, long-term demand, or when data must stay on your own premises.

**Where should you run your AI?**

```mermaid
flowchart TD
  A{"Is a hosted model API<br/>good enough, and may the data<br/>go to the provider?"} -- "yes" --> API["Use the API<br/>no hardware to manage;<br/>pay per token"]
  A -- "no: need open weights, custom models,<br/>or data must stay in your control" --> B{"Usage steady<br/>and large?"}
  B -- "no, or just experimenting" --> C["Rent GPUs on demand<br/>(cloud or neocloud), or<br/>run locally (section 4)"]
  B -- "yes, for months" --> D{"For years, and you can<br/>run data centers?"}
  D -- "no" --> E["Reserved capacity from<br/>a cloud or neocloud"]
  D -- "yes" --> F["Own the hardware<br/>(on premises or colocation)"]
```

| Option | Good for | Watch out for |
|---|---|---|
| Model APIs | Most applications and agents; best closed models | Per-token cost at very high volume; data terms; rate limits |
| Managed model hosting on a cloud | Open or fine-tuned models with less operations work | Price premium over raw GPUs |
| Rented GPUs (on demand) | Experiments, fine-tuning, bursty work | Highest hourly price; availability |
| Reserved capacity (cloud or neocloud) | Steady serving or training for months | Paying even when idle; commitment length |
| Owned hardware | Very large, steady, long-term use; strict data control | Upfront cost, operations staff, hardware ageing |
| Local machine | Privacy, offline use, learning | Smaller models, slower (section 4) |

---

# Part C: How the AI industry fits together

## 9. The map

**In short:** AI is a stack. Power and land at the bottom, then factories and equipment, then chips and memory, then networks, servers and data centers, then the clouds and models, then software, and finally the devices and machines where AI meets the physical world. A shortage at any layer limits everything above it.

```mermaid
flowchart TB
  subgraph USE["Where AI is used"]
    direction LR
    U1["Apps, agents,<br/>AI software and security (20)"] ~~~ U2["Edge and physical AI:<br/>phones, PCs, robots, cars (18, 19)"] ~~~ U3["Drones, defense<br/>and space (21)"]
  end
  subgraph CLOUD["Who runs the models"]
    direction LR
    M1["Model labs<br/>OpenAI, Anthropic, Google, Meta..."] ~~~ M2["Hyperscalers<br/>AWS, Azure, Google Cloud, Oracle (14)"] ~~~ M3["Neoclouds and HPC<br/>CoreWeave, Nebius... (15)"]
  end
  subgraph DC["Data centers"]
    direction LR
    S1["Servers and racks (14)"] ~~~ S2["Networking and optics (12)"] ~~~ S3["Cooling and<br/>power equipment (16)"]
  end
  subgraph CHIPS["Chips"]
    direction LR
    C1["GPUs and custom ASICs (10)"] ~~~ C2["HBM memory (10)"] ~~~ C3["Foundries and<br/>packaging (11, 13)"]
  end
  subgraph BASE["Foundations"]
    direction LR
    B1["Equipment, materials, EDA (11)"] ~~~ B2["Electricity: grid, gas,<br/>nuclear, renewables (16, 17)"]
  end
  BASE --> CHIPS --> DC --> CLOUD --> USE
```

Numbers in brackets are the sections below. Read them in any order; section 22 ties them together.

---

## 10. Core AI compute and HBM

**What it is:** the chips that do the AI math (GPUs and custom accelerators) and the special memory stacked next to them (HBM).

**Why it matters:** this is where most AI infrastructure money goes. A modern AI server's cost is dominated by its accelerators and their HBM.

**Accelerators**
- **NVIDIA** is the leader, with roughly 70% of the AI chip market by recent estimates. Its yearly platform cadence goes Hopper (2022) → Blackwell (2024-25) → Rubin (volume shipments from mid-2026, with a Vera CPU, NVLink 6 switches and new network chips) → Rubin Ultra and Feynman planned later. NVIDIA sells whole rack-scale systems (for example the 72-GPU NVL72), not just chips.
- **AMD** Instinct GPUs (MI300 and MI350 series, MI400/MI450 next) are the main merchant alternative.
- **Custom ASICs:** every major cloud designs its own chip with a design partner, mostly **Broadcom** or **Marvell** (together about 95% of custom AI chip co-design): Google TPU (the most mature; now also sold to outside customers), Amazon Trainium (Anthropic's "Project Rainier" campus in Indiana ran about 500,000 Trainium2 chips), Microsoft Maia, Meta MTIA, and OpenAI's own chip effort.

**HBM (high-bandwidth memory)**
- DRAM dies stacked 8 to 16 high, connected vertically by through-silicon vias (TSVs), and placed millimeters from the GPU in the same package. It gives far more bandwidth than ordinary memory, at a much higher price per gigabyte.
- Each new GPU generation needs more HBM per chip (Rubin: 288 GB of HBM4 across 8 stacks), so HBM output is a hard cap on how many AI chips can ship.
- Only three suppliers make it at scale. By revenue in the third quarter of 2026, Counterpoint Research put SK hynix at 44%, Samsung at 35% and Micron at 21%; Samsung gained share quickly as its HBM4 shipments to NVIDIA ramped.
- **Side effect:** memory makers shifted capacity to HBM, which tightened supply and raised prices for ordinary DRAM. Microsoft said rising memory and component prices added about $25 billion to its 2026 capital spending.

**Bottlenecks to watch:** HBM supply and yields, advanced packaging capacity (section 11), power per chip (now well over 1 kW for top GPUs), and export controls on selling advanced chips to China.

---

## 11. Equipment, materials, packaging and EDA

**What it is:** the companies that sell the tools, chemicals, design software and packaging services that every chipmaker depends on.

**Equipment (the machines in a fab)**

| Step | Leading suppliers | Note |
|---|---|---|
| Lithography | ASML (sole supplier of EUV) | An EUV scanner costs about $200 million; the newer High-NA EUV about $400 million |
| Deposition and etch | Applied Materials, Lam Research, Tokyo Electron | Hundreds of steps per wafer |
| Inspection and measurement | KLA | Finds defects early, protecting yield |
| Test | Advantest, Teradyne | Every AI chip and HBM stack is tested several times |

- ASML's standard EUV machines were reported in September 2026 to be all but sold out through 2027, with customers committing to High-NA tools. Intel began using High-NA EUV on some layers of its 18A chips in high-volume production in July 2026; TSMC has said it will adopt High-NA from 2030.

**Materials:** silicon wafers (Shin-Etsu, SUMCO, GlobalWafers), photoresists and specialty chemicals (JSR, Tokyo Ohka, Entegris and others), ultra-pure gases (Linde, Air Liquide), and packaging substrates (Ibiden, Unimicron). Many are concentrated in Japan, Taiwan and Korea.

**Advanced packaging:** placing multiple dies together as if they were one chip.
- **2.5D (CoWoS):** GPU dies and HBM stacks sit side by side on a silicon interposer. TSMC's CoWoS capacity was reported at roughly 130,000 wafers per month by the end of 2026, with plans to double it by 2028; the industry shortage was expected to ease from 2027.
- **3D stacking and hybrid bonding:** dies stacked directly on top of each other (TSMC SoIC, Intel Foveros), and used inside HBM.
- **Chiplets:** building one big chip from several smaller dies, which improves yield and lets parts use different process nodes.
- Others: Intel (EMIB, Foveros) and outsourced assembly and test companies (OSATs) such as ASE and Amkor.

**EDA and IP**
- **EDA:** Synopsys, Cadence and Siemens EDA make the software used to design and verify every chip. Chips are now so complex that AI is used inside EDA to speed up layout and verification.
- **IP:** licensed building blocks, most importantly **Arm** CPU designs (used in phones, Apple Silicon, NVIDIA's Grace and Vera CPUs, and most cloud CPUs such as AWS Graviton and Google Axion).

---

## 12. Connectivity and photonics

**What it is:** the links and switches that turn thousands of chips into one computer, and the optics that carry data as light.

**Why it matters:** in large training jobs, GPUs spend a lot of time waiting for each other. Faster, more efficient networks directly raise how much useful work a cluster does.

**Three layers of networking**

```mermaid
flowchart LR
  subgraph UP["Scale-up: inside a rack"]
    direction TB
    U["NVLink, AMD Infinity Fabric,<br/>UALink standard<br/>copper, a few meters"]
  end
  subgraph OUT["Scale-out: across racks"]
    direction TB
    O["InfiniBand or Ethernet<br/>(Spectrum-X, Ultra Ethernet)<br/>optical cables"]
  end
  subgraph ACROSS["Scale-across: between data centers"]
    direction TB
    A["Long-distance optical links<br/>to join sites into one cluster"]
  end
  UP --> OUT --> ACROSS
```

- **Copper versus light:** copper is cheap and efficient but only reaches about two meters at these speeds. Beyond that, signals become light in **optical transceivers** (lasers, modulators, detectors) and travel through fiber.
- **Co-packaged optics (CPO):** moves the optical parts right next to the switch or GPU chip instead of in a pluggable module at the front of the box. SemiAnalysis estimates this can cut the energy needed to send each bit by more than half. CPO switches from NVIDIA and Broadcom are the first products; scale-up CPO for GPUs is expected later this decade.
- **Key players:** switch chips and networking (NVIDIA, Broadcom, Marvell, Cisco, Arista), signal chips and active cables (Marvell, Credo, Astera Labs), lasers and transceivers (Coherent, Lumentum, plus many Asian module makers), fiber (Corning), long-haul optical systems (Ciena), and photonics startups (Ayar Labs, Lightmatter, Celestial AI and others).
- **Standards:** UALink (an open alternative to NVLink for scale-up) and Ultra Ethernet (Ethernet tuned for AI) aim to give buyers alternatives to single-vendor networks.

---

## 13. Foundries and specialty fabs

**What it is:** the factories that manufacture chips for others (section 3), from the most advanced logic to specialized analog, power and photonics chips.

**Leading-edge logic**

| Foundry | Position (late 2026) |
|---|---|
| **TSMC** (Taiwan, with fabs in Arizona and Japan) | Makes nearly all leading AI chips. Reported 2nm capacity of about 90,000 wafers per month by end-2026; 2026 capital spending guided at $60-64 billion |
| **Samsung Foundry** (Korea, Texas) | 2nm gate-all-around production; working to win more outside AI customers |
| **Intel Foundry** (US, Ireland) | Intel 18A in high-volume production for its own chips, the first to use High-NA EUV in production; courting outside customers |
| **Rapidus** (Japan) | New government-backed company aiming to make 2nm chips |
| **SMIC** (China) | China's most advanced foundry, limited by export controls on EUV and other tools |

**Specialty fabs:** most chips in the world are not cutting-edge. GlobalFoundries, UMC, Tower Semiconductor, Vanguard, Texas Instruments, Infineon, STMicroelectronics, onsemi and others make:
- **Power chips** (silicon carbide and gallium nitride): convert and deliver electricity efficiently. Every AI rack needs many of them, and data centers are moving to higher-voltage power distribution to cut losses.
- **Analog and RF chips:** sensors, radios, power management.
- **Silicon photonics:** the optical chips used in transceivers and CPO (section 12).
- **Microcontrollers and automotive chips:** in every car, robot and appliance.

**Why geography matters:** leading-edge manufacturing is concentrated in Taiwan. Governments (US CHIPS Act, Japan, Europe, Korea, China) are subsidizing new fabs closer to home, and export controls restrict which chips and tools can be sold to China.

---

## 14. Hyperscalers, AI models and servers

**What it is:** the largest cloud companies (Amazon Web Services, Microsoft Azure, Google Cloud, plus Oracle and Meta's own infrastructure), the AI model labs that depend on them, and the companies that build their servers.

**Capital spending is the engine of the whole stack**
- Google, Amazon, Microsoft and Meta planned to spend a combined roughly $725 billion on capital expenditure in 2026, up about 77% from 2025's record, mostly on AI data centers, chips and networking (Financial Times figures as reported by Tom's Hardware).
- That spending becomes orders for GPUs and custom chips (section 10), memory, networking (section 12), servers, buildings and power (section 16).

**Model labs and clouds are tightly linked**
- Labs need huge, reliable compute; clouds need AI demand to justify their spending. So they partner: OpenAI with Microsoft, Oracle and others; Anthropic with Amazon (Trainium) and Google (TPUs); Google DeepMind on Google's own TPUs; Meta on its own data centers plus rented capacity.
- Clouds increasingly use their own chips to lower cost and dependence on NVIDIA, while still buying NVIDIA at massive scale.

**Servers and racks**
- **Server brands:** Dell, HPE, Supermicro, Lenovo. **Contract manufacturers (ODMs):** Foxconn, Quanta, Wistron, Wiwynn build most hyperscaler servers to their designs.
- AI racks are dense and hot: a current GPU rack draws well over 100 kW (a traditional server rack draws around 10 kW), which forces **liquid cooling** (cold plates on chips, coolant distribution units). Cooling and power equipment makers such as Vertiv, Schneider Electric and Eaton are now part of the AI supply chain.

---

## 15. Neoclouds and HPC

**What it is:** **neoclouds** are specialized clouds that mainly rent out GPU capacity for AI, often under multi-year contracts. **HPC** (high-performance computing) is the older world of scientific supercomputers, which uses many of the same chips and networks.

**Why they exist:** demand for GPUs grew faster than the big clouds could build. Neoclouds win on speed: they line up power, buildings and GPUs quickly and sign large single-customer contracts.

- **Examples:** CoreWeave and Nebius (public companies), and Lambda, Crusoe, Nscale and Fluidstack (private), among others. Several began as cryptocurrency miners, which gave them power contracts and data center experience.
- **Who rents from them:** AI labs, and even the hyperscalers themselves. For example, CoreWeave signed a $21 billion agreement with Meta for capacity through 2032, and Microsoft accounted for about two-thirds of CoreWeave's 2025 revenue.
- **The business model and its risks:** they borrow heavily to buy GPUs, then rent them out. Returns depend on high utilization and on customers renewing before the hardware ages, and a few large customers make up much of their revenue.
- **HPC:** national labs and research centers run supercomputers for science (climate, physics, drug discovery). AI and HPC are converging: new supercomputers are built with AI GPUs and used for both.

---

## 16. Data center power and buildout

**What it is:** building the facilities (land, buildings, power connections, cooling) that hold AI hardware, and supplying them with electricity.

**Why it matters:** power has become the main limit on AI growth in many places. You can order chips, but a new large grid connection can take years.

- **Scale:** the International Energy Agency (IEA) reported that data center electricity use grew 17% in 2025. In its World Energy Outlook 2026 (November 2026), it projected data center electricity use roughly doubling to about 1,000 terawatt-hours by 2030 in its main scenario.
- **Campuses are now measured in gigawatts.** One gigawatt is roughly the output of a large nuclear reactor, enough for several hundred thousand homes. The largest AI campuses plan for one to several gigawatts each.
- **Grid strain:** in places such as Northern Virginia, Texas, Denmark and Finland, proposed data center capacity already exceeds the current peak load of the whole local grid. US states adopted many more moratoria on data center projects in 2026 than in 2025, over land, water and electricity prices.
- **On-site power:** where the grid cannot connect them in time, developers build their own generation, mostly natural gas turbines; the IEA counted about 180 GW of planned new gas plants linked to US data center developers as of August 2026. Gas turbines, transformers and switchgear now have long waiting lists.
- **Inside the building:** power arrives at high voltage, is stepped down by transformers and switchgear, passes through backup systems (UPS, batteries, generators), and reaches racks. Liquid cooling removes the heat; some sites need large amounts of water, others use closed-loop systems.

```mermaid
flowchart LR
  G["Grid or on-site generation<br/>gas, nuclear, solar + batteries"] --> SUB["Substation and<br/>transformers"]
  SUB --> UPS["Switchgear, UPS,<br/>batteries, backup generators"]
  UPS --> RACK["AI racks<br/>100+ kW each"]
  RACK --> COOL["Liquid cooling loop<br/>to chillers or dry coolers"]
```

---

## 17. Nuclear, grid and generation

**What it is:** the power plants and transmission lines that feed data centers, and the utilities that run them.

**Why AI companies care about nuclear:** AI data centers want **firm** power (available 24 hours a day), lots of it in one place, at stable prices, ideally without carbon emissions. Nuclear plants provide exactly that, which made tech companies major buyers.

**Three ways tech companies are buying nuclear power**
1. **Contracts with existing plants and restarts.** Microsoft agreed with Constellation Energy to restart a reactor at Three Mile Island (about 835 MW). Amazon signed deals tied to Talen Energy's Susquehanna plant. In January 2026, Meta announced agreements with three nuclear companies for up to 6.6 GW by 2035, including support to extend existing plants.
2. **Uprates:** squeezing more output from existing reactors through upgrades.
3. **New reactors, mostly small modular reactors (SMRs):** smaller, factory-built designs from companies such as X-energy (backed by Amazon), Kairos Power (Google), TerraPower and Oklo (Meta). The IEA reported that conditional power agreements between data center operators and SMR projects grew from 25 GW at the end of 2024 to 45 GW in 2026. Few if any SMRs operate commercially in the US yet, so most of this power arrives in the 2030s.

**The grid itself:** transmission lines, substations and transformers are slow to build and often the real bottleneck. Grid operators (for example PJM in the eastern US) are changing rules to handle data center demand, and there is an active debate about who pays for new grid capacity so that household electricity bills do not rise.

**Other sources:** natural gas (fastest to add), solar and wind with batteries (cheap energy but variable), geothermal, and longer term, fusion research (several tech-backed fusion companies, none commercial yet).

---

## 18. Edge AI and physical AI silicon

**What it is:** chips that run AI outside data centers: in phones, laptops, cars, robots, cameras and industrial machines. **Physical AI** means AI that senses and acts in the physical world.

**Why it matters:** some AI must run on the device: when there is no reliable connection, when milliseconds count (a car braking, a robot arm moving), for privacy, or to avoid cloud costs.

| Device class | Examples of chips | Typical AI |
|---|---|---|
| Phones and laptops | Apple A- and M-series (Neural Engine, unified memory), Qualcomm Snapdragon (Hexagon NPU), Intel and AMD laptop chips with NPUs, MediaTek | Small on-device language and image models, photo and voice features |
| Robots and machines | NVIDIA Jetson (Thor and Orin), Qualcomm robotics chips | Vision, planning, and vision-language-action models |
| Cars | NVIDIA DRIVE, Tesla's own chips, Mobileye, Qualcomm Snapdragon Ride, Horizon Robotics (China) | Perception, driver assistance, self-driving |
| Cameras, sensors, microcontrollers | Ambarella, NXP, STMicroelectronics, Arm-based microcontrollers | Small vision and audio models at very low power |

- **Example:** NVIDIA's Jetson AGX Thor, a robot "brain" module, delivers up to 2,070 FP4 teraflops with 128 GB of memory in a 130 W power budget; in July 2026 NVIDIA added smaller, cheaper Thor modules (T3000 and T2000) for mass-market robots and edge devices.
- **The constraint is power:** a data center GPU uses over 1,000 W; a robot or car computer must fit in tens to a couple of hundred watts, and a phone in a few watts. That is why edge AI depends on small models, quantization and efficient chips (main guide [section 4](ai.md#4-how-a-model-is-trained)).

---

## 19. Robotics and autonomous driving

**What it is:** machines that perceive, decide and move by themselves: self-driving cars, warehouse and factory robots, and humanoid robots.

**How the AI works:** cameras and other sensors feed models that build a picture of the world, predict what will happen, and choose actions. The newest approach uses **vision-language-action (VLA)** models: like LLMs, but their outputs are movements. They are trained on huge amounts of video, simulation and recorded robot data, using data center GPUs, then run on edge chips (section 18).

```mermaid
flowchart LR
  SIM["Simulation and synthetic data<br/>(digital twins)"] --> TRAIN["Train in the data center<br/>on GPUs"]
  REAL["Real-world driving<br/>and robot data"] --> TRAIN
  TRAIN --> EDGE["Deploy to the robot or car<br/>edge AI chip"]
  EDGE -- "new data and edge cases" --> REAL
```

**Autonomous driving (late 2026)**
- **Waymo** (Alphabet) runs driverless robotaxis in multiple US cities and announced expansion to Denver, San Diego and Tampa, which would bring it to 14 cities.
- **Zoox** (Amazon) began paid rides in Las Vegas in 2026 and is expanding to Houston and San Diego.
- **Tesla** runs a robotaxi service in Austin and is developing its Cybercab vehicle. Uber and Lyft partner with several autonomy companies; Chinese companies (Baidu Apollo Go, Pony.ai, WeRide) operate large fleets in China.
- Safety and regulation still pace growth: thousands of robotaxis were recalled in 2026 for software issues.

**Robots**
- **Industrial robots** are the established market: China installed about 295,000 new industrial robots in 2024, far more than any other country (Stanford AI Index 2026).
- **Humanoid and general-purpose robots** (Figure, Agility Robotics, Boston Dynamics, 1X, Tesla Optimus, Unitree and others) are moving from labs into pilot deployments in warehouses and factories. The open questions are reliability, cost, safety around people, and gathering enough training data.

---

## 20. AI software and security

**What it is:** the software that turns hardware into useful AI, and the security that protects AI systems and uses AI to defend others.

**The software layers**

| Layer | What it does | Examples |
|---|---|---|
| Low-level platforms | Make chips programmable | NVIDIA CUDA, AMD ROCm, Google JAX/XLA, AWS Neuron |
| Frameworks | Build and train models | PyTorch, JAX |
| Serving engines | Run models efficiently for many users | vLLM, SGLang, TensorRT-LLM (main guide section 7) |
| Models and APIs | The models themselves | OpenAI, Anthropic, Google, plus open-weight models (main guide section 4) |
| Data and AI platforms | Store data, run pipelines, manage models | Databricks, Snowflake, cloud AI platforms |
| Applications and agents | Do work for people and businesses | Coding agents, assistants, enterprise software with AI built in |

**Security has two sides**
- **Securing AI:** protecting models and agents from prompt injection, data leaks, poisoned training data, stolen weights, and malicious tools or MCP servers (main guide [section 9](ai.md#9-safety-and-risks)). New tools scan prompts and outputs, manage agent permissions, and audit what agents did.
- **AI for security:** AI triages alerts, investigates incidents and finds vulnerabilities, used by security companies such as CrowdStrike, Palo Alto Networks, Microsoft, Google and many others.
- **The dual-use problem:** the most capable 2026 models can find and exploit serious software vulnerabilities on their own. Labs now release their strongest cyber capabilities first, or only, to vetted defenders (for example Anthropic's Project Glasswing and OpenAI's Daybreak program), so defenders can patch before attackers catch up.

---

## 21. Drones, defense and space

**Why it is relevant to AI:** defense is one of the fastest-growing users of AI and autonomy, and it shares hardware (edge AI chips, sensors) and software (autonomy, computer vision, LLMs for analysis) with the civilian industries above.

- **Autonomous drones and aircraft:** AI pilots let drones navigate and coordinate without GPS or a constant human link, which matters where signals are jammed. The US Air Force's Collaborative Combat Aircraft (CCA) program is building uncrewed "loyal wingman" aircraft, with companies such as Anduril, General Atomics and Shield AI involved.
- **Defense technology companies:** Anduril (autonomous systems run by its Lattice software; in March 2026 the US Army announced a 10-year contract with it worth up to $20 billion), Shield AI (Hivemind AI pilot software), Palantir (data and AI platforms for defense and government), Helsing in Europe, and many drone makers. Traditional contractors (Lockheed Martin, Northrop Grumman, RTX, General Dynamics) are adding autonomy too.
- **Counter-drone systems:** AI detects and classifies incoming drones and chooses a response, a major need after the widespread use of drones in recent conflicts.
- **LLMs in defense:** analyzing intelligence, logistics, planning and cyber defense. Major AI labs now have government contracts, with debates over usage restrictions and human control.
- **Space:** satellite constellations (SpaceX Starlink, Amazon Leo (formerly Project Kuiper)) provide connectivity for remote AI devices; AI analyzes Earth-observation imagery; more processing happens on the satellites themselves; and there are early proposals to put data centers in orbit to use solar power.
- **The policy questions:** how much autonomy weapons may have, keeping humans accountable for lethal decisions, and export controls on AI chips and models.

---

## 22. How it all works together

**Follow the money and the bottlenecks**

```mermaid
flowchart TB
  D["Demand: people and businesses use AI<br/>(apps, agents, enterprise)"] --> L["Model labs and clouds<br/>need more compute"]
  L --> CAP["Capital spending<br/>(about $725B by the four largest in 2026)"]
  CAP --> CH["Orders for GPUs and custom chips"]
  CAP --> DCB["Data center construction"]
  CH --> HBM["HBM memory<br/>(3 suppliers)"]
  CH --> PKG["Advanced packaging<br/>(CoWoS)"]
  CH --> FAB["Leading-edge foundry<br/>(mostly TSMC)"]
  FAB --> EQ["Equipment and materials<br/>(ASML EUV, etch, deposition)"]
  DCB --> NET["Networking and optics"]
  DCB --> PWR["Power: grid connections,<br/>gas turbines, nuclear deals"]
  PWR -. "slowest to expand:<br/>years, not months" .-> L
```

- **Demand flows down:** usage of AI products makes labs and clouds spend; that spending becomes orders for chips, memory, packaging, network gear and buildings; those orders flow to foundries and equipment makers.
- **Constraints flow up:** whichever layer cannot grow fast enough limits everything above it. In 2023-24 it was GPUs and CoWoS packaging; in 2025-26 increasingly HBM, power and grid connections. Power is the slowest to fix.
- **Everyone depends on a few chokepoints:** ASML for EUV, TSMC for leading-edge manufacturing and packaging, three companies for HBM, and local grids for power. That concentration explains government subsidies and export controls.
- **The flywheel and its risk:** better models create more demand, which funds more infrastructure, which trains better models. If AI revenue does not keep up with spending, the stack is exposed: neoclouds with heavy debt, data centers built ahead of demand, and suppliers that expanded capacity.

**China, export controls and sovereign AI**

- **Export controls:** since 2022 the US, joined by the Netherlands and Japan, has restricted sales of advanced AI chips and of the tools to make them to China. EUV scanners have never been sold there, and advanced chips have been allowed or blocked as rules changed: chips designed to fit the limits (such as NVIDIA's H20) were later blocked in April 2025. In December 2025 the US announced it would allow sales of NVIDIA's H200, with 25% of the revenue going to the US government, and formally approved limited sales in January 2026; shipments have been slow, and NVIDIA's newer Blackwell and Rubin chips remain barred.
- **China's response:** a push to build the whole stack at home. Huawei's Ascend chips (the 910C and the newer 950 series) are the main alternative; Huawei offsets weaker individual chips by connecting many of them (its CloudMatrix 384 system joins 384 Ascend chips). Analysts estimate Huawei is several years behind NVIDIA per chip, and China's leading foundry SMIC is limited to about 7nm-class technology without EUV. Beijing has pushed companies and agencies to buy domestic chips; DeepSeek adapted its V4 model for Ascend, and Huawei expects AI chip revenue of about $12 billion in 2026. China is also building domestic memory (CXMT) and equipment makers.
- **Sovereign AI:** many governments now treat AI compute like energy or telecoms, as national infrastructure, and are funding their own data centers and models:
  - **European Union:** "AI factories" and up to seven **AI gigafactories** (very large sites with on the order of 100,000 advanced chips each), tendered in July 2026 with about €10 billion of public support expected to draw at least €20 billion of private investment.
  - **United Arab Emirates and Saudi Arabia:** Stargate UAE, a 1-gigawatt AI cluster with OpenAI, the open Falcon models, and Saudi Arabia's Humain.
  - **India:** the IndiaAI Mission subsidizes shared GPU capacity and backs Indian-language models (for example Sarvam AI's sovereign model effort).
  - **Others:** Japan, South Korea, Canada and others fund national compute. The Center for a New American Security counts more than 130 national sovereign AI initiatives, with the UAE and Japan accounting for nearly two-thirds of disclosed investment.
- **Why it matters for builders:** where a model runs, and who controls the chips and data centers, now affects which models and services are available in a country, data-residency rules, and prices.

**A quick self-check**
- Why can't more AI GPUs simply be made next quarter? (HBM, CoWoS packaging and leading-edge wafers are all limited, and new capacity takes one to three years.)
- Why do AI companies sign nuclear deals for power arriving in the 2030s? (Firm, carbon-free power at large scale is scarce, and grid connections take years.)
- Why does a 1 kW GPU need liquid cooling? (Air cannot remove that much heat from a rack drawing 100+ kW.)
- Why do clouds design their own chips if they keep buying NVIDIA? (Lower cost for their own workloads, and bargaining power, while NVIDIA serves everything else.)

---

# Part D: AI across industries

## 23. AI across industries

**In short:** AI has moved from experiments to everyday business use in almost every industry. The gains are biggest where work is digital, structured and easy to check (code, documents, support tickets, forecasts), and the newest step is agents that do multi-step work rather than only answer questions.

### The big picture in numbers

From Stanford's AI Index 2026 (https://hai.stanford.edu/ai-index/2026-ai-index-report), which covers data through 2025:
- **Adoption:** the share of organizations using AI rose from 55% in 2023 to 88% in 2025. Generative AI reached 53% adoption within three years, faster than the personal computer or the internet.
- **Agents are approaching human level on computer tasks:** on OSWorld, a benchmark of real computer tasks, the best AI score rose from about 5% in 2024 to 66.3% in 2025, against a human baseline of 72.35%.
- **Investment:** global corporate AI investment reached about $582 billion in 2025.
- **Jobs:** headcounts fell for workers aged 22 to 25 in software development and customer support, while most older groups grew. Asked about the next year, 32% of organizations expected AI to reduce their workforce, 13% expected an increase, and 43% expected little or no change.
- **Physical world:** China installed about 295,000 new industrial robots in 2024, more than the next four countries combined (more on robots in section 19).
- **Risks are rising too:** reported AI incidents reached a record 362 in 2025.

### How progress spreads: three waves

```mermaid
flowchart LR
  W1["Wave 1: Predictive ML<br/>2010s onward<br/>fraud scores, recommendations,<br/>demand forecasts"] --> W2["Wave 2: Generative assistants<br/>2022 onward<br/>drafting, summarizing,<br/>answering, coding help"]
  W2 --> W3["Wave 3: Agents<br/>2025 onward<br/>multi-step work with tools:<br/>fix the bug, process the claim"]
```

Most industries now run all three side by side: classical models for numbers (main guide, [section 1](ai.md#1-big-picture)), LLM assistants for language, and agents for whole workflows. Advances come from a cycle: better models make new tasks possible, companies connect them to their own data and tools (RAG, MCP, agents: main guide, [section 6](ai.md#6-agents)), measured gains justify more investment, and that funds the next generation of models.

### Industry by industry

| Industry | What AI does today | Where it is heading |
|---|---|---|
| **Software engineering** | Coding agents write, test, review and fix code across whole repositories (main guide, [section 8](ai.md#8-agentic-software-development)) | Teams of agents handling routine changes end to end, with engineers specifying and reviewing |
| **Customer service** | Chat and voice assistants resolve common requests, draft replies, summarize calls | Agents that complete actions (refunds, bookings, changes) with a human for exceptions |
| **Healthcare** | Drafting clinical notes from doctor-patient conversations ("ambient scribes"), triaging medical images, answering patient messages, coding and billing | Earlier diagnosis from images and records; models tuned for clinical use under health-data rules |
| **Life sciences and drug discovery** | Protein structure prediction (AlphaFold; its creators shared the 2024 Nobel Prize in Chemistry), designing candidate molecules, predicting how DNA changes affect cells (Google's AlphaGenome 2, November 2026) | Faster, cheaper early-stage research; AI-designed drug candidates moving through clinical trials |
| **Finance and insurance** | Fraud detection (classic ML), reading and checking documents, research summaries, compliance monitoring, claims processing | Agents that prepare analyses and filings end to end; strict audit and explainability requirements |
| **Legal** | Contract review, legal research, drafting, discovery over huge document sets | Faster, cheaper routine work; careful checking, since invented citations have led to court sanctions |
| **Education** | Personal tutors, practice questions, feedback on writing, help for teachers with lesson plans and grading | Tutoring that adapts to each student; schools rethinking homework and assessment |
| **Manufacturing and robotics** | Visual quality inspection, predictive maintenance, production planning, industrial robots | Robots driven by models that combine vision, language and action, learning new tasks from demonstration |
| **Retail and e-commerce** | Search and recommendations, product descriptions, demand forecasting, support | Shopping agents that compare, buy and return on the customer's behalf |
| **Media, marketing and creative work** | Image, video, music and voice generation; translation and dubbing; ad variations | Faster production; open questions about copyright, consent and labelling AI content |
| **Science, weather and climate** | AI weather forecasting models (for example Google's WeatherNext), materials discovery, helping with math and code in research | AI as a research assistant that proposes and runs experiments |
| **Cybersecurity** | Finding vulnerabilities, triaging alerts, analyzing malware | Frontier models can now find and exploit serious flaws, so labs restrict their most capable cyber models to vetted defenders (for example Anthropic's Project Glasswing and OpenAI's Daybreak program) |
| **Transportation and logistics** | Route optimization, warehouse robots, driverless robotaxis operating in several cities | Wider driverless services and autonomous trucking, gated by safety approvals |
| **Energy and utilities** | Forecasting demand and renewable output, grid balancing, inspecting equipment with drones | Also a growing customer: AI data centers are driving new power demand |
| **Government and public sector** | Processing forms and documents, citizen help lines, translation, analysis | Faster services, under rules on transparency and fairness |

### What separates real gains from hype

- **Measurable, checkable work wins first.** Code can be tested and support tickets have outcomes. Tasks without a clear check (strategy, sensitive judgments) improve more slowly and need more human review.
- **Integration matters more than the model.** Most value comes from connecting models to a company's own data, tools and workflows (RAG, MCP, agents: main guide, [section 6](ai.md#6-agents)) and measuring results (evals: main guide, [section 6](ai.md#6-agents)).
- **Errors are still the main cost.** Hallucinations, prompt injection and over-confident agents (main guide, [section 9](ai.md#9-safety-and-risks)) mean high-stakes uses keep humans in the loop.
- **Entry-level work is changing fastest.** Routine first-job tasks are the easiest to automate, which raises questions about how people gain experience.
- **Constraints:** energy and computing supply, regulation (privacy, health, finance, the EU AI Act), copyright disputes, and public trust.

---

# Reference

## 24. Hardware glossary

- **2.5D / 3D packaging**: placing dies side by side on a shared base (2.5D) or stacking them on top of each other (3D) so they act like one chip.
- **All-reduce / collective**: a group operation in which every GPU ends up with the combined (for example averaged) result of all GPUs' data.
- **ASIC**: a chip designed for one specific job, such as a cloud company's own AI accelerator (TPU, Trainium).
- **Checkpoint**: a saved copy of a training job's full state, used to restart after a failure.
- **Chiplet**: one of several smaller dies combined in one package to make a larger chip.
- **CoWoS**: TSMC's advanced packaging that puts GPU dies and HBM on a silicon interposer; a key AI bottleneck.
- **CPO (co-packaged optics)**: optical parts placed right next to a switch or processor chip to save power.
- **CUDA**: NVIDIA's programming platform for its GPUs; most AI software is built on it first.
- **CXL**: Compute Express Link, a standard for attaching extra memory and devices to servers.
- **Data / tensor / pipeline / expert parallelism**: splitting training or serving across GPUs by data, within each layer, by groups of layers, or by MoE experts.
- **DCGM**: NVIDIA's Data Center GPU Manager, a tool for monitoring GPU health and usage.
- **Die**: one chip cut from a wafer, before packaging.
- **DPU / SuperNIC**: chips that handle networking, storage and security for a server so its CPU and GPUs do not have to.
- **EDA**: electronic design automation, the software used to design and verify chips.
- **EUV / High-NA EUV**: extreme-ultraviolet lithography used for the smallest chip features; High-NA is the newer, higher-resolution version. Made only by ASML.
- **Export controls**: government rules restricting which chips and chipmaking tools may be sold to which countries.
- **Fabless / foundry / IDM / OSAT**: designs chips only / manufactures chips for others / designs and makes its own / outsourced assembly, packaging and test.
- **Firm power**: electricity available around the clock, regardless of weather.
- **FLOPS (FP16, FP8, FP4)**: floating-point operations per second at a given number precision; lower precision runs faster.
- **GAA (gate-all-around)**: the transistor design used at the newest nodes, with the gate surrounding the channel.
- **Gigawatt (GW)**: one billion watts; roughly a large nuclear reactor's output. Large AI campuses are planned at one to several GW.
- **Goodput**: the share of a cluster's time spent making real progress, after failures, restarts and waiting.
- **HBM**: high-bandwidth memory, DRAM dies stacked and placed beside the GPU in the same package.
- **HPC**: high-performance computing, scientific supercomputers.
- **Hyperscaler**: one of the largest cloud and internet companies (Amazon, Microsoft, Google, Meta, Oracle).
- **Interposer**: a silicon base that connects dies placed side by side in 2.5D packaging.
- **Liquid cooling**: removing heat with coolant piped to cold plates on the chips; needed for racks over about 50 to 100 kW.
- **Lithography**: printing a chip layer's pattern onto a wafer with light.
- **Memory wall**: the gap between how fast chips can compute and how fast they can read memory.
- **MFU (model FLOPs utilization)**: the share of a GPU's peak arithmetic a job actually achieves.
- **NCCL**: NVIDIA's library for collective communication between GPUs.
- **Neocloud**: a cloud company specialized in renting GPU capacity for AI.
- **Node (3nm, 2nm, 18A)**: a manufacturing generation; the name is a label, not a measured size.
- **NPU**: neural processing unit, a small AI accelerator in phones and laptops.
- **NVLink / UALink**: fast chip-to-chip links inside a server or rack (NVIDIA's own / an open standard).
- **Parallel file system**: storage that many servers can read and write at once at very high speed (for example Lustre, WEKA, VAST).
- **Physical AI**: AI that senses and acts in the physical world (robots, vehicles, drones).
- **Scale-up / scale-out / scale-across**: linking GPUs inside a rack / across racks / across data centers.
- **SMR**: small modular reactor, a smaller, factory-built nuclear reactor design.
- **Sovereign AI**: a country building or controlling its own AI compute, data and models.
- **SRAM**: very fast, small memory built into a chip.
- **Straggler**: one slow GPU, link or server that holds back a synchronized job.
- **TCO (total cost of ownership)**: the full cost of owning hardware over its life, including power, space, staff and depreciation.
- **TSV**: through-silicon via, a vertical wire through a die, used to stack HBM.
- **Utilization**: how much of the time hardware is doing useful work; the main driver of AI infrastructure cost.
- **VLA (vision-language-action) model**: a model that takes in images and instructions and outputs robot or vehicle actions.
- **Wafer**: a thin, round slice of ultra-pure silicon (usually 300 mm) on which chips are built.

---

## 25. Sources

Figures in this file come from these sources (checked December 2026). Later figures may differ.

- NVIDIA Rubin shipping specifications: ServeTheHome, https://servethehome.com/nvidia-updates-rubin-gpu-specs-as-first-production-hardware-arrives
- HBM market share, Q3 2026: Counterpoint Research via Korea Times, https://koreatimes.co.kr/business/tech-science/20261213/gap-between-sk-samsung-in-hbm-market-share-narrows-to-single-digits
- TSMC 2nm and CoWoS capacity, 2026 capex: TrendForce, https://www.trendforce.com/news/2026-09-14/news-tsmc-reportedly-targets-22-2nm-16-3nm-capacity-boost-by-mid-2027-cowos-to-double-by-2028/
- ASML EUV and High-NA demand: Reuters via The Star, https://www.thestar.com.my/tech/tech-news/2026/09/14/analysis-asml-extends-chipmaking-dominance-as-customers-embrace-high-na ; Intel 18A on High-NA: ASML, https://www.asml.com/en/news/press-releases/2026/high-na-euv-reaches-new-readiness-milestone
- Co-packaged optics: SemiAnalysis, https://newsletter.semianalysis.com/p/co-packaged-optics-cpo-book-scaling
- Custom AI chips and NVIDIA share: Tom's Hardware, https://www.tomshardware.com/tech-industry/semiconductors/custom-ai-asics-examined-from-broadcom-to-mtia
- Hyperscaler capex 2026 and memory costs: Tom's Hardware (citing the Financial Times), https://www.tomshardware.com/tech-industry/big-tech/microsoft-attributed-25-billion-of-its-record-ai-budget-to-memory-chip-costs
- Neoclouds: Yahoo Finance on CoreWeave and Meta, https://finance.yahoo.com/sectors/technology/articles/coreweave-becomes-ais-landlord-meta-043617835.html
- Data center power: IEA, https://iea.org/news/data-centre-electricity-use-surged-in-2025-even-with-tightening-bottlenecks-driving-a-scramble-for-solutions ; World Energy Outlook 2026 coverage, S&P Global, https://www.spglobal.com/energy/en/news-research/latest-news/electric-power/111926-ai-boom-set-to-double-data-center-power-demand-by-2030-iea
- Nuclear deals: Carnegie Endowment, https://carnegieendowment.org/research/2026/06/beyond-the-hype-assessing-hyperscaler-nuclear-commitments-against-us-energy-realities ; Meta nuclear agreements (AFP), https://www.spacedaily.com/afp/260109162528.5yysoy8r.html
- Edge and physical AI: NVIDIA, https://developer.nvidia.com/blog/introducing-nvidia-jetson-thor-the-ultimate-platform-for-physical-ai.md and https://blogs.nvidia.com/blog/2026/07/15/jetson-thor-robotics-edge-ai-agent/
- Robotaxis: Fox News stations report, September 2026, https://www.fox5atlanta.com/news/driverless-robotaxis-expand-more-us-cities
- Defense: American Machinist on the Anduril Army contract, https://www.americanmachinist.com/news/news/55364072/us-army-books-ai-tech-worth-20b-anduril-industries
- Industry adoption, jobs and robots: Stanford AI Index 2026, https://hai.stanford.edu/ai-index/2026-ai-index-report
- Local AI hardware: https://llmhardware.io/guides/dgx-spark-vs-mac-studio-vs-strix-halo
- Training failures and MFU: Meta, "The Llama 3 Herd of Models", https://arxiv.org/abs/2407.21783
- Falling cost per token: Stanford AI Index 2025, https://hai.stanford.edu/ai-index/2025-ai-index-report
- GPU rental prices: MarkTechPost neocloud comparison, August 2026, https://www.marktechpost.com/2026/08/23/best-gpu-neoclouds-2026/
- Rubin platform chips: GCN, https://gcn.com/nvidia-vera-rubin-chips-begin-shipping/20421/
- China and export controls: Council on Foreign Relations, https://www.cfr.org/article/chinas-ai-chip-deficit-why-huawei-cant-catch-nvidia-and-us-export-controls-should-remain ; Tom's Hardware on Huawei AI chip revenue, https://www.tomshardware.com/tech-industry/huawei-expects-12-billion-in-ai-chip-revenue-this-year-as-nvidias-china-market-share-hits-zero ; Axios on the H200 decision, https://www.axios.com/2025/12/10/trump-nvidia-china-ai-h200-alibaba
- Sovereign AI: CNAS, https://interactives.cnas.org/?p=2715 ; EU AI Gigafactories tender, https://hackernoon.com/europe-turns-ai-sovereignty-into-a-euro30-billion-compute-tender ; Stargate UAE, https://www.weforum.org/stories/2025/06/stargate-uae-ai-national-infrastructure
