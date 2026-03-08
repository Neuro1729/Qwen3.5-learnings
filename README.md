---

# **Parallelizing Gated Delta Net: Formal Derivation and Scan Procedure**

The Gated Delta Net recurrence can be represented as an **affine transformation** of the previous hidden state. This linear-ish structure is the "secret sauce" that allows us to bypass sequential bottlenecks using an **associative scan**, reducing computation time from $O(N)$ to $O(\log N)$.

---

## **1. Architecture Context: Qwen3.5**

Qwen3.5 utilizes a hybrid Transformer block to balance long-context efficiency with high-precision modeling:

* **3 Linear Attention Layers:** Specifically **Gated DeltaNet** types. These replace traditional $O(N^2)$ attention with $O(N)$ recurrent-style layers that are parallelizable.
* **1 Quadratic Attention Layer:** Standard Softmax attention to maintain exact token-to-token interactions.

---

## **2. Mathematical Derivation**

### **The Gated Delta Net Equations**

For each step $t$, given input $x_t$, we compute the gate, key, and value:

* **Gate:** $\alpha_t = \sigma(W_\alpha x_t + b_\alpha)$
* **Key:** $k_t = W_k x_t + b_k$
* **Value:** $v_t = W_v x_t + b_v$

The hidden state update $h_t$ is defined by the delta rule with gating:


$$h_t = (1 - \alpha_t) h_{t-1} + \alpha_t (v_t - (h_{t-1} \cdot k_t) v_t)$$

### **The Affine Form**

By rearranging the terms, we can express the update as a linear recurrence:


$$h_t = A_t h_{t-1} + b_t$$

**Where:**

* $A_t = (1 - \alpha_t)I - \alpha_t v_t k_t^\top$ (The "Eraser" matrix)
* $b_t = \alpha_t v_t$ (The "Writer" vector)

### **Associative Composition**

Composition of two transformations $f$ and $g$ yields:


$$g \circ f (h) = A_g (A_f h + b_f) + b_g = (A_g A_f) h + (A_g b_f + b_g)$$


Because this operation is **associative**, we can use a parallel scan.

---

## **3. Parallel Scan for $n = 8$ Tokens**

The scan proceeds in two phases: **Up-Sweep** (Reduction) and **Down-Sweep** (Propagation). Each step $t$ is represented by the pair $(A_t, b_t)$.

### **Phase A: Up-Sweep (Reduction)**

The GPU builds a tree of combined transformations in $\log_2(8) = 3$ parallel steps.

* **Level 0 (Leaves):** Individual pairs $(A_1, b_1) \dots (A_8, b_8)$
* **Level 1 (Pairwise Fusion):**
* $(A_{12}, b_{12}) = (A_2 A_1, A_2 b_1 + b_2)$
* $(A_{34}, b_{34}) = (A_4 A_3, A_4 b_3 + b_4)$
* $(A_{56}, b_{56}) = (A_6 A_5, A_6 b_5 + b_6)$
* $(A_{78}, b_{78}) = (A_8 A_7, A_8 b_7 + b_8)$


* **Level 2 (Block Fusion):**
* $(A_{14}, b_{14}) = (A_{34} A_{12}, A_{34} b_{12} + b_{34})$
* $(A_{58}, b_{58}) = (A_{78} A_{56}, A_{78} b_{56} + b_{78})$


* **Level 3 (Root):**
* $(A_{18}, b_{18}) = (A_{58} A_{14}, A_{58} b_{14} + b_{58})$



---

### **Phase B: Down-Sweep (Propagation)**

We distribute the prefixes downward to compute every intermediate state $h_t$ simultaneously.

1. **Level 3 (Root):** Start with Identity $(I, 0)$.
2. **Level 2:**
* Left $[1,4]$ gets prefix $(I, 0)$.
* Right $[5,8]$ gets prefix $(A_{14}, b_{14})$.


3. **Level 1:**
* Node $[5,6]$ inherits $(A_{14}, b_{14})$.
* Node $[7,8]$ receives the composition $(A_{56}, b_{56}) \circ (A_{14}, b_{14})$.


4. **Level 0 (Final States):**
* $h_1 = b_1$
* $h_4 = A_4 A_3 A_2 b_1 + A_4 A_3 b_2 + A_4 b_3 + b_4$
* $h_8 = A_8 A_7 A_{56} b_{14} + A_8 A_7 b_{56} + A_8 b_7 + b_8$



---

## **4. Evolution of Sequence Models**

| Model | Equation | Parallelism | Key Characteristic |
| --- | --- | --- | --- |
| **Traditional SSM** | $x_t = Ax_{t-1} + Bu_t$ | **Yes** | Linear convolution; good for time-series. |
| **Simple RNN** | $x_t = \sigma(Ax_{t-1} + Bu_t)$ | **No** | Non-linearity breaks associativity. |
| **Mamba** | $x_t = A(u_t)x_{t-1} + B(u_t)u_t$ | **Yes** | Input-dependent (Selection mechanism). |
| **DeltaNet** | $h_t = h_{t-1} + \Delta h_t$ | **Yes** | Updates via change rather than total state. |
| **Gated DeltaNet** | $h_t = (1-\alpha)h_{t-1} + \alpha(\Delta h_t)$ | **Yes** | Adds gating for memory stability; used in Qwen3.5. |

---

This is a perfectly timed addition to your documentation. It bridges the gap between the "clean" mathematical theory of the $n=8$ tree and the "messy" reality of GPU memory constraints that Aaryan Pathak (Neuro1729) would encounter in a real B.Tech project or at MyhtyaVerse.

I've formatted this specifically for Google Docs with clean headers, bold terms for scannability, and LaTeX for the math.

---

## **5. Chunked Parallel Scan: Scaling to Long Sequences**

While a binary tree scan for 8 tokens is mathematically elegant, scaling it to real-world sequences (e.g., 4,096 or 1M tokens) presents a hardware challenge. A 4,096-token sequence would require a tree depth of 12, and storing every intermediate node would quickly deplete GPU VRAM.

To solve this, **Qwen3.5** utilizes a **Chunked Parallel Scan**. This approach maintains logarithmic efficiency while staying within practical memory limits.

---

### **How Chunking Works**

The process breaks the global problem into local "mini-problems" that are solved in parallel, then bridged together.

1. **Sequence Division**: The long sequence ($N$) is divided into fixed-size chunks (e.g., $C = 64$ tokens per chunk).
2. **Intra-chunk Scan (Local)**: A complete parallel scan is performed **independently** inside every chunk simultaneously. This produces:
* **Combined Chunk Map ($F_i$):** An affine pair $(A_i^c, b_i^c)$ that represents the total transformation of the entire chunk.
* **Internal Maps ($G_{i,j}$):** For every token $j$ in chunk $i$, a map representing the transformation from the *start of that chunk* to that token.


3. **Inter-chunk Scan (Global)**: We treat each chunk as a single "super-step." We perform an associative scan on the sequence of chunk maps $F_1, F_2, \dots, F_k$. This yields a **Prefix Map ($P_i$)** for each chunk:

$$P_1 = (I,0),\quad P_2 = F_1,\quad P_3 = F_2 \circ F_1, \dots$$


4. **Prefix Application**: Each chunk now receives its true starting state $s_i = P_i(h_0)$. We apply this to the internal maps to get the final hidden state for every token:

$$h_{i,j} = G_{i,j}(s_i) = A_{i,j}^G s_i + b_{i,j}^G$$



---

### **Concrete Example: 16 Tokens (Chunk Size = 4)**

Imagine 16 tokens divided into 4 chunks (1–4, 5–8, 9–12, 13–16).

#### **Step 1: Intra-chunk Scans**

Each chunk performs a 4-token scan.

* **Chunk 1** calculates its total "recipe" $F_1$ and internal steps $G_{1,1 \dots 4}$.
* **Chunk 2** does the same, calculating $F_2$ and $G_{2,1 \dots 4}$ (assuming it starts from zero).

#### **Step 2: Inter-chunk Scan (The Bridge)**

We run the associative scan on the 4 chunk summaries ($F_1, F_2, F_3, F_4$):

* **Prefix for Chunk 2:** $P_2 = F_1$
* **Prefix for Chunk 3:** $P_3 = F_2 \circ F_1$

#### **Step 3: Apply Prefixes**

Now, Chunk 2 knows it didn't actually start from zero; it started from $s_2 = F_1(h_0)$. It simply updates its internal tokens:


$$h_{2,j} = G_{2,j}(s_2)$$


This is a single matrix-vector multiplication and addition per token—highly efficient for GPU tensor cores.

---
