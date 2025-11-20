# Music Generation (Generate.py)

The `Generate.py` script provides the full logic for creating new musical sequences using the trained H-LSTM model. It includes **four distinct generation strategies**, each balancing determinism and creativity differently. These methods control how the next event is selected from the model’s output probability distribution.

---

## 1. Greedy Search

### **Method**
Always selects the single most probable event at each timestep.

### **Strategy**
- Deterministic  
- Picks `argmax(probabilities)` at every step

### **Output**
Produces the most likely sequence according to the model.

### **Effect**
- Often repetitive  
- Lacks global structure  
- Easily falls into loops or overly predictable phrases

---

## 2. Temperature Sampling

### **Method**
Applies a temperature parameter **τ** to adjust the “sharpness” or randomness of the probability distribution.

### **Strategy**
- For temperature **τ > 1**:  
  Increases randomness; low-probability events become more likely.
- For temperature **τ < 1**:  
  Makes the distribution peakier; moves closer to Greedy Search.

### **Effect**
- Produces more diverse and expressive sequences  
- Still guided by the model's learned probabilities  
- Useful for generating stylistically varied music

---

## 3. Top-K Sampling

### **Method**
Limits the sampling space to the **K most probable tokens**.

### **Strategy**
- Sort vocabulary by probability  
- Keep only the top **K**  
- Sample from this restricted set

### **Parameter**
- **K** (e.g., K = 10 keeps only the 10 highest-probability next events)

### **Effect**
- Prevents rare, musically implausible events  
- Still allows creative variation  
- More stable than pure temperature sampling

---

## 4. Nucleus Sampling (Top-P Sampling)

### **Method**
Selects from the **smallest set of events whose cumulative probability ≥ P**.

### **Strategy**
- Sort events by probability  
- Accumulate probabilities until they exceed **P**  
- Sample from this adaptive subset

### **Parameter**
- **P** (e.g., P = 0.9 means the sampling pool contains events totaling 90% of the probability mass)

### **Effect**
- Sampling pool adapts dynamically  
- When the model is confident → small pool  
- When uncertain → larger pool  
- Balances creativity and coherence across diverse musical contexts

---

## Post-Processing

After generating the event sequence:

1. Events are **converted back into MIDI** format.
2. MIDI is then converted into **WAV audio** for listening and evaluation.
3. All outputs pass through a final **constraint enforcement step**, ensuring the sequence respects musical rules defined for the model.

This ensures that, regardless of sampling method, the final output remains musically valid and stylistically consistent.
