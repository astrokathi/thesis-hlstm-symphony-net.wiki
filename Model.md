# H-LSTM Model Architecture (Model.py)

The core of this work is the **3-layered Hierarchical Long Short-Term Memory (H-LSTM)** network. It is designed to overcome the limitations of standard LSTMs in capturing musical structure over long sequences by explicitly modeling macro-level dependencies.

---

## Overview of the Hierarchical Structure

The H-LSTM consists of **three interconnected LSTM layers**, each responsible for a different temporal or conceptual level of the music:

### **1. Structural (Macro) Layer — Top**
Handles long-term musical structure such as **phrases** and **sections**.

### **2. Rhythmic (Intermediate) Layer — Middle**
Models rhythmic progression, tempo-related behavior, and medium-range dependencies.

### **3. Micro-Level (Event) Layer — Bottom**
Generates fine-grained **musical events** such as:
- Note-On  
- Note-Off  
- Time-Shift  

This layer is responsible for predicting the next event token.

---

## Key Components

### **1. Embeddings**
All event tokens (Style, Instrument, Pitch, etc.) are converted into dense vectors through embedding layers.  
This allows the network to learn distributed representations of musical attributes.

---

### **2. LSTM Layers**

Each layer is a standard PyTorch LSTM. Their hierarchical nature comes from how they exchange hidden states:

#### **Input to Structural Layer**
Receives macro-level tokens such as:
- Style  
- Phrase/Section  

#### **Input to Rhythmic Layer**
Receives:
- The hidden state of the Structural Layer  
- Rhythm-related event tokens  

This allows rhythmic decisions to be shaped by overall structure.

#### **Input to Micro-Level Layer**
Receives:
- The hidden state of the Rhythmic Layer  
- Event-level tokens (Note-On/Off, Time-Shift)

This ensures each predicted event reflects both rhythm and global musical structure.

---

### **3. Output Layer (Softmax)**

The output of the Micro-Level Layer is fed into a:
- **Linear layer**, then  
- **Softmax**, producing a probability distribution over the complete vocabulary.

This distribution determines the next event in the sequence.

---

### **4. Style and Instrument Conditioning**

The model treats **Style** and **Instrument** as explicit conditioning inputs.  
During training and generation, tokens such as:
- `Contemporary`, `Classical` used as 1 and 0
- `Piano`, `Violin`  will be used against its midi instrument index which is in the range of 0-127

are passed directly into the model to steer the output behavior.

This ensures controllable generation aligned with the chosen musical attributes.

---

## Implementation Notes

The implementation in **Model.py** uses PyTorch and ensures:

- The three LSTM layers follow the hierarchical flow of information.  
- Hidden and cell states (`h` and `c`) are passed between levels.  
- The forward pass respects the top → middle → bottom dependency chain.

This design enables the model to capture long-term coherence while also handling detailed event prediction.
